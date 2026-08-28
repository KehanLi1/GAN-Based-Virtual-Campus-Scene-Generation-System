"""校园 AI 系统 Web 服务入口。

三条核心流水线:
  1) StyleGAN2-ADA 隐空间编辑生成校园图
  2) LLaVA多模态视觉问答
  3) GLM-4 文本扩写提示词
中央路由 `parse_user_intent` 决定每轮走 1) 还是 2)。
"""

import os
import sys
import torch
import time
import uuid
import json
import sqlite3
import html
import base64
import re
from collections import Counter
from contextlib import contextmanager
from io import BytesIO

from PIL import Image
from flask import Flask, request, Response, render_template, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from itsdangerous import URLSafeTimedSerializer
from zhipuai import ZhipuAI as _LlavaTextClient

from intent_router import parse_user_intent, _read_llava_key


# 触发"问图"路径的关键词:命中即跳过 LLM 意图解析,直接走 LLaVA 视觉问答
QA_KEYWORDS = ("分析", "点评", "描述", "这张图", "天气怎样", "什么风格")

# 与前端面板对齐的标准特征名,用于在旧消息中通过文本扫描兜底统计特征出现频次
CANONICAL_FEATURES = (
    '古典红砖', '夜景灯光', '广阔天空', '建筑', '建筑特写', '拥挤密集',
    '无树纯建筑', '晴天', '晴朗蓝天', '树木', '沙地', '现代玻璃幕墙',
    '秋冬枯黄', '空旷', '空旷广场', '绿树成荫', '远景鸟瞰', '阴天灰白',
    '高饱和鲜艳', '黑白老照片',
)

_IMG_SRC_RE = re.compile(r"<img[^>]+src='([^']+)'")
_PROMPT_RE = re.compile(r"🎓</span>\s*<span[^>]*>([^<]+)</span>")

_ANALYSIS_RE = re.compile(
    r"<div class='llava-analysis'[^>]*>(.*?)</div>\s*$|</b><br><br>(.*?)</div>",
    re.DOTALL,
)
_DATA_FEAT_RE = re.compile(r'data-feat="([^"]*)"')
_FEAT_CHIP_RE = re.compile(r"✦\s*([^\s<,]+)")


def sse(payload: dict) -> str:
    """将 payload 序列化为 SSE 事件字符串。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "campus_chat.db")


os.environ['STYLEGAN_NO_CUSTOM_OP'] = '1'


STYLEGAN_DIR = os.path.join(BASE_DIR, "stylegan2-ada-pytorch")
if STYLEGAN_DIR not in sys.path:
    sys.path.append(STYLEGAN_DIR)

import dnnlib  # pyright: ignore[reportMissingImports]
import legacy  # pyright: ignore[reportMissingImports]



device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"✅ 正在使用设备: {device} ")

MODEL_PATH = os.path.join(BASE_DIR, "campus_generator.pkl")
print("🚀 正在加载 StyleGAN2 模型到显卡...")
try:
    with dnnlib.util.open_url(MODEL_PATH) as f:
        G = legacy.load_network_pkl(f)['G_ema'].to(device)
    print("✅ 模型加载成功！")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    G = None

# 加载 directions/ 下所有 .pt 隐空间方向向量,文件名即特征名(去 dir_ 前缀)
DIRECTIONS_DIR = os.path.join(BASE_DIR, "directions")
directions = {}
if os.path.isdir(DIRECTIONS_DIR):
    for file in os.listdir(DIRECTIONS_DIR):
        if not file.endswith('.pt'):
            continue
        name = file[len('dir_'):-len('.pt')] if file.startswith('dir_') else file[:-len('.pt')]
        directions[name] = torch.load(os.path.join(DIRECTIONS_DIR, file), map_location=device)
print(f"✅ 成功加载 {len(directions)} 个特征向量: {list(directions.keys())}")


print("🚀 正在加载本地 LLaVA 多模态权重 (CLIP + Qwen3 + stage2)...")

_LLAVA_TEXT_ENDPOINT = "glm-4"
_LLAVA_VISION_ENDPOINT = "glm-4v-flash"

llava_runner = None

try:
    _LLAVA_API_KEY = _read_llava_key()
    text_client = _LlavaTextClient(api_key=_LLAVA_API_KEY) if _LLAVA_API_KEY else None
except Exception as e:
    print(f"❌ 文本扩写客户端初始化失败: {e}")
    text_client = None

def llava_qa_stream(prompt, pil_image):
    """SSE 事件生成器：调用本地 LLaVA 多模态模型回答关于图片的问题"""
    yield sse({'token': '👁️ 正在观察图片...\n', 'type': 'thinking'})

    if text_client is None:
        yield sse({'done': True, 'message': '❌ 感知大脑未加载'})
        return

    try:
        yield sse({'token': '🧠 正在进行多模态逻辑推理...\n', 'type': 'thinking'})

        buf = BytesIO()
        pil_image.save(buf, format="JPEG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        response = text_client.chat.completions.create(
            model=_LLAVA_VISION_ENDPOINT,
            stream=True,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt or "请描述这张图片"},
                ],
            }],
        )

        chunks = []
        for ev in response:
            piece = ev.choices[0].delta.content or ""
            if not piece:
                continue
            chunks.append(piece)
            yield sse({'token': piece, 'type': 'answer'})

        answer = "".join(chunks).strip()

        # 把多余空行折叠成段落,再用 <p> 渲染,避免连续 <br><br> 撑出大空白
        answer = re.sub(r'\n{3,}', '\n\n', answer)
        paragraphs = [p.strip() for p in answer.split('\n\n') if p.strip()]
        body_html = "".join(
            f"<p style='margin:0 0 8px; line-height:1.65;'>{html.escape(p).replace(chr(10), '<br>')}</p>"
            for p in paragraphs
        )

        # llava-analysis 是图库识别此条点评的锚点 class,供 /api/gallery JOIN 时定位
        final_html = (
            "<div class='llava-analysis' style='background:#2a2b32; padding:14px 16px; "
            "border-radius:10px; border-left:4px solid #19c37d; color:#ececf1;'>"
            f"{body_html}"
            "</div>"
        )

        yield sse({'done': True, 'message': final_html})

    except Exception as e:
        yield sse({'done': True, 'message': f'❌ 推理失败: {e}'})


app = Flask(
    __name__,
    template_folder="UI",
    static_folder="UI",
    static_url_path="/UI",
)
_flask_secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "campus-ai-dev-secret-change-in-production"
)
app.secret_key = _flask_secret_key
token_signer = URLSafeTimedSerializer(_flask_secret_key, salt="campus-auth-v1")


def get_db():
    """建立 SQLite 连接:开启外键约束、行结果改用 Row 便于按列名取值。"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def db_session():
    """`with` 语法糖,确保连接最终被关闭,避免 SQLite 文件锁残留。"""
    conn = get_db()
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """首次启动建表:users / chat_sessions / chat_messages,并尝试老库迁移。"""
    conn = get_db()
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chat_sessions (
            session_id TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY (session_id) REFERENCES chat_sessions(session_id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()
    _migrate_users_password_column(conn)
    conn.close()


def _migrate_users_password_column(conn):
    """老库兼容:把早期明文 `password` 字段平滑迁移到 `password_hash`。"""
    rows = conn.execute("PRAGMA table_info(users)").fetchall()
    if not rows:
        return
    col_names = {r[1] for r in rows}
    if "password_hash" in col_names:
        return
    if "password" not in col_names:
        return
    try:
        conn.execute("ALTER TABLE users ADD COLUMN password_hash TEXT")
        conn.execute(
            """
            UPDATE users
            SET password_hash = password
            WHERE password IS NOT NULL AND trim(password) != ''
            """
        )
        conn.commit()
        print("✅ 已迁移 users 表")
    except sqlite3.OperationalError as e:
        print(f"⚠️ users 表迁移未执行: {e}")


init_db()


def normalize_weights(raw):
    """限定权重为 float 且裁剪到 [-5, 5],防止 LLM 返回越界值导致生成图崩坏。"""
    if not isinstance(raw, dict):
        return {}
    out = {}
    for k, v in raw.items():
        try:
            w = float(v)
        except (TypeError, ValueError):
            continue
        out[k] = max(-5.0, min(5.0, w))
    return out


def campus_generation_stream(prompt):
    """SSE 事件生成器:LLM 解析意图 → StyleGAN2 加权融合生成校园图。"""
    yield sse({'token': '🧠 正在解析您的意图...\n', 'type': 'thinking'})

    parsed = parse_user_intent(prompt)
    raw_weights = parsed.get("weights", {}) if isinstance(parsed, dict) else {}
    weights = normalize_weights(raw_weights)
    if weights:
        weight_info = ", ".join(f"{k}({v})" for k, v in weights.items())
        yield sse({'token': f'✨ 解析完成！正在组合特征：{weight_info}。发送到 GPU 渲染...\n', 'type': 'thinking'})
    else:
        yield sse({'token': '✨ 未检测到明显特征，采用随机模式渲染...\n', 'type': 'thinking'})

    yield sse({'token': '🖥️ 正在使用 RTX 3060 显卡渲染图像，请稍候...\n', 'type': 'thinking'})

    if G is None:
        err = "<p style='color:red;'>❌ 模型未加载成功，无法生成图片。请检查启动日志。</p>"
        yield sse({'done': True, 'message': err})
        return

    try:
        # ===== 核心算法:StyleGAN2 隐空间方向向量加权融合 =====
        # 1) 采样随机隐向量 z,经 mapping 网络映射到解耦的 W 空间
        z = torch.randn([1, G.z_dim]).to(device)
        c = None
        w = G.mapping(z, c, truncation_psi=0.7, truncation_cutoff=8)
        # 2) 在 W 空间叠加 LLM 解析出的特征方向向量,实现可控语义编辑
        for key, weight in weights.items():
            if key in directions:
                w += weight * directions[key]
        # 3) synthesis 网络将编辑后的 W 解码为 RGB 图像
        img_tensor = G.synthesis(w, noise_mode='const')[0]
        img_array = (img_tensor.permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).to(torch.uint8).cpu().numpy()
        img_pil = Image.fromarray(img_array, 'RGB')
        unique_filename = f"campus_{uuid.uuid4().hex[:8]}.jpg"
        out_dir = os.path.join(BASE_DIR, "UI", "outputs")
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, unique_filename)
        img_pil.save(save_path)
    except Exception as e:
        err = f"<p style='color:red;'>❌ 本地 GPU 生成崩溃: {html.escape(str(e))}</p>"
        yield sse({'done': True, 'message': err})
        return

    img_url = f"/UI/outputs/{unique_filename}"
    safe_prompt = html.escape((prompt or "")[:500], quote=True)

    # 把本次使用的特征以 data-feat 隐藏属性 + 可见占比条嵌入卡片,供后续统计/审阅复用
    feat_names = list(weights.keys()) if weights else []
    feat_attr = html.escape(",".join(feat_names), quote=True)
    feat_chips = ""
    if feat_names:
        abs_total = sum(abs(v) for v in weights.values()) or 1.0
        pairs = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
        rows_html = []
        for name, val in pairs:
            pct = abs(val) / abs_total * 100
            safe_name = html.escape(name)
            rows_html.append(
                "<div style='display:flex; align-items:center; gap:8px; margin:4px 0; font-size:0.72rem; color:#cfd8e6;'>"
                f"<span style='flex:0 0 88px; color:#4fc3f7;'>✦ {safe_name}</span>"
                "<div style='flex:1; height:6px; background:rgba(255,255,255,0.08); border-radius:3px; overflow:hidden;'>"
                f"<div style='width:{pct:.1f}%; height:100%; background:linear-gradient(90deg,#4fc3f7,#19c37d);'></div>"
                "</div>"
                f"<span style='flex:0 0 42px; text-align:right; color:#a0c4d8;'>{pct:.1f}%</span>"
                "</div>"
            )
        feat_chips = (
            "<div style='margin-bottom:12px; padding:10px 12px; background:rgba(15,52,96,0.35); border-radius:10px;'>"
            "<div style='font-size:0.72rem; color:#8fb3d1; margin-bottom:4px; letter-spacing:0.5px;'>🎯 特征占比</div>"
            + "".join(rows_html) +
            "</div>"
        )

    final_message = (
        f"<div data-feat=\"{feat_attr}\" style='background:linear-gradient(135deg,#1a1a2e,#16213e); padding:20px; border-radius:16px; border:1px solid #0f3460; max-width:520px;'>"
        "<div style='display:flex; align-items:center; margin-bottom:12px; gap:8px;'>"
        "<span style='font-size:1.4rem;'>🎓</span>"
        f"<span style='color:#e0e0e0; font-size:0.9rem; font-weight:600;'>{safe_prompt}</span>"
        "</div>"
        f"<img src='{img_url}' style='width:100%; border-radius:12px; display:block; box-shadow:0 4px 20px rgba(0,0,0,0.5); margin-bottom:12px;'>"
        f"{feat_chips}"
        "<div style='display:flex; justify-content:space-between; align-items:center; flex-wrap: wrap; gap: 8px;'>"
        "<div>"
        f"<button type='button' onclick=\"downloadWithPicker('{img_url}', '{unique_filename}')\" style='background:#4fc3f7; color:#1a1a2e; border:none; padding:6px 14px; border-radius:8px; font-size:0.8rem; font-weight:bold; cursor:pointer; box-shadow:0 2px 8px rgba(79,195,247,0.3); margin-right:8px;'>💾 保存</button>"
        f"<button type='button' onclick='requestAnalysis()' style='background:#19c37d; color:#fff; border:none; padding:6px 14px; border-radius:8px; font-size:0.8rem; font-weight:bold; cursor:pointer; box-shadow:0 2px 8px rgba(25,195,125,0.3);'>🔍 专家点评</button>"
        "</div>"
        "<span style='color:#666; font-size:0.72rem;'>🚀 渲染成功！</span>"
        "</div>"
        "</div>"
    )
    yield sse({'done': True, 'message': final_message})


# ========== 用户认证与会话路由 ==========
def current_user():
    """从 Authorization Bearer 头解出已签名 token,返回 {uid, username} 或 None。"""
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth[7:].strip()
    if not token:
        return None
    try:
        # token 30 天有效,过期或被篡改则 loads 抛异常
        return token_signer.loads(token, max_age=86400 * 30)
    except Exception:
        return None


def require_login():
    """所有 /api 路由的统一登录守卫:未登录直接返回 401。"""
    u = current_user()
    if not u:
        return None, (jsonify({"error": "未授权"}), 401)
    return u, None


def session_owned_by_user(conn, session_id, user_id):
    """会话归属校验:防止 A 用户通过猜测 session_id 越权访问 B 的会话。"""
    row = conn.execute(
        "SELECT user_id FROM chat_sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    return row is not None and row["user_id"] == user_id


@app.route("/")
def index():
    return render_template("multichat.html")

@app.route("/multichat.html")
def multichat_page():
    return render_template("multichat.html")

@app.route("/login.html")
def login_page():
    return render_template("login.html")

@app.route("/register.html")
def register_page():
    return render_template("register.html")


def _password_login_ok(row, password):
    """校验密码,并将历史明文密码透明升级为哈希存储。"""
    stored = row.get("password_hash") or row.get("password") or ""
    if isinstance(stored, bytes):
        stored = stored.decode("utf-8", errors="replace")
    if not stored:
        return False
    try:
        if check_password_hash(stored, password):
            return True
    except (ValueError, TypeError):
        pass
    # 旧账号若仍以明文存储,验证通过时立即重写为哈希,避免明文长期驻留数据库
    if stored == password:
        uid = row.get("id")
        if uid is not None:
            try:
                ph = generate_password_hash(password)
                with db_session() as conn:
                    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (ph, uid))
                    conn.commit()
            except Exception as exc:
                print(f"⚠️ 明文密码升级为哈希失败: {exc}")
        return True
    return False


@app.route("/register", methods=["POST"])
def register():
    """注册:校验长度 → 密码哈希 → 写入 users 表(用户名唯一约束触发 409)。"""
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    if len(username) < 3:
        return "用户名至少需要3个字符", 400
    if len(password) < 6:
        return "密码至少需要6个字符", 400
    ph = generate_password_hash(password)
    try:
        with db_session() as conn:
            conn.execute("INSERT INTO users (username, password_hash) VALUES (?, ?)", (username, ph))
            conn.commit()
    except sqlite3.IntegrityError:
        return "用户名已存在", 409
    return jsonify({"ok": True})


@app.route("/login", methods=["POST"])
def login():
    """登录:支持 form 和 json 两种入参,成功后签发 30 天有效 Bearer token。"""
    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    if not username and request.is_json:
        body = request.get_json(silent=True) or {}
        username = (body.get("username") or "").strip()
        password = body.get("password") or ""

    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        r = dict(row) if row else None

    if not r:
        return "用户名或密码错误", 401
    if not _password_login_ok(r, password):
        return "用户名或密码错误", 401

    uid = r.get("id")
    uname = r.get("username")
    if uid is None or uname is None:
        return "账号数据异常，请联系管理员或重新注册", 500

    token = token_signer.dumps({"uid": uid, "username": uname})
    return jsonify({"token": token, "username": uname})


@app.route("/api/sessions", methods=["GET"])
def api_list_sessions():
    """列出当前用户的全部会话(按创建时间倒序),附带每个会话的消息条数。"""
    user, err = require_login()
    if err:
        return err
    assert user is not None
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT s.session_id, s.title, s.created_at,
                   (SELECT COUNT(*) FROM chat_messages m WHERE m.session_id = s.session_id) AS turn_count
            FROM chat_sessions s
            WHERE s.user_id = ?
            ORDER BY s.created_at DESC
            """,
            (user["uid"],),
        ).fetchall()
    return jsonify([{"session_id": r["session_id"], "title": r["title"], "turn_count": r["turn_count"]} for r in rows])


@app.route("/api/sessions/new", methods=["POST"])
def api_new_session():
    """新建会话:UUID 作主键,初始标题"新对话",首次发消息时被截断为前 40 字。"""
    user, err = require_login()
    if err:
        return err
    assert user is not None
    sid = str(uuid.uuid4())
    now = time.time()
    with db_session() as conn:
        conn.execute(
            "INSERT INTO chat_sessions (session_id, user_id, title, created_at) VALUES (?, ?, ?, ?)",
            (sid, user["uid"], "新对话", now),
        )
        conn.commit()
    return jsonify({"session_id": sid})


@app.route("/api/sessions/<session_id>", methods=["DELETE"])
def api_delete_session(session_id):
    """删除会话(连带 chat_messages 通过外键 ON DELETE CASCADE 一并清理)。"""
    user, err = require_login()
    if err:
        return err
    assert user is not None
    with db_session() as conn:
        if not session_owned_by_user(conn, session_id, user["uid"]):
            return jsonify({"error": "会话不存在"}), 404
        conn.execute("DELETE FROM chat_sessions WHERE session_id = ?", (session_id,))
        conn.commit()
    return jsonify({"ok": True})


# ========== 历史图库:图片 + LLaVA 视觉点评 关联查询 ==========
@app.route("/api/gallery", methods=["GET"])
def api_gallery():
    user, err = require_login()
    if err:
        return err
    assert user is not None
    
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT m.id, m.session_id, m.content, m.created_at, s.title
            FROM chat_messages m
            JOIN chat_sessions s ON m.session_id = s.session_id
            WHERE s.user_id = ? AND m.role = 'assistant' AND m.content LIKE '%<img %'
            ORDER BY m.created_at DESC
            """,
            (user["uid"],)
        ).fetchall()

    gallery = []
    with db_session() as conn2:
        for r in rows:
            content = r["content"]

            # 提取卡片中的图片 URL
            img_match = _IMG_SRC_RE.search(content)
            if not img_match:
                continue
            img_url = img_match.group(1)

            # 提取用户当时的提示词
            prompt_match = _PROMPT_RE.search(content)
            prompt = prompt_match.group(1) if prompt_match else "未命名"

            # 关联同会话中后续生成的 LLaVA 点评气泡(若用户尚未点击点评则保持占位文本)
            analysis_text = "暂未生成描述，请在聊天记录中点击下方的“🔍 专家点评”获取。"
            # 兼容两种点评格式:新版 llava-analysis class / 旧版"校园分析专家"前缀
            analysis_row = conn2.execute(
                """
                SELECT content FROM chat_messages
                WHERE session_id = ? AND id > ? AND role = 'assistant'
                  AND (content LIKE '%llava-analysis%' OR content LIKE '%校园分析专家%')
                ORDER BY id ASC LIMIT 1
                """,
                (r["session_id"], r["id"])
            ).fetchone()

            if analysis_row:
                text_match = _ANALYSIS_RE.search(analysis_row["content"])
                if text_match:
                    raw = text_match.group(1) or text_match.group(2) or ""
                    # HTML 反序列化:<p>/<br> → 换行,其余标签剥离,实体解码,得到纯文本展示
                    raw = re.sub(r"</p>\s*<p[^>]*>", "\n\n", raw)
                    raw = re.sub(r"</?p[^>]*>", "", raw)
                    raw = raw.replace("<br>", "\n").replace("<br/>", "\n").replace("<br />", "\n")
                    raw = re.sub(r"<[^>]+>", "", raw)
                    analysis_text = html.unescape(raw).strip()

            gallery.append({
                "url": img_url,
                "prompt": html.unescape(prompt),
                "analysis": analysis_text,
                "date": time.strftime('%Y-%m-%d %H:%M', time.localtime(r["created_at"])),
                "session_title": r["title"]
            })

    return jsonify(gallery)


@app.route("/api/stats", methods=["GET"])
def api_stats():
    user, err = require_login()
    if err:
        return err

    with db_session() as conn:
        # assistant 消息含卡片(data-feat / ✦ chip),user 消息用作旧记录的兜底来源
        rows = conn.execute(
            """
            SELECT role, content FROM chat_messages
            WHERE session_id IN (SELECT session_id FROM chat_sessions WHERE user_id = ?)
            """,
            (user["uid"],)
        ).fetchall()

    total_imgs = 0
    feature_counts: Counter = Counter()

    # 特征统计三层解析,优先级由高到低,逐层兜底兼容历史数据格式
    for r in rows:
        content = r["content"] or ""
        role = r["role"]

        if role == "assistant":
            if "<img " in content:
                total_imgs += 1
            # 第 1 层:新版卡片的 data-feat 隐藏属性(最准确)
            feat_attr = _DATA_FEAT_RE.search(content)
            if feat_attr and feat_attr.group(1).strip():
                feature_counts.update(
                    name for name in (s.strip() for s in feat_attr.group(1).split(",")) if name
                )
                continue
            # 第 2 层:中期版本以 ✦ 标签 chip 渲染特征
            feature_counts.update(
                name for name in (m.strip() for m in _FEAT_CHIP_RE.findall(content)) if name
            )
        elif role == "user":
            # 第 3 层:更早期记录无任何标记,直接在用户原始 prompt 中扫描标准特征名
            for feat in CANONICAL_FEATURES:
                if feat in content:
                    feature_counts[feat] += 1

    top_features = feature_counts.most_common(10)

    return jsonify({
        "total_images": total_imgs,
        "top_features": [{"name": k, "count": v} for k, v in top_features]
    })

@app.route("/api/sessions/<session_id>/history", methods=["GET"])
def api_history(session_id):
    """拉取会话的全部消息(按 id 升序),前端用于渲染历史记录。"""
    user, err = require_login()
    if err:
        return err
    assert user is not None
    with db_session() as conn:
        if not session_owned_by_user(conn, session_id, user["uid"]):
            return jsonify({"error": "会话不存在"}), 404
        rows = conn.execute(
            "SELECT role, content FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
    return jsonify([{"role": r["role"], "content": r["content"]} for r in rows])


@app.route("/api/sessions/<session_id>/chat/stream", methods=["POST"])
def api_chat_stream(session_id):
    """主聊天入口(SSE 流式):落库用户消息 → 路由意图 → 推流助手回复 → 落库。"""
    user, err = require_login()
    if err:
        return err
    assert user is not None

    data = request.get_json(silent=True) or {}
    prompt = (data.get("message") or "").strip()
    image_base64 = data.get("image_base64")

    if not prompt and not image_base64:
        return jsonify({"error": "消息或图片不能为空"}), 400
    if len(prompt) > 4000:
        return jsonify({"error": "消息过长（最多 4000 字）"}), 400

    with db_session() as conn:
        if not session_owned_by_user(conn, session_id, user["uid"]):
            return jsonify({"error": "会话不存在"}), 404
        title_row = conn.execute(
            "SELECT title FROM chat_sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if title_row and title_row["title"] == "新对话":
            short = prompt[:40] + ("…" if len(prompt) > 40 else "")
            if not short and image_base64:
                short = "图片分析"
            conn.execute("UPDATE chat_sessions SET title = ? WHERE session_id = ?", (short, session_id))

        now = time.time()
        display_prompt = "📎 [图片] " + prompt if image_base64 else prompt

        conn.execute(
            "INSERT INTO chat_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (session_id, "user", display_prompt, now),
        )
        conn.commit()

    def generate():
        assistant_html = ""
        try:
            stream_func = None

            # ===== 中央意图路由:决定本轮走 LLaVA 视觉问答还是 StyleGAN 生成 =====
            if image_base64:
                # 路径 A:用户上传了图片,直接走多模态视觉问答
                _, encoded = image_base64.split(",", 1)
                img_data = base64.b64decode(encoded)
                pil_image = Image.open(BytesIO(img_data)).convert("RGB")
                stream_func = llava_qa_stream(prompt if prompt else "请描述这张图片", pil_image)
            else:
                # 关键词命中先于 LLM 调用,降低明显问图意图的延迟与 token 消耗
                if any(kw in prompt for kw in QA_KEYWORDS):
                    intent = "qa"
                else:
                    parsed = parse_user_intent(prompt)
                    intent = parsed.get("intent", "generate")

                if intent == "qa":
                    # 路径 B:用户对历史图发问,从最近 5 条 assistant 消息中回溯最新生成图
                    with db_session() as conn:
                        rows = conn.execute(
                            "SELECT content FROM chat_messages WHERE session_id = ? AND role = 'assistant' ORDER BY id DESC LIMIT 5",
                            (session_id,),
                        ).fetchall()
                    last_img_url = None
                    for r in rows:
                        match = _IMG_SRC_RE.search(r["content"])
                        if match:
                            last_img_url = match.group(1)
                            break

                    if last_img_url:
                        filename = os.path.basename(last_img_url)
                        local_img_path = os.path.join(BASE_DIR, "UI", "outputs", filename)
                        if os.path.exists(local_img_path):
                            pil_image = Image.open(local_img_path).convert("RGB")
                            stream_func = llava_qa_stream(prompt, pil_image)
                        else:
                            stream_func = iter([sse({'done': True, 'message': '❌ 历史图片文件已丢失'})])
                    else:
                        stream_func = iter([sse({'done': True, 'message': '⚠️ 我需要看到图片才能回答你的问题。请让我画一张图，或者点击 📎 上传图片！'})])
                else:
                    # 路径 C:走 StyleGAN2 生成
                    stream_func = campus_generation_stream(prompt)

            for chunk in stream_func:
                yield chunk
                # 边推流边解析 done 事件,把最终 HTML 留作 finally 落库的内容
                raw = chunk.strip()
                if raw.startswith("data: "):
                    try:
                        payload = json.loads(raw[6:].strip())
                        if payload.get("done") and payload.get("message"):
                            assistant_html = payload["message"]
                    except json.JSONDecodeError:
                        pass
        except Exception as e:
            safe_err = html.escape(str(e), quote=True)
            err_msg = f"<p style='color:red;'>❌ 处理失败: {safe_err}</p>"
            yield sse({'done': True, 'message': err_msg})
            assistant_html = err_msg
        finally:
            # 即使客户端中途断开,只要 finally 走到这里就把 assistant 内容落库,
            # 防止刷新/断网导致历史记录与图片卡片丢失。
            if assistant_html:
                try:
                    with db_session() as conn2:
                        conn2.execute(
                            "INSERT INTO chat_messages (session_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                            (session_id, "assistant", assistant_html, time.time()),
                        )
                        conn2.commit()
                except Exception as db_err:
                    print(f"⚠️ 数据库保存失败: {db_err}")

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.route("/api/enhance_prompt", methods=["POST"])
def api_enhance_prompt():
    """调 GLM-4 语言塔,把用户随手写的短句扩写为含光影/材质/植被的专业提示词。"""
    user, err = require_login()
    if err: return err
    
    data = request.get_json()
    original_prompt = data.get("prompt", "").strip()
    if not original_prompt: return jsonify({"error": "请输入初始描述"}), 400

    try:
        # 文本扩写走智谱 GLM-4(纯文本通路),与本地 LLaVA 解耦
        if text_client is None:
            return jsonify({"error": "文本扩写客户端未初始化"}), 500
        response = text_client.chat.completions.create(
            model=_LLAVA_TEXT_ENDPOINT,
            messages=[
                {"role": "system", "content": "你是一个景观设计专家。请将用户简单的校园场景描述扩充为一段具有画面感、包含建筑风格、光影、植被细节的专业提示词。字数控制在 100 字以内，直接返回扩充后的文本。"},
                {"role": "user", "content": original_prompt}
            ]
        )
        enhanced = response.choices[0].message.content.strip()
        return jsonify({"enhanced": enhanced})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    print("✅ 系统已准备就绪！")
    print("👉 请在浏览器访问: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)