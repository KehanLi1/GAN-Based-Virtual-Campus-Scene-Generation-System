"""中央意图路由:自然语言 → {intent, weights} 的结构化指令。

把用户的中文输入送进 GLM-4-Flash,在严格 JSON 输出约束下产出:
  - intent  : "generate"(走 StyleGAN2 生成) 或 "qa"(走 LLaVA 视觉问答)
  - weights : generate 路径下作为 StyleGAN2 隐空间方向向量的线性叠加系数,
              键名被白名单 SUPPORTED_FEATURES 约束,确保命中 directions/*.pt
"""

import json
import os
import urllib.error
import urllib.request

_LLAVA_LANG_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
_LLAVA_LANG_ENDPOINT = "glm-4-flash"  


def _read_llava_key():
    # 优先读环境变量,缺失时回落到内置开发密钥,便于本地调试
    return os.environ.get("LLAVA_API_KEY") or "660b3b9d047a498691e208d5903bf08c.9P0Fp9iF1cc34nXB"


SUPPORTED_FEATURES = [
    "黑白老照片", "高饱和鲜艳", 
    "古典红砖", "现代玻璃幕墙", "建筑特写", 
    "晴朗蓝天", "阴天灰白", "夜景灯光", 
    "绿树成荫", "秋冬枯黄", "无树纯建筑", 
    "广阔天空", "空旷广场", "远景鸟瞰", "拥挤密集"
]

SYSTEM_PROMPT = f"""
你是一个智能校园系统的中央路由大脑。
你需要判断用户的输入意图是【请求生成新校园图片】还是【针对图片进行提问/评价】。

【特征库】: {SUPPORTED_FEATURES}

【输出规范】:
必须严格只输出 JSON 格式字典，严禁包含 Markdown 标记，包含两个字段：
1. "intent": 必须是 "generate" (请求画图/生成) 或 "qa" (提问/评价图里的内容)。
2. "weights": 如果是 generate，提取特征权重（如 {{"空旷广场": 3.0}}，必须来自特征库）；如果是 qa，固定输出 {{}}。

【示例】:
输入: "给我画一张古典的夜景校园"
输出: {{"intent": "generate", "weights": {{"古典红砖": 4.0, "夜景灯光": 4.5}}}}
输入: "这张图里的天气怎么样？" / "请详细分析这张校园照片"
输出: {{"intent": "qa", "weights": {{}}}}
"""

def _llava_lang_completions(
    messages: list[dict[str, str]], temperature: float = 0.1
) -> dict | None:
    """LLaVA 语言塔推理:OpenAI 兼容 chat/completions 接口的 UTF-8 安全封装。

    显式以 UTF-8 编码 JSON 后通过 urllib 发送,避免 Windows 默认 ASCII 编码
    在中文 prompt 上导致的 UnicodeEncodeError。
    """
    api_key = _read_llava_key()
    if not api_key:
        return None

    payload = {
        "model": _LLAVA_LANG_ENDPOINT,
        "messages": messages,
        "temperature": temperature,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        _LLAVA_LANG_API_URL,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json; charset=utf-8",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLaVA 语言塔 HTTP {e.code}: {err_body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"LLaVA 语言塔 网络错误: {e}") from e

    return json.loads(raw)


def parse_user_intent(user_input):
    """中央路由大脑:自然语言 → {intent, weights}。

    调用 LLM 输出严格 JSON,intent 决定走 StyleGAN 生成还是 LLaVA 视觉问答;
    generate 路径下 weights 即为 StyleGAN2 隐空间方向向量的线性叠加系数。
    """
    if not _read_llava_key():
        print("⚠️ 未配置 LLaVA 推理密钥，跳过意图解析")
        return {}

    text = (user_input or "").strip()
    if not text:
        return {}
    if len(text) > 4000:
        text = text[:4000]

    raw_content = ""
    try:
        result = _llava_lang_completions(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            temperature=0.1,
        )
        if result is None:
            return {}

        err = result.get("error")
        if err:
            print(f"❌ LLaVA 语言塔返回错误: {err}")
            return {}

        choices = result.get("choices") or []
        if not choices:
            return {}

        msg = choices[0].get("message") or {}
        raw_content = (msg.get("content") or "").strip()
        if not raw_content:
            return {}

        # 模型偶尔会包裹 ```json ... ``` Markdown 代码块,需先剥离再解析
        clean_content = raw_content.replace("```json", "").replace("```", "").strip()

        weights = json.loads(clean_content)
        if not isinstance(weights, dict):
            return {}

        return weights

    except json.JSONDecodeError as e:
        print(f"❌ 解析失败（JSON 无效）: {e}\n模型原始返回内容: {raw_content}")
        return {}
    except Exception as e:
        print(f"❌ 解析失败: {e}")
        return {}