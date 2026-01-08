from __future__ import annotations
import os
import base64
import imghdr
from typing import Optional, Sequence, Tuple, Dict, Any, List
import settings
from llm_schema import CaseCheckResult


ALLOWED_CATEGORIES: Tuple[str, ...] = (
    "堆置土石方",
    "新增建物",
    "天災",
    "傾倒廢棄物",
    "作物變化",
    "道路變化",
    "自然植被改變",
    "整地",
    "其他",
)


def detect_mime(image_bytes: bytes) -> str:
    kind = imghdr.what(None, h=image_bytes)
    if kind == "jpeg":
        return "image/jpeg"
    if kind == "png":
        return "image/png"
    if kind == "gif":
        return "image/gif"
    if kind == "webp":
        return "image/webp"
    return "image/jpeg"


def to_data_url(image_bytes: bytes, mime: str) -> str:
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def build_prompt(case_id: str, category: str, desc: str) -> str:
    allowed = "、".join(ALLOWED_CATEGORIES)
    return f"""
你是土地變異回報審查助理。你會拿到：
1) 變異類型（固定選項）
2) 內容描述（文字）
3) 現地照片（可能有/可能沒有）

任務：
A. 判斷「變異類型」與「內容描述」是否吻合（type_vs_desc: match/mismatch/uncertain）
B. 判斷「內容描述」與「現地照片」是否吻合（desc_vs_photo: match/mismatch/uncertain/no_image）
C. 綜合給 overall（consistent / inconsistent / uncertain）
D. 若不一致，建議 suggested_category（必須從允許清單選；或留空）
E. 若照片資訊不足：用 uncertain 或 no_image，不要硬猜。

允許的變異類型清單：{allowed}

請列出：
- issues：不一致/可疑點（簡短條列）
- photo_observations：照片中客觀可見重點（簡短條列；無圖則空）
- confidence：0~1（越高越確定）

Case:
- case_id: {case_id}
- provided_category: {category}
- description: {desc}
""".strip()


# -----------------------
# OpenAI
# -----------------------
def call_openai(
    case_id: str,
    category: str,
    desc: str,
    image_bytes: Optional[bytes],
    model: str,
) -> CaseCheckResult:
    """
    Uses OpenAI Responses API Structured Outputs parse with Pydantic. :contentReference[oaicite:4]{index=4}
    Image input via input_image with base64 data URL. :contentReference[oaicite:5]{index=5}
    """
    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    prompt = build_prompt(case_id, category, desc)
    #print(prompt)

    content: List[Dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    # for i in content:
    #     print(i)
    #     print("-------------------------")
    ###print(content)
    print(content)
    if image_bytes:
        mime = detect_mime(image_bytes)
        content.append({"type": "input_image", "image_url": to_data_url(image_bytes, mime)})

    #print(content)

    # Structured Outputs parse
    ###https://platform.openai.com/docs/guides/structured-outputs
    resp = client.responses.parse(
        model=model,
        input=[{"role": "user", "content": content}],
        text_format=CaseCheckResult,
    )

    result: CaseCheckResult = resp.output_parsed
    print(result)
    # Hard-guard suggested_category
    if result.suggested_category and result.suggested_category not in ALLOWED_CATEGORIES:
        result.suggested_category = None

    return result


# -----------------------
# Gemini
# -----------------------
def call_gemini(
    case_id: str,
    category: str,
    desc: str,
    image_bytes: Optional[bytes],
    model: str,
) -> CaseCheckResult:
    """
    Gemini structured outputs using response_json_schema. :contentReference[oaicite:6]{index=6}
    Pass inline image bytes via types.Part.from_bytes. :contentReference[oaicite:7]{index=7}
    """
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key)

    prompt = build_prompt(case_id, category, desc)

    parts = []
    # Gemini examples show image bytes can be included in contents.
    if image_bytes:
        mime = detect_mime(image_bytes)
        parts.append(types.Part.from_bytes(data=image_bytes, mime_type=mime))
    parts.append(prompt)

    response = client.models.generate_content(
        model=model,
        contents=parts,
        config={
            "response_mime_type": "application/json",
            "response_json_schema": CaseCheckResult.model_json_schema(),
        },
    )

    result = CaseCheckResult.model_validate_json(response.text)

    if result.suggested_category and result.suggested_category not in ALLOWED_CATEGORIES:
        result.suggested_category = None

    return result


# -----------------------
# Router / fallback
# -----------------------
def call_with_fallback(
    case_id: str,
    category: str,
    desc: str,
    image_bytes: Optional[bytes],
    prefer: str = "openai",
    openai_model: str = "gpt-4o-2024-08-06",
    gemini_model: str = "gemini-2.5-flash",
) -> Tuple[Optional[CaseCheckResult], str, str]:
    """
    Returns (result, provider_used, error_message_if_any)
    """
    order = ["openai", "gemini"] if prefer == "openai" else ["gemini", "openai"]
    last_err = ""

    for provider in order:
        try:
            if provider == "openai":
                return call_openai(case_id, category, desc, image_bytes, openai_model), "openai", ""
            else:
                return call_gemini(case_id, category, desc, image_bytes, gemini_model), "gemini", ""
        except Exception as e:
            last_err = f"{provider} failed: {e}"

    return None, "none", last_err
