"""Multimodal VLM helpers (Google Gemini primary, OpenAI optional fallback).

Uses only Python's standard library (``urllib.request``) so no extra pip packages are
required on Raspberry Pi OS. Used for:
- Finding custom / non-COCO items during Search-and-Find (e.g. a Pikachu plushie, keys, glasses)
- Answering free-form visual questions from XiaoZhi's ``picar_look`` MCP tool
"""

from __future__ import annotations

import base64
import json
import logging
from typing import Any, Callable, Dict, Optional, Tuple
import urllib.error
import urllib.parse
import urllib.request

from .config import PatrolConfig

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def has_vlm_configured(config: PatrolConfig) -> bool:
    """Return True if either a Google Gemini or OpenAI API key is configured."""
    return bool(config.gemini_api_key.strip() or config.openai_api_key.strip())


def extract_gemini_text(parsed: Dict[str, Any]) -> str:
    """Extract non-thought text output from a Gemini ``generateContent`` JSON response."""
    candidates = parsed.get("candidates") or []
    if not candidates or not isinstance(candidates, list):
        return ""
    content = (candidates[0] or {}).get("content") or {}
    parts = content.get("parts") or []
    chunks = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought"):
            continue
        txt = part.get("text")
        if txt:
            chunks.append(str(txt))
    text = "".join(chunks).strip()
    # Strip optional markdown code fences if a model wraps JSON in ```json ... ```
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def _post_json(
    url: str,
    body: Dict[str, Any],
    headers: Dict[str, str],
    timeout_s: float = 15.0,
) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_target_with_gemini(
    jpeg_bytes: bytes,
    target_description: str,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 15.0,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _post_json,
) -> Tuple[bool, float, str]:
    """Ask Google Gemini Vision (strict JSON) whether ``target_description`` is visible."""
    if not api_key or not jpeg_bytes or not target_description.strip():
        return (False, 0.0, "")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    safe_model = urllib.parse.quote(model.strip(), safe="-._")
    url = f"{GEMINI_API_BASE}/{safe_model}:generateContent"
    body = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You inspect an indoor robot car camera frame. "
                        "Match reasonable spelling variations, toys/plushies, and English or Norwegian names. "
                        'Reply ONLY with JSON: {"found": true/false, "confidence": 0.0-1.0, "summary": "short description"}'
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            f"Is '{target_description}' clearly visible in this camera frame? "
                            "Only set found=true if you can actually see it."
                        )
                    },
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": b64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "maxOutputTokens": 180,
        },
    }
    headers = {
        "x-goog-api-key": api_key.strip(),
        "Content-Type": "application/json",
    }
    try:
        parsed = post_fn(url, body, headers, timeout_s)
        text = extract_gemini_text(parsed)
        if not text:
            return (False, 0.0, "")
        result = json.loads(text)
        conf = float(result.get("confidence", 0.0))
        found = bool(result.get("found")) and conf >= 0.55
        return (found, conf, str(result.get("summary", "")).strip())
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        logger.warning("Gemini Vision check failed (HTTP %s): %s %s", exc.code, exc.reason, detail)
        return (False, 0.0, "")
    except Exception as exc:
        logger.warning("Gemini Vision check failed: %s", exc)
        return (False, 0.0, "")


def describe_frame_with_gemini(
    jpeg_bytes: bytes,
    question: str,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
    timeout_s: float = 15.0,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _post_json,
) -> Optional[str]:
    """Answer a free-form visual question about a camera frame using Google Gemini."""
    if not api_key or not jpeg_bytes or not question.strip():
        return None

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    safe_model = urllib.parse.quote(model.strip(), safe="-._")
    url = f"{GEMINI_API_BASE}/{safe_model}:generateContent"
    body = {
        "systemInstruction": {
            "parts": [
                {
                    "text": (
                        "You are the eyes of a small indoor robot car (PiCar-X). "
                        "Answer the user's question concisely in 1-2 natural spoken sentences based only on the image."
                    )
                }
            ]
        },
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": question.strip()},
                    {
                        "inlineData": {
                            "mimeType": "image/jpeg",
                            "data": b64,
                        }
                    },
                ],
            }
        ],
        "generationConfig": {
            "maxOutputTokens": 200,
        },
    }
    headers = {
        "x-goog-api-key": api_key.strip(),
        "Content-Type": "application/json",
    }
    try:
        parsed = post_fn(url, body, headers, timeout_s)
        text = extract_gemini_text(parsed)
        return text or None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
        except Exception:
            pass
        logger.warning("Gemini Vision describe failed (HTTP %s): %s %s", exc.code, exc.reason, detail)
        return None
    except Exception as exc:
        logger.warning("Gemini Vision describe failed: %s", exc)
        return None


def verify_target_with_openai(
    jpeg_bytes: bytes,
    target_description: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout_s: float = 15.0,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _post_json,
) -> Tuple[bool, float, str]:
    """Ask OpenAI Vision (strict JSON, optional fallback) whether ``target_description`` is visible."""
    if not api_key or not jpeg_bytes or not target_description.strip():
        return (False, 0.0, "")

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {
        "model": model,
        "response_format": {"type": "json_object"},
        "max_tokens": 120,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You inspect a robot car camera frame. "
                    "Match reasonable spelling variations, toys/plushies, and English or Norwegian names. "
                    'Reply ONLY with JSON: {"found": true/false, "confidence": 0.0-1.0, "summary": "short description"}'
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"Is '{target_description}' clearly visible in this frame?",
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                    },
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    try:
        parsed = post_fn("https://api.openai.com/v1/chat/completions", body, headers, timeout_s)
        content = parsed["choices"][0]["message"]["content"]
        result = json.loads(content)
        conf = float(result.get("confidence", 0.0))
        found = bool(result.get("found")) and conf >= 0.55
        return (found, conf, str(result.get("summary", "")).strip())
    except Exception as exc:
        logger.warning("OpenAI Vision check failed: %s", exc)
        return (False, 0.0, "")


def describe_frame_with_openai(
    jpeg_bytes: bytes,
    question: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    timeout_s: float = 15.0,
    post_fn: Callable[[str, Dict[str, Any], Dict[str, str], float], Dict[str, Any]] = _post_json,
) -> Optional[str]:
    """Answer a free-form visual question using OpenAI Vision (optional fallback)."""
    if not api_key or not jpeg_bytes or not question.strip():
        return None

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    body = {
        "model": model,
        "max_tokens": 180,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are the eyes of a small indoor robot car (PiCar-X). "
                    "Answer the user's question concisely in 1-2 sentences based on the camera image."
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question.strip()},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"},
                    },
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }
    try:
        parsed = post_fn("https://api.openai.com/v1/chat/completions", body, headers, timeout_s)
        content = parsed["choices"][0]["message"]["content"]
        return str(content).strip() if content else None
    except Exception as exc:
        logger.warning("OpenAI Vision describe call failed: %s", exc)
        return None


def verify_target_with_vlm(
    jpeg_bytes: bytes,
    target_description: str,
    config: PatrolConfig,
) -> Tuple[bool, float, str, str]:
    """Check whether ``target_description`` is visible using Gemini (preferred) or OpenAI."""
    if config.gemini_api_key.strip():
        found, conf, summary = verify_target_with_gemini(
            jpeg_bytes,
            target_description,
            api_key=config.gemini_api_key,
            model=config.gemini_vision_model,
        )
        return (found, conf, summary, "gemini")
    if config.openai_api_key.strip():
        found, conf, summary = verify_target_with_openai(
            jpeg_bytes,
            target_description,
            api_key=config.openai_api_key,
            model=config.openai_vision_model,
        )
        return (found, conf, summary, "openai")
    return (False, 0.0, "", "")


def describe_frame_with_vlm(
    jpeg_bytes: bytes,
    question: str,
    config: PatrolConfig,
) -> Optional[str]:
    """Describe what PiCar-X sees using Google Gemini (preferred) or OpenAI."""
    if config.gemini_api_key.strip():
        return describe_frame_with_gemini(
            jpeg_bytes,
            question,
            api_key=config.gemini_api_key,
            model=config.gemini_vision_model,
        )
    if config.openai_api_key.strip():
        return describe_frame_with_openai(
            jpeg_bytes,
            question,
            api_key=config.openai_api_key,
            model=config.openai_vision_model,
        )
    return None
