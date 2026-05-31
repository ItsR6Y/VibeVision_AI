"""
caption_engine.py
-----------------
Builds a compact prompt and calls a local Gemma 2B model via Ollama.
No API key needed — runs 100% offline on your machine.
"""

import re
import requests


# ─── Ollama config ────────────────────────────────────────────────────────────

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma:2b"


def _build_prompt(scene: str, vibes: list[str]) -> str:
    style_str = " + ".join(vibes) if vibes else "casual"

    prompt = (
        f"Generate exactly 3 short {style_str} social media captions for this scene:\n"
        f'"{scene}"\n\n'
        "Rules:\n"
        "- Reference specific details from the scene (objects, setting, activity)\n"
        "- lowercase style\n"
        "- modern Instagram/TikTok tone\n"
        "- max 12 words each\n"
        "- include 1-2 relevant emojis\n"
        "- number them 1. 2. 3.\n"
        "- no extra explanation, just the 3 captions"
    )
    return prompt


def _parse_captions(raw_text: str) -> list[str]:
    """
    Extract 3 captions from Gemma's response.
    Handles numbered lists like '1. caption text' or '1) caption text'.
    """
    lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]

    captions = []
    for line in lines:
        # Strip leading numbering: "1.", "1)", "1 -", etc.
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
        if cleaned:
            captions.append(cleaned)

    # Return exactly 3; pad with fallbacks if needed
    while len(captions) < 3:
        captions.append("vibes immaculate, words optional ✨")

    return captions[:3]


def check_ollama_running() -> bool:
    """Return True if Ollama is reachable on localhost."""
    try:
        r = requests.get("http://localhost:11434", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def generate_captions(scene: str, vibes: list[str]) -> list[str]:
    """
    Generate 3 social media captions using local Gemma 2B via Ollama.

    Args:
        scene:  Short scene description from scene_analyzer.
        vibes:  List of selected vibe labels.

    Returns:
        List of 3 caption strings.

    Raises:
        ConnectionError: If Ollama is not running.
        RuntimeError:    If the model call fails.
    """
    if not check_ollama_running():
        raise ConnectionError(
            "Ollama is not running. Start it with: ollama serve"
        )

    prompt = _build_prompt(scene, vibes)

    payload = {
        "model":  OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature":   0.9,   # creative but coherent
            "num_predict":   150,   # cap output tokens
            "top_p":         0.9,
        },
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        raw = response.json().get("response", "")
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama request failed: {e}")

    return _parse_captions(raw)
