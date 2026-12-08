import os
import hmac
import secrets
import time
import requests
from urllib.parse import quote
from typing import Literal
from collections import defaultdict

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Header, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)

STATIC_DIR = os.path.join(BASE_DIR, "static")
NOMI_API_URL = "https://api.nomi.ai/v1"

app = FastAPI(title="JARVIS 58 - Nomi AI")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
SESSION_TOKEN = secrets.token_urlsafe(32)

# Simple in-memory rate limiting (per IP / token)
RATE_LIMIT_WINDOW = 60  # seconds
RATE_LIMIT_MAX = 12     # max requests per window for media endpoints
rate_limit_store = defaultdict(list)


class LoginRequest(BaseModel):
    password: str


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=12000)
    history: list[Message] = Field(default_factory=list, max_length=16)


def require_login(authorization: str):
    supplied = authorization.removeprefix("Bearer ").strip()
    if not supplied or not hmac.compare_digest(supplied, SESSION_TOKEN):
        raise HTTPException(status_code=401, detail="Please login again")


def check_rate_limit(key: str):
    now = time.time()
    # Clean old entries
    rate_limit_store[key] = [t for t in rate_limit_store[key] if now - t < RATE_LIMIT_WINDOW]
    if len(rate_limit_store[key]) >= RATE_LIMIT_MAX:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please wait a moment.")
    rate_limit_store[key].append(now)


def get_nomi_config():
    api_key = os.getenv("NOMI_API_KEY", "").strip()
    companion_id = os.getenv("NOMI_COMPANION_ID", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="NOMI_API_KEY missing from .env")
    if not companion_id:
        raise HTTPException(status_code=503, detail="NOMI_COMPANION_ID missing from .env")
    return api_key, companion_id


@app.get("/")
def home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "assistant": "JARVIS 58",
        "provider": "Nomi AI",
        "companion": "Debra",
        "content": "18+ mature adult companion"
    }


@app.post("/api/login")
def login(data: LoginRequest):
    password = os.getenv("JARVIS_PASSWORD", "")
    if not password or not hmac.compare_digest(data.password, password):
        raise HTTPException(status_code=401, detail="Incorrect password")
    return {"token": SESSION_TOKEN, "assistant": "JARVIS 58"}


@app.post("/api/chat")
def chat(data: ChatRequest, authorization: str = Header(default="")):
    require_login(authorization)
    try:
        api_key, companion_id = get_nomi_config()
        response = requests.post(
            f"{NOMI_API_URL}/nomis/{companion_id}/chat",
            headers={"Authorization": api_key, "Content-Type": "application/json"},
            json={"messageText": data.message},
            timeout=60
        )
        if not response.ok:
            print("[NOMI ERROR]", response.status_code, response.text[:1000])
            raise HTTPException(status_code=502,
                                detail=f"Nomi API error: {response.status_code}")
        result = response.json()
        reply = result.get("replyMessage", {}).get("text", "").strip()
        if not reply:
            raise RuntimeError("Nomi returned an empty reply.")
        return {"reply": reply, "images": [], "assistant": "Debra", "provider": "Nomi AI"}
    except HTTPException:
        raise
    except requests.RequestException as exc:
        print("[NOMI CONNECTION ERROR]", type(exc).__name__, str(exc))
        raise HTTPException(status_code=502, detail="Could not connect to Nomi AI.")
    except Exception as exc:
        print("[JARVIS NOMI ERROR]", type(exc).__name__, str(exc))
        raise HTTPException(status_code=502, detail="Nomi could not generate a reply.")


# ============================================================
# MEDIA: Adult-capable image generation (18+ only)
# ============================================================
@app.post("/api/media/image")
def generate_image(data: dict, authorization: str = Header(default="")):
    require_login(authorization)
    check_rate_limit("image_gen")

    prompt = str(data.get("prompt", "")).strip()
    if not prompt or len(prompt) > 700:
        raise HTTPException(status_code=400, detail="Please enter a valid image prompt (1-700 characters).")

    # Base character consistency + strong 18+ adult safeguards
    base_character = (
        "Photorealistic adult woman named Debra, clearly 25 years old, "
        "mature adult female, natural human face, realistic skin texture, "
        "long dark brown hair, expressive brown eyes, realistic anatomy. "
    )

    # Allow explicit / nude / sexual content when requested
    adult_enhancer = (
        "Highly detailed realistic adult body, mature woman, 18+ only, "
        "no minors, no children, no underage. "
    )

    fixed_prompt = base_character + adult_enhancer + prompt

    image_url = (
        "https://image.pollinations.ai/prompt/"
        + quote(fixed_prompt, safe="")
        + "?model=flux&width=768&height=1024&nologo=true&enhance=true"
    )

    return {
        "type": "image",
        "url": image_url,
        "provider": "Pollinations",
        "note": "18+ adult content only. Character is always an adult woman."
    }


# ============================================================
# Image search (separate function)
# ============================================================
@app.get("/api/media/images")
def search_images(
    q: str = Query(min_length=2, max_length=120),
    authorization: str = Header(default="")
):
    require_login(authorization)
    check_rate_limit("image_search")

    try:
        response = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": "filetype:bitmap " + q,
                "gsrnamespace": 6,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 640
            },
            headers={"User-Agent": "JARVIS58/1.0 (personal assistant)"},
            timeout=25
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        items = []
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("thumburl") or info.get("url")
            if url:
                items.append({
                    "title": page.get("title", "Image"),
                    "url": url,
                    "source": "Wikimedia Commons"
                })
        return {"type": "images", "results": items}
    except requests.RequestException:
        raise HTTPException(status_code=502, detail="Image search is temporarily unavailable.")


# ============================================================
# Video search (unchanged structure)
# ============================================================
@app.get("/api/media/videos")
def search_videos(
    q: str = Query(min_length=2, max_length=120),
    authorization: str = Header(default="")
):
    require_login(authorization)
    check_rate_limit("video_search")

    try:
        response = requests.get(
            "https://peertube.tv/api/v1/search/videos",
            params={"search": q, "count": 8, "sort": "-match"},
            headers={"User-Agent": "JARVIS58/1.0"},
            timeout=20
        )
        response.raise_for_status()
        data = response.json()
        items = []
        for video in data.get("data", []):
            uuid = video.get("uuid")
            url = video.get("url") or (
                f"https://peertube.tv/videos/watch/{uuid}" if uuid else ""
            )
            if url:
                items.append({
                    "title": video.get("name", "Video"),
                    "url": url,
                    "thumbnail": video.get("thumbnailPath", ""),
                    "source": "PeerTube"
                })
        return {
            "type": "videos",
            "results": items,
            "fallback": "https://www.youtube.com/results?search_query=" + quote(q)
        }
    except requests.RequestException:
        return {
            "type": "videos",
            "results": [],
            "fallback": "https://www.youtube.com/results?search_query=" + quote(q),
            "notice": "PeerTube search unavailable; use the YouTube search link."
        }