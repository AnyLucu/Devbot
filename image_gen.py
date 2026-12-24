"""Fast zero-dependency image generation (Cloudflare FLUX.1-schnell or Pollinations.ai)."""

from __future__ import annotations

import base64
import logging
import random
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

CLOUDFLARE_FLUX_URL = (
    "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
)
POLLINATIONS_URL = (
    "https://image.pollinations.ai/prompt/{prompt}?width={width}&height={height}&seed={seed}&nologo=true"
)


@dataclass(frozen=True)
class GeneratedImage:
    data: bytes
    provider: str
    latency_ms: int
    mime: str = "image/jpeg"


def _generate_cloudflare(
    prompt: str,
    *,
    account_id: str,
    api_token: str,
    steps: int = 4,
    timeout: float = 25.0,
) -> bytes:
    url = CLOUDFLARE_FLUX_URL.format(account_id=account_id)
    resp = httpx.post(
        url,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
        json={"prompt": prompt, "steps": steps},
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Cloudflare AI error {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    b64 = (data.get("result") or {}).get("image")
    if not b64:
        raise RuntimeError("Cloudflare AI returned no image data")
    return base64.b64decode(b64)


def _generate_pollinations(
    prompt: str,
    *,
    width: int = 512,
    height: int = 512,
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    seed = random.randint(1, 2_000_000_000)
    url = POLLINATIONS_URL.format(
        prompt=quote(prompt, safe=""),
        width=width,
        height=height,
        seed=seed,
    )
    resp = httpx.get(url, timeout=timeout, follow_redirects=True)
    if resp.status_code >= 400:
        raise RuntimeError(f"Pollinations error {resp.status_code}: {resp.text[:160]}")
    ctype = (resp.headers.get("content-type") or "image/jpeg").split(";", 1)[0].strip()
    if not ctype.startswith("image/") or len(resp.content) < 512:
        raise RuntimeError(f"Pollinations returned non-image response ({ctype})")
    return resp.content, ctype


def generate_image(
    prompt: str,
    *,
    cloudflare_account_id: str = "",
    cloudflare_api_token: str = "",
    width: int = 512,
    height: int = 512,
) -> GeneratedImage:
    """Generate an image fast: Cloudflare FLUX.1-schnell if configured, else Pollinations."""
    clean = prompt.strip()
    if not clean:
        raise ValueError("Image prompt cannot be empty")

    if cloudflare_account_id and cloudflare_api_token:
        t0 = time.monotonic()
        try:
            raw = _generate_cloudflare(
                clean,
                account_id=cloudflare_account_id,
                api_token=cloudflare_api_token,
            )
            return GeneratedImage(
                data=raw,
                provider="flux-1-schnell",
                latency_ms=int((time.monotonic() - t0) * 1000),
                mime="image/jpeg",
            )
        except Exception as exc:
            log.warning("Cloudflare FLUX failed (%s); falling back to Pollinations.", exc)

    t0 = time.monotonic()
    raw, mime = _generate_pollinations(clean, width=width, height=height)
    return GeneratedImage(
        data=raw,
        provider="pollinations",
        latency_ms=int((time.monotonic() - t0) * 1000),
        mime=mime,
    )
