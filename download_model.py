"""Download the default 360M-parameter GGUF model for local CPU inference."""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

DEFAULT_REPO = "bartowski/SmolLM2-360M-Instruct-GGUF"
DEFAULT_FILE = "SmolLM2-360M-Instruct-Q4_K_M.gguf"
DEFAULT_OUT = Path(__file__).resolve().parent / "models" / DEFAULT_FILE
MODEL_URL = "https://huggingface.co/{repo}/resolve/main/{file}"
CHUNK = 1024 * 1024


def download(repo: str, filename: str, out: Path) -> None:
    url = MODEL_URL.format(repo=repo, file=filename)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(out.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": "devgroup-bot/1.0"}
    if existing:
        headers["Range"] = f"bytes={existing}-"

    print(f"Downloading {url}\n  -> {out}" + (f" (resuming {existing:,} bytes)" if existing else ""))
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            append = existing > 0 and response.status == 206
            if not append:
                existing = 0
            with part.open("ab" if append else "wb") as dest:
                downloaded = existing
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    dest.write(block)
                    downloaded += len(block)
                    print(f"\r  {downloaded / 1024 / 1024:.1f} MB", end="", flush=True)
    except Exception:
        print(f"\nDownload interrupted; partial data kept in {part}. Re-run to resume.")
        raise
    print()

    with part.open("rb") as f:
        if f.read(4) != b"GGUF":
            part.unlink()
            raise RuntimeError("Downloaded file is not a valid GGUF model")
    shutil.move(str(part), str(out))
    print(f"Done: {out} ({out.stat().st_size / 1024 / 1024:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repo ID")
    parser.add_argument("--file", default=DEFAULT_FILE, help="GGUF filename in the repo")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Local destination path")
    args = parser.parse_args()
    try:
        download(args.repo, args.file, args.out)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
