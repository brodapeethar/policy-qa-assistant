"""Fetch the generation model from Hugging Face into ./models/.

Idempotent: an existing file of the expected size is left alone. The GGUF is
never committed, so this is the step a reviewer runs after pip install.

    python scripts/get_model.py

The file named by MODEL_PATH selects which GGUF to download, so the default here
and in .env.example cannot drift apart.
"""

import argparse
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings  # noqa: E402

GGUF_URLS = {
    "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf": "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
    "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf": "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="")
    parser.add_argument("--out", default=str(settings.model_path))
    args = parser.parse_args()

    target = Path(args.out)
    url = args.url or GGUF_URLS.get(target.name, "")
    if not url:
        print(f"no known download for {target.name}; pass --url, or use one of:", file=sys.stderr)
        for name in sorted(GGUF_URLS):
            print(f"  {name}", file=sys.stderr)
        return 1

    if target.is_file() and target.stat().st_size > 100_000_000:
        print(f"already present: {target} ({target.stat().st_size / 1e6:.0f} MB)")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"downloading {url}\n        -> {target}")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        if response.status_code != 200:
            print(f"download failed: HTTP {response.status_code}", file=sys.stderr)
            return 1
        total = int(response.headers.get("content-length", "0"))
        done = 0
        with open(partial, "wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{done / 1e6:6.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    partial.rename(target)
    print(f"ready: {target} ({target.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
