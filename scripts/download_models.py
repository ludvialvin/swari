#!/usr/bin/env python3
"""Download ONNX TTS voices into the models directory.

The voices come from the public ``rhasspy/piper-voices`` repository, which
publishes VITS models in exactly the layout used by the ONNX Model Zoo speech
examples: a ``.onnx`` graph plus a ``.onnx.json`` sidecar containing the phoneme
vocabulary, sample rate and speaker map.

Usage
-----
    python scripts/download_models.py                 # default set (en + id)
    python scripts/download_models.py --list          # show the catalogue
    python scripts/download_models.py id_ID-news_tts-medium
    python scripts/download_models.py --all
    python scripts/download_models.py --dest /data/models --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"

#: voice id -> (path relative to BASE_URL, approximate size, language, label)
CATALOG: dict[str, tuple[str, str, str, str]] = {
    "en_US-lessac-low": (
        "en/en_US/lessac/low/en_US-lessac-low",
        "63 MB",
        "en",
        "Lessac — low quality, 16 kHz, fastest English voice",
    ),
    "en_US-amy-medium": (
        "en/en_US/amy/medium/en_US-amy-medium",
        "63 MB",
        "en",
        "Amy — medium quality, 22.05 kHz, clear English voice",
    ),
    "en_US-ryan-high": (
        "en/en_US/ryan/high/en_US-ryan-high",
        "110 MB",
        "en",
        "Ryan — high quality, 22.05 kHz, best fidelity English voice",
    ),
    "id_ID-news_tts-medium": (
        "id/id_ID/news_tts/medium/id_ID-news_tts-medium",
        "63 MB",
        "id",
        "News TTS — medium quality, 22.05 kHz, Indonesian voice",
    ),
    # More English voices so the language has real variety (the Indonesian
    # catalogue upstream only ships news_tts; see README for the honest note).
    "en_US-hfc_female-medium": (
        "en/en_US/hfc_female/medium/en_US-hfc_female-medium",
        "63 MB",
        "en",
        "HFC Female — medium quality, 22.05 kHz, warmer English voice",
    ),
    "en_GB-alan-medium": (
        "en/en_GB/alan/medium/en_GB-alan-medium",
        "63 MB",
        "en",
        "Alan — medium quality, 22.05 kHz, British English voice",
    ),
    "en_US-joe-medium": (
        "en/en_US/joe/medium/en_US-joe-medium",
        "63 MB",
        "en",
        "Joe — medium quality, 22.05 kHz, male English voice",
    ),
}

#: Indonesian voices available upstream. Only one exists; the README documents
#: this so nobody assumes a missing download is a bug in this script.
INDONESIAN_VOICES = ("id_ID-news_tts-medium",)

DEFAULT_SELECTION = ("en_US-lessac-low", "id_ID-news_tts-medium")


def human_bytes(count: int) -> str:
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / (1024 * 1024):.1f} MB"


def download(url: str, destination: Path, force: bool = False) -> None:
    """Stream ``url`` to ``destination`` atomically."""
    if destination.exists() and not force:
        size = destination.stat().st_size
        if size > 1024:
            print(f"  skip  {destination.name} ({human_bytes(size)})")
            return
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tts-studio/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("Content-Length") or 0)
            written = 0
            with partial.open("wb") as handle:
                while True:
                    block = response.read(1024 * 256)
                    if not block:
                        break
                    handle.write(block)
                    written += len(block)
                    if total:
                        percent = written * 100 / total
                        print(f"\r  get   {destination.name} {percent:5.1f}%", end="", flush=True)
            print()
    except urllib.error.HTTPError as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"download failed for {url}: HTTP {exc.code}") from exc
    except urllib.error.URLError as exc:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"download failed for {url}: {exc.reason}") from exc
    shutil.move(str(partial), str(destination))


def fetch_voice(voice_id: str, dest: Path, force: bool = False) -> None:
    remote, approx, _, label = CATALOG[voice_id]
    print(f"* {voice_id}  (~{approx}) - {label}")
    for suffix in (".onnx", ".onnx.json"):
        download(f"{BASE_URL}/{remote}{suffix}", dest / f"{voice_id}{suffix}", force=force)
    print(f"  ok    {voice_id}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download ONNX TTS voices.")
    parser.add_argument("voices", nargs="*", help="Voice ids to download.")
    parser.add_argument("--all", action="store_true", help="Download every catalogued voice.")
    parser.add_argument("--list", action="store_true", help="List the catalogue and exit.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=PROJECT_ROOT / "models",
        help="Target directory (default: ./models).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args(argv)

    if args.list:
        print("Available voices:")
        for voice_id, (_, approx, language, label) in CATALOG.items():
            marker = " *" if voice_id in INDONESIAN_VOICES else "  "
            print(f" {marker} {voice_id:26s} {language:3s} ~{approx:8s} {label}")
        print("\n  * = Indonesian voice (only one exists upstream)")
        return 0

    if args.all:
        selection = list(CATALOG)
    elif args.voices:
        selection = args.voices
    else:
        selection = list(DEFAULT_SELECTION)

    unknown = [voice for voice in selection if voice not in CATALOG]
    if unknown:
        print(f"Unknown voice(s): {', '.join(unknown)}", file=sys.stderr)
        print("Run with --list to see the catalogue.", file=sys.stderr)
        return 2

    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(selection)} voice(s) into {args.dest}\n")
    for voice_id in selection:
        fetch_voice(voice_id, args.dest, force=args.force)

    (args.dest / "README.txt").write_text(
        "ONNX TTS voices\n"
        "================\n"
        "Each voice is a pair of files:\n"
        "  <voice>.onnx       - the VITS graph consumed by onnxruntime\n"
        "  <voice>.onnx.json  - phoneme id map, sample rate, speaker id map\n\n"
        "Downloaded with scripts/download_models.py from the public\n"
        "rhasspy/piper-voices repository (MIT-licensed models).\n",
        encoding="utf-8",
    )
    print("\nDone. Restart the API (or GET /api/voices) to see the new voices.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
