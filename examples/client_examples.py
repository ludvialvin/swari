#!/usr/bin/env python3
"""Client examples for the Swari API.

Run against a live server (default http://127.0.0.1:8000):

    python examples/client_examples.py                 # all examples
    python examples/client_examples.py basic batch     # selected ones

Only the standard library is used (urllib + json), so this file works anywhere
Python does. Set SWARI_URL and SWARI_API_KEY to point at another instance.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE = os.getenv("SWARI_URL", "http://127.0.0.1:8000")
API_KEY = os.getenv("SWARI_API_KEY", "")
OUT_DIR = Path(__file__).resolve().parent / "output"


def _request(method: str, path: str, payload: dict | None = None) -> dict:
    """Minimal JSON request helper with API-key support."""
    url = f"{BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    if API_KEY:
        request.add_header("X-API-Key", API_KEY)
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc


def _download(path: str, filename: str) -> Path:
    """Download an audio URL to examples/output/."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / filename
    url = f"{BASE}{path}"
    request = urllib.request.Request(url)
    if API_KEY:
        request.add_header("X-API-Key", API_KEY)
    with urllib.request.urlopen(request, timeout=120) as response:
        target.write_bytes(response.read())
    return target


def _post_multipart(path: str, files: list[tuple[str, str, bytes]]) -> dict:
    """Upload files as multipart/form-data without extra dependencies."""
    boundary = uuid.uuid4().hex
    body = bytearray()
    for field, filename, content in files:
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode()
        body += b"Content-Type: audio/wav\r\n\r\n"
        body += content + b"\r\n"
    body += f"--{boundary}--\r\n".encode()

    request = urllib.request.Request(f"{BASE}{path}", data=bytes(body), method="POST")
    request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    if API_KEY:
        request.add_header("X-API-Key", API_KEY)
    with urllib.request.urlopen(request, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


# --------------------------------------------------------------------- examples
def basic() -> None:
    """1. Check health, list voices, synthesise one sentence."""
    health = _request("GET", "/api/health")
    print(f"  status={health['status']} engine={health['default_engine']} "
          f"voices={health['voices_total']}")

    voices = _request("GET", "/api/voices")
    print(f"  tersedia {len(voices)} voice, contoh: {', '.join(v['id'] for v in voices[:3])}")

    result = _request("POST", "/api/tts", {
        "text": "Halo! Ini contoh pemanggilan API dari Python.",
        "include_base64": False,
    })
    path = _download(result["audio_url"], f"basic-{result['id']}.wav")
    print(f"  dibuat {result['duration_seconds']}s ({result['size_bytes']} byte) -> {path.name}")


def streamed() -> None:
    """2. Stream synthesis and write the bytes as they arrive."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "streamed.wav"
    url = f"{BASE}/api/tts/stream"
    body = json.dumps({"text": "Kalimat pertama. Kalimat kedua. Kalimat ketiga."}).encode()
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    if API_KEY:
        request.add_header("X-API-Key", API_KEY)

    started = time.perf_counter()
    first_byte = None
    with urllib.request.urlopen(request, timeout=120) as response, target.open("wb") as handle:
        while True:
            block = response.read(8192)
            if not block:
                break
            if first_byte is None:
                first_byte = time.perf_counter() - started
            handle.write(block)
    total = time.perf_counter() - started
    print(f"  byte pertama {first_byte:.2f}s, selesai {total:.2f}s -> {target.name}")


def batch() -> None:
    """3. Synthesise several texts, then download the ZIP of good results."""
    result = _request("POST", "/api/tts/batch", {
        "items": [
            {"text": "Item pertama."},
            {"text": "Item kedua."},
            {"text": ""},  # deliberately invalid: reported per item, batch survives
        ],
    })
    print(f"  total={result['total']} ok={result['succeeded']} gagal={result['failed']}")
    for item in result["results"]:
        state = "ok" if item["status"] == "ok" else f"error: {item['error']}"
        print(f"    #{item['index']} {state}")
    if result.get("archive_url"):
        archive = _download(result["archive_url"], f"{result['batch_id']}.zip")
        print(f"  arsip ZIP -> {archive.name} ({archive.stat().st_size} byte)")


def long_job() -> None:
    """4. Queue a long text as a background job and poll until done."""
    text = "Ini kalimat panjang untuk job latar belakang. " * 30
    job = _request("POST", "/api/jobs", {"text": text})
    print(f"  job {job['id']} status={job['status']}")

    deadline = time.time() + 180
    status = job
    while time.time() < deadline:
        status = _request("GET", f"/api/jobs/{job['id']}")
        if status["status"] in {"done", "failed", "cancelled"}:
            break
        print(f"    progress {status['progress'] * 100:.0f}% - {status['message']}")
        time.sleep(1.5)

    if status["status"] == "done" and status.get("result"):
        path = _download(status["result"]["audio_url"], f"job-{job['id']}.wav")
        print(f"  selesai: {status['result']['duration_seconds']}s -> {path.name}")
    else:
        print(f"  job berakhir dengan status {status['status']}: {status.get('error')}")


def voice_clone() -> None:
    """5. Create a clone profile, upload a sample, train it, then use it."""
    # Reuse a generated clip as the training sample.
    sample = _request("POST", "/api/tts", {"text":
        "Contoh rekaman untuk melatih klon suara. Kalimat ini diucapkan dengan jelas.",
        "include_base64": False})
    wav = _download(sample["audio_url"], "clone-sample.wav").read_bytes()

    profile = _request("POST", "/api/clones", {"name": "Contoh Klon"})
    profile_id = profile["id"]
    print(f"  profil {profile_id} dibuat")

    upload = _post_multipart(f"/api/clones/{profile_id}/samples",
                             [("files", "sample.wav", wav)])
    print(f"  sampel diterima: {len(upload['samples'])}, ditolak: {len(upload['rejected'])}")

    trained = _request("POST", f"/api/clones/{profile_id}/train")
    print(f"  status={trained['profile']['status']} kualitas={trained['profile']['quality']} "
          f"skor={trained['profile']['quality_score']}")

    clone_voice = _request("POST", "/api/tts", {
        "text": "Halo, ini suara hasil kloning.", "voice": profile["voice_id"],
        "include_base64": False})
    path = _download(clone_voice["audio_url"], f"clone-{profile_id}.wav")
    print(f"  sintesis klon {clone_voice['duration_seconds']}s -> {path.name}")

    _request("DELETE", f"/api/clones/{profile_id}")
    print("  profil uji dihapus")


EXAMPLES = {
    "basic": basic,
    "stream": streamed,
    "batch": batch,
    "job": long_job,
    "clone": voice_clone,
}


def main(argv: list[str]) -> int:
    selected = argv[1:] or list(EXAMPLES)
    unknown = [name for name in selected if name not in EXAMPLES]
    if unknown:
        print(f"Contoh tidak dikenal: {', '.join(unknown)}", file=sys.stderr)
        print(f"Pilihan: {', '.join(EXAMPLES)}", file=sys.stderr)
        return 2

    print(f"Target: {BASE}{' (dengan API key)' if API_KEY else ''}\n")
    failures = 0
    for name in selected:
        print(f"[{name}]")
        try:
            EXAMPLES[name]()
        except Exception as exc:  # noqa: BLE001 - each example stands alone
            failures += 1
            print(f"  GAGAL: {exc}")
        print()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
