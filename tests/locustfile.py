"""Load test for the synthesis endpoints.

Run against a live server:

    pip install locust
    locust -f tests/locustfile.py --host http://127.0.0.1:8000

Then open http://localhost:8089 for the web UI, or run headless:

    locust -f tests/locustfile.py --host http://127.0.0.1:8000 \
        --headless -u 8 -r 1 -t 60s --csv load-report

Notes
-----
* The default user weights keep the cheap engines in front so a laptop is not
  saturated; point ``SWARI_LOAD_VOICE`` at a real ONNX voice to measure the
  neural path.
* Audio generation is CPU-bound, so numbers are only meaningful relative to the
  machine. What matters is the shape: latency distribution and error rate.
* ``/api/health`` is used as a baseline: if that is slow, the bottleneck is not
  synthesis.
"""

from __future__ import annotations

import os
import random

from locust import HttpUser, between, task

VOICE = os.getenv("SWARI_LOAD_VOICE", "") or None
ENGINE = os.getenv("SWARI_LOAD_ENGINE", "fallback")
API_KEY = os.getenv("SWARI_API_KEY", "")

TEXTS = [
    "Halo, ini uji beban singkat.",
    "Selamat pagi! Bagaimana kabar Anda hari ini?",
    "Ini kalimat yang sedikit lebih panjang untuk mengukur latensi sintesis pada kondisi beban.",
    "Satu dua tiga empat lima.",
    "Aplikasi ini mengubah teks menjadi audio menggunakan model ONNX.",
]


class SynthesisUser(HttpUser):
    """A client that mostly synthesises, with some metadata reads."""

    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        if API_KEY:
            self.client.headers.update({"X-API-Key": API_KEY})

    def _body(self, text: str) -> dict:
        body = {
            "text": text,
            "response_format": "wav",
            "include_base64": False,
        }
        if VOICE:
            body["voice"] = VOICE
        elif ENGINE:
            body["engine"] = ENGINE
        return body

    @task(6)
    def synthesize(self) -> None:
        """The hot path: POST /api/tts."""
        text = random.choice(TEXTS)
        with self.client.post("/api/tts", json=self._body(text), catch_response=True) as response:
            if response.status_code == 200:
                payload = response.json()
                if not payload.get("duration_seconds"):
                    response.failure("durasi nol pada respons sukses")
                else:
                    response.success()
            elif response.status_code == 429:
                # Rate limiting is expected behaviour under load, not a failure.
                response.success()
            else:
                response.failure(f"HTTP {response.status_code}: {response.text[:200]}")

    @task(2)
    def list_voices(self) -> None:
        self.client.get("/api/voices")

    @task(1)
    def health(self) -> None:
        """Baseline: measures the server without doing any work."""
        self.client.get("/api/health")
