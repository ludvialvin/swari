# Menambah engine TTS baru

Dokumen ini memandu menambahkan mesin sintesis suara baru ke Swari. Satu engine = satu
berkas + satu baris registrasi.

## 1. Kontrak engine

Semua engine adalah turunan `TTSEngine` di [`app/engines/base.py`](../app/engines/base.py).
Lihat dulu berkas itu — ia mendefinisikan empat tipe data:

| Tipe | Isi |
|---|---|
| `Voice` | suara yang bisa dipilih klien (id, nama, bahasa, kualitas, sample rate, ekstra) |
| `SynthesisRequest` | teks + voice + speed/pitch/volume/speaker |
| `SynthesisResult` | `audio` (float32 mono), `sample_rate`, `engine`, `voice_id`, `notes` |
| `TTSEngine` | kelas dasar: `is_available`, `list_voices`, `synthesize`, `warmup` |

Kontrak penting:

- `synthesize` **harus** mengembalikan float32 mono di rentang [-1, 1]; helper
  `app.audio.as_float32` menormalkan ini.
- `is_available()` dipanggil berulang kali dan **wajib murah**. Jangan memuat model
  di situ — lakukan di `warmup()` atau lazy saat sintesis pertama.
- Error yang bisa dijelaskan ke pengguna dilempar sebagai `SynthesisError` (→ 422).
  Engine yang tidak bisa jalan sama sekali memakai `EngineUnavailable` (→ 503).
- `synthesize` harus thread-safe. Engine dipanggil dari thread pool.

## 2. Contoh minimal

Berkas baru `app/engines/myengine.py`:

```python
"""Engine contoh: mengubah teks menjadi nada."""
from __future__ import annotations

import numpy as np

from app.audio import as_float32
from app.config import Settings, settings as default_settings
from app.engines.base import (
    SynthesisError, SynthesisRequest, SynthesisResult, TTSEngine, Voice,
)


class MyEngine(TTSEngine):
    #: Wajib unik; dipakai di API (?engine=myengine) dan sebagai label grup voice.
    id = "myengine"
    label = "My Engine"
    description = "Mesin contoh yang membangkitkan nada per kata."
    kind = "offline"          # "neural" | "system" | "offline" | "clone"

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings

    def is_available(self) -> bool:
        """Murah dan jujur: cek dependensi/binari saja, jangan muat model."""
        return True

    def list_voices(self) -> list[Voice]:
        return [
            Voice(
                id="myengine-tone",
                name="Contoh Nada",
                language="id",
                engine=self.id,
                quality="low",
                sample_rate=16000,
                description="Contoh voice untuk dokumentasi.",
                extra={"base_f0": 220.0},
            )
        ]

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not request.text.strip():
            raise SynthesisError("teks kosong")

        rate = 16000
        f0 = float(request.voice.extra.get("base_f0", 200.0))
        # 60 ms per karakter, dibagi kecepatan.
        count = int(rate * 0.06 * max(1, len(request.text)) / max(0.3, request.speed))
        t = np.arange(count, dtype=np.float32) / rate
        audio = 0.4 * np.sin(2 * np.pi * f0 * t)

        return SynthesisResult(
            audio=as_float32(audio * request.volume),
            sample_rate=rate,
            engine=self.id,
            voice_id=request.voice.id,
        )
```

## 3. Daftarkan engine

Di [`app/engines/__init__.py`](../app/engines/__init__.py), dalam `build_registry()`,
tambahkan blok `try/except` — pola ini memastikan dependensi opsional yang hilang
hanya mematikan engine tersebut, bukan seluruh aplikasi:

```python
try:
    from app.engines.myengine import MyEngine

    registry.register(MyEngine(config))
except Exception:  # pragma: no cover - optional dependency
    logger.warning("myengine unavailable", exc_info=True)
```

Urutan registrasi tidak menentukan urutan default — itu diatur `ENGINE_PRIORITY` di
[`app/config.py`](../app/config.py). Kalau engine Anda layak jadi default, tambahkan
id-nya ke tuple tersebut (dan pikirkan urutan fallback-nya).

## 4. Test

Tambahkan tes ke `tests/test_engines.py` dengan pola yang sudah ada:

```python
def test_myengine_returns_audio(self):
    engine = MyEngine(Settings())
    assert engine.is_available() is True
    voice = engine.list_voices()[0]
    result = engine.synthesize(SynthesisRequest(text="halo", voice=voice))
    assert result.sample_rate > 0
    assert result.audio.size > 0
    assert abs(result.audio).max() <= 1.0
```

Jalankan:

```bash
.venv/bin/python -m pytest tests/test_engines.py -q
```

## 5. Yang otomatis didapat

Setelah terdaftar, engine Anda langsung:

- muncul di `GET /api/engines` beserta status ketersediaannya;
- semua voice-nya muncul di `GET /api/voices` dan bisa dipilih di UI Studio;
- bisa dipakai lewat `POST /api/tts` dengan `{"engine": "myengine"}` atau
  `{"voice": "myengine-tone"}`;
- mendapat metrik Prometheus (`swari_synthesis_total{engine="myengine"}`);
- divalidasi hasilnya oleh `app/verify.py` (hening/NaN ditolak);
- ikut dalam pembersihan sesi idle bila mengimplementasikan `evict_idle(seconds)`.

## 6. Opsional yang berguna

| Hook / fitur | Gunanya |
|---|---|
| `warmup()` | muat model saat startup, bukan saat request pertama |
| `evict_idle(max_idle_seconds)` | lepaskan memori model yang lama tidak dipakai |
| `resolve_voice()` override | aturan pemilihan voice kustom |
| `notes` pada `SynthesisResult` | pesan ke pengguna (mis. "pakai voice X untuk hasil lebih baik") |

## 7. Jebakan yang sering muncul

- **Melupakan `as_float32`** → amplitudo > 1.0, audio pecah setelah encoding 16-bit.
- **Memuat model di `is_available()`** → startup lambat dan memori membengkak; ia
  dipanggil di setiap `GET /api/engines`.
- **Blocking I/O berat tanpa lock** → mesin yang tidak thread-safe harus dilindungi,
  lihat cara `OnnxVitsEngine` membungkus sesinya dengan `threading.Lock`.
- **Mengembalikan audio stereo** → API mengasumsikan mono; rata-ratakan channel dulu.
- **Error tanpa pesan jelas** → `SynthesisError` dikirim apa adanya ke pengguna;
  tulis pesan yang bisa ditindaklanjuti, dalam bahasa Indonesia.
