# Swari

Aplikasi **text-to-audio** sederhana: backend **FastAPI**, mesin suara **ONNX Runtime**,
dan antarmuka **Tailwind CSS**. Tulis teks → tekan Generate → audio langsung diputar
dan bisa diunduh.

**Swari** — dari *swara* (suara) dan *sari* (inti): inti dari sebuah suara. Satu kata,
empat suku kata, mudah diucapkan maupun diingat, dan gampang ditulis di URL.

Aplikasi ini dirancang agar **selalu bisa dijalankan**: mesin neural ONNX dipakai bila
model tersedia, dan otomatis turun ke `espeak-ng` atau synthesizer placeholder bila belum.

```
┌──────────────────────────┐      POST /api/tts       ┌────────────────────────────┐
│  UI Tailwind (static/)   │ ───────────────────────► │  FastAPI  (app/main.py)    │
│  index.html + app.js     │ ◄─────────────────────── │  ├─ TTSService (app/)      │
└──────────────────────────┘   { audio_url, base64 }  │  └─ EngineRegistry         │
        ▲                                             └─────────────┬──────────────┘
        │  GET /api/audio/{id}                                      │
        └──────────────────────── outputs/*.wav ◄──────────────────┘
                                              onnx │ espeak │ fallback
```

---

## 1. Fitur

- **Sintesis teks → audio** dengan mesin neural VITS via `onnxruntime`.
- **4 engine dengan fallback otomatis** — `onnx` → `espeak` → `clone` → `fallback`.
- **Voice cloning** — unggah contoh suara, latih profilnya, lalu pakai sebagai voice
  baru di Studio. Detail dan batasannya di [bagian 4](#halaman-voice-clone) dan
  [bagian 6](#voice-cloning).
- **Multi-bahasa** — termasuk Bahasa Indonesia (`id_ID-news_tts-medium`).
- **Pemecahan teks panjang** per kalimat, lalu digabung kembali menjadi satu audio.
- **Kontrol**: pilihan voice, kecepatan (0.5–2.0×), volume, format WAV/MP3.
- **Dua halaman** lewat menu: *Studio* dan *Voice Clone*, dengan hash routing.
- **Mode terang/gelap** dengan pilihan *Sistem* sebagai default (mengikuti tema OS).
- **Streaming** sintesis (`POST /api/tts/stream`) — audio mulai mengalir per kalimat.
- **Batch** (`POST /api/tts/batch`) — banyak teks sekaligus, hasilnya satu ZIP.
- **Job latar belakang** (`POST /api/jobs`) — teks sangat panjang tanpa menahan koneksi.
- **Normalisasi teks per bahasa** — angka, tanggal, mata uang, dan singkatan diucapkan
  sebagai kata (Indonesia & Inggris).
- **Kontrol akses opsional** — API key (`X-API-Key`) dan rate limiting token bucket.
- **Observabilitas** — log JSON dengan request id, metrik Prometheus di `/metrics`.
- **Riwayat** tersimpan di disk (bertahan setelah server restart) dengan hapus per item.
- **API self-documented** di `/docs` (Swagger UI) dan `/redoc`.
- **UI Tailwind** tanpa build step saat runtime (CSS sudah dikompilasi ke `static/tailwind.css`).
- **Tanpa dependensi audio native** — encoding WAV memakai modul `wave` bawaan Python;
  decoding unggahan bertingkat (`wave` → `soundfile` → `ffmpeg`).

---

## 1b. Identitas merek

| Aset | Berkas | Dipakai di |
|---|---|---|
| Logo utama (gradien) | `static/favicon.svg` | favicon, ikon header, app manifest |
| Lockup horizontal | `static/logo.svg` · `static/logo.png` | materi promosi, OG image |
| Versi monokrom | `static/logo-mono.svg` | footer, konteks satu warna |
| Ikon iOS | `static/apple-touch-icon.png` (180×180) | `rel="apple-touch-icon"` |
| Gambar sosial | `static/og-image.png` (1200×630) | `og:image` |

**Konsep mark**: dua bar membulat dengan tinggi berbeda — dibaca sebagai awal
gelombang suara, dan bar kanan yang lebih terang adalah "gema" dari bar kiri
(makna kloning suara). Sengaja hanya dua bentuk: pada ukuran favicon 16px mark
masih terlihat sebagai dua tanda terpisah, bukan gumpalan. Sudut membulat
mengikuti bentuk tile aplikasi, dan gradien ungu→fuchsia sama dengan warna UI.

Semua logo memakai SVG yang sama secara geometri, jadi tidak ada perbedaan bentuk
antara favicon, header, dan ikon aplikasi. Kalau logo diubah, cukup sunting
`static/favicon.svg` lalu jalankan ulang skrip render untuk PNG turunannya.

### Tangkapan layar

| Mode terang | Mode gelap |
|---|---|
| ![Studio terang](docs/screenshots/studio-light.png) | ![Studio gelap](docs/screenshots/studio-dark.png) |
| ![Voice Clone terang](docs/screenshots/clone-light.png) | ![Voice Clone gelap](docs/screenshots/clone-dark.png) |

---

## 2. Kebutuhan sistem

| Komponen | Versi | Catatan |
|---|---|---|
| Python | 3.10+ | diuji pada 3.11 |
| pip / venv | - | untuk instalasi dependensi |
| Node.js | 18+ | **hanya** untuk mengompilasi ulang Tailwind (opsional) |
| espeak-ng | 1.50+ | opsional; dipakai `EspeakEngine` dan phonemizer ONNX |
| ffmpeg | - | opsional; hanya untuk output MP3 |

Model ONNX bersifat opsional — tanpa model, aplikasi tetap jalan memakai engine fallback.

---

## 3. Instalasi

```bash
git clone <repo-anda> ai-audio-tools
cd ai-audio-tools

# 1) Virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2) Dependensi Python
pip install -r requirements.txt

# 3) espeak-ng (opsional tapi disarankan)
sudo apt-get install -y espeak-ng   # Debian/Ubuntu
# macOS: brew install espeak-ng      # Windows: unduh installer resmi espeak-ng

# 4) Unduh model suara ONNX (±63 MB per voice)
python scripts/download_models.py                # default: 1 voice Inggris + 1 Indonesia
python scripts/download_models.py --list         # lihat katalog
python scripts/download_models.py en_US-amy-medium id_ID-news_tts-medium
python scripts/download_models.py --all          # semua voice (±300 MB)

# 5) Jalankan
uvicorn app.main:app --reload --port 8000
```

Buka **http://127.0.0.1:8000** untuk UI, atau **http://127.0.0.1:8000/docs** untuk API.

> **Tanpa model?** Lewati langkah 4. `/api/health` akan melaporkan engine `fallback`
> (atau `espeak` bila espeak-ng terpasang) dan aplikasi tetap menghasilkan audio.

### Menjalankan tanpa mengunduh model sama sekali

```bash
pip install fastapi uvicorn numpy            # cukup untuk engine fallback
uvicorn app.main:app --port 8000
```

---

## 4. Cara pakai UI

Aplikasi punya dua halaman, dipilih lewat menu di bagian atas:

| Menu | Alamat | Isi |
|---|---|---|
| **Studio** | `#/studio` | TTS biasa: teks → audio dengan voice bawaan atau voice klon |
| **Voice Clone** | `#/clone` | kelola klon suara: unggah sampel, latih, pratinjau |

### Halaman Studio

1. Tulis atau tempel teks pada kotak **Teks** (tombol contoh tersedia: Bahasa Indonesia /
   English / Teks panjang).
2. Pilih **Suara** — dikelompokkan per engine. Voice ONNX diberi label kualitas
   (`low` / `medium` / `high`) dan sample rate-nya. Klon yang sudah dilatih muncul di
   grup *Voice Clone*.
3. Atur **Kecepatan** dan **Volume**.
4. Pilih **Format** (WAV selalu tersedia; MP3 hanya bila `ffmpeg` terpasang).
5. Tekan **Generate Audio** (atau `Ctrl + Enter`). Audio langsung diputar dan bisa diunduh.
6. Hasil sebelumnya muncul di panel **Riwayat** — bisa diputar ulang atau dihapus.

### Tema tampilan

Ikon di pojok kanan atas punya tiga pilihan: **Terang**, **Sistem**, dan **Gelap**.
Default-nya **Sistem** — tampilan mengikuti pengaturan tema OS dan ikut berubah saat OS
berganti tema. Pilihan disimpan di `localStorage` dengan kunci `tts-theme`. Tema
diterapkan sebelum halaman digambar sehingga tidak ada kedipan warna.

### Halaman Voice Clone

1. **Buat clone** — isi nama (wajib) dan deskripsi, lalu tekan *Buat clone*.
2. **Unggah sampel** — tarik berkas ke area unggah atau klik untuk memilih. Beberapa
   berkas sekaligus diperbolehkan. Format: WAV, MP3, OGG, FLAC, M4A, WEBM, AAC, OPUS.
3. **Latih** — tekan *Latih* pada kartu klon. Selama proses berjalan akan muncul
   indikator, lalu panel *Hasil pelatihan* menampilkan skor kualitas dan fitur suara
   yang terdeteksi (pitch median, rentang, kecerahan).
4. **Pratinjau** — tulis teks pendek, pilih voice dasar bila perlu, lalu tekan *Pratinjau
   suara*. Hasilnya diputar langsung di halaman.
5. Setelah berstatus siap, klon otomatis tersedia di menu **Studio** sebagai suara
   `clone:<id>`.

> ### Sejujurnya soal batasan kloning
>
> Fitur ini adalah **konversi suara klasik berbasis sinyal**, bukan model embedding
> pembicara. Kata-kata diucapkan oleh mesin TTS dasar (voice ONNX/espeak), lalu dua hal
> dari profil klon ditransplantasikan:
>
> 1. **Pitch** — frekuensi dasar rata-rata digeser ke pitch speaker yang dikloning
>    memakai WSOLA, sehingga panjang audio tetap terjaga.
> 2. **Timbre** — long-term average spectrum (LTAS) profil dikenakan ke suara dasar,
>    yang memindahkan posisi formant.
>
> Hasilnya cukup mirip untuk dikenali, dan berjalan penuh di CPU tanpa GPU, tanpa
> dataset, dan tanpa paket berat. Tetapi hasilnya **bukan** suara yang sama persis:
> cara melafalkan kata, aksen, dan detail gaya bicara tetap milik suara dasar. Kalau
> Anda butuh kloning tingkat riset (Zero-shot / neural speaker embedding), itu butuh
> model terpisah dan GPU — belum termasuk di versi ini.
>
> Yang dijamin: pitch hasil klon diukur ulang dan mendekati profil. Pada uji nyata
> dengan sampel 12,8 detik, selisih pitch 0,8 Hz (0,4%).

**Tips agar hasil kloning bagus**

- Unggah 10–30 detik audio bersih; satu pembicara saja.
- Tanpa musik latar, gema, atau derau ruangan.
- Rekaman yang benar-benar ucapan (bukan lagu) — porsi "bersuara" tinggi.
- Tambah 2–3 sampel berbeda untuk hasil lebih stabil.
- Setelah menambah sampel, profil kembali berstatus draf; latih ulang.

---

## 5. Referensi API

Semua endpoint berada di bawah prefiks `/api`. Dokumentasi interaktif: `/docs`.

### `GET /api/health`
```json
{
  "status": "ok",
  "app": "Swari",
  "version": "0.1.0",
  "default_engine": "onnx",
  "engines_available": ["onnx", "espeak", "fallback"],
  "voices_total": 10,
  "models_dir": "/app/models",
  "output_dir": "/app/outputs",
  "history_items": 3,
  "max_text_length": 5000
}
```

### `GET /api/config`
Limit dan default yang dipakai UI (`max_text_length`, `default_voice`, `formats`,
`ffmpeg_available`, `history_limit`).

### `GET /api/engines`
Daftar engine beserta `available: true|false` dan voice yang disediakannya.

### `GET /api/voices?engine=onnx&language=id`
Daftar voice yang bisa dipakai. Parameter filter bersifat opsional.

### `POST /api/tts`
```bash
curl -X POST http://127.0.0.1:8000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{
        "text": "Selamat pagi! Ini uji coba text to speech.",
        "voice": "id_ID-news_tts-medium",
        "speed": 1.0,
        "volume": 1.0,
        "response_format": "wav",
        "include_base64": false
      }'
```

| Field | Tipe | Default | Keterangan |
|---|---|---|---|
| `text` | string | — | **wajib**, maksimum `max_text_length` karakter |
| `voice` | string\|null | `null` | id voice dari `/api/voices` |
| `engine` | string\|null | `null` | paksa engine tertentu (`onnx`, `espeak`, `fallback`) |
| `speed` | float | `1.0` | 0.25–3.0 |
| `pitch` | float | `0.0` | -12…12 (hanya engine fallback) |
| `volume` | float | `1.0` | 0.1–2.0 |
| `speaker` | string\|null | `null` | nama/indeks speaker untuk model multi-speaker |
| `response_format` | `wav`\|`mp3` | `wav` | MP3 butuh ffmpeg |
| `include_base64` | bool | `true` | sertakan data URI di respons |

Respons:
```json
{
  "id": "20261230-51e73bd24d",
  "status": "ok",
  "engine": "onnx",
  "voice": "id_ID-news_tts-medium",
  "voice_name": "News TTS (Indonesian)",
  "sample_rate": 22050,
  "duration_seconds": 3.913,
  "size_bytes": 172588,
  "format": "wav",
  "audio_url": "/api/audio/20261230-51e73bd24d",
  "download_url": "/api/audio/20261230-51e73bd24d/download",
  "audio_base64": "data:audio/wav;base64,UklGRiSiAgBXQVZFZm...",
  "text_preview": "Selamat pagi! Ini uji coba text to speech.",
  "char_count": 51,
  "chunk_count": 1,
  "cached": false,
  "notes": [],
  "created_at": "2026-12-30T07:54:35+00:00"
}
```

### `GET /api/audio/{id}` · `GET /api/audio/{id}/download`
Mengirim berkas audio (`audio/wav` atau `audio/mpeg`). Varian `/download`
menambahkan header `Content-Disposition: attachment`.

### `GET /api/history?limit=20` · `DELETE /api/history` · `DELETE /api/history/{id}`
Riwayat sintesis, hapus semua, atau hapus satu item.

### Voice cloning

Semua endpoint kloning berada di bawah `/api/clones`.

| Metode | Path | Fungsi |
|---|---|---|
| `GET` | `/api/clones` | daftar klon + batas yang berlaku |
| `POST` | `/api/clones` | buat profil klon (`{name, description, language}`) |
| `GET` | `/api/clones/{id}` | detail klon + sampel + laporan pelatihan |
| `DELETE` | `/api/clones/{id}` | hapus klon beserta seluruh berkasnya |
| `POST` | `/api/clones/{id}/samples` | unggah sampel (multipart, field `files`, bisa berulang) |
| `DELETE` | `/api/clones/{id}/samples/{sample_id}` | hapus satu sampel |
| `GET` | `/api/clones/{id}/samples/{sample_id}/audio` | putar sampel asli |
| `POST` | `/api/clones/{id}/samples/{sample_id}/analyze` | ukur ulang (melatih ulang bila sudah siap) |
| `POST` | `/api/clones/{id}/train` | latih profil |
| `POST` | `/api/clones/{id}/reset` | batalkan pelatihan |
| `POST` | `/api/clones/{id}/preview` | sintesis pratinjau memakai klon |

Contoh alur lengkap dengan `curl`:

```bash
# 1) buat profil
ID=$(curl -sS -X POST http://127.0.0.1:8000/api/clones \
  -H 'Content-Type: application/json' \
  -d '{"name":"Suara Saya"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

# 2) unggah satu atau beberapa berkas audio
curl -sS -X POST "http://127.0.0.1:8000/api/clones/$ID/samples" \
  -F "files=@rekaman1.wav;type=audio/wav" \
  -F "files=@rekaman2.wav;type=audio/wav"

# 3) latih
curl -sS -X POST "http://127.0.0.1:8000/api/clones/$ID/train"

# 4) pakai sebagai voice biasa
curl -sS -X POST http://127.0.0.1:8000/api/tts \
  -H 'Content-Type: application/json' \
  -d "{\"text\":\"Halo, ini suara hasil kloning.\",\"voice\":\"clone:$ID\"}"
```

Bentuk profil klon:

```json
{
  "id": "vc-20261230-db4397",
  "name": "Amy Clone",
  "description": "dibuat dari suara ONNX Amy",
  "status": "ready",
  "voice_id": "clone:vc-20261230-db4397",
  "language": "id",
  "created_at": "2026-12-30T08:22:41+00:00",
  "updated_at": "2026-12-30T08:22:54+00:00",
  "trained_at": "2026-12-30T08:22:54+00:00",
  "quality": "good",
  "quality_score": 0.775,
  "features": {
    "median_f0_hz": 198.4,
    "f0_min_hz": 166.4,
    "f0_max_hz": 235.4,
    "f0_std_hz": 15.2,
    "brightness_hz": 2276.9,
    "spectral_tilt": -3.06,
    "voiced_ratio": 0.79,
    "rms_dbfs": -20.4,
    "duration_seconds": 12.8,
    "sample_rate": 22050,
    "ltas_freqs": [80.0, 90.3, "..."],
    "ltas_db": [-12.1, -11.8, "..."]
  },
  "notes": ["Baru satu sampel. Menambah rekaman lain meningkatkan kemiripan."],
  "error": null,
  "base_voice": null,
  "base_engine": null,
  "sample_count": 1,
  "total_sample_seconds": 12.8
}
```

Status: `draft` (belum/tidak valid), `training`, `ready`, `failed`.

Respons unggah berisi `profile`, `samples`, dan `rejected`. Berkas yang gagal tidak
menggagalkan yang lain — tiap penolakan menyebut nama berkas dan alasannya:

```json
{
  "profile": { "...": "..." },
  "samples": [
    {
      "id": "s-9f2c41ab",
      "filename": "rekaman.wav",
      "duration_seconds": 12.8,
      "sample_rate": 22050,
      "channels": 1,
      "size_bytes": 580140,
      "created_at": "2026-12-30T08:22:45+00:00",
      "usable": true,
      "warning": null,
      "audio_url": "/api/clones/vc-20261230-db4397/samples/s-9f2c41ab/audio"
    }
  ],
  "rejected": [{ "filename": "rusak.wav", "reason": "gagal didekode: ..." }]
}
```

Kode status untuk kloning: `201` saat membuat profil, `404` bila klon/sampel tidak ada,
`422` bila nama kosong, tidak ada sampel, audio terlalu pendek, atau klon belum dilatih,
`503` bila engine kloning tidak terpasang.

### Endpoint lanjutan

| Metode | Path | Fungsi |
|---|---|---|
| `POST` | `/api/tts/stream` | sintesis bertahap; audio mengalir per potongan kalimat |
| `POST` | `/api/tts/batch` | banyak teks sekaligus; item gagal dilaporkan per indeks |
| `GET` | `/api/tts/batch/{id}` | unduh arsip ZIP hasil batch |
| `POST` | `/api/jobs` | antrekan sintesis panjang, balas `202` + status job |
| `GET` | `/api/jobs` | daftar job terakhir |
| `GET` | `/api/jobs/{id}` | status + progres + hasil job |
| `DELETE` | `/api/jobs/{id}` | batalkan job |
| `GET` | `/metrics` | metrik Prometheus (bisa dimatikan dengan `TTS_METRICS=0`) |

Contoh streaming:

```bash
curl -N -X POST http://127.0.0.1:8000/api/tts/stream \
  -H 'Content-Type: application/json' \
  -d '{"text":"Kalimat pertama. Kalimat kedua."}' \
  -o hasil.wav
```

Respons batch:

```json
{
  "batch_id": "c180f1d7ad06",
  "total": 3,
  "succeeded": 2,
  "failed": 1,
  "format": "wav",
  "archive_url": "/api/tts/batch/batch-c180f1d7ad06",
  "results": [
    {"index": 0, "status": "ok", "id": "20261230-...", "duration_seconds": 1.2},
    {"index": 1, "status": "error", "error": "teks kosong"}
  ]
}
```

### Kode status

| Kode | Arti |
|---|---|
| `200` | sukses |
| `202` | job diterima dan akan diproses |
| `401` | API key tidak valid / tidak dikirim (bila `TTS_API_KEY` diset) |
| `404` | audio, klon, batch, atau job tidak ditemukan |
| `422` | teks kosong/terlalu panjang, voice tidak dikenal, sintesis gagal |
| `429` | melewati rate limit; lihat header `Retry-After` |
| `503` | engine yang diminta tidak tersedia di lingkungan ini |

---

## 6. Arsitektur

```
ai-audio-tools/
├── app/
│   ├── main.py            # aplikasi FastAPI, routing, error handler
│   ├── config.py          # Settings dari environment variable
│   ├── schemas.py         # model Pydantic (kontrak API)
│   ├── service.py         # orkestrasi: pilih engine, cache, riwayat, MP3
│   ├── audio.py           # utility numpy/wave: encode, resample, gabung
│   ├── audio_io.py        # decoding unggahan: wave -> soundfile -> ffmpeg
│   ├── text.py            # normalisasi, pemecahan kalimat, chunking
│   ├── dsp.py             # pitch (F0), LTAS, WSOLA, transfer timbre
│   ├── clone.py           # penyimpanan profil, sampel, pelatihan
│   ├── routers/
│   │   └── clone.py       # endpoint /api/clones (+ upload multipart)
│   └── engines/
│       ├── __init__.py    # EngineRegistry + build_registry()
│       ├── base.py        # TTSEngine, Voice, SynthesisRequest/Result
│       ├── onnx_tts.py    # mesin neural ONNX Runtime (VITS)
│       ├── espeak.py      # mesin sistem espeak-ng
│       ├── clone.py       # mesin voice clone (konversi spektral)
│       └── fallback.py    # synthesizer placeholder 100% numpy
├── static/
│   ├── index.html         # UI (dua halaman: studio & clone)
│   ├── app.js             # router hash, tema, logika studio
│   ├── clone.js           # logika halaman voice clone
│   ├── input.css          # sumber Tailwind
│   ├── tailwind.css       # hasil kompilasi (dipakai runtime)
│   └── tailwind.config.js
├── scripts/download_models.py
├── tests/                 # pytest
├── models/                # *.onnx + *.onnx.json (tidak di-commit)
├── outputs/               # audio + metadata hasil (tidak di-commit)
├── clones/                # profil + sampel klon (tidak di-commit)
├── requirements.txt
├── TODO.md
└── README.md
```

Struktur direktori satu klon:

```
clones/vc-20261230-db4397/
├── profile.json      # metadata + fingerprint (fitur suara + LTAS)
├── samples.json      # satu entri per berkas yang diunggah
├── report.json       # laporan pelatihan terakhir
├── reference.wav     # gabungan sampel yang dipakai melatih
└── samples/
    └── s-9f2c41ab.wav
```

### Voice cloning

Alurnya tiga tahap:

1. **Unggah** (`app/clone.py`, `app/audio_io.py`) — tiap berkas didekode lalu
   dinormalisasi ke mono 22.05 kHz, dipangkas bagian heningnya, dibatasi durasinya,
   dan diukur level serta durasinya. Berkas yang tidak lolos ditolak dengan alasan.
2. **Latih** (`app/dsp.py: extract_features`) — semua sampel digabung, lalu diukur:
   pitch dasar per frame (autokorelasi via FFT + interpolasi parabola), rentang pitch,
   kecerahan (centroid spektral), kemiringan spektral, rasio bagian bersuara, dan
   **LTAS** pada grid log 64 pita. Hasilnya disimpan sebagai fingerprint di
   `profile.json`, beserta skor kualitas 0–1.
3. **Sintesis** (`app/engines/clone.py`) — mesin TTS dasar mengucapkan teks, lalu
   `app/dsp.py: convert_voice` mentransplantasikan identitas suara:
   - **Pitch**: rasio `target_f0 / source_f0` (dibatasi 0.5–2×) diterapkan lewat
     resample + WSOLA (`pitch_shift`), jadi durasi tidak berubah.
   - **Timbre**: selisih LTAS target terhadap LTAS sumber (dibatasi ±15 dB) dikenakan
     ke tiap frame STFT (`apply_gain_curve`).

Pemilihan voice dasar: `base_voice` tersimpan → voice dengan bahasa sama → default
registry. Selalu dari engine non-klon, jadi tidak ada rekursi.

Fungsi publik yang paling penting ada di `app/dsp.py` — `estimate_f0_track`,
`extract_features`, `pitch_shift`, `time_stretch`, `convert_voice` — semuanya
murni numpy dan terpisah dari FastAPI, sehingga bisa diuji langsung.

### Konsep engine

Setiap engine adalah subclass `TTSEngine` (`app/engines/base.py`) dengan tiga metode:
`is_available()`, `list_voices()`, dan `synthesize(request) -> SynthesisResult`.
`EngineRegistry` memilih engine pertama yang tersedia menurut prioritas
`onnx → espeak → fallback`, sehingga API tetap melayani permintaan dalam kondisi
apa pun. Menambah engine baru = satu berkas + satu baris registrasi.

### Mesin ONNX

`app/engines/onnx_tts.py` menjalankan graf VITS secara langsung lewat
`onnxruntime.InferenceSession` — bukan melalui wrapper — sehingga alur inferensinya
transparan dan mudah diganti dengan model ONNX lain:

```
input          int64  [batch, phonemes]   id fonem
input_lengths  int64  [batch]
scales         float  [3]                 (noise_scale, length_scale, noise_w)
output         float  [batch, 1, 1, samples]
```

Tahapannya: teks → fonem (phonemizer espeak-ng) → id fonem (dari `.onnx.json`)
→ `InferenceSession.run` → array float mono → WAV. Sesi ONNX di-cache per voice,
dan setiap sesi dilindungi lock karena sesi ONNX tidak aman dipakai bersamaan.

Model yang dipakai mengikuti skema graf yang sama dengan model speech pada
[ONNX Model Zoo](https://github.com/onnx/models) (VITS termasuk keluarga ini),
sehingga graf ONNX dari sumber tersebut bisa dijatuhkan ke `models/` selama
memiliki sidecar `.onnx.json` dengan `phoneme_id_map` dan `audio.sample_rate`.

### Format sidecar `*.onnx.json`

```jsonc
{
  "audio": { "sample_rate": 22050, "quality": "medium" },
  "language": { "code": "id_ID", "family": "id", "name_english": "Indonesian" },
  "dataset": "news_tts",
  "num_speakers": 1,
  "phoneme_id_map": { "_": [0], "^": [1], "$": [2], "a": [12], "...": [] },
  "speaker_id_map": {},
  "inference": { "noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8 }
}
```

---

## 7. Konfigurasi (environment variable)

| Variabel | Default | Keterangan |
|---|---|---|
| `TTS_MODELS_DIR` | `./models` | lokasi berkas `*.onnx` + `*.onnx.json` |
| `TTS_OUTPUT_DIR` | `./outputs` | lokasi audio hasil |
| `TTS_DEFAULT_VOICE` | voice pertama | id voice default |
| `TTS_DEFAULT_SPEED` | `1.0` | kecepatan default |
| `TTS_MAX_TEXT_LENGTH` | `5000` | batas karakter per permintaan |
| `TTS_MAX_CHUNK_CHARS` | `280` | panjang maksimum per potongan sintesis |
| `TTS_HISTORY_LIMIT` | `24` | jumlah audio yang disimpan |
| `TTS_ONNX_THREADS` | `0` | 0 = otomatis |
| `TTS_CLONES_DIR` | `./clones` | lokasi profil + sampel klon |
| `TTS_CLONE_SAMPLE_RATE` | `22050` | sample rate kerja untuk sampel klon |
| `TTS_CLONE_MIN_SAMPLE_SECONDS` | `1.0` | durasi minimum satu berkas unggahan |
| `TTS_CLONE_MAX_SAMPLE_SECONDS` | `120` | unggahan lebih panjang dipotong |
| `TTS_CLONE_MIN_TRAINING_SECONDS` | `3.0` | total audio minimum agar bisa dilatih |
| `TTS_CLONE_MAX_UPLOAD_MB` | `25` | batas ukuran satu berkas |
| `TTS_CLONE_PITCH_STRENGTH` | `1.0` | kekuatan transfer pitch (0–1) |
| `TTS_CLONE_TIMBRE_STRENGTH` | `1.0` | kekuatan transfer timbre (0–1) |
| `TTS_CLONE_LANGUAGE` | `id` | bahasa default profil baru |
| `TTS_API_KEY` | *(kosong)* | bila diisi, `/api/*` wajib header `X-API-Key` |
| `TTS_RATE_LIMIT_PER_MINUTE` | `120` | batas permintaan per menit; `0` mematikan |
| `TTS_RATE_LIMIT_BURST` | `0` | headroom di atas rate; `0` = sebesar rate |
| `TTS_TEXT_NORMALIZATION` | `auto` | `auto` \| `off` \| `id` \| `en` |
| `TTS_VERIFY_OUTPUT` | `true` | tolak audio hening/NaN, bukan menyajikannya |
| `TTS_LOG_FORMAT` | `text` | `json` untuk log shipper |
| `TTS_METRICS` | `true` | sediakan `/metrics` |
| `TTS_OUTPUT_TTL_HOURS` | `24` | hapus audio lebih tua dari ini; `0` matikan |
| `TTS_CLEANUP_INTERVAL_SECONDS` | `900` | frekuensi sweeper latar belakang |
| `TTS_ONNX_IDLE_EVICTION_SECONDS` | `1800` | lepaskan sesi ONNX yang dingin |
| `TTS_ONNX_PROVIDERS` | `CPUExecutionProvider` | mis. `CUDAExecutionProvider,CPUExecutionProvider` |
| `TTS_JOB_MAX_CONCURRENT` | `2` | job paralel maksimum |
| `TTS_STORAGE` | `local` | `local` atau `s3` (lihat `docs/deployment.md`) |
| `TTS_CLONE_MAX_PROFILES` | `50` | batas jumlah profil klon |
| `TTS_CORS_ORIGINS` | `*` | daftar origin dipisah koma |
| `TTS_ENABLE_DOCS` | `true` | matikan `/docs` di produksi |
| `TTS_LOG_LEVEL` | `INFO` | level logging |

Contoh:
```bash
TTS_DEFAULT_VOICE=id_ID-news_tts-medium TTS_MAX_TEXT_LENGTH=2000 \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 8. Menambah voice ONNX

1. Unduh pasangan berkas `<nama>.onnx` dan `<nama>.onnx.json` ke `models/`.
2. Pastikan sidecar berisi `phoneme_id_map` dan `audio.sample_rate`.
3. Muat ulang server, lalu cek `GET /api/voices`.

Voice dari katalog Piper dapat diunduh dengan:
```bash
huggingface-cli download rhasspy/piper-voices \
  en/en_US/ryan/high/en_US-ryan-high.onnx --local-dir models/
huggingface-cli download rhasspy/piper-voices \
  en/en_US/ryan/high/en_US-ryan-high.onnx.json --local-dir models/
```

---

## 9. Mengompilasi ulang Tailwind

CSS hasil kompilasi sudah ikut di repo, jadi langkah ini hanya perlu setelah
mengubah `static/index.html` atau `static/app.js`.

```bash
cd static
npm install                       # sekali saja
npx tailwindcss -c tailwind.config.js -i input.css -o tailwind.css --minify
```

Mode watch saat pengembangan:
```bash
npx tailwindcss -c tailwind.config.js -i input.css -o tailwind.css --watch
```

---

## 10. Pengujian

```bash
source .venv/bin/activate
pytest -q
```

Cakupan tes (**278 tes**, coverage ±83%): normalisasi & chunking teks, normalisasi
angka/tanggal/mata uang per bahasa (`tests/test_normalize.py`), encoding/resample audio,
registry engine, pelacakan pitch & konversi suara (`tests/test_dsp.py`),
penyimpanan/pelatihan klon (`tests/test_clone.py`), keamanan (API key, rate limit),
job manager, storage, verifikasi output dan observability (`tests/test_ops.py`),
regresi kualitas audio (`tests/test_quality.py`), serta seluruh endpoint API.

```bash
pytest --cov=app --cov-report=term-missing   # coverage
pytest tests/locustfile.py --help             # tidak dipakai; lihat di bawah
```

### Uji beban

```bash
.venv/bin/python -m locust -f tests/locustfile.py --host http://127.0.0.1:8000
# atau headless:
.venv/bin/python -m locust -f tests/locustfile.py --host http://127.0.0.1:8000 \
  --headless -u 8 -r 2 -t 30s --only-summary
```

Setel `SWARI_LOAD_VOICE` ke voice ONNX untuk mengukur jalur neural, `SWARI_LOAD_ENGINE`
untuk engine lain. Angka hanya bermakna relatif terhadap mesin yang dipakai.

Tes kloning memakai sinyal suara sintetis (buzz harmonik + formant) sehingga tidak
membutuhkan berkas audio biner di repo. Setiap tes mendapat direktori sementara
sendiri, jadi hasilnya tidak saling mempengaruhi.

---

## 11. Pemecahan masalah

| Gejala | Penyebab & solusi |
|---|---|
| `/api/health` → `"default_engine": "fallback"` | Belum ada model ONNX. Jalankan `python scripts/download_models.py`. |
| `/api/health` → `"engines_available": []` | Tidak ada engine sama sekali. Pastikan `numpy` terpasang (`pip install -r requirements.txt`). |
| Error `no espeak-ng phonemizer available` | Pasang paket `piper-tts` (`pip install piper-tts`) yang membawa bridge espeak-ng. |
| `espeak-ng: command not found` | `sudo apt-get install -y espeak-ng` (atau setara di OS Anda). |
| Audio keluaran terasa robotik | Sedang memakai `fallback`/`espeak`. Unduh voice ONNX untuk suara natural. |
| Suara tidak keluar di browser | Autoplay diblokir; tekan tombol play pada pemutar. |
| MP3 tidak tersedia | `ffmpeg` tidak terdeteksi. Pasang ffmpeg atau pakai WAV. |
| Teks panjang gagal | Naikkan `TTS_MAX_TEXT_LENGTH`, atau pecah teks di sisi klien. |
| Respons pertama lambat | Sesi ONNX dimuat saat permintaan pertama (lalu di-cache). |
| Tombol **Latih** tidak aktif | Klon belum punya sampel. Unggah minimal 1 berkas (total ≥ 3 detik). |
| Error "audio terlalu pendek" saat unggah | Satu berkas minimum 1 detik. Rekam ulang atau tambah durasi. |
| Error "gagal didekode" | Format tidak dikenali/berkas rusak. Coba WAV atau MP3; pastikan `soundfile`/`ffmpeg` terpasang. |
| Hasil klon terdengar seperti suara dasar | Wajar: kata-kata tetap dari voice dasar. Perbaiki dengan 20–30 detik sampel bersih dan satu pembicara. |
| Klon berstatus `failed` | Lihat pesan error pada profil; biasanya sampel terlalu sedikit/hening. Tambah sampel lalu latih lagi. |
| Tidak bisa unggah | Berkas melebihi `TTS_CLONE_MAX_UPLOAD_MB` (default 25 MB) atau ekstensi tidak didukung. |
| Klon hilang dari Studio | Profil kembali `draft` setelah sampel diubah/hapus. Latih ulang. |

---

## 12. Lisensi & atribusi

- Kode aplikasi: bebas dipakai dan dimodifikasi.
- Model suara diunduh dari repositori publik **rhasspy/piper-voices** (lisensi MIT
  untuk model yang dikatalogkan `scripts/download_models.py`). Periksa lisensi
  masing-masing model sebelum penggunaan komersial.
- Voice cloning memakai algoritma DSP klasik (autokorelasi, LTAS, WSOLA, transfer
  amplop spektral) — tidak ada model terlatih pihak ketiga yang ikut serta.
  **Catatan etika**: hanya kloning suara Anda sendiri atau suara yang Anda punya
  izin menyimpan dan menggunakannya.
- Referensi skema graf ONNX: [ONNX Model Zoo](https://github.com/onnx/models).
