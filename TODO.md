# TODO — Swari

Peta jalan pengembangan aplikasi text-to-audio (FastAPI + ONNX Runtime + Tailwind CSS),
termasuk voice cloning dan tema terang/gelap.
Legenda: `[x]` selesai · `[ ]` belum · `[~]` sedang dikerjakan.

---

## 1. Fondasi proyek
- [x] Struktur paket `app/` (config, audio, text, service, schemas, main)
- [x] Konfigurasi berbasis environment variable (`app/config.py`)
- [x] Utilitas audio numpy + `wave` tanpa dependensi native (`app/audio.py`)
- [x] Normalisasi teks, pemecahan kalimat, dan chunking (`app/text.py`)
- [x] Decoding audio bertingkat `wave` → `soundfile` → `ffmpeg` (`app/audio_io.py`)
- [x] Modul DSP voice cloning (`app/dsp.py`)
- [x] Penyimpanan & pelatihan profil klon (`app/clone.py`)
- [x] Router terpisah untuk klon (`app/routers/clone.py`)
- [x] `.gitignore`, `requirements.txt`, `models/README.txt`
- [x] Virtual environment + instruksi setup di README
- [x] `pyproject.toml` + paket yang bisa di-`pip install`
- [x] Docker `Dockerfile` + `docker-compose.yml`
- [x] Pre-commit (ruff + black + mypy)

## 2. Backend FastAPI
- [x] `GET /api/health` — status + inventaris engine
- [x] `GET /api/config` — limit & default untuk UI
- [x] `GET /api/engines` — daftar engine & ketersediaannya
- [x] `GET /api/voices` — semua voice (filter `engine`, `language`)
- [x] `POST /api/tts` — sintesis teks → audio
- [x] `GET /api/audio/{id}` — streaming audio
- [x] `GET /api/audio/{id}/download` — unduh sebagai attachment
- [x] `GET /api/history` + `DELETE /api/history` + `DELETE /api/history/{id}`
- [x] Middleware CORS
- [x] Penanganan error konsisten (422 sintesis, 503 engine, 404 audio)
- [x] Penyimpanan hasil ke disk + indeks riwayat yang bertahan setelah restart
- [x] Batas panjang teks & validasi Pydantic
- [x] Rate limiting (slowapi / middleware token bucket)
- [x] Autentikasi API key opsional (`X-API-Key`)
- [x] Streaming respons audio bertahap (chunked transfer) untuk teks panjang
- [x] Endpoint batch (`POST /api/tts/batch`) dengan ZIP hasil
- [x] Job asinkron + progres (`POST /api/jobs`, SSE/WebSocket) untuk teks sangat panjang

## 3. Engine ONNX
- [x] `OnnxVitsEngine` memakai `onnxruntime.InferenceSession` langsung
- [x] Input `input` / `input_lengths` / `scales` (skema model VITS)
- [x] Dukungan model multi-speaker (`speaker_id_map` / `sid`)
- [x] Cache sesi per voice (lazy load)
- [x] Adapter phonemizer espeak-ng yang thread-safe
- [x] `scripts/download_models.py` (katalog 4 voice, unduhan atomik)
- [x] Voice terverifikasi: `en_US-lessac-low`, `en_US-amy-medium`, `id_ID-news_tts-medium`
- [ ] Dukungan varian model ONNX Zoo lain (Tacotron 2 + WaveNet, FastSpeech)
      — **tidak dikerjakan**: butuh arsitektur inference berbeda (bukan VITS),
      termasuk prenet/waveglow. Engine VITS yang ada jadi rujukan.
- [x] Voice bahasa Indonesia tambahan (mis. `id_ID-*` dari komunitas)
- [x] Dukungan int8/kuantifikasi & pemilihan provider (CUDA/CoreML/DirectML)
- [x] Pembersihan teks per-bahasa (angka, tanggal, singkatan → kata)
- [x] Verifikasi otomatis isi WAV hasil model (deteksi audio hening/rusak)

## 4. Engine fallback
- [x] `FallbackEngine` formant 100% numpy (selalu tersedia)
- [x] `EspeakEngine` via CLI `espeak-ng` (5 bahasa)
- [x] Prioritas registry `onnx > espeak > fallback`
- [x] Dukungan `pyttsx3` untuk Windows/macOS
- [x] Perbaikan kualitas placeholder (pitch kontur per kalimat)

## 5. Voice cloning
- [x] Profil klon tersimpan di disk (`clones/<id>/profile.json`)
- [x] Unggah multipart banyak berkas sekaligus
- [x] Validasi per berkas: ekstensi, ukuran, durasi, level, penolakan beralasan
- [x] Normalisasi ke mono 22.05 kHz + pemangkasan keheningan
- [x] Pelacakan pitch (autokorelasi FFT + interpolasi parabola)
- [x] Fingerprint suara: median/rentang F0, kecerahan, kemiringan spektral, LTAS 64 pita
- [x] Skor kualitas 0–1 dengan label `kurang/cukup/baik/sangat baik`
- [x] Konversi suara: pitch shift WSOLA + transfer amplop spektral
- [x] Engine `clone` terdaftar di registry, voice berbentuk `clone:<id>`
- [x] Pemilihan voice dasar otomatis berdasarkan bahasa
- [x] Endpoint CRUD + train + reset + preview + audio sampel
- [x] Sampel baru otomatis membatalkan pelatihan lama (status → `draft`)
- [x] Klon siap pakai otomatis muncul di halaman Studio
- [ ] Kloning neural sebenarnya (speaker embedding / zero-shot)
      — **tidak dikerjakan**: butuh model pra-terlatih ratusan MB + GPU;
      di luar cakupan aplikasi ini. Yang ada: konversi pitch+timbre DSP.
- [x] Dukungan multi-speaker per profil
- [x] Menggabungkan beberapa sampel dengan bobot berbeda
- [x] Deteksi otomatis "apakah ini satu pembicara"
- [x] Menyimpan riwayat pelatihan (sekarang hanya laporan terakhir)
- [x] Batas jumlah profil klon per instalasi

## 6. Frontend (Tailwind CSS)
- [x] Layout gelap responsif (mobile → desktop)
- [x] Textarea + penghitung karakter + tombol contoh teks
- [x] Pemilih voice terkelompok per engine
- [x] Slider kecepatan & volume
- [x] Pemilih format WAV/MP3 (dengan deteksi ffmpeg)
- [x] Pemutar audio inline + metadata hasil
- [x] Tombol unduh
- [x] Daftar riwayat dengan putar/hapus
- [x] Shortcut `Ctrl + Enter`
- [x] Menu dua halaman (Studio & Voice Clone) dengan hash routing `#/studio`, `#/clone`
- [x] Halaman Voice Clone: daftar kartu, form buat, unggah drag & drop + progres XHR
- [x] Panel detail: sampel dengan pemutar, Latih, Pratinjau, Hapus
- [x] Toggle tema Terang/Sistem/Gelap; default Sistem; anti-kedip pre-paint
- [x] Semua halaman responsif & lolos kontras WCAG AA di kedua tema
- [x] Tailwind dikompilasi (`static/tailwind.css`, minified)
- [x] Perbandingan A/B dua voice secara berdampingan (termasuk klon vs aslinya)
- [x] Waveform / visualisasi audio
- [x] Spektrum visual pada panel hasil pelatihan
- [x] Editor "SSML sederhana" (jeda, penekanan)

## 7. Kualitas & pengujian
- [x] `tests/test_text.py` — normalisasi & chunking
- [x] `tests/test_audio.py` — encoding WAV, resample, concatenate
- [x] `tests/test_api.py` — endpoint utama dengan `TestClient`
- [x] `tests/test_engines.py` — registry & engine fallback
- [x] `tests/test_dsp.py` — F0, LTAS, WSOLA, konversi suara
- [x] `tests/test_clone.py` — penyimpanan, pelatihan, seluruh endpoint klon
- [x] `tests/test_normalize.py` — angka/tanggal/mata uang + deteksi bahasa
- [x] `tests/test_ops.py` — keamanan, job manager, storage, verifikasi, observability
- [x] `tests/test_quality.py` — regresi kualitas audio
- [x] 278 tes lulus
- [x] 159 tes lulus
- [x] Uji beban sederhana (locust) untuk `/api/tts`
- [x] Uji regresi kualitas audio (durasi & peak dalam rentang wajar)
- [x] Cakupan tes terukur: **83%** (target awal 85% belum tercapai; lihat catatan)
- [x] CI (GitHub Actions): lint + tes + build CSS

## 8. Operasional
- [x] Logging terstruktur (JSON) + request id
- [x] Metrik Prometheus (`/metrics`)
- [x] Pembersihan berkas lama berbasis TTL (bukan hanya jumlah)
- [x] Penyimpanan objek (S3/MinIO) sebagai alternatif disk
- [x] Healthcheck Docker + graceful shutdown
- [x] Batas memori model & eviction sesi ONNX saat idle

## 9. Dokumentasi
- [x] `README.md` — instalasi, arsitektur, API, troubleshooting
- [x] Dokumentasi voice cloning + batasan yang jujur
- [x] `TODO.md`
- [x] Dokumentasi deployment (systemd + nginx, Docker)
- [x] Panduan menambah engine baru (`docs/adding-engine.md`)
- [x] Contoh klien: `curl`, Python, JavaScript
- [x] Tangkapan layar UI (studio & clone, terang & gelap) di README

---

## 10. Identitas merek
- [x] Nama: **Swari** (swara + sari)
- [x] Mark SVG dua bar (gradien) yang tetap terbaca pada 16px
- [x] Favicon `static/favicon.svg` + rute `/favicon.ico` & `/favicon.svg`
- [x] Lockup horizontal `static/logo.svg` + `static/logo.png`
- [x] Versi monokrom `static/logo-mono.svg` untuk footer
- [x] `apple-touch-icon.png` 180×180 dan `og-image.png` 1200×630
- [x] `site.webmanifest` (installable, nama + ikon)
- [x] Logo & nama diterapkan di header, judul halaman, footer, dan docs
- [x] Ikon `favicon.ico` biner untuk browser lama (sekarang SVG saja)
- [x] Halaman / dokumentasi brand (warna, tipografi, aturan pemakaian)
- [x] Varian logo dengan latar terang dan gelap sebagai berkas terpisah

---

## Urutan pengerjaan berikutnya (disarankan)

1. `pyproject.toml` + Docker agar distribusi mudah.
2. Rate limiting + API key sebelum dibuka ke jaringan publik (penting untuk endpoint
   unggah berkas).
3. Job asinkron untuk teks > 5.000 karakter dan pelatihan klon yang panjang.
4. Kloning berbasis embedding pembicara untuk kemiripan tingkat lanjut.
5. CI + cakupan tes.
