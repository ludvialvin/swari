# Deployment

Tiga jalur yang sudah diuji atau disiapkan di repo ini: **Docker**, **systemd + nginx**
di VPS biasa, dan **jalan langsung** di belakang reverse proxy yang sudah ada.

Semua jalur memakai `python -m uvicorn app.main:app` (bukan `uvicorn` langsung) supaya
tidak bergantung pada shebang virtualenv. Itu penting karena shebang menunjuk path
absolut dan akan rusak kalau direktori dipindah.

---

## 1. Docker (paling cepat)

```bash
docker compose up -d --build          # build + jalankan, port 8000
docker compose logs -f swari          # lihat log
docker compose down                   # hentikan (volume tetap)
```

Volume `swari-models`, `swari-outputs`, `swari-clones` menyimpan model, audio hasil, dan
profil klon antar-restart. Menghapusnya berarti menghapus semua data.

Build tanpa mengunduh model (image lebih kecil ±200 MB):

```bash
docker build --build-arg BUILD_MODELS=0 -t swari:slim .
```

Tanpa `docker compose`, pakai `docker run`:

```bash
docker run -d --name swari -p 8000:8000 \
  -v swari-models:/app/models \
  -v swari-outputs:/app/outputs \
  -v swari-clones:/app/clones \
  -e TTS_API_KEY=ganti-dengan-rahasia \
  swari:latest
```

Image sudah menyertakan `espeak-ng`, `ffmpeg`, dan `HEALTHCHECK` ke `/api/health`.

---

## 2. VPS: systemd + nginx

### 2.1 Siapkan aplikasi

```bash
sudo mkdir -p /opt/swari && sudo chown "$USER" /opt/swari
git clone <repo> /opt/swari
cd /opt/swari
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# model suara (opsional, tapi disarankan)
.venv/bin/python scripts/download_models.py
```

Buat direktori data yang writable oleh user service:

```bash
sudo useradd --system --create-home --shell /usr/sbin/nologin swari
sudo mkdir -p /var/lib/swari/{outputs,clones,models}
sudo chown -R swari:swari /var/lib/swari
```

### 2.2 Unit systemd

`/etc/systemd/system/swari.service`:

```ini
[Unit]
Description=Swari text-to-speech service
After=network.target

[Service]
Type=simple
User=swari
Group=swari
WorkingDirectory=/opt/swari
Environment="TTS_OUTPUT_DIR=/var/lib/swari/outputs"
Environment="TTS_CLONES_DIR=/var/lib/swari/clones"
Environment="TTS_MODELS_DIR=/var/lib/swari/models"
Environment="TTS_API_KEY=ganti-dengan-rahasia"
Environment="TTS_RATE_LIMIT_PER_MINUTE=60"
Environment="TTS_LOG_FORMAT=json"
Environment="TTS_ENABLE_DOCS=0"
ExecStart=/opt/swari/.venv/bin/python -m uvicorn app.main:app \
          --host 127.0.0.1 --port 8000 --workers 1
Restart=on-failure
RestartSec=5
# Selesaikan sintesis yang sedang berjalan sebelum berhenti.
KillSignal=SIGINT
TimeoutStopSec=30

# Pengamanan dasar
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/swari

[Install]
WantedBy=multi-user.target
```

> **Penting soal `--workers`.** Job manager dan rate limiter menyimpan state di memori
> per proses. Dengan lebih dari satu worker, `GET /api/jobs/{id}` bisa menanyakan proses
> yang salah. Jalankan **satu worker** (default di atas). Bila butuh throughput lebih,
> skala secara horizontal dengan beberapa container di belakang load balancer yang
> mendukung sticky session, atau tunggu dukungan queue eksternal.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now swari
sudo systemctl status swari
journalctl -u swari -f
```

### 2.3 nginx

`/etc/nginx/sites-available/swari`:

```nginx
server {
    listen 80;
    server_name tts.example.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl http2;
    server_name tts.example.com;

    ssl_certificate     /etc/letsencrypt/live/tts.example.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/tts.example.com/privkey.pem;

    # Unggahan sampel suara untuk fitur voice clone.
    client_max_body_size 30m;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Streaming TTS mengirim audio bertahap; jangan di-buffer.
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }
}
```

```bash
sudo ln -s /etc/nginx/sites-available/swari /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
```

`proxy_buffering off` wajib untuk `POST /api/tts/stream` — tanpa itu nginx menahan
seluruh audio sampai selesai, yang menghapus manfaat streaming.

---

## 3. Konfigurasi produksi yang disarankan

| Variabel | Nilai | Alasan |
|---|---|---|
| `TTS_API_KEY` | rahasia acak panjang | melindungi endpoint unggah berkas |
| `TTS_RATE_LIMIT_PER_MINUTE` | `30`–`60` | mencegah satu klien menghabiskan CPU |
| `TTS_ENABLE_DOCS` | `0` | jangan tampilkan /docs ke publik |
| `TTS_LOG_FORMAT` | `json` | siap dikirim ke Loki/CloudWatch |
| `TTS_OUTPUT_TTL_HOURS` | `24`–`72` | audio lama terhapus otomatis |
| `TTS_CLONE_MAX_PROFILES` | `20` | batasi penggunaan disk |
| `TTS_CLONE_MAX_UPLOAD_MB` | `25` | batasi unggahan |
| `TTS_CORS_ORIGINS` | domain Anda | jangan `*` bila ada API key |
| `TTS_ONNX_IDLE_EVICTION_SECONDS` | `1800` | lepaskan memori model yang dingin |

Hasilkan API key:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Klien mengirimnya sebagai header:

```bash
curl -H "X-API-Key: $TTS_API_KEY" http://127.0.0.1:8000/api/voices
```

Browser tidak bisa menyetel header pada `<audio src>`, jadi tautan audio boleh membawa
`?api_key=...`. Perlakuan ini didokumentasikan dan **hanya berlaku untuk `/api/*`**;
aset statis dan `/` tetap publik.

---

## 4. Memantau

```bash
curl -s localhost:8000/api/health | jq
curl -s localhost:8000/metrics | grep swari_
```

Metrik yang tersedia:

| Metrik | Tipe | Label |
|---|---|---|
| `swari_http_requests_total` | counter | method, route, status |
| `swari_http_request_seconds` | histogram | method, route |
| `swari_synthesis_total` | counter | engine, status |
| `swari_synthesis_seconds` | histogram | engine |
| `swari_synthesis_characters_total` | counter | engine |
| `swari_clone_trainings_total` | counter | status |
| `swari_jobs_active` | gauge | — |

`route` memakai template (`/api/audio/{record_id}`), bukan path mentah, supaya jumlah
time series tidak meledak.

Contoh scrape config Prometheus:

```yaml
scrape_configs:
  - job_name: swari
    static_configs:
      - targets: ["127.0.0.1:8000"]
```

---

## 5. Backup

Yang perlu dicadangkan hanya data pengguna: `clones/` (profil + sampel) dan — bila
ingin riwayat audio bertahan — `outputs/`. Model bisa diunduh ulang kapan saja.

```bash
tar -czf swari-backup-$(date +%F).tar.gz \
  -C /var/lib/swari clones outputs
```

---

## 6. Pemecahan masalah di server

| Gejala | Penyebab & solusi |
|---|---|
| `cannot execute: required file not found` | venv dibuat di path lain, shebang rusak. Jalankan `python -m uvicorn`, bukan `./venv/bin/uvicorn`. |
| 502 dari nginx | service mati: `journalctl -u swari -n 50`. |
| Streaming tidak jalan | `proxy_buffering off` belum diset di nginx. |
| `GET /api/jobs/x` → 404 acak | lebih dari satu worker uvicorn; pakai `--workers 1`. |
| Semua request 401 | `TTS_API_KEY` diset tapi klien tidak mengirim header. |
| 429 terus-menerus | rate limit terlalu rendah atau satu IP dipakai bersama (NAT). Naikkan atau matikan. |
| Disk penuh | turunkan `TTS_OUTPUT_TTL_HOURS`, bersihkan `outputs/` dan `clones/`. |
| Audio pertama lambat | model dimuat saat request pertama; normal setelah warmup. |
