#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Contoh pemanggilan Swari API dengan curl.
#
#   ./examples/curl.sh              # jalankan semua
#   ./examples/curl.sh basic clone  # pilih bagian
#
# Butuh: curl, python3 (untuk mem-parse JSON).
# ---------------------------------------------------------------------------
set -euo pipefail

BASE="${SWARI_URL:-http://127.0.0.1:8000}"
KEY="${SWARI_API_KEY:-}"
OUT="$(cd "$(dirname "$0")" && pwd)/output"
mkdir -p "$OUT"

# Header auth hanya ditambahkan bila API key diset.
auth=()
if [[ -n "$KEY" ]]; then
  auth=(-H "X-API-Key: $KEY")
fi

# Helper: ambil satu field dari JSON di stdin.
jget() { python3 -c "import sys,json; print(json.load(sys.stdin)$1)"; }

section_basic() {
  echo "[basic]"
  echo "  health : $(curl -sS "${auth[@]}" "$BASE/api/health" | jget "['status']")"
  echo "  voices : $(curl -sS "${auth[@]}" "$BASE/api/voices" | jget ".__len__()") buah"

  body='{"text":"Halo dari curl! Ini contoh paling sederhana.","include_base64":false}'
  response=$(curl -sS "${auth[@]}" -X POST "$BASE/api/tts" \
    -H 'Content-Type: application/json' -d "$body")
  url=$(echo "$response" | jget "['audio_url']")
  dur=$(echo "$response" | jget "['duration_seconds']")
  file="$OUT/basic-$(echo "$response" | jget "['id']").wav"
  curl -sS "${auth[@]}" "$BASE$url" -o "$file"
  echo "  audio  : ${dur}s -> $(basename "$file")"
  echo
}

section_voices() {
  echo "[voices]"
  curl -sS "${auth[@]}" "$BASE/api/voices?language=id" \
    | python3 -c "
import sys, json
for v in json.load(sys.stdin):
    print(f\"  {v['id']:26s} {v['name'][:28]:28s} {v['quality']:6s} {v['sample_rate']} Hz\")"
  echo
}

section_stream() {
  echo "[stream]"
  # Tulis byte demi byte sambil dihitung, supaya terlihat mengalir.
  curl -sS "${auth[@]}" -N -X POST "$BASE/api/tts/stream" \
    -H 'Content-Type: application/json' \
    -d '{"text":"Kalimat pertama. Kalimat kedua. Kalimat ketiga."}' \
    -o "$OUT/stream.wav" \
    -w '  diterima: %{size_download} byte dalam %{time_total}s\n'
  echo
}

section_batch() {
  echo "[batch]"
  response=$(curl -sS "${auth[@]}" -X POST "$BASE/api/tts/batch" \
    -H 'Content-Type: application/json' \
    -d '{"items":[{"text":"Satu."},{"text":"Dua."},{"text":""}]}')
  echo "$response" | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(f\"  total={d['total']} ok={d['succeeded']} gagal={d['failed']}\")
for item in d['results']:
    print(f\"    #{item['index']} {item['status']}\")
print(f\"  arsip: {d.get('archive_url')}\")"
  echo
}

section_job() {
  echo "[job]"
  job=$(curl -sS "${auth[@]}" -X POST "$BASE/api/jobs" \
    -H 'Content-Type: application/json' \
    -d '{"text":"Teks panjang untuk diproses di latar belakang. Ini contoh job."}')
  job_id=$(echo "$job" | jget "['id']")
  echo "  job: $job_id"

  for _ in $(seq 1 60); do
    status=$(curl -sS "${auth[@]}" "$BASE/api/jobs/$job_id")
    state=$(echo "$status" | jget "['status']")
    progress=$(echo "$status" | jget "['progress']")
    echo "    $state ($progress)"
    [[ "$state" == "done" || "$state" == "failed" ]] && break
    sleep 1
  done

  if [[ "$state" == "done" ]]; then
    url=$(echo "$status" | jget "['result']['audio_url']")
    curl -sS "${auth[@]}" "$BASE$url" -o "$OUT/job-$job_id.wav"
    echo "  audio: $(basename "$OUT/job-$job_id.wav")"
  fi
  echo
}

section_clone() {
  echo "[clone]"
  # Pakai hasil sintesis sebagai sampel latihan.
  sample_path="$OUT/clone-sample.wav"
  if [[ ! -f "$sample_path" ]]; then
    tts=$(curl -sS "${auth[@]}" -X POST "$BASE/api/tts" \
      -H 'Content-Type: application/json' \
      -d '{"text":"Contoh rekaman untuk melatih klon suara. Diucapkan dengan jelas.","include_base64":false}')
    curl -sS "${auth[@]}" "$BASE$(echo "$tts" | jget "['audio_url']")" -o "$sample_path"
  fi

  profile=$(curl -sS "${auth[@]}" -X POST "$BASE/api/clones" \
    -H 'Content-Type: application/json' -d '{"name":"Klon dari curl"}')
  id=$(echo "$profile" | jget "['id']")
  voice=$(echo "$profile" | jget "['voice_id']")
  echo "  profil: $id"

  curl -sS "${auth[@]}" -X POST "$BASE/api/clones/$id/samples" \
    -F "files=@$sample_path;type=audio/wav" \
    | python3 -c "import sys,json; d=json.load(sys.stdin); print(f\"  sampel: {len(d['samples'])} diterima, {len(d['rejected'])} ditolak\")"

  curl -sS "${auth[@]}" -X POST "$BASE/api/clones/$id/train" \
    | python3 -c "import sys,json; p=json.load(sys.stdin)['profile']; print(f\"  status={p['status']} kualitas={p['quality']}\")"

  tts=$(curl -sS "${auth[@]}" -X POST "$BASE/api/tts" \
    -H 'Content-Type: application/json' \
    -d "{\"text\":\"Halo, ini suara hasil kloning.\",\"voice\":\"$voice\",\"include_base64\":false}")
  curl -sS "${auth[@]}" "$BASE$(echo "$tts" | jget "['audio_url']")" -o "$OUT/clone-result.wav"
  echo "  audio: clone-result.wav"

  curl -sS "${auth[@]}" -X DELETE "$BASE/api/clones/$id" > /dev/null
  echo "  profil uji dihapus"
  echo
}

main() {
  # Tanpa argumen: jalankan semua bagian berurutan.
  local requested=()
  if [[ $# -eq 0 ]]; then
    requested=(basic voices stream batch job clone)
  else
    requested=("$@")
  fi
  for name in "${requested[@]}"; do
    case "$name" in
      basic)  section_basic ;;
      voices) section_voices ;;
      stream) section_stream ;;
      batch)  section_batch ;;
      job)    section_job ;;
      clone)  section_clone ;;
      *)      echo "Bagian tidak dikenal: $name" >&2; exit 2 ;;
    esac
  done
}

main "$@"
