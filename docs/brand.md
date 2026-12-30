# Identitas merek Swari

Panduan singkat agar tampilan tetap konsisten saat aplikasi dikembangkan.

> **Nama**: **Swari** — dari *swara* (suara) dan *sari* (inti): inti dari sebuah suara.
> Selalu ditulis "Swari" (huruf kapital di awal). Jangan "swari", "SWARI" (kecuali di
> logo huruf besar), atau "Swari TTS".

---

## 1. Berkas logo

| Berkas | Ukuran | Pakai untuk |
|---|---|---|
| [`favicon.svg`](../static/favicon.svg) | 64×64 | favicon, mark header, manifest |
| [`favicon.ico`](../static/favicon.ico) | 16/32/48 | browser lama |
| [`logo.svg`](../static/logo.svg) | lockup 190×44 | materi promosi, header dokumen |
| [`logo-mono.svg`](../static/logo-mono.svg) | 64×64 | footer, cetak satu warna |
| [`apple-touch-icon.png`](../static/apple-touch-icon.png) | 180×180 | iOS home screen |
| [`og-image.png`](../static/og-image.png) | 1200×630 | pratinjau sosial |

Semua berkas memakai geometri yang sama: **dua bar membulat**, bar kiri tinggi penuh,
bar kanan lebih pendek dan 60% opasitas.

**Mengapa dua bar?** Bar kiri dibaca sebagai awal gelombang suara; bar kanan yang lebih
terang adalah gemanya — merujuk ke fitur voice cloning. Hanya dua bentuk agar tetap
terbaca pada 16px (favicon): pada ukuran itu mark masih tampil sebagai dua tanda
terpisah, bukan gumpalan.

---

## 2. Warna

| Peran | Terang | Gelap | Catatan |
|---|---|---|---|
| Gradien merek (awal) | `#8b5cf6` | sama | violet-500 |
| Gradien merek (akhir) | `#d946ef` | sama | fuchsia-500 |
| Aksen teks | `#7c3aed` | `#c4b5fd` | violet-600 / violet-300 |
| Latar halaman | `#f8fafc` | `#0b1020` | slate-50 / kustom |
| Teks utama | `#0f172a` | `#e2e8f0` | slate-900 / slate-200 |
| Teks sekunder | `#475569` | `#94a3b8` | slate-600 / slate-400 |

Gradien CSS:

```css
background: linear-gradient(135deg, #8b5cf6 0%, #d946ef 100%);
```

Kontras teks sekunder sudah diuji memenuhi **WCAG AA** di kedua tema. Jangan memakai
`slate-500` untuk teks di atas latar berwarna — nilainya marginal (4.34:1).

---

## 3. Tipografi

- Keluarga: `Inter`, lalu `ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto`.
- Judul aplikasi: 18–20px, `font-semibold`, `tracking-tight`.
- Teks isi: 14px.
- Metadata/label kecil: 11–12px.
- Angka yang berubah (penghitung, durasi): `tabular-nums`.

---

## 4. Aturan pemakaian

**Boleh:**

- Mark sendiri (tanpa wordmark) untuk ikon, favicon, avatar.
- Lockup horizontal untuk header dan materi pemasaran.
- Skala bebas selama proporsional dan tidak di bawah 16px untuk mark.

**Jangan:**

- Mengubah warna gradien atau menaruhnya di atas latar yang ramai.
- Meregangkan/memiringkan logo.
- Menambah bayangan, garis luar, atau efek pada mark.
- Memakai mark di atas foto tanpa lapisan gelap di belakangnya.
- Menulis ulang nama dengan ejaan lain.

**Ruang kosong minimum**: setengah tinggi mark di semua sisi.

---

## 5. Menerapkan ulang logo

Logo di header adalah SVG inline di `static/index.html` (tanpa permintaan jaringan
tambahan). Bila geometri berubah, sunting `/workspace/ai-audio-tools/static/favicon.svg`
lalu sinkronkan tiga tempat:

1. SVG inline di header `static/index.html` (id gradien: `swariHeaderGradient`).
2. SVG inline di footer (versi monokrom, memakai `currentColor`).
3. Berkas turunan: `favicon.ico`, `apple-touch-icon.png`, `logo.png`, `og-image.png`.

> **Catatan**: setiap SVG harus memakai **id gradien yang unik**. `favicon.svg` dan
> logo di header sama-sama ada di DOM; id yang sama akan membuat salah satu kehilangan
> gradiennya.
