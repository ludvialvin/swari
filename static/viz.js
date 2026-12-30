/**
 * Swari — visualisasi audio: waveform dan spektrum.
 *
 * Semua penggambaran memakai <canvas> dengan penyesuaian devicePixelRatio agar
 * tajam di layar retina. Tidak ada dependensi luar; decoding audio memakai
 * AudioContext bawaan browser.
 *
 * Modul ini sengaja bebas dari state aplikasi: fungsi menerima elemen dan data,
 * lalu menggambar. Pemanggil yang mengurus kapan menggambar ulang.
 */
"use strict";

/** Cache hasil decode per URL supaya kembali ke hasil yang sama tidak mengunduh dua kali. */
const waveformCache = new Map();

/** AudioContext dibuat sekali; sebagian browser membatasi jumlahnya. */
let sharedAudioContext = null;

function getAudioContext() {
  if (sharedAudioContext) return sharedAudioContext;
  const Ctor = window.AudioContext || window.webkitAudioContext;
  if (!Ctor) return null;
  try {
    sharedAudioContext = new Ctor();
  } catch (error) {
    console.warn("AudioContext tidak tersedia", error);
    sharedAudioContext = null;
  }
  return sharedAudioContext;
}

/**
 * Unduh dan decode audio menjadi array rata-rata amplitudo per bucket.
 *
 * @param {string} url - URL audio (relatif boleh).
 * @param {number} buckets - jumlah batang yang diinginkan.
 * @returns {Promise<number[]|null>} nilai 0..1, atau null bila gagal decode.
 */
async function loadWaveformPeaks(url, buckets = 120) {
  if (!url) return null;
  const cacheKey = `${url}|${buckets}`;
  if (waveformCache.has(cacheKey)) return waveformCache.get(cacheKey);

  const context = getAudioContext();
  if (!context) return null;

  try {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const buffer = await response.arrayBuffer();
    const audio = await context.decodeAudioData(buffer);
    const channel = audio.getChannelData(0);
    const size = Math.max(1, Math.floor(channel.length / buckets));
    const peaks = new Array(buckets).fill(0);

    for (let index = 0; index < buckets; index += 1) {
      const start = index * size;
      const end = Math.min(channel.length, start + size);
      let peak = 0;
      for (let cursor = start; cursor < end; cursor += 1) {
        const value = Math.abs(channel[cursor]);
        if (value > peak) peak = value;
      }
      peaks[index] = peak;
    }

    // Normalisasi supaya waveform selalu mengisi tinggi kanvas.
    const maximum = Math.max(...peaks, 1e-6);
    const normalised = peaks.map((value) => Math.min(1, value / maximum));
    waveformCache.set(cacheKey, normalised);
    return normalised;
  } catch (error) {
    console.warn("gagal decode waveform", error);
    return null;
  }
}

/** Siapkan kanvas agar koordinat CSS dan piksel fisik konsisten. */
function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || canvas.width || 300;
  const height = canvas.clientHeight || canvas.height || 64;
  if (canvas.width !== Math.floor(width * ratio) || canvas.height !== Math.floor(height * ratio)) {
    canvas.width = Math.floor(width * ratio);
    canvas.height = Math.floor(height * ratio);
  }
  const context = canvas.getContext("2d");
  if (!context) return null;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height };
}

function isDarkTheme() {
  return document.documentElement.classList.contains("dark");
}

/**
 * Gambar waveform batang.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {number[]} peaks - nilai 0..1
 * @param {number} progress - 0..1 bagian yang sudah diputar
 */
function drawWaveform(canvas, peaks, progress = 0) {
  const prepared = prepareCanvas(canvas);
  if (!prepared || !peaks || !peaks.length) return;
  const { context, width, height } = prepared;

  const dark = isDarkTheme();
  const played = dark ? "#c4b5fd" : "#7c3aed";
  const pending = dark ? "rgba(148,163,184,0.35)" : "rgba(100,116,139,0.28)";
  const barWidth = Math.max(1, width / peaks.length - 1);
  const radius = Math.min(barWidth / 2, 2);
  const middle = height / 2;

  peaks.forEach((peak, index) => {
    const x = (index / peaks.length) * width;
    const amplitude = Math.max(0.04, peak) * (height * 0.45);
    context.fillStyle = index / peaks.length <= progress ? played : pending;
    context.beginPath();
    // roundRect dipakai bila tersedia; fallback ke rect biasa.
    if (typeof context.roundRect === "function") {
      context.roundRect(x, middle - amplitude, barWidth, amplitude * 2, radius);
      context.fill();
    } else {
      context.fillRect(x, middle - amplitude, barWidth, amplitude * 2);
    }
  });
}

/**
 * Gambar spektrum LTAS (garis + area) dari data profil klon.
 *
 * Sumbu X logaritmik (80 Hz .. 8 kHz), sumbu Y dalam dB relatif.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {number[]} freqs - frekuensi Hz, naik
 * @param {number[]} values - dB sejajar freqs
 */
function drawSpectrum(canvas, freqs, values) {
  if (!canvas) return;
  const prepared = prepareCanvas(canvas);
  if (!prepared) return;
  const { context, width, height } = prepared;
  if (!Array.isArray(freqs) || !Array.isArray(values) || freqs.length < 2 || freqs.length !== values.length) {
    return;
  }

  const dark = isDarkTheme();
  const padding = { left: 30, right: 8, top: 8, bottom: 18 };
  const plotWidth = Math.max(10, width - padding.left - padding.right);
  const plotHeight = Math.max(10, height - padding.top - padding.bottom);

  const minFreq = Math.log10(Math.max(20, freqs[0]));
  const maxFreq = Math.log10(Math.max(freqs[freqs.length - 1], freqs[0] + 1));
  const minDb = Math.min(...values);
  const maxDb = Math.max(...values);
  const dbSpan = Math.max(1e-6, maxDb - minDb);

  const xOf = (freq) =>
    padding.left + ((Math.log10(Math.max(freq, 20)) - minFreq) / Math.max(1e-6, maxFreq - minFreq)) * plotWidth;
  const yOf = (db) =>
    padding.top + plotHeight - ((db - minDb) / dbSpan) * plotHeight;

  // Grid horizontal halus
  context.strokeStyle = dark ? "rgba(148,163,184,0.15)" : "rgba(100,116,139,0.15)";
  context.lineWidth = 1;
  for (let step = 0; step <= 4; step += 1) {
    const y = padding.top + (plotHeight / 4) * step;
    context.beginPath();
    context.moveTo(padding.left, y);
    context.lineTo(padding.left + plotWidth, y);
    context.stroke();
  }

  // Area di bawah kurva
  const gradient = context.createLinearGradient(0, padding.top, 0, padding.top + plotHeight);
  if (dark) {
    gradient.addColorStop(0, "rgba(167,139,250,0.45)");
    gradient.addColorStop(1, "rgba(167,139,250,0.02)");
  } else {
    gradient.addColorStop(0, "rgba(124,58,237,0.30)");
    gradient.addColorStop(1, "rgba(124,58,237,0.02)");
  }
  context.beginPath();
  context.moveTo(xOf(freqs[0]), padding.top + plotHeight);
  freqs.forEach((freq, index) => context.lineTo(xOf(freq), yOf(values[index])));
  context.lineTo(xOf(freqs[freqs.length - 1]), padding.top + plotHeight);
  context.closePath();
  context.fillStyle = gradient;
  context.fill();

  // Garis kurva
  context.beginPath();
  freqs.forEach((freq, index) => {
    const x = xOf(freq);
    const y = yOf(values[index]);
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  context.strokeStyle = dark ? "#c4b5fd" : "#7c3aed";
  context.lineWidth = 1.6;
  context.stroke();

  // Label sumbu X pada frekuensi penting
  context.fillStyle = dark ? "rgba(226,232,240,0.65)" : "rgba(51,65,85,0.75)";
  context.font = "9px ui-sans-serif, system-ui, sans-serif";
  context.textAlign = "center";
  [
    [100, "100"],
    [1000, "1k"],
    [4000, "4k"],
    [8000, "8k"],
  ].forEach(([freq, label]) => {
    if (freq < freqs[0] || freq > freqs[freqs.length - 1]) return;
    const x = xOf(freq);
    context.fillText(label, x, height - 5);
    context.beginPath();
    context.moveTo(x, padding.top);
    context.lineTo(x, padding.top + plotHeight);
    context.strokeStyle = dark ? "rgba(148,163,184,0.10)" : "rgba(100,116,139,0.10)";
    context.stroke();
  });

  // Keterangan sumbu Y (dB tertinggi)
  context.textAlign = "right";
  context.fillText(`${Math.round(maxDb)} dB`, padding.left - 4, padding.top + 8);
}

/**
 * Pasang waveform pada sebuah kanvas: muat peaks, gambar, dan ikuti progres.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {HTMLAudioElement} audio
 * @param {string} url
 */
async function attachWaveform(canvas, audio, url) {
  if (!canvas || !url) return;
  const peaks = await loadWaveformPeaks(url);
  if (!peaks) {
    canvas.classList.add("hidden");
    return;
  }
  canvas.classList.remove("hidden");
  canvas.dataset.peaks = "ready";
  canvas._peaks = peaks;
  drawWaveform(canvas, peaks, 0);

  if (audio && !audio._waveformBound) {
    audio._waveformBound = true;
    audio.addEventListener("timeupdate", () => {
      if (!isFinite(audio.duration) || audio.duration <= 0) return;
      drawWaveform(canvas, canvas._peaks || peaks, audio.currentTime / audio.duration);
    });
    audio.addEventListener("ended", () => drawWaveform(canvas, canvas._peaks || peaks, 0));
  }
}

/** Seek audio saat waveform diklik. */
function bindWaveformSeek(canvas, audio) {
  if (!canvas || canvas._seekBound) return;
  canvas._seekBound = true;
  canvas.style.cursor = "pointer";
  canvas.addEventListener("click", (event) => {
    if (!audio || !isFinite(audio.duration) || audio.duration <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
    audio.currentTime = ratio * audio.duration;
  });
}

/** Gambar ulang kanvas setelah tema berubah. */
function redrawForTheme(canvas, kind, data = {}) {
  if (!canvas) return;
  if (kind === "waveform" && canvas._peaks) {
    const audio = data.audio;
    const progress = audio && isFinite(audio.duration) && audio.duration > 0
      ? audio.currentTime / audio.duration
      : 0;
    drawWaveform(canvas, canvas._peaks, progress);
  } else if (kind === "spectrum") {
    drawSpectrum(canvas, data.freqs, data.values);
  }
}

window.SwariViz = {
  loadWaveformPeaks,
  drawWaveform,
  drawSpectrum,
  attachWaveform,
  bindWaveformSeek,
  redrawForTheme,
};
