/**
 * Swari frontend.
 *
 * Plain ES2020 - no build step, no framework. State lives in `state`, the DOM is
 * updated by small render helpers, and every network call funnels through
 * `request()` so errors surface in one place.
 *
 * Halaman diatur dengan hash routing sederhana: "#/studio" (bawaan) dan
 * "#/clone". Tema (sistem/terang/gelap) disimpan di localStorage "tts-theme".
 */
"use strict";

const API = "/api";

const THEME_KEY = "tts-theme";

/** Label cadangan kalau /api/engines belum memuat engine tersebut. */
const ENGINE_LABELS = { clone: "Voice Clone (hasil pelatihan)" };

const state = {
  config: null,
  voices: [],
  engines: [],
  format: "wav",
  busy: false,
  current: null,
  route: "studio",
};

const $ = (id) => document.getElementById(id);

const els = {
  text: $("text-input"),
  charCount: $("char-count"),
  maxChars: $("max-chars"),
  voice: $("voice-select"),
  voiceHint: $("voice-hint"),
  speed: $("speed"),
  speedValue: $("speed-value"),
  volume: $("volume"),
  volumeValue: $("volume-value"),
  generate: $("generate-btn"),
  btnLabel: $("btn-label"),
  btnSpinner: $("btn-spinner"),
  btnIcon: $("btn-icon"),
  errorBox: $("error-box"),
  errorText: $("error-text"),
  statusDot: $("status-dot"),
  statusText: $("status-text"),
  resultEmpty: $("result-empty"),
  resultContent: $("result-content"),
  resultBadge: $("result-badge"),
  player: $("audio-player"),
  download: $("download-link"),
  metaDuration: $("meta-duration"),
  metaSize: $("meta-size"),
  metaEngine: $("meta-engine"),
  metaRate: $("meta-rate"),
  resultNotes: $("result-notes"),
  historyList: $("history-list"),
  historyEmpty: $("history-empty"),
  clearHistory: $("clear-history"),
  footerEngines: $("footer-engines"),
  pageStudio: $("page-studio"),
  pageClone: $("page-clone"),
  navStudio: $("nav-studio"),
  navClone: $("nav-clone"),
  themeSwitcher: $("theme-switcher"),
};

const SAMPLES = {
  id: "Selamat pagi! Ini adalah aplikasi text-to-speech sederhana yang dibangun dengan FastAPI dan ONNX Runtime. Silakan ubah teks ini dan dengarkan hasilnya.",
  en: "Good morning! This is a simple text-to-speech studio built with FastAPI and ONNX Runtime. Type any sentence and listen to the result.",
  long:
    "Membaca teks panjang membutuhkan pemecahan kalimat. Mesin suara memiliki batas panjang masukan, " +
    "sehingga aplikasi memecah teks menjadi beberapa bagian berdasarkan tanda baca, lalu menggabungkan " +
    "kembali hasilnya menjadi satu berkas audio. Dengan cara ini, paragraf yang panjang tetap dapat " +
    "dibacakan dengan lancar. Cobalah menempelkan beberapa paragraf untuk menguji mekanisme tersebut. " +
    "Setiap bagian dirender secara berurutan dan diberi jeda singkat agar terdengar alami.",
};

/* ------------------------------------------------------------------ helpers */

function formatBytes(bytes) {
  if (!bytes) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatDuration(seconds) {
  if (!seconds && seconds !== 0) return "—";
  const total = Math.round(seconds * 10) / 10;
  if (total < 60) return `${total.toFixed(1)} dtk`;
  const minutes = Math.floor(total / 60);
  const rest = Math.round(total % 60);
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function relativeTime(iso) {
  if (!iso) return "";
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return "";
  const diff = Math.max(0, Date.now() - then) / 1000;
  if (diff < 60) return "baru saja";
  if (diff < 3600) return `${Math.floor(diff / 60)} mnt lalu`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} jam lalu`;
  return `${Math.floor(diff / 86400)} hari lalu`;
}

/** "2026-12-30T08:00:00+00:00" -> "30 Des 2026" (kosong kalau tidak valid). */
function formatDate(iso) {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "—";
  try {
    return date.toLocaleDateString("id-ID", { day: "numeric", month: "short", year: "numeric" });
  } catch (error) {
    return date.toISOString().slice(0, 10);
  }
}

/**
 * Ambil JSON dari API. Melempar Error dengan `.status` dan `.payload` supaya
 * pemanggil bisa menampilkan `detail` dari backend.
 */
async function request(path, options = {}) {
  const response = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json().catch(() => null) : null;
  if (!response.ok) {
    const detail = payload && payload.detail ? payload.detail : `HTTP ${response.status}`;
    const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function showError(message) {
  if (!els.errorBox || !els.errorText) return;
  els.errorText.textContent = message;
  els.errorBox.classList.remove("hidden");
}

function hideError() {
  if (!els.errorBox) return;
  els.errorBox.classList.add("hidden");
}

/* -------------------------------------------------------------------- tema */

const THEME_QUERY = "(prefers-color-scheme: dark)";

/** @returns {MediaQueryList|null} */
function systemThemeQuery() {
  return typeof window.matchMedia === "function" ? window.matchMedia(THEME_QUERY) : null;
}

function readStoredTheme() {
  try {
    const value = window.localStorage.getItem(THEME_KEY);
    return value === "light" || value === "dark" || value === "system" ? value : "system";
  } catch (error) {
    return "system";
  }
}

function storeTheme(mode) {
  try {
    window.localStorage.setItem(THEME_KEY, mode);
  } catch (error) {
    /* localStorage bisa diblokir; pilihan tetap berlaku untuk sesi ini. */
  }
}

/** Apakah mode ini menghasilkan tampilan gelap sekarang? */
function themeIsDark(mode) {
  if (mode === "dark") return true;
  if (mode === "light") return false;
  const query = systemThemeQuery();
  return query ? query.matches : false;
}

/**
 * Terapkan tema: kelas `dark` pada <html> + kelas aktif pada tombol.
 * Skrip inline di <head> sudah menyetel kelas sebelum paint, fungsi ini hanya
 * menyinkronkan UI dan reaksi terhadap perubahan preferensi sistem.
 */
function applyTheme(mode) {
  const resolved = mode === "light" || mode === "dark" ? mode : "system";
  const dark = themeIsDark(resolved);
  document.documentElement.classList.toggle("dark", dark);
  document.documentElement.setAttribute("data-theme", resolved);

  document.querySelectorAll(".theme-btn").forEach((button) => {
    const active = button.dataset.themeValue === resolved;
    button.setAttribute("aria-pressed", active ? "true" : "false");
    button.className = active ? THEME_BTN_ACTIVE : THEME_BTN_IDLE;
  });
}

const THEME_BTN_BASE =
  "theme-btn flex h-7 w-7 items-center justify-center rounded-full transition focus:outline-none focus:ring-2 focus:ring-violet-500/40";
const THEME_BTN_ACTIVE = `${THEME_BTN_BASE} bg-violet-600 text-white shadow-sm`;
const THEME_BTN_IDLE = `${THEME_BTN_BASE} text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-400 dark:hover:bg-white/10 dark:hover:text-white`;

function initTheme() {
  applyTheme(readStoredTheme());

  document.querySelectorAll(".theme-btn").forEach((button) => {
    button.addEventListener("click", () => {
      const mode = button.dataset.themeValue;
      storeTheme(mode);
      applyTheme(mode);
    });
  });

  const query = systemThemeQuery();
  if (!query) return;
  const onChange = () => {
    if (readStoredTheme() === "system") applyTheme("system");
  };
  if (typeof query.addEventListener === "function") query.addEventListener("change", onChange);
  else if (typeof query.addListener === "function") query.addListener(onChange);
}

/* ------------------------------------------------------------------ router */

const ROUTES = {
  studio: { page: () => els.pageStudio, nav: () => els.navStudio, title: "Swari — Text to Audio" },
  clone: { page: () => els.pageClone, nav: () => els.navClone, title: "Voice Clone — Swari" },
};

/** "#/clone" -> "clone"; hash kosong/asing -> "studio". */
function currentRoute() {
  const raw = (window.location.hash || "").replace(/^#\/?/, "").split("?")[0].trim().toLowerCase();
  return Object.prototype.hasOwnProperty.call(ROUTES, raw) ? raw : "studio";
}

const NAV_TAB_BASE =
  "nav-tab inline-flex items-center gap-2 rounded-xl px-3 py-1.5 text-sm font-medium transition focus:outline-none focus:ring-2 focus:ring-violet-500/40";
const NAV_TAB_ACTIVE = `${NAV_TAB_BASE} bg-gradient-to-r from-violet-600 to-fuchsia-600 text-white shadow-lg shadow-violet-500/25`;
const NAV_TAB_IDLE = `${NAV_TAB_BASE} text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white`;

function renderRoute(route) {
  state.route = route;

  for (const [name, config] of Object.entries(ROUTES)) {
    const page = config.page();
    const nav = config.nav();
    const active = name === route;
    if (page) page.classList.toggle("hidden", !active);
    if (nav) {
      nav.setAttribute("aria-selected", active ? "true" : "false");
      nav.setAttribute("tabindex", active ? "0" : "-1");
      nav.className = active ? NAV_TAB_ACTIVE : NAV_TAB_IDLE;
    }
  }

  const title = ROUTES[route] ? ROUTES[route].title : ROUTES.studio.title;
  if (document.title !== title) document.title = title;

  /* Halaman clone memuat datanya sendiri, dan suara di Studio perlu disegarkan
     setelah pelatihan selesai - jadi beri tahu modul clone lewat event. */
  document.dispatchEvent(new CustomEvent("tts:route", { detail: { route } }));
}

function initRouter() {
  window.addEventListener("hashchange", () => renderRoute(currentRoute()));
  renderRoute(currentRoute());
}

/* -------------------------------------------------------------------- setup */

async function bootstrap() {
  try {
    const [config, voices, engines] = await Promise.all([
      request("/config"),
      request("/voices"),
      request("/engines"),
    ]);
    state.config = config;
    state.voices = voices;
    state.engines = engines;

    if (els.maxChars) els.maxChars.textContent = config.max_text_length;
    if (els.text) els.text.maxLength = config.max_text_length;
    renderVoices(config.default_voice);
    renderStatus(engines);
    renderFooter(config, engines);
    setFormat(config.formats.includes("wav") ? "wav" : config.formats[0]);
    updateCharCount();
    await loadHistory();
  } catch (error) {
    setStatus("error", "Offline");
    showError(`Tidak dapat memuat konfigurasi server: ${error.message}`);
  }
}

/** Muat ulang daftar suara (dipakai setelah clone selesai dilatih). */
async function reloadVoices() {
  try {
    const [voices, engines] = await Promise.all([request("/voices"), request("/engines")]);
    state.voices = Array.isArray(voices) ? voices : [];
    state.engines = Array.isArray(engines) ? engines : [];
    const previous = els.voice ? els.voice.value : null;
    renderVoices(previous);
    renderStatus(state.engines);
  } catch (error) {
    console.warn("gagal memuat ulang daftar suara", error);
  }
}

function renderStatus(engines) {
  const list = Array.isArray(engines) ? engines : [];
  const available = list.filter((engine) => engine.available);
  if (!available.length) {
    setStatus("error", "Tidak ada engine");
    return;
  }
  const neural = available.find((engine) => engine.kind === "neural");
  const label = neural ? "Neural ONNX siap" : `${available[0].label}`;
  setStatus("ok", label);
}

function setStatus(kind, text) {
  if (!els.statusDot || !els.statusText) return;
  els.statusText.textContent = text;
  els.statusDot.className = "h-2 w-2 rounded-full";
  if (kind === "ok") els.statusDot.classList.add("bg-emerald-500", "dark:bg-emerald-400");
  else if (kind === "error") els.statusDot.classList.add("bg-rose-500", "dark:bg-rose-400");
  else els.statusDot.classList.add("bg-amber-400", "animate-pulse");
}

function renderVoices(preferred) {
  if (!els.voice) return;
  els.voice.innerHTML = "";
  const voices = Array.isArray(state.voices) ? state.voices : [];

  if (!voices.length) {
    const option = document.createElement("option");
    option.textContent = "Tidak ada suara tersedia";
    option.value = "";
    els.voice.append(option);
    els.voice.disabled = true;
    if (els.generate) els.generate.disabled = true;
    if (els.voiceHint) els.voiceHint.textContent = "Latih sebuah voice clone untuk menambah suara baru.";
    return;
  }
  els.voice.disabled = false;
  if (els.generate) els.generate.disabled = state.busy;

  const groups = new Map();
  for (const voice of voices) {
    if (!groups.has(voice.engine)) groups.set(voice.engine, []);
    groups.get(voice.engine).push(voice);
  }

  for (const [engineId, groupVoices] of groups) {
    const engine = (state.engines || []).find((item) => item.id === engineId);
    const group = document.createElement("optgroup");
    group.label = engine && engine.label ? engine.label : ENGINE_LABELS[engineId] || engineId;
    for (const voice of groupVoices) {
      const option = document.createElement("option");
      option.value = voice.id;
      const speakers =
        voice.multi_speaker && voice.speakers ? ` · ${Object.keys(voice.speakers).length} speaker` : "";
      const language = voice.language ? String(voice.language).toUpperCase() : "??";
      option.textContent = `${voice.name} — ${language} · ${voice.quality}${speakers}`;
      group.append(option);
    }
    els.voice.append(group);
  }

  const ids = voices.map((voice) => voice.id);
  const target = ids.includes(preferred) ? preferred : ids[0];
  els.voice.value = target;
  updateVoiceHint();
  if (window.SwariUi) window.SwariUi.populateAbVoices(state.voices);
}

function updateVoiceHint() {
  if (!els.voiceHint || !els.voice) return;
  const voice = (state.voices || []).find((item) => item.id === els.voice.value);
  if (!voice) {
    els.voiceHint.textContent = "";
    return;
  }
  if (voice.engine === "clone") {
    els.voiceHint.textContent = voice.description || "Voice clone hasil pelatihan Anda.";
    return;
  }
  els.voiceHint.textContent = voice.description || `${voice.sample_rate} Hz`;
}

function renderFooter(config, engines) {
  if (!els.footerEngines) return;
  const list = Array.isArray(engines) ? engines : [];
  const parts = list
    .filter((engine) => engine.available)
    .map((engine) => `${engine.label} (${(engine.voices || []).length})`);
  els.footerEngines.textContent = parts.length ? `Engine aktif: ${parts.join(" · ")}` : "Tidak ada engine aktif";
  if (config && !config.ffmpeg_available) {
    els.footerEngines.textContent += " · ffmpeg tidak terdeteksi";
  }
}

/* --------------------------------------------------------------------- form */

function updateCharCount() {
  if (!els.text || !els.charCount) return;
  const count = els.text.value.length;
  els.charCount.textContent = count;
  const limit = (state.config && state.config.max_text_length) || 5000;
  const over = count > limit;
  const parent = els.charCount.parentElement;
  if (parent) {
    parent.classList.toggle("text-rose-600", over);
    parent.classList.toggle("dark:text-rose-300", over);
  }
}

function setFormat(format) {
  state.format = format;
  document.querySelectorAll(".format-btn").forEach((button) => {
    const active = button.dataset.format === format;
    button.className = active
      ? "format-btn rounded-lg px-4 py-1.5 text-xs font-medium text-white transition bg-violet-600"
      : "format-btn rounded-lg px-4 py-1.5 text-xs font-medium text-slate-600 transition hover:text-slate-900 dark:text-slate-400 dark:hover:text-white";
  });
}

function setBusy(busy) {
  state.busy = busy;
  if (els.generate) els.generate.disabled = busy || !(state.voices || []).length;
  if (els.btnLabel) els.btnLabel.textContent = busy ? "Membuat audio…" : "Generate Audio";
  if (els.btnSpinner) els.btnSpinner.classList.toggle("hidden", !busy);
  if (els.btnIcon) els.btnIcon.classList.toggle("hidden", busy);
}

/* ------------------------------------------------------------------ generate */

async function generate() {
  if (state.busy || !els.text || !els.voice) return;
  hideError();

  // Mode SSML diterjemahkan di klien: teks bersih + pengali kecepatan.
  const resolved = window.SwariUi
    ? window.SwariUi.resolveRequestText()
    : { text: els.text.value, speedMultiplier: 1, valid: true, error: null };

  if (!resolved.valid) {
    showError(resolved.error || "SSML tidak valid. Periksa tag yang belum ditutup.");
    return;
  }
  const text = String(resolved.text || "").trim();
  if (!text) {
    showError("Teks masih kosong. Tulis sesuatu terlebih dahulu.");
    els.text.focus();
    return;
  }

  setBusy(true);
  try {
    // Kecepatan slider dikalikan pengali prosody, lalu dijepit ke batas API.
    const speed = Math.min(3, Math.max(0.25, Number(els.speed.value) * (resolved.speedMultiplier || 1)));
    const payload = {
      text,
      voice: els.voice.value || null,
      speed,
      volume: Number(els.volume.value),
      response_format: state.format,
      include_base64: false,
    };
    const result = await request("/tts", { method: "POST", body: JSON.stringify(payload) });
    state.current = result;
    renderResult(result);
    await loadHistory();
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function renderResult(result) {
  if (!els.resultEmpty || !els.resultContent) return;
  els.resultEmpty.classList.add("hidden");
  els.resultContent.classList.remove("hidden");

  if (els.player) {
    els.player.src = result.audio_url;
    els.player.load();
    els.player.play().catch(() => {
      /* Autoplay may be blocked; the user can press play. */
    });
  }

  // Waveform harus dipasang SETELAH `src` diisi: ia membaca src audio.
  if (window.SwariUi) window.SwariUi.attachResultWaveform();

  if (els.metaDuration) els.metaDuration.textContent = formatDuration(result.duration_seconds);
  if (els.metaSize) els.metaSize.textContent = formatBytes(result.size_bytes);
  if (els.metaEngine) els.metaEngine.textContent = result.engine;
  if (els.metaRate) {
    els.metaRate.textContent = result.sample_rate
      ? `${result.sample_rate.toLocaleString("id-ID")} Hz`
      : "—";
  }

  if (els.download) els.download.href = result.download_url;
  if (els.resultBadge) {
    const chunks = result.chunk_count ? ` · ${result.chunk_count} bagian` : "";
    els.resultBadge.textContent = `${String(result.format || "").toUpperCase()}${chunks}`;
    els.resultBadge.className = BADGE_ACTIVE;
  }

  if (els.resultNotes) {
    if (result.notes && result.notes.length) {
      els.resultNotes.textContent = result.notes.join(" ");
      els.resultNotes.classList.remove("hidden");
    } else {
      els.resultNotes.classList.add("hidden");
    }
  }
}

const BADGE_IDLE =
  "rounded-full border border-slate-200 bg-slate-100 px-2 py-0.5 text-[11px] text-slate-600 dark:border-white/10 dark:bg-white/5 dark:text-slate-400";
const BADGE_ACTIVE =
  "rounded-full border border-violet-300 bg-violet-100 px-2 py-0.5 text-[11px] text-violet-700 dark:border-violet-400/30 dark:bg-violet-500/15 dark:text-violet-200";

/* ------------------------------------------------------------------- history */

async function loadHistory() {
  try {
    const items = await request("/history?limit=20");
    renderHistory(Array.isArray(items) ? items : []);
  } catch (error) {
    console.warn("gagal memuat riwayat", error);
  }
}

function renderHistory(items) {
  if (!els.historyList || !els.historyEmpty) return;
  els.historyList.innerHTML = "";
  els.historyEmpty.classList.toggle("hidden", items.length > 0);

  for (const item of items) {
    const row = document.createElement("li");
    row.className =
      "group flex items-center gap-2 rounded-xl border border-slate-200 bg-slate-50 p-2 transition hover:border-violet-300 hover:bg-white dark:border-white/5 dark:bg-white/5 dark:hover:border-violet-400/30 dark:hover:bg-white/10";

    const play = document.createElement("button");
    play.type = "button";
    play.title = "Putar";
    play.setAttribute("aria-label", `Putar audio: ${item.text_preview || "tanpa teks"}`);
    play.className =
      "flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-violet-100 text-violet-700 transition hover:bg-violet-200 dark:bg-violet-500/20 dark:text-violet-200 dark:hover:bg-violet-500/40";
    play.innerHTML =
      '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5.14v13.72L19 12 8 5.14Z"/></svg>';
    play.addEventListener("click", () => {
      if (!els.player) return;
      els.player.src = item.audio_url;
      els.player.play().catch(() => {});
      if (els.resultEmpty) els.resultEmpty.classList.add("hidden");
      if (els.resultContent) els.resultContent.classList.remove("hidden");
      if (els.resultBadge) {
        els.resultBadge.textContent = String(item.format || "").toUpperCase();
        els.resultBadge.className = BADGE_ACTIVE;
      }
      if (els.download) els.download.href = item.download_url;
      if (els.metaDuration) els.metaDuration.textContent = formatDuration(item.duration_seconds);
      if (els.metaSize) els.metaSize.textContent = formatBytes(item.size_bytes);
      if (els.metaEngine) els.metaEngine.textContent = item.engine;
      if (els.metaRate) els.metaRate.textContent = "—";
    });

    const body = document.createElement("div");
    body.className = "min-w-0 flex-1";
    const preview = document.createElement("p");
    preview.className = "truncate text-xs text-slate-700 dark:text-slate-200";
    preview.textContent = item.text_preview || "(tanpa teks)";
    preview.title = item.text_preview || "";
    const meta = document.createElement("p");
    meta.className = "truncate text-[11px] text-slate-600 dark:text-slate-400";
    meta.textContent = `${relativeTime(item.created_at)} · ${formatDuration(item.duration_seconds)} · ${item.voice_name || item.voice}`;
    body.append(preview, meta);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.title = "Hapus";
    remove.setAttribute("aria-label", "Hapus riwayat ini");
    remove.className =
      "hidden h-7 w-7 shrink-0 items-center justify-center rounded-lg text-slate-400 transition hover:bg-rose-100 hover:text-rose-600 group-hover:flex dark:text-slate-400 dark:hover:bg-rose-500/20 dark:hover:text-rose-300";
    remove.innerHTML =
      '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M6 18 18 6M6 6l12 12"/></svg>';
    remove.addEventListener("click", async (event) => {
      event.stopPropagation();
      try {
        await request(`/history/${item.id}`, { method: "DELETE" });
        await loadHistory();
      } catch (error) {
        showError(error.message);
      }
    });

    row.append(play, body, remove);
    els.historyList.append(row);
  }
}

/* -------------------------------------------------------------------- events */

function initStudioEvents() {
  if (els.text) els.text.addEventListener("input", updateCharCount);
  if (els.voice) els.voice.addEventListener("change", updateVoiceHint);
  if (els.generate) els.generate.addEventListener("click", generate);

  if (els.speed && els.speedValue) {
    els.speed.addEventListener("input", () => {
      els.speedValue.textContent = `${Number(els.speed.value).toFixed(2)}×`;
    });
  }
  if (els.volume && els.volumeValue) {
    els.volume.addEventListener("input", () => {
      els.volumeValue.textContent = `${Math.round(Number(els.volume.value) * 100)}%`;
    });
  }

  document.querySelectorAll(".format-btn").forEach((button) => {
    button.addEventListener("click", () => setFormat(button.dataset.format));
  });

  document.querySelectorAll(".sample-btn").forEach((button) => {
    button.addEventListener("click", () => {
      if (!els.text) return;
      els.text.value = SAMPLES[button.dataset.sample] || "";
      updateCharCount();
      els.text.focus();
    });
  });

  const clearText = $("clear-text");
  if (clearText) {
    clearText.addEventListener("click", () => {
      if (!els.text) return;
      els.text.value = "";
      updateCharCount();
      els.text.focus();
    });
  }

  if (els.clearHistory) {
    els.clearHistory.addEventListener("click", async () => {
      if (!confirm("Hapus semua riwayat audio?")) return;
      try {
        await request("/history", { method: "DELETE" });
        await loadHistory();
        if (els.resultContent) els.resultContent.classList.add("hidden");
        if (els.resultEmpty) els.resultEmpty.classList.remove("hidden");
        if (els.resultBadge) {
          els.resultBadge.textContent = "belum ada";
          els.resultBadge.className = BADGE_IDLE;
        }
      } catch (error) {
        showError(error.message);
      }
    });
  }

  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && state.route === "studio") {
      event.preventDefault();
      generate();
    }
  });
}

/* API kecil untuk clone.js supaya helper tidak diduplikasi. */
window.TTS = {
  API,
  state,
  request,
  formatBytes,
  formatDuration,
  relativeTime,
  formatDate,
  showError,
  hideError,
  reloadVoices,
  currentRoute,
};

initTheme();
initRouter();
initStudioEvents();
bootstrap();
