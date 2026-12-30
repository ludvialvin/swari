/**
 * Halaman Voice Clone (`#/clone`) untuk Swari.
 *
 * Alur: buat clone -> unggah sampel -> latih -> pratinjau. Semua panggilan
 * memakai `/api/clones...` dan kesalahannya ditampilkan di kotak error halaman
 * ini (bukan kotak error Studio).
 *
 * Helper bersama (request, formatBytes, ...) disediakan app.js lewat
 * `window.TTS`; ada salinan kecil sebagai cadangan kalau app.js gagal dimuat.
 */
"use strict";

(function () {
  const TTS = window.TTS || {};
  const API = TTS.API || "/api";

  /* ------------------------------------------------------- helper cadangan */

  const fallbackRequest = async (path, options = {}) => {
    const response = await fetch(`${API}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const payload = (response.headers.get("content-type") || "").includes("application/json")
      ? await response.json().catch(() => null)
      : null;
    if (!response.ok) {
      const detail = payload && payload.detail ? payload.detail : `HTTP ${response.status}`;
      const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
      error.status = response.status;
      throw error;
    }
    return payload;
  };

  const request = typeof TTS.request === "function" ? TTS.request : fallbackRequest;

  const formatBytes =
    typeof TTS.formatBytes === "function"
      ? TTS.formatBytes
      : (bytes) => (bytes ? `${(bytes / 1024).toFixed(1)} KB` : "—");

  const formatDuration =
    typeof TTS.formatDuration === "function"
      ? TTS.formatDuration
      : (seconds) => (seconds || seconds === 0 ? `${Number(seconds).toFixed(1)} dtk` : "—");

  const formatDate =
    typeof TTS.formatDate === "function"
      ? TTS.formatDate
      : (iso) => (iso ? String(iso).slice(0, 10) : "—");

  const $ = (id) => document.getElementById(id);

  const els = {
    errorBox: $("clone-error-box"),
    errorText: $("clone-error-text"),
    errorClose: $("clone-error-close"),
    createForm: $("clone-create-form"),
    createName: $("clone-name"),
    createDescription: $("clone-description"),
    createBtn: $("clone-create-btn"),
    createSpinner: $("clone-create-spinner"),
    createLabel: $("clone-create-label"),
    count: $("clone-count"),
    refresh: $("clone-refresh"),
    empty: $("clone-empty"),
    loading: $("clone-loading"),
    list: $("clone-list"),
    detail: $("clone-detail"),
    detailHint: $("clone-detail-hint"),
    detailName: $("detail-name"),
    detailStatus: $("detail-status"),
    detailDescription: $("detail-description"),
    detailTrain: $("detail-train"),
    detailTrainSpinner: $("detail-train-spinner"),
    detailTrainLabel: $("detail-train-label"),
    detailTrainStatus: $("detail-train-status"),
    detailDelete: $("detail-delete"),
    detailSampleCount: $("detail-sample-count"),
    detailSeconds: $("detail-seconds"),
    detailQuality: $("detail-quality"),
    detailCreated: $("detail-created"),
    report: $("detail-report"),
    reportScore: $("detail-report-score"),
    reportBar: $("detail-report-bar"),
    reportFill: $("detail-report-fill"),
    reportFeatures: $("detail-report-features"),
    reportNotes: $("detail-report-notes"),
    spectrum: $("detail-spectrum"),
    spectrumCanvas: $("detail-spectrum-canvas"),
    history: $("detail-history"),
    historyBody: $("detail-history-body"),
    speakerWarning: $("detail-speaker-warning"),
    dropzone: $("clone-dropzone"),
    fileInput: $("clone-file-input"),
    uploadBtn: $("clone-upload-btn"),
    uploadSpinner: $("clone-upload-spinner"),
    uploadLabel: $("clone-upload-label"),
    uploadStatus: $("clone-upload-status"),
    uploadProgress: $("clone-upload-progress"),
    uploadFill: $("clone-upload-fill"),
    rejected: $("clone-rejected"),
    rejectedList: $("clone-rejected-list"),
    samplesEmpty: $("clone-samples-empty"),
    samplesList: $("clone-samples-list"),
    previewText: $("clone-preview-text"),
    previewBtn: $("clone-preview-btn"),
    previewSpinner: $("clone-preview-spinner"),
    previewLabel: $("clone-preview-label"),
    previewMeta: $("clone-preview-meta"),
    previewPlayer: $("clone-preview-player"),
  };

  if (!els.list || !els.detail) return; // Halaman clone tidak ada di DOM.

  const pageState = {
    clones: [],
    current: null,
    selectedId: null,
    pendingFiles: [],
    busy: false,
    loaded: false,
    lastLoadedAt: 0,
  };

  const MAX_PREVIEW_CHARS = 500;

  /* ------------------------------------------------------------------ utils */

  function showError(message) {
    if (!els.errorBox || !els.errorText) return;
    els.errorText.textContent = message;
    els.errorBox.classList.remove("hidden");
    els.errorBox.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function hideError() {
    if (!els.errorBox) return;
    els.errorBox.classList.add("hidden");
  }

  function secondsLabel(value) {
    const seconds = Number(value || 0);
    return `${seconds.toFixed(1)} dtk`;
  }

  /* ------------------------------------------------------------------ status */

  const STATUS_META = {
    draft: { label: "Draf", className: "border-slate-300 bg-slate-100 text-slate-600 dark:border-white/15 dark:bg-white/10 dark:text-slate-300" },
    training: { label: "Sedang dilatih", className: "border-amber-300 bg-amber-100 text-amber-700 dark:border-amber-400/30 dark:bg-amber-400/15 dark:text-amber-200" },
    ready: { label: "Siap", className: "border-emerald-300 bg-emerald-100 text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-400/15 dark:text-emerald-200" },
    failed: { label: "Gagal", className: "border-rose-300 bg-rose-100 text-rose-700 dark:border-rose-400/30 dark:bg-rose-400/15 dark:text-rose-200" },
  };

  const QUALITY_LABELS = {
    insufficient: "Kurang",
    fair: "Cukup",
    good: "Bagus",
    excellent: "Sangat bagus",
  };

  function statusBadge(status) {
    const meta = STATUS_META[status] || STATUS_META.draft;
    const badge = document.createElement("span");
    badge.className = `inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${meta.className}`;
    badge.textContent = meta.label;
    return badge;
  }

  function qualityLabel(quality, score) {
    const text = QUALITY_LABELS[quality] || quality || "—";
    const numeric = typeof score === "number" ? ` (${Math.round(score * 100)}%)` : "";
    return `${text}${numeric}`;
  }

  /* ------------------------------------------------------------------ daftar */

  function renderCount() {
    if (els.count) els.count.textContent = String(pageState.clones.length);
  }

  function setListLoading(loading) {
    if (els.loading) els.loading.classList.toggle("hidden", !loading);
    if (loading && els.list) els.list.innerHTML = "";
  }

  function renderList() {
    if (!els.list) return;
    els.list.innerHTML = "";
    const clones = pageState.clones;
    if (els.empty) els.empty.classList.toggle("hidden", clones.length > 0);
    renderCount();

    for (const clone of clones) {
      const card = document.createElement("li");
      card.dataset.cloneId = clone.id;
      const selected = clone.id === pageState.selectedId;
      card.className = selected
        ? "rounded-2xl border border-violet-400/70 bg-violet-50/70 p-4 shadow-lg shadow-violet-500/10 dark:border-violet-400/40 dark:bg-violet-500/10"
        : "rounded-2xl border border-slate-200 bg-slate-50/70 p-4 transition hover:border-violet-300 hover:bg-white dark:border-white/10 dark:bg-white/[0.02] dark:hover:border-violet-400/30 dark:hover:bg-white/5";

      const head = document.createElement("div");
      head.className = "flex flex-wrap items-start justify-between gap-2";

      // Nama + deskripsi sekaligus tombol "buka detail" supaya kartu tetap
      // ringkas: hanya tiga tombol aksi yang diminta (Latih/Pratinjau/Hapus).
      const titleWrap = document.createElement("button");
      titleWrap.type = "button";
      titleWrap.setAttribute("aria-label", `Buka detail clone ${clone.name || clone.id}`);
      titleWrap.className = "min-w-0 flex-1 rounded-lg text-left focus:outline-none focus:ring-2 focus:ring-violet-500/40";
      titleWrap.addEventListener("click", () => openClone(clone.id));
      const name = document.createElement("p");
      name.className = "truncate text-sm font-semibold text-slate-900 dark:text-slate-100";
      name.textContent = clone.name || "(tanpa nama)";
      const desc = document.createElement("p");
      desc.className = "mt-0.5 truncate text-xs text-slate-600 dark:text-slate-400";
      desc.textContent = clone.description || "Klik untuk detail, unggah sampel, dan latih.";
      titleWrap.append(name, desc);

      head.append(titleWrap, statusBadge(clone.status));

      const meta = document.createElement("dl");
      meta.className = "mt-3 grid grid-cols-2 gap-2 text-[11px] sm:grid-cols-4";
      const pairs = [
        ["Sampel", `${clone.sample_count || 0}`],
        ["Durasi", secondsLabel(clone.total_sample_seconds)],
        ["Kualitas", qualityLabel(clone.quality, clone.quality_score)],
        ["Dibuat", formatDate(clone.created_at)],
      ];
      for (const [label, value] of pairs) {
        const cell = document.createElement("div");
        cell.className = "rounded-lg border border-slate-200 bg-white p-2 dark:border-white/5 dark:bg-white/5";
        const dt = document.createElement("dt");
        dt.className = "text-slate-600 dark:text-slate-400";
        dt.textContent = label;
        const dd = document.createElement("dd");
        dd.className = "mt-0.5 truncate font-medium text-slate-800 dark:text-slate-200";
        dd.textContent = value;
        dd.title = value;
        cell.append(dt, dd);
        meta.append(cell);
      }

      const actions = document.createElement("div");
      actions.className = "mt-3 flex flex-wrap items-center gap-2";

      const trainBtn = smallButton("Latih", "primary");
      trainBtn.addEventListener("click", () => trainClone(clone.id));
      const previewBtn = smallButton("Pratinjau", "ghost");
      previewBtn.addEventListener("click", () => openClone(clone.id, { focusPreview: true }));
      const deleteBtn = smallButton("Hapus", "danger");
      deleteBtn.addEventListener("click", () => deleteClone(clone.id, clone.name));

      actions.append(trainBtn, previewBtn, deleteBtn);

      card.append(head, meta, actions);
      els.list.append(card);
    }
  }

  function smallButton(text, variant) {
    const button = document.createElement("button");
    button.type = "button";
    const base =
      "inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-[11px] font-medium transition focus:outline-none focus:ring-2 focus:ring-violet-500/40 disabled:cursor-not-allowed disabled:opacity-60";
    const variants = {
      primary:
        "bg-gradient-to-r from-violet-600 to-fuchsia-600 text-white shadow-sm shadow-violet-500/25 hover:from-violet-500 hover:to-fuchsia-500",
      ghost:
        "border border-slate-200 bg-white text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:border-white/10 dark:bg-white/5 dark:text-slate-300 dark:hover:bg-white/10 dark:hover:text-white",
      danger:
        "border border-rose-300 bg-rose-50 text-rose-700 hover:bg-rose-100 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-200 dark:hover:bg-rose-500/20",
    };
    button.className = `${base} ${variants[variant] || variants.ghost}`;
    button.textContent = text;
    return button;
  }

  async function loadClones(options = {}) {
    const silent = Boolean(options.silent);
    if (!silent) setListLoading(true);
    try {
      const payload = await request("/clones");
      const clones = payload && Array.isArray(payload.clones) ? payload.clones : [];
      pageState.clones = clones;
      pageState.loaded = true;
      pageState.lastLoadedAt = Date.now();
      hideError();
      renderList();
      if (pageState.selectedId && !clones.some((clone) => clone.id === pageState.selectedId)) {
        closeDetail();
      }
    } catch (error) {
      pageState.clones = [];
      renderList();
      if (els.empty) els.empty.classList.add("hidden");
      showError(`Gagal memuat daftar voice clone: ${error.message}`);
    } finally {
      setListLoading(false);
    }
  }

  /* ------------------------------------------------------------------ detail */

  function closeDetail() {
    pageState.selectedId = null;
    pageState.current = null;
    pageState.pendingFiles = [];
    if (els.detail) els.detail.classList.add("hidden");
    if (els.detailHint) els.detailHint.classList.remove("hidden");
    if (els.samplesList) els.samplesList.innerHTML = "";
    if (els.rejected) els.rejected.classList.add("hidden");
    if (els.report) els.report.classList.add("hidden");
    if (els.previewPlayer) {
      els.previewPlayer.pause();
      els.previewPlayer.removeAttribute("src");
      els.previewPlayer.classList.add("hidden");
    }
    if (els.uploadStatus) els.uploadStatus.textContent = "";
    renderFileSelection();
    renderList();
  }

  /** @returns {Promise<boolean>} true kalau detail berhasil dimuat. */
  async function openClone(cloneId, options = {}) {
    try {
      hideError();
      const payload = await request(`/clones/${encodeURIComponent(cloneId)}`);
      pageState.selectedId = cloneId;
      pageState.current = payload;
      pageState.pendingFiles = [];
      renderDetail();
      renderList();
      if (els.detail) els.detail.classList.remove("hidden");
      if (els.detailHint) els.detailHint.classList.add("hidden");
      if (options.focusPreview && els.previewText) {
        if (els.detail) els.detail.scrollIntoView({ behavior: "smooth", block: "start" });
        els.previewText.focus();
      }
      return true;
    } catch (error) {
      showError(`Gagal memuat detail clone: ${error.message}`);
      return false;
    }
  }

  function currentProfile() {
    if (!pageState.current) return null;
    return pageState.current.profile || pageState.current;
  }

  function renderDetail(reportOverride) {
    const profile = currentProfile();
    if (!profile) return;

    if (els.detailName) els.detailName.textContent = profile.name || "(tanpa nama)";
    if (els.detailDescription) {
      els.detailDescription.textContent = profile.description || "Tanpa deskripsi";
    }
    if (els.detailStatus) {
      const meta = STATUS_META[profile.status] || STATUS_META.draft;
      els.detailStatus.textContent = meta.label;
      els.detailStatus.className = `rounded-full border px-2 py-0.5 text-[11px] font-medium ${meta.className}`;
    }
    if (els.detailSampleCount) els.detailSampleCount.textContent = String(profile.sample_count || 0);
    if (els.detailSeconds) els.detailSeconds.textContent = secondsLabel(profile.total_sample_seconds);
    if (els.detailQuality) els.detailQuality.textContent = qualityLabel(profile.quality, profile.quality_score);
    if (els.detailCreated) els.detailCreated.textContent = formatDate(profile.created_at);

    const training = profile.status === "training";
    setTrainBusy(training);
    if (els.detailTrainStatus && !training) els.detailTrainStatus.classList.add("hidden");

    const report = reportOverride || pageState.current.report;
    renderReport(report, profile);
    renderHistory(pageState.current && pageState.current.history);

    renderSamples();
    renderPreviewState(profile);
    renderList();
  }

  /**
   * Gambar grafik spektrum LTAS dari features profil.
   * Data bisa kosong (profil belum dilatih) - panel disembunyikan.
   */
  function renderSpectrum(features) {
    if (!els.spectrum || !els.spectrumCanvas) return;
    const freqs = features && Array.isArray(features.ltas_freqs) ? features.ltas_freqs : [];
    const values = features && Array.isArray(features.ltas_db) ? features.ltas_db : [];
    if (freqs.length < 2 || freqs.length !== values.length) {
      els.spectrum.classList.add("hidden");
      return;
    }
    els.spectrum.classList.remove("hidden");
    // Beri kesempatan layout selesai sebelum menggambar.
    requestAnimationFrame(() => {
      if (window.SwariViz) window.SwariViz.drawSpectrum(els.spectrumCanvas, freqs, values);
    });
    window.__swariRedrawSpectrum = () => {
      if (window.SwariViz) window.SwariViz.drawSpectrum(els.spectrumCanvas, freqs, values);
    };
  }

  /** Tampilkan peringatan bila sampel tampak berasal dari beberapa pembicara. */
  function renderSpeakerWarning(report, profile) {
    if (!els.speakerWarning) return;
    const check = report && report.speaker_check;
    const note = check && check.likely_multiple && check.note ? check.note : null;
    if (!note) {
      els.speakerWarning.classList.add("hidden");
      els.speakerWarning.textContent = "";
      return;
    }
    els.speakerWarning.textContent = note;
    els.speakerWarning.classList.remove("hidden");
  }

  /** Tabel ringkas riwayat pelatihan. */
  function renderHistory(entries) {
    if (!els.history || !els.historyBody) return;
    const rows = Array.isArray(entries) ? entries : [];
    if (!rows.length) {
      els.history.classList.add("hidden");
      els.historyBody.innerHTML = "";
      return;
    }
    els.history.classList.remove("hidden");
    els.historyBody.innerHTML = "";
    // Terbaru di atas.
    for (const entry of [...rows].reverse()) {
      const tr = document.createElement("tr");
      tr.className = "border-t border-violet-200/60 dark:border-violet-400/10";
      const cells = [
        formatDate(entry.trained_at),
        `${entry.sample_count || 0} sampel`,
        secondsLabel(entry.usable_seconds),
        qualityLabel(entry.quality, entry.quality_score),
        entry.median_f0_hz ? `${Math.round(entry.median_f0_hz)} Hz` : "—",
      ];
      for (const value of cells) {
        const td = document.createElement("td");
        td.className = "px-2 py-1 text-violet-900 dark:text-violet-100";
        td.textContent = String(value);
        tr.append(td);
      }
      els.historyBody.append(tr);
    }
  }

  function renderPreviewState(profile) {
    const ready = profile.status === "ready";
    if (els.previewBtn) {
      els.previewBtn.disabled = !ready || pageState.busy;
      els.previewBtn.title = ready ? "" : "Latih clone ini dulu sebelum pratinjau.";
    }
  }

  /* --------------------------------------------------------- hasil pelatihan */

  const FEATURE_LABELS = [
    ["median_f0_hz", "F0 median", (value) => `${Number(value).toFixed(1)} Hz`],
    ["f0_min_hz", "F0 minimum", (value) => `${Number(value).toFixed(1)} Hz`],
    ["f0_max_hz", "F0 maksimum", (value) => `${Number(value).toFixed(1)} Hz`],
    ["f0_std_hz", "F0 simpangan", (value) => `${Number(value).toFixed(1)} Hz`],
    ["brightness_hz", "Kecerahan", (value) => `${Math.round(Number(value))} Hz`],
    ["spectral_tilt", "Kemiringan spektral", (value) => Number(value).toFixed(2)],
    ["voiced_ratio", "Porsi bersuara", (value) => `${Math.round(Number(value) * 100)}%`],
    ["rms_dbfs", "Keras (RMS)", (value) => `${Number(value).toFixed(1)} dBFS`],
    ["duration_seconds", "Durasi bahan", (value) => `${Number(value).toFixed(1)} dtk`],
    ["sample_rate", "Sample rate", (value) => `${Number(value).toLocaleString("id-ID")} Hz`],
  ];

  function renderReport(report, profile) {
    if (!els.report) return;
    const features = (profile && profile.features) || (report && report.features) || null;
    const score =
      typeof (report && report.quality_score) === "number"
        ? report.quality_score
        : profile && typeof profile.quality_score === "number"
          ? profile.quality_score
          : null;
    const notes = []
      .concat((report && report.notes) || [])
      .concat((profile && profile.notes) || [])
      .filter(Boolean);

    const hasSomething = Boolean(features) || score !== null || notes.length > 0;
    if (!hasSomething) {
      els.report.classList.add("hidden");
      return;
    }
    els.report.classList.remove("hidden");

    if (els.reportScore) {
      const quality = report && report.quality ? report.quality : profile && profile.quality;
      /* Backend mengirim quality_label berbahasa Indonesia kalau tersedia. */
      const label = report && report.quality_label ? report.quality_label : null;
      if (label) {
        els.reportScore.textContent =
          score === null ? label : `${label} · ${Math.round(score * 100)}%`;
      } else {
        els.reportScore.textContent =
          score === null ? qualityLabel(quality, null) : qualityLabel(quality, score);
      }
    }

    const percent = score === null ? 0 : Math.max(0, Math.min(100, Math.round(score * 100)));
    if (els.reportFill) els.reportFill.style.width = `${percent}%`;
    if (els.reportBar) {
      els.reportBar.setAttribute(
        "aria-label",
        score === null ? "Skor kualitas tidak tersedia" : `Skor kualitas ${percent} persen`,
      );
    }

    if (els.reportFeatures) {
      els.reportFeatures.innerHTML = "";
      if (features) {
        for (const [key, label, format] of FEATURE_LABELS) {
          const raw = features[key];
          if (raw === null || raw === undefined) continue;
          const numeric = Number(raw);
          const dt = document.createElement("div");
          dt.className = "rounded-lg border border-violet-200 bg-white/80 p-2 dark:border-violet-400/20 dark:bg-white/5";
          const term = document.createElement("dt");
          term.className = "text-violet-700/80 dark:text-violet-200/70";
          term.textContent = label;
          const dd = document.createElement("dd");
          dd.className = "mt-0.5 font-medium text-violet-900 dark:text-violet-100";
          dd.textContent = Number.isFinite(numeric) ? format(raw) : String(raw);
          dt.append(term, dd);
          els.reportFeatures.append(dt);
        }
      }
    }

    renderSpectrum(features);
    renderSpeakerWarning(report, profile);

    if (els.reportNotes) {
      els.reportNotes.innerHTML = "";
      for (const note of notes) {
        const item = document.createElement("li");
        item.className = "flex gap-1.5";
        const bullet = document.createElement("span");
        bullet.setAttribute("aria-hidden", "true");
        bullet.textContent = "•";
        // Decorative marker: keep it non-text-contrast (aria-hidden) but visible.
        bullet.className = "text-violet-700 dark:text-violet-300";
        const text = document.createElement("span");
        text.textContent = String(note);
        item.append(bullet, text);
        els.reportNotes.append(item);
      }
      els.reportNotes.classList.toggle("hidden", notes.length === 0);
    }
  }

  /* ------------------------------------------------------------------ sampel */

  /**
   * Kirim bobot baru untuk satu sampel.
   * Backend menurunkan status profil ke draft karena pelatihan harus diulang.
   */
  async function updateSampleWeight(sampleId, weight) {
    if (!pageState.selectedId) return;
    const payload = await request(
      `/clones/${encodeURIComponent(pageState.selectedId)}/samples/${encodeURIComponent(sampleId)}`,
      { method: "PATCH", body: JSON.stringify({ weight }) },
    );
    if (pageState.current) {
      pageState.current.profile = payload.profile;
      pageState.current.samples = payload.samples;
      pageState.clones = pageState.clones.map((clone) =>
        clone.id === payload.profile.id ? { ...clone, ...payload.profile } : clone,
      );
      renderDetail();
    }
  }

  function renderSamples() {
    if (!els.samplesList) return;
    const samples = (pageState.current && pageState.current.samples) || [];
    els.samplesList.innerHTML = "";
    if (els.samplesEmpty) els.samplesEmpty.classList.toggle("hidden", samples.length > 0);

    for (const sample of samples) {
      const row = document.createElement("li");
      row.className =
        "flex flex-col gap-2 rounded-xl border border-slate-200 bg-slate-50 p-3 sm:flex-row sm:items-center dark:border-white/5 dark:bg-white/5";

      const info = document.createElement("div");
      info.className = "min-w-0 flex-1";
      const filename = document.createElement("p");
      filename.className = "truncate text-xs font-medium text-slate-800 dark:text-slate-200";
      filename.textContent = sample.filename || "(tanpa nama)";
      filename.title = sample.filename || "";
      const meta = document.createElement("p");
      meta.className = "mt-0.5 text-[11px] text-slate-600 dark:text-slate-400";
      const rate = sample.sample_rate ? `${Number(sample.sample_rate).toLocaleString("id-ID")} Hz` : "—";
      const channels = sample.channels ? `${sample.channels} ch` : "—";
      meta.textContent = `${formatDuration(sample.duration_seconds)} · ${rate} · ${channels} · ${formatBytes(sample.size_bytes)}`;
      info.append(filename, meta);

      if (sample.warning) {
        const warning = document.createElement("p");
        warning.className = "mt-1 text-[11px] text-amber-700 dark:text-amber-300";
        warning.textContent = `⚠ ${sample.warning}`;
        info.append(warning);
      }

      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.className = "h-9 w-full shrink-0 sm:w-56";
      audio.setAttribute("aria-label", `Putar sampel ${sample.filename || ""}`.trim());
      const src = sample.audio_url || `/api/clones/${pageState.selectedId}/samples/${sample.id}/audio`;
      audio.src = src;

      // Bobot: seberapa besar sampel ini memengaruhi hasil pelatihan.
      const weightWrap = document.createElement("label");
      weightWrap.className = "flex shrink-0 items-center gap-1.5 text-[11px] text-slate-600 dark:text-slate-400";
      weightWrap.title = "Bobot sampel saat pelatihan (0.1-3.0). Latih ulang agar berlaku.";
      const weightLabel = document.createElement("span");
      weightLabel.textContent = "Bobot";
      const weightInput = document.createElement("input");
      weightInput.type = "number";
      weightInput.min = "0.1";
      weightInput.max = "3";
      weightInput.step = "0.1";
      weightInput.value = String(sample.weight ?? 1);
      weightInput.setAttribute("aria-label", `Bobot sampel ${sample.filename || ""}`.trim());
      weightInput.className =
        "w-14 rounded-lg border border-slate-200 bg-white px-1.5 py-1 text-[11px] text-slate-800 focus:outline-none focus:ring-2 focus:ring-violet-500/40 dark:border-white/10 dark:bg-slate-950/60 dark:text-slate-100";
      let weightTimer = null;
      weightInput.addEventListener("change", () => {
        const value = Number(weightInput.value);
        if (!Number.isFinite(value) || value < 0.1 || value > 3) {
          weightInput.value = String(sample.weight ?? 1);
          return;
        }
        clearTimeout(weightTimer);
        weightTimer = setTimeout(() => {
          updateSampleWeight(sample.id, value).catch(() => {
            weightInput.value = String(sample.weight ?? 1);
          });
        }, 150);
      });
      weightWrap.append(weightLabel, weightInput);

      const remove = document.createElement("button");
      remove.type = "button";
      remove.setAttribute("aria-label", `Hapus sampel ${sample.filename || ""}`.trim() || "Hapus sampel");
      remove.title = "Hapus sampel";
      remove.className =
        "flex h-8 w-8 shrink-0 items-center justify-center self-start rounded-lg border border-slate-200 text-slate-600 transition hover:bg-rose-50 hover:text-rose-600 focus:outline-none focus:ring-2 focus:ring-rose-400/50 sm:self-auto dark:border-white/10 dark:text-slate-400 dark:hover:bg-rose-500/20 dark:hover:text-rose-200";
      remove.innerHTML =
        '<svg class="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path stroke-linecap="round" stroke-linejoin="round" d="M6 7.5h12m-1.5 0-.6 10.5a1.5 1.5 0 0 1-1.5 1.4h-4.8a1.5 1.5 0 0 1-1.5-1.4L7.5 7.5m2.25 0V6a1.5 1.5 0 0 1 1.5-1.5h1.5A1.5 1.5 0 0 1 14.25 6v1.5"/></svg>';
      remove.addEventListener("click", () => deleteSample(sample));

      row.append(info, audio, weightWrap, remove);
      els.samplesList.append(row);
    }
  }

  async function deleteSample(sample) {
    if (!pageState.selectedId) return;
    if (!window.confirm(`Hapus sampel "${sample.filename || sample.id}"?`)) return;
    try {
      hideError();
      const payload = await request(
        `/clones/${encodeURIComponent(pageState.selectedId)}/samples/${encodeURIComponent(sample.id)}`,
        { method: "DELETE" },
      );
      if (payload) pageState.current = payload;
      renderDetail();
      await refreshListSilently();
    } catch (error) {
      showError(`Gagal menghapus sampel: ${error.message}`);
    }
  }

  /* -------------------------------------------------------------- pemilihan berkas */

  function renderFileSelection() {
    const files = pageState.pendingFiles;
    if (els.uploadLabel) {
      els.uploadLabel.textContent = files.length
        ? `Unggah ${files.length} berkas`
        : "Unggah berkas terpilih";
    }
    if (els.uploadBtn) els.uploadBtn.disabled = !files.length || !pageState.selectedId || pageState.busy;
    if (els.uploadStatus) {
      if (!files.length) els.uploadStatus.textContent = "";
      else {
        const total = files.reduce((sum, file) => sum + (file.size || 0), 0);
        els.uploadStatus.textContent = `${files.length} berkas siap · ${formatBytes(total)}`;
      }
    }
  }

  function setPendingFiles(fileList) {
    const allowed = /\.(wav|mp3|ogg|flac|m4a|webm|aac|opus)$/i;
    const files = Array.from(fileList || []);
    const accepted = files.filter(
      (file) => (file.type && file.type.startsWith("audio/")) || allowed.test(file.name || ""),
    );
    const skipped = files.length - accepted.length;
    pageState.pendingFiles = accepted;

    if (els.uploadStatus && skipped > 0) {
      els.uploadStatus.textContent = `${skipped} berkas dilewati (bukan audio)`;
      setTimeout(renderFileSelection, 2500);
    }
    renderFileSelection();
    if (accepted.length) uploadSamples();
  }

  function setUploadBusy(busy) {
    pageState.busy = busy;
    if (els.uploadSpinner) els.uploadSpinner.classList.toggle("hidden", !busy);
    renderFileSelection();
    if (els.dropzone) els.dropzone.setAttribute("aria-busy", busy ? "true" : "false");
    if (els.uploadProgress) els.uploadProgress.classList.toggle("hidden", !busy);
    if (!busy && els.uploadFill) els.uploadFill.style.width = "0%";
  }

  /**
   * Unggah multipart dengan progres. Sengaja memakai XHR karena fetch belum
   * menyediakan progres unggahan. Content-Type TIDAK diset manual agar browser
   * menuliskan boundary multipart sendiri.
   */
  function uploadSamplesXHR(cloneId, files, onProgress) {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      for (const file of files) form.append("files", file, file.name);

      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API}/clones/${encodeURIComponent(cloneId)}/samples`);
      xhr.responseType = "json";
      xhr.upload.addEventListener("progress", (event) => {
        if (event.lengthComputable && onProgress) onProgress(event.loaded / event.total);
      });
      xhr.addEventListener("load", () => {
        const payload = xhr.response;
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
          return;
        }
        let detail = `HTTP ${xhr.status}`;
        if (payload && payload.detail) {
          detail = typeof payload.detail === "string" ? payload.detail : JSON.stringify(payload.detail);
        }
        reject(new Error(detail));
      });
      xhr.addEventListener("error", () => reject(new Error("Koneksi gagal saat mengunggah.")));
      xhr.addEventListener("abort", () => reject(new Error("Unggahan dibatalkan.")));
      xhr.send(form);
    });
  }

  async function uploadSamples() {
    if (!pageState.selectedId || !pageState.pendingFiles.length || pageState.busy) return;
    const files = pageState.pendingFiles.slice();

    setUploadBusy(true);
    hideError();
    if (els.rejected) els.rejected.classList.add("hidden");
    if (els.uploadStatus) els.uploadStatus.textContent = `Mengunggah ${files.length} berkas…`;

    try {
      const payload = await uploadSamplesXHR(pageState.selectedId, files, (ratio) => {
        if (els.uploadFill) els.uploadFill.style.width = `${Math.round(ratio * 100)}%`;
      });
      pageState.pendingFiles = [];
      if (els.fileInput) els.fileInput.value = "";
      if (payload && payload.profile) {
        pageState.current = { ...(pageState.current || {}), ...payload };
      }

      const rejected = (payload && payload.rejected) || [];
      if (rejected.length && els.rejected && els.rejectedList) {
        els.rejectedList.innerHTML = "";
        for (const item of rejected) {
          const entry = document.createElement("li");
          entry.textContent = `${item.filename || "(tanpa nama)"}: ${item.reason || "ditolak"}`;
          els.rejectedList.append(entry);
        }
        els.rejected.classList.remove("hidden");
      }

      const accepted = (payload && payload.samples) || [];
      if (els.uploadStatus) {
        els.uploadStatus.textContent = rejected.length
          ? `${accepted.length} berkas masuk, ${rejected.length} ditolak.`
          : `${accepted.length} berkas berhasil diunggah.`;
      }
      renderDetail();
      await refreshListSilently();
    } catch (error) {
      showError(`Gagal mengunggah sampel: ${error.message}`);
      if (els.uploadStatus) els.uploadStatus.textContent = "";
    } finally {
      setUploadBusy(false);
      renderFileSelection();
    }
  }

  /* -------------------------------------------------------------------- aksi */

  function setTrainBusy(busy) {
    if (els.detailTrainSpinner) els.detailTrainSpinner.classList.toggle("hidden", !busy);
    if (els.detailTrainLabel) els.detailTrainLabel.textContent = busy ? "Melatih…" : "Latih";
    if (els.detailTrain) els.detailTrain.disabled = busy;
  }

  async function trainClone(cloneId) {
    if (pageState.busy) return;
    hideError();

    if (pageState.selectedId !== cloneId) {
      const opened = await openClone(cloneId);
      if (!opened) return;
    }

    pageState.busy = true;
    setTrainBusy(true);
    renderList();
    if (els.detailTrainStatus) {
      els.detailTrainStatus.textContent =
        "Melatih suara… proses ini bisa memakan waktu hingga sekitar satu menit untuk rekaman panjang.";
      els.detailTrainStatus.classList.remove("hidden");
    }

    const started = Date.now();
    const timer = window.setInterval(() => {
      if (!els.detailTrainStatus) return;
      const elapsed = Math.round((Date.now() - started) / 1000);
      els.detailTrainStatus.textContent = `Melatih suara… ${elapsed} dtk berlalu. Mohon tunggu.`;
    }, 1000);

    try {
      const payload = await request(`/clones/${encodeURIComponent(cloneId)}/train`, { method: "POST" });
      if (payload) {
        pageState.current = { ...(pageState.current || {}), ...payload, samples: (pageState.current || {}).samples || [] };
      }
      renderDetail(payload && payload.report);
      if (els.detailTrainStatus) {
        const seconds = Math.round((Date.now() - started) / 1000);
        els.detailTrainStatus.textContent = `Pelatihan selesai dalam ${seconds} dtk. Suara siap dipakai di halaman Studio.`;
      }
      await refreshListSilently();
      await afterTraining();
    } catch (error) {
      showError(`Pelatihan gagal: ${error.message}`);
      if (els.detailTrainStatus) {
        els.detailTrainStatus.textContent = `Pelatihan gagal: ${error.message}`;
      }
      await refreshListSilently();
    } finally {
      window.clearInterval(timer);
      pageState.busy = false;
      setTrainBusy(false);
      renderPreviewState(currentProfile() || {});
      renderFileSelection();
      renderList();
    }
  }

  /** Setelah pelatihan, muat ulang profil + segarkan pilihan suara di Studio. */
  async function afterTraining() {
    if (typeof TTS.reloadVoices === "function") await TTS.reloadVoices();
    if (!pageState.selectedId) return;
    try {
      const payload = await request(`/clones/${encodeURIComponent(pageState.selectedId)}`);
      pageState.current = payload;
      renderDetail();
    } catch (error) {
      console.warn("gagal memuat ulang profil setelah pelatihan", error);
    }
  }

  async function previewClone() {
    const profile = currentProfile();
    if (!profile || pageState.busy) return;
    const text = (els.previewText && els.previewText.value.trim()) || "";
    if (!text) {
      showError("Teks pratinjau masih kosong.");
      if (els.previewText) els.previewText.focus();
      return;
    }
    if (text.length > MAX_PREVIEW_CHARS) {
      showError(`Teks pratinjau maksimal ${MAX_PREVIEW_CHARS} karakter.`);
      return;
    }

    pageState.busy = true;
    hideError();
    if (els.previewSpinner) els.previewSpinner.classList.remove("hidden");
    if (els.previewLabel) els.previewLabel.textContent = "Membuat…";
    if (els.previewBtn) els.previewBtn.disabled = true;
    if (els.previewMeta) els.previewMeta.textContent = "";

    try {
      const result = await request(`/clones/${encodeURIComponent(profile.id)}/preview`, {
        method: "POST",
        body: JSON.stringify({ text, voice: null }),
      });
      if (result && els.previewPlayer) {
        els.previewPlayer.src = result.audio_url;
        els.previewPlayer.classList.remove("hidden");
        els.previewPlayer.load();
        els.previewPlayer.play().catch(() => {
          /* Autoplay bisa diblokir; pengguna tinggal menekan tombol play. */
        });
      }
      if (els.previewMeta) {
        els.previewMeta.textContent = result
          ? `${formatDuration(result.duration_seconds)} · ${formatBytes(result.size_bytes)} · ${(result.format || "").toUpperCase()}`
          : "";
      }
    } catch (error) {
      showError(`Pratinjau gagal: ${error.message}`);
    } finally {
      pageState.busy = false;
      if (els.previewSpinner) els.previewSpinner.classList.add("hidden");
      if (els.previewLabel) els.previewLabel.textContent = "Pratinjau suara";
      renderPreviewState(currentProfile() || {});
    }
  }

  async function deleteClone(cloneId, name) {
    if (!window.confirm(`Hapus voice clone "${name || cloneId}" beserta semua sampelnya?`)) return;
    try {
      hideError();
      await request(`/clones/${encodeURIComponent(cloneId)}`, { method: "DELETE" });
      if (pageState.selectedId === cloneId) closeDetail();
      await loadClones({ silent: true });
      if (typeof TTS.reloadVoices === "function") await TTS.reloadVoices();
    } catch (error) {
      showError(`Gagal menghapus clone: ${error.message}`);
    }
  }

  async function createClone(event) {
    if (event) event.preventDefault();
    if (pageState.busy) return;

    const name = (els.createName && els.createName.value.trim()) || "";
    const description = (els.createDescription && els.createDescription.value.trim()) || "";
    if (!name) {
      showError("Nama clone wajib diisi.");
      if (els.createName) els.createName.focus();
      return;
    }

    pageState.busy = true;
    hideError();
    if (els.createSpinner) els.createSpinner.classList.remove("hidden");
    if (els.createLabel) els.createLabel.textContent = "Membuat…";
    if (els.createBtn) els.createBtn.disabled = true;

    try {
      const profile = await request("/clones", {
        method: "POST",
        body: JSON.stringify({ name, description }),
      });
      if (els.createForm) els.createForm.reset();
      await loadClones({ silent: true });
      if (profile && profile.id) await openClone(profile.id);
      if (els.dropzone) els.dropzone.focus();
    } catch (error) {
      showError(`Gagal membuat clone: ${error.message}`);
    } finally {
      pageState.busy = false;
      if (els.createSpinner) els.createSpinner.classList.add("hidden");
      if (els.createLabel) els.createLabel.textContent = "Buat clone";
      if (els.createBtn) els.createBtn.disabled = false;
    }
  }

  async function refreshListSilently() {
    try {
      const payload = await request("/clones");
      if (payload && Array.isArray(payload.clones)) {
        pageState.clones = payload.clones;
        renderCount();
        renderList();
      }
    } catch (error) {
      console.warn("gagal menyegarkan daftar clone", error);
    }
  }

  /* ------------------------------------------------------------------ events */

  function initDropzone() {
    if (!els.dropzone || !els.fileInput) return;

    els.dropzone.addEventListener("click", (event) => {
      if (event.target === els.fileInput) return; // hindari dialog ganda
      els.fileInput.click();
    });

    els.dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        els.fileInput.click();
      }
    });

    els.fileInput.addEventListener("change", () => setPendingFiles(els.fileInput.files));

    const stop = (event) => {
      event.preventDefault();
      event.stopPropagation();
    };

    ["dragenter", "dragover"].forEach((type) => {
      els.dropzone.addEventListener(type, (event) => {
        stop(event);
        els.dropzone.classList.add("border-violet-500", "bg-violet-50", "dark:bg-violet-500/10");
      });
    });

    ["dragleave", "dragend"].forEach((type) => {
      els.dropzone.addEventListener(type, (event) => {
        stop(event);
        els.dropzone.classList.remove("border-violet-500", "bg-violet-50", "dark:bg-violet-500/10");
      });
    });

    els.dropzone.addEventListener("drop", (event) => {
      stop(event);
      els.dropzone.classList.remove("border-violet-500", "bg-violet-50", "dark:bg-violet-500/10");
      const files = event.dataTransfer ? event.dataTransfer.files : null;
      if (files && files.length) setPendingFiles(files);
    });

    /* Cegah browser membuka berkas kalau pengguna meleset dari drop zone. */
    ["dragover", "drop"].forEach((type) => {
      window.addEventListener(type, (event) => {
        if (!els.dropzone || !els.dropzone.contains(event.target)) event.preventDefault();
      });
    });
  }

  function initEvents() {
    if (els.createForm) els.createForm.addEventListener("submit", createClone);
    if (els.refresh) els.refresh.addEventListener("click", () => loadClones());
    if (els.uploadBtn) els.uploadBtn.addEventListener("click", uploadSamples);
    if (els.detailTrain) els.detailTrain.addEventListener("click", () => pageState.selectedId && trainClone(pageState.selectedId));
    if (els.detailDelete) {
      els.detailDelete.addEventListener("click", () => {
        const profile = currentProfile();
        if (profile) deleteClone(profile.id, profile.name);
      });
    }
    if (els.previewBtn) els.previewBtn.addEventListener("click", previewClone);
    if (els.errorClose) els.errorClose.addEventListener("click", hideError);
    if (els.previewText) {
      els.previewText.addEventListener("keydown", (event) => {
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
          event.preventDefault();
          previewClone();
        }
      });
    }

    /* Muat data saat halaman clone pertama kali dibuka. */
    document.addEventListener("tts:route", (event) => {
      const route = event.detail && event.detail.route;
      if (route !== "clone") return;
      const stale = Date.now() - pageState.lastLoadedAt > 15000;
      if (!pageState.loaded) loadClones();
      else if (stale) loadClones({ silent: true });
    });
  }

  initDropzone();
  initEvents();
  renderFileSelection();
  renderList();

  if (typeof TTS.currentRoute === "function" && TTS.currentRoute() === "clone") {
    loadClones();
  }
})();
