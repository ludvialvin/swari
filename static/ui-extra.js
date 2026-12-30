/**
 * Swari — panel perbandingan A/B, editor SSML, dan pemasangan visualisasi.
 *
 * Berkas ini mengisi fitur UI yang markup-nya ada di index.html:
 *   - panel A/B (bandingkan dua suara dengan teks yang sama)
 *   - editor SSML sederhana (toolbar sisip, validasi, pratinjau teks bersih)
 *   - waveform pada kartu hasil
 *
 * Bergantung pada helper global dari app.js (`request`, `els`, `state`) dan
 * SwariViz / SwariSsml.
 */
"use strict";

const abState = {
  a: null,
  b: null,
  busy: false,
  playingBoth: false,
};

/* ------------------------------------------------------------------ helpers */

function abEls() {
  const $ = (id) => document.getElementById(id);
  return {
    toggle: $("ab-toggle"),
    panel: $("ab-panel"),
    chevron: $("ab-chevron"),
    text: $("ab-text"),
    fromMain: $("ab-text-from-main"),
    error: $("ab-error"),
    status: $("ab-status"),
    playBoth: $("ab-play-both"),
    slots: {
      a: {
        voice: $("ab-voice-a"),
        generate: $("ab-generate-a"),
        spinner: $("ab-spinner-a"),
        label: $("ab-label-a"),
        empty: $("ab-empty-a"),
        result: $("ab-result-a"),
        player: $("ab-player-a"),
        meta: $("ab-meta-a"),
        wave: $("ab-wave-a"),
        cursor: $("ab-cursor-a"),
      },
      b: {
        voice: $("ab-voice-b"),
        generate: $("ab-generate-b"),
        spinner: $("ab-spinner-b"),
        label: $("ab-label-b"),
        empty: $("ab-empty-b"),
        result: $("ab-result-b"),
        player: $("ab-player-b"),
        meta: $("ab-meta-b"),
        wave: $("ab-wave-b"),
        cursor: $("ab-cursor-b"),
      },
    },
  };
}

function showAbError(message) {
  const { error } = abEls();
  if (!error) return;
  if (!message) {
    error.classList.add("hidden");
    error.textContent = "";
    return;
  }
  error.textContent = message;
  error.classList.remove("hidden");
}

/* --------------------------------------------------------------- tampilkan */

function setAbBusy(slot, busy) {
  const nodes = abEls().slots[slot];
  if (!nodes) return;
  if (nodes.spinner) nodes.spinner.classList.toggle("hidden", !busy);
  if (nodes.label) nodes.label.textContent = busy ? "Membuat…" : "Hasilkan";
  if (nodes.generate) nodes.generate.disabled = busy || abState.busy;
}

function renderAbSlot(slot, result) {
  const nodes = abEls().slots[slot];
  if (!nodes) return;
  abState[slot] = result;

  if (nodes.empty) nodes.empty.classList.add("hidden");
  if (nodes.result) nodes.result.classList.remove("hidden");
  if (nodes.meta) {
    nodes.meta.textContent = `${result.voice_name || result.voice} · ${result.duration_seconds.toFixed(2)} dtk`;
  }
  if (nodes.player) {
    nodes.player.src = result.audio_url;
    nodes.player.load();
  }
  if (nodes.wave && window.SwariViz) {
    window.SwariViz.attachWaveform(nodes.wave, nodes.player, result.audio_url).then(() => {
      window.SwariViz.bindWaveformSeek(nodes.wave, nodes.player);
    });
  }
  updatePlayBothState();
}

function updatePlayBothState() {
  const { playBoth } = abEls();
  if (playBoth) playBoth.disabled = !(abState.a && abState.b);
}

/* --------------------------------------------------------------- generate */

async function generateAbSlot(slot) {
  const nodes = abEls().slots[slot];
  if (!nodes || abState.busy) return;
  showAbError(null);

  const text = (abEls().text && abEls().text.value || "").trim();
  if (!text) {
    showAbError("Teks untuk perbandingan masih kosong.");
    return;
  }

  abState.busy = true;
  setAbBusy("a", false);
  setAbBusy("b", false);
  setAbBusy(slot, true);

  try {
    const payload = {
      text,
      voice: nodes.voice && nodes.voice.value ? nodes.voice.value : null,
      speed: 1.0,
      volume: 1.0,
      response_format: "wav",
      include_base64: false,
    };
    const result = await request("/tts", { method: "POST", body: JSON.stringify(payload) });
    renderAbSlot(slot, result);
    nodes.player.play().catch(() => {});
  } catch (error) {
    showAbError(`Gagal membuat ${slot.toUpperCase()}: ${error.message}`);
  } finally {
    abState.busy = false;
    setAbBusy("a", false);
    setAbBusy("b", false);
  }
}

/** Putar A lalu B secara berurutan. */
function playBoth() {
  const { slots } = abEls();
  if (!abState.a || !abState.b) return;
  const first = slots.a.player;
  const second = slots.b.player;
  if (!first || !second) return;

  abState.playingBoth = true;
  const chain = () => {
    first.removeEventListener("ended", chain);
    second.currentTime = 0;
    second.play().catch(() => {});
  };
  first.removeEventListener("ended", chain);
  first.addEventListener("ended", chain);
  first.currentTime = 0;
  first.play().catch(() => {});
}

/* ----------------------------------------------------------- isi voice list */

function populateAbVoices(voices) {
  const { slots } = abEls();
  const options = (selected) =>
    voices
      .map((voice) => {
        const label = `${voice.name} — ${String(voice.language).toUpperCase()} · ${voice.quality}`;
        const isSelected = selected && voice.id === selected ? " selected" : "";
        return `<option value="${voice.id}"${isSelected}>${label}</option>`;
      })
      .join("");

  // Markup membawa satu <option value=""> placeholder, jadi cek jumlah option
  // tidak cukup: anggap belum terisi bila tidak ada opsi dengan value.
  const isUnfilled = (select) =>
    !select || Array.from(select.options).every((option) => !option.value);

  if (isUnfilled(slots.a.voice)) {
    // Default A ke voice pertama, B ke voice kedua agar langsung informatif.
    slots.a.voice.innerHTML = options(voices[0] && voices[0].id);
  }
  if (isUnfilled(slots.b.voice)) {
    const fallback = voices[1] || voices[0];
    slots.b.voice.innerHTML = options(fallback && fallback.id);
  }
}

/* ------------------------------------------------------------- panel SSML */

const ssmlState = { enabled: false };

function ssmlEls() {
  const $ = (id) => document.getElementById(id);
  return {
    toggle: $("ssml-toggle"),
    panel: $("ssml-panel"),
    status: $("ssml-status"),
    preview: $("ssml-preview"),
    toolbar: $("ssml-toolbar"),
    hint: $("ssml-hint"),
  };
}

function setSsmlStatus(kind, message) {
  const { status } = ssmlEls();
  if (!status) return;
  if (!message) {
    status.classList.add("hidden");
    status.textContent = "";
    return;
  }
  status.textContent = message;
  status.classList.remove("hidden");
  const tone =
    kind === "error"
      ? "border-rose-300 bg-rose-50 text-rose-700 dark:border-rose-400/30 dark:bg-rose-500/10 dark:text-rose-200"
      : "border-amber-300 bg-amber-50 text-amber-800 dark:border-amber-400/30 dark:bg-amber-500/10 dark:text-amber-200";
  status.className = `mt-2 rounded-lg border px-2 py-1.5 text-[11px] ${tone}`;
}

/** Validasi ulang teks SSML dan perbarui pratinjau + status tanpa melempar error. */
function refreshSsmlPreview() {
  const { preview } = ssmlEls();
  const mainEl = document.getElementById("text-input");
  if (!ssmlState.enabled || !preview || !mainEl) return;

  const parsed = window.SwariSsml.parseSsml(mainEl.value);

  if (!parsed.ok) {
    preview.textContent = "—";
    setSsmlStatus("error", parsed.error || "SSML tidak valid.");
    return;
  }
  preview.textContent = parsed.text;
  if (parsed.warnings.length) {
    setSsmlStatus("warning", parsed.warnings.join(" "));
  } else {
    setSsmlStatus("warning", "Tidak ada penyesuaian tambahan.");
  }
}

function toggleSsml(force) {
  const { toggle, panel } = ssmlEls();
  const next = typeof force === "boolean" ? force : !ssmlState.enabled;
  ssmlState.enabled = next;
  if (panel) panel.classList.toggle("hidden", !next);
  if (toggle) {
    toggle.setAttribute("aria-pressed", String(next));
    toggle.classList.toggle("bg-violet-600", next);
    toggle.classList.toggle("text-white", next);
  }
  if (next) refreshSsmlPreview();
  else setSsmlStatus(null, null);
}

/** Sisipkan tag di posisi kursor pada textarea utama. */
function insertSsmlTag(tag, label) {
  const mainEl = document.getElementById("text-input");
  if (!mainEl) return;
  const start = mainEl.selectionStart ?? mainEl.value.length;
  const end = mainEl.selectionEnd ?? mainEl.value.length;
  const before = mainEl.value.slice(0, start);
  const after = mainEl.value.slice(end);

  // Untuk <break/> cukup sisip di kursor; untuk tag berpasangan, bungkus
  // seleksi bila ada, atau sisipkan placeholder "teks" di antara tag.
  const isPaired = /<\s*(emphasis|prosody|say-as)/i.test(tag);
  let inserted = tag;
  if (isPaired) {
    const openEnd = tag.indexOf(">") + 1;
    const open = tag.slice(0, openEnd);
    const close = tag.slice(openEnd);
    const inner = start !== end ? mainEl.value.slice(start, end) : "teks";
    inserted = `${open}${inner}${close}`;
  }

  mainEl.value = `${before}${inserted}${after}`;
  const cursor = before.length + (isPaired ? inserted.indexOf(">") + 1 : inserted.length);
  mainEl.focus();
  mainEl.setSelectionRange(cursor, cursor);
  mainEl.dispatchEvent(new Event("input", { bubbles: true }));
  refreshSsmlPreview();
}

/* --------------------------------------------------- pasang semua perilaku */

function initAbPanel() {
  const nodes = abEls();
  if (!nodes.toggle || !nodes.panel) return;

  nodes.toggle.addEventListener("click", () => {
    const open = nodes.panel.classList.toggle("hidden") === false;
    nodes.toggle.setAttribute("aria-expanded", String(open));
    if (nodes.chevron) nodes.chevron.classList.toggle("rotate-180", open);
  });

  if (nodes.fromMain) {
    nodes.fromMain.addEventListener("click", () => {
      const mainEl = document.getElementById("text-input");
      if (mainEl && nodes.text) {
        // SSML dibersihkan dulu agar perbandingan memakai teks yang sama.
        const parsed = ssmlState.enabled ? window.SwariSsml.parseSsml(mainEl.value) : null;
        nodes.text.value = parsed && parsed.ok ? parsed.text : mainEl.value;
      }
    });
  }

  ["a", "b"].forEach((slot) => {
    const slotNodes = nodes.slots[slot];
    if (slotNodes.generate) {
      slotNodes.generate.addEventListener("click", () => generateAbSlot(slot));
    }
  });

  if (nodes.playBoth) nodes.playBoth.addEventListener("click", playBoth);
  updatePlayBothState();
}

function initSsmlEditor() {
  const { toggle, toolbar } = ssmlEls();
  if (!toggle) return;

  toggle.addEventListener("click", () => toggleSsml());

  if (toolbar) {
    toolbar.addEventListener("click", (event) => {
      const button = event.target.closest("[data-ssml-insert]");
      if (!button) return;
      insertSsmlTag(button.dataset.ssmlInsert, button.dataset.ssmlLabel || "");
    });
  }

  const mainEl = document.getElementById("text-input");
  if (mainEl) {
    mainEl.addEventListener("input", () => {
      if (ssmlState.enabled) refreshSsmlPreview();
    });
  }
}

/**
 * Teks final yang akan dikirim saat generate.
 * Dipakai app.js kalau mode SSML aktif seluruhnya.
 *
 * @returns {{text: string, speedMultiplier: number, valid: boolean, error: string|null}}
 */
function resolveRequestText() {
  const mainEl = document.getElementById("text-input");
  const raw = mainEl ? mainEl.value : "";
  if (!ssmlState.enabled) {
    return { text: raw, speedMultiplier: 1, valid: true, error: null };
  }
  const parsed = window.SwariSsml.parseSsml(raw);
  return {
    text: parsed.text,
    speedMultiplier: parsed.speedMultiplier,
    valid: parsed.ok,
    error: parsed.error,
  };
}

/** Muat waveform untuk kartu hasil studio. */
async function attachResultWaveform() {
  const wave = document.getElementById("result-wave");
  const player = document.getElementById("audio-player");
  const wrap = document.getElementById("result-wave-wrap");
  if (!wave || !player || !wrap || !window.SwariViz) return;
  const url = player.getAttribute("src");
  if (!url) return;
  wrap.classList.remove("hidden");

  // Kartu hasil baru saja ditampilkan; beri browser satu-dua frame untuk
  // menghitung layout, kalau tidak canvas berukuran 0 dan tidak menghasilkan apa pun.
  await new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  if (!wave.clientWidth) {
    // Masih 0 (mis. elemen induk baru dibuka). Coba lagi sekali setelah jeda.
    await new Promise((resolve) => setTimeout(resolve, 120));
  }

  await window.SwariViz.attachWaveform(wave, player, url);
  window.SwariViz.bindWaveformSeek(wave, player);
}

/** Gambar ulang semua kanvas setelah tema berubah. */
function redrawAllVisuals() {
  if (!window.SwariViz) return;
  const pairs = [
    ["result-wave", "waveform", { audio: document.getElementById("audio-player") }],
    ["ab-wave-a", "waveform", { audio: document.getElementById("ab-player-a") }],
    ["ab-wave-b", "waveform", { audio: document.getElementById("ab-player-b") }],
  ];
  pairs.forEach(([id, kind, data]) => {
    const canvas = document.getElementById(id);
    if (canvas) window.SwariViz.redrawForTheme(canvas, kind, data);
  });
  if (window.__swariRedrawSpectrum) window.__swariRedrawSpectrum();
}

// Dengarkan perubahan kelas tema pada <html> (dipasang sekali).
(function watchTheme() {
  const observer = new MutationObserver((mutations) => {
    for (const mutation of mutations) {
      if (mutation.attributeName === "class") {
        redrawAllVisuals();
        break;
      }
    }
  });
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
})();

window.SwariUi = {
  initAbPanel,
  initSsmlEditor,
  populateAbVoices,
  resolveRequestText,
  attachResultWaveform,
  refreshSsmlPreview,
  toggleSsml,
  insertSsmlTag,
  redrawAllVisuals,
  ssmlState,
  abState,
};

document.addEventListener("DOMContentLoaded", () => {
  initAbPanel();
  initSsmlEditor();
});
