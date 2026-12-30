/**
 * Swari — parser SSML sederhana.
 *
 * Backend hanya menerima teks biasa (`POST /api/tts`), jadi SSML di sini
 * diterjemahkan *di klien* menjadi teks + penyesuaian parameter. Itu berarti
 * fitur ini jujur soal batasannya: jeda dan penekanan didekati lewat tanda
 * baca, bukan disintesis sebagai SSML sungguhan.
 *
 * Tag yang didukung:
 *   <break time="500ms"/> / <break time="1s"/>
 *   <emphasis level="strong">teks</emphasis>
 *   <prosody rate="slow|normal|fast">teks</prosody>
 *   <say-as interpret-as="characters">ABC</say-as>
 *
 * Fungsi utama: `parseSsml(source)` -> { ok, text, speedMultiplier, warnings, error }
 */
"use strict";

/** Tag yang punya pasangan buka/tutup; dipakai untuk validasi keseimbangan. */
const SSML_PAIRED = new Set(["emphasis", "prosody", "say-as"]);

/** Tag tanpa isi. */
const SSML_VOID = new Set(["break"]);

/**
 * Validasi keseimbangan tag tanpa mem-parse isi (cukup untuk editor kecil).
 *
 * @param {string} source
 * @returns {string|null} pesan kesalahan, atau null bila seimbang
 */
function validateSsml(source) {
  const tagPattern = /<\s*(\/?)\s*([a-z-]+)([^>]*)>/gi;
  const stack = [];
  let match;

  while ((match = tagPattern.exec(source)) !== null) {
    const closing = match[1] === "/";
    const name = match[2].toLowerCase();

    if (!SSML_PAIRED.has(name) && !SSML_VOID.has(name)) {
      return `Tag <${name}> tidak didukung. Yang tersedia: break, emphasis, prosody, say-as.`;
    }

    if (SSML_VOID.has(name)) {
      if (closing) return `Tag <${name}> tidak punya penutup, jadi </${name}> tidak valid.`;
      if (!/\/\s*>$/.test(match[0])) {
        return `Tag <${name}> harus ditulis self-closing, contoh: <break time="500ms"/>`;
      }
      continue;
    }

    if (closing) {
      if (!stack.length) return `Penutup </${name}> tidak punya pembuka.`;
      const opened = stack.pop();
      if (opened !== name) return `Penutup </${name}> tidak cocok dengan <${opened}>.`;
    } else {
      stack.push(name);
    }
  }

  if (stack.length) {
    return `Tag <${stack[stack.length - 1]}> belum ditutup.`;
  }
  // Karakter '<' yang tidak membentuk tag juga patut dilaporkan.
  const stripped = source.replace(/<[^>]*>/g, "");
  if (stripped.includes("<") || stripped.includes(">")) {
    return "Ada karakter < atau > yang tidak membentuk tag valid.";
  }
  return null;
}

/** Ubah durasi "500ms" / "1s" menjadi milidetik. */
function parseDuration(raw) {
  const value = String(raw || "").trim().toLowerCase();
  const match = value.match(/^(\d+(?:\.\d+)?)\s*(ms|s)$/);
  if (!match) return null;
  const amount = parseFloat(match[1]);
  return match[2] === "s" ? amount * 1000 : amount;
}

/** Peta rate prosody ke pengali kecepatan backend. */
const PROSODY_SPEED = { slow: 0.75, medium: 1.0, normal: 1.0, fast: 1.4, xslow: 0.6, xfast: 1.8 };

/**
 * Terjemahkan SSML menjadi teks bersih + parameter sintesis.
 *
 * @param {string} source - teks dengan tag SSML
 * @returns {{ok: boolean, text: string, speedMultiplier: number, warnings: string[], error: string|null}}
 */
function parseSsml(source) {
  const warnings = [];
  const raw = String(source || "");

  const validationError = validateSsml(raw);
  if (validationError) {
    return { ok: false, text: raw, speedMultiplier: 1, warnings, error: validationError };
  }

  let speedMultiplier = 1;
  let emphasisCount = 0;
  let breakMs = 0;

  // <say-as interpret-as="characters">ABC</say-as> -> "A B C"
  let working = raw.replace(
    /<say-as[^>]*interpret-as\s*=\s*["']characters["'][^>]*>([\s\S]*?)<\/say-as>/gi,
    (_, inner) => String(inner).replace(/\s+/g, " ").split("").filter((c) => c.trim()).join(" "),
  );

  // <break time="..."/> -> titik + spasi. Jeda nyata tidak bisa dikirim ke
  // backend, jadi dipetakan ke tanda baca: koma untuk jeda pendek, titik untuk
  // jeda panjang. Diungkapkan sebagai warning supaya tidak menyesatkan.
  working = working.replace(/<break[^>]*time\s*=\s*["']([^"']+)["'][^>]*\/>/gi, (_, rawTime) => {
    const ms = parseDuration(rawTime);
    if (ms === null) {
      warnings.push(`Durasi jeda "${rawTime}" tidak dikenali; diabaikan.`);
      return " ";
    }
    breakMs += ms;
    return ms >= 700 ? ". " : ", ";
  });

  // <emphasis level="strong">...</emphasis> -> teks + penanda jeda ringan.
  working = working.replace(/<emphasis[^>]*>([\s\S]*?)<\/emphasis>/gi, (_, inner) => {
    emphasisCount += 1;
    return `${String(inner).trim()}`;
  });

  // <prosody rate="...">...</prosody> -> global speed multiplier.
  working = working.replace(/<prosody[^>]*rate\s*=\s*["']([^"']+)["'][^>]*>([\s\S]*?)<\/prosody>/gi, (_, rate, inner) => {
    const factor = PROSODY_SPEED[String(rate).toLowerCase()];
    if (factor === undefined) {
      warnings.push(`Rate prosody "${rate}" tidak dikenal; memakai normal.`);
    } else {
      speedMultiplier *= factor;
    }
    return String(inner);
  });

  // Sisa tag yang tidak terduga (mis. atribut salah) dibersihkan.
  const leftovers = working.match(/<[^>]*>/g);
  if (leftovers) {
    warnings.push(`${leftovers.length} tag tidak dikenali dibuang dari teks.`);
    working = working.replace(/<[^>]*>/g, " ");
  }

  const text = working.replace(/\s{2,}/g, " ").replace(/\s+([.,!?])/g, "$1").trim();

  if (emphasisCount > 0) {
    warnings.push(
      `${emphasisCount} bagian <emphasis> dikirim sebagai teks biasa; API belum mendukung penekanan per kata.`,
    );
  }
  if (breakMs > 0) {
    warnings.push(
      `Total jeda ${breakMs} ms didekati dengan tanda baca (backend menerima teks biasa).`,
    );
  }
  if (Math.abs(speedMultiplier - 1) > 1e-6) {
    warnings.push(`Kecepatan global disesuaikan menjadi ${speedMultiplier.toFixed(2)}x.`);
  }

  if (!text) {
    return { ok: false, text: "", speedMultiplier, warnings, error: "Teks kosong setelah tag dilepas." };
  }
  return { ok: true, text, speedMultiplier, warnings, error: null };
}

window.SwariSsml = { parseSsml, validateSsml, parseDuration };
