/**
 * Turns a spoken sentence (English, Hindi or mixed) into report fields.
 * Pure functions, no DOM, so they can be tested in Node.
 * Example: "part number 4 5 2 1 scratch quantity three station 5 operator Ramesh"
 */

export interface Reason { id: string; en: string; hi: string; keywords: string[]; }

export const REASONS: Reason[] = [
  { id: 'scratch', en: 'Scratch', hi: 'खरोंच', keywords: ['scratch', 'scratches', 'scratched', 'scratching', 'खरोंच', 'खरोंचें', 'स्क्रैच', 'स्क्रेच', 'kharonch'] },
  { id: 'dent', en: 'Dent', hi: 'डेंट', keywords: ['dent', 'dents', 'dented', 'डेंट', 'पिचका', 'पिचकी', 'पिचक'] },
  { id: 'crack', en: 'Crack', hi: 'दरार', keywords: ['crack', 'cracks', 'cracked', 'क्रैक', 'दरार', 'चटक', 'चटका', 'तड़क'] },
  { id: 'burr', en: 'Burr', hi: 'बर', keywords: ['burr', 'burrs', 'बर', 'बर्र'] },
  { id: 'rust', en: 'Rust', hi: 'जंग', keywords: ['rust', 'rusted', 'rusty', 'जंग', 'रस्ट', 'zang'] },
  { id: 'paint', en: 'Paint / coating', hi: 'पेंट', keywords: ['paint', 'coating', 'पेंट', 'पैंट', 'कोटिंग', 'रंग'] },
  { id: 'dimension', en: 'Wrong size', hi: 'गलत माप', keywords: ['dimension', 'dimensions', 'size', 'oversize', 'undersize', 'साइज', 'साइज़', 'माप', 'नाप', 'डायमेंशन'] },
  { id: 'broken', en: 'Broken', hi: 'टूटा', keywords: ['broken', 'break', 'broke', 'टूटा', 'टूटी', 'टूट', 'ब्रोकन'] },
  { id: 'missing', en: 'Missing part', hi: 'गायब', keywords: ['missing', 'गायब', 'मिसिंग'] },
  { id: 'bent', en: 'Bent', hi: 'मुड़ा', keywords: ['bent', 'bend', 'deformed', 'मुड़ा', 'मुड़ी', 'टेढ़ा', 'टेढ़ी', 'बेंट'] },
  { id: 'other', en: 'Other', hi: 'अन्य', keywords: [] },
];

const NUMBER_WORDS: Record<string, number> = {
  zero: 0, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, eleven: 11, twelve: 12,
  thirteen: 13, fourteen: 14, fifteen: 15, sixteen: 16, seventeen: 17, eighteen: 18, nineteen: 19, twenty: 20,
  'शून्य': 0, 'एक': 1, 'दो': 2, 'तीन': 3, 'चार': 4, 'पांच': 5, 'पाँच': 5, 'छह': 6, 'छः': 6, 'छे': 6, 'सात': 7, 'आठ': 8, 'नौ': 9,
  'दस': 10, 'ग्यारह': 11, 'बारह': 12, 'तेरह': 13, 'चौदह': 14, 'पंद्रह': 15, 'पन्द्रह': 15, 'सोलह': 16, 'सत्रह': 17, 'अठारह': 18,
  'उन्नीस': 19, 'बीस': 20,
  ek: 1, do: 2, teen: 3, char: 4, paanch: 5, panch: 5, chhe: 6, saat: 7, aath: 8, nau: 9, das: 10,
};

const KEY = {
  part: ['part', 'parts', 'पार्ट', 'पार्ट्स'],
  qty: ['quantity', 'qty', 'quantities', 'मात्रा', 'संख्या', 'क्वांटिटी', 'क्वांटीटी', 'क्वान्टिटी'],
  station: ['station', 'line', 'स्टेशन', 'लाइन'],
  operator: ['operator', 'name', 'ऑपरेटर', 'ओपरेटर', 'ऑपरेटर', 'नाम'],
} as const;
type Field = keyof typeof KEY;

const FILLER = new Set(['number', 'no', 'no.', 'num', 'is', 'are', 'की', 'का', 'है', 'हैं', 'नंबर', 'नम्बर', 'नं', 'नं.', 'my', 'मेरा', 'the', 'for', 'a', 'of', 'to']);
const QTY_UNITS = new Set(['pieces', 'piece', 'pcs', 'pc', 'nos', 'units', 'नग', 'पीस', 'पीसेस', 'पीसेज']);

const DEVANAGARI_DIGITS = '०१२३४५६७८९';

function normalize(text: string): string {
  return text
    .toLowerCase()
    .replace(/[०-९]/g, (d) => String(DEVANAGARI_DIGITS.indexOf(d)))
    .replace(/[,;:!?।]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

const allReasonWords = new Set(REASONS.flatMap((r) => r.keywords));
const fieldOf = (tok: string): Field | null => {
  for (const f of Object.keys(KEY) as Field[]) if ((KEY[f] as readonly string[]).includes(tok)) return f;
  return null;
};
const toDigits = (tok: string) => (tok in NUMBER_WORDS ? String(NUMBER_WORDS[tok]) : tok);

/** Every reason mentioned in the text, in the order spoken, without repeats. */
export function matchReasons(text: string): Reason[] {
  const padded = ` ${normalize(text)} `;
  const found: { r: Reason; at: number }[] = [];
  for (const r of REASONS) {
    let first = -1;
    for (const k of r.keywords) {
      const at = padded.indexOf(` ${k} `);
      if (at >= 0 && (first < 0 || at < first)) first = at;
    }
    if (first >= 0) found.push({ r, at: first });
  }
  return found.sort((x, y) => x.at - y.at).map((f) => f.r);
}

export interface Parsed { partNumber?: string; reasonIds?: string[]; quantity?: number; station?: string; operator?: string; }

export function parseSpeech(text: string): Parsed {
  const tokens = normalize(text).split(' ').filter(Boolean);
  const out: Parsed = {};
  const segments: Partial<Record<Field, string[]>> = {};
  let current: Field | null = null;
  for (const tok of tokens) {
    const f = fieldOf(tok);
    if (f) { current = f; segments[f] = segments[f] ?? []; continue; }
    if (allReasonWords.has(tok) || tok === 'my' || tok === 'मेरा') { current = null; continue; }
    if (current) {
      const seg = segments[current]!;
      if (seg.length === 0 && FILLER.has(tok)) continue;
      seg.push(tok);
    }
  }
  const reasons = matchReasons(text);
  if (reasons.length) out.reasonIds = reasons.map((r) => r.id);

  if (segments.part?.length) {
    const v = segments.part.map(toDigits).join('').replace(/[^a-z0-9\-_/\u0900-\u097f]/gi, '').toUpperCase();
    if (v) out.partNumber = v;
  }
  if (segments.station?.length) {
    const v = segments.station.map(toDigits).join(' ').trim();
    if (v) out.station = v.toUpperCase();
  }
  if (segments.operator?.length) {
    const v = segments.operator.filter((t) => !FILLER.has(t)).join(' ').trim();
    if (v) out.operator = v.replace(/(^|\s)(\S)/g, (_, a, b) => a + b.toUpperCase());
  }
  // Quantity: after a quantity keyword, or "<n> pieces".
  const q = (segments.qty ?? []).map(toDigits).find((t) => /^\d+$/.test(t));
  if (q) out.quantity = Number(q);
  else {
    for (let i = 1; i < tokens.length; i++) {
      if (QTY_UNITS.has(tokens[i]) && /^\d+$/.test(toDigits(tokens[i - 1]))) { out.quantity = Number(toDigits(tokens[i - 1])); break; }
    }
  }
  if (out.quantity !== undefined && (out.quantity < 1 || out.quantity > 9999)) delete out.quantity;
  return out;
}

export type DictationField = 'part' | 'station' | 'operator' | 'qty';

/** Turns what was said into the value for one specific field (used when the operator taps that field first). */
export function dictate(field: DictationField, text: string): string {
  const tokens = normalize(text).split(' ').filter((t) => t && !FILLER.has(t));
  switch (field) {
    case 'part': return tokens.map(toDigits).join('').replace(/[^a-z0-9\-_/\u0900-\u097f]/gi, '').toUpperCase();
    case 'station': return tokens.map(toDigits).join(' ').toUpperCase();
    case 'operator': return tokens.join(' ').replace(/(^|\s)(\S)/g, (_, a, b) => a + b.toUpperCase());
    case 'qty': { const n = tokens.map(toDigits).find((t) => /^\d+$/.test(t)); return n ?? ''; }
  }
}
