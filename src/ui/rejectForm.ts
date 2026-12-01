import { el } from './dom';
import { addReport } from '../core/reports';
import { listen, voiceSupported, type Listener, type VoiceLang } from '../core/voice';
import { parseSpeech, REASONS } from '../core/voiceParse';

const LS_OPERATOR = 'visionkit.operator';
const LS_STATION = 'visionkit.station';
const LS_LANG = 'visionkit.voiceLang';

interface Options {
  /** Annotated image saved with the report. */
  photo: Blob;
  /** Frame without overlays, used to look for a barcode. */
  frame: HTMLCanvasElement;
  moduleName: string;
}

async function scanBarcode(frame: HTMLCanvasElement): Promise<string | null> {
  const BD = (window as unknown as { BarcodeDetector?: new () => { detect(i: CanvasImageSource): Promise<{ rawValue: string }[]> } }).BarcodeDetector;
  if (!BD) return null;
  try { return (await new BD().detect(frame))[0]?.rawValue ?? null; } catch { return null; }
}

/** Opens the rejection form. Resolves true if a report was saved. */
export function openRejectForm({ photo, frame, moduleName }: Options): Promise<boolean> {
  return new Promise((resolve) => {
    const sheet = el('div', 'sheet');
    const card = el('div', 'sheetcard');
    sheet.append(card);
    const close = (saved: boolean) => { recording?.stop(); sheet.remove(); resolve(saved); };
    let recording: Listener | null = null;
    let transcript = '';

    const url = URL.createObjectURL(photo);
    const img = el('img', 'thumb'); img.src = url; img.onload = () => URL.revokeObjectURL(url);
    card.append(el('h2', '', 'Reject part'), img);

    // ----- Voice -----
    let lang = (localStorage.getItem(LS_LANG) as VoiceLang) || 'hi-IN';
    const voiceRow = el('div', 'voicerow');
    const mic = el('button', 'mic', '🎤 Hold to speak');
    const langBtn = el('button', 'lang', lang === 'hi-IN' ? 'हिंदी' : 'English');
    langBtn.onclick = () => {
      lang = lang === 'hi-IN' ? 'en-IN' : 'hi-IN';
      localStorage.setItem(LS_LANG, lang);
      langBtn.textContent = lang === 'hi-IN' ? 'हिंदी' : 'English';
    };
    voiceRow.append(mic, langBtn);
    const heard = el('div', 'heard');
    const hint = el('div', 'hint', voiceSupported()
      ? 'Say: "part number 4521, scratch, quantity 3, station 5, operator Ramesh". Hindi, English or mixed. Speak close to the mic. Voice uses your browser\'s speech service (audio goes to Google/Apple); the photo stays on this device.'
      : 'Voice input is not available in this browser. Fill the form by tapping.');
    if (!voiceSupported()) mic.disabled = true;

    // ----- Fields -----
    const field = (label: string, input: HTMLElement) => { const w = el('label', 'field'); w.append(el('span', '', label), input); return w; };
    const part = el('input'); part.placeholder = 'Scan, speak or type'; part.autocapitalize = 'characters';
    const station = el('input'); station.value = localStorage.getItem(LS_STATION) ?? ''; station.placeholder = 'e.g. Line 2 / Stn 5';
    const operator = el('input'); operator.value = localStorage.getItem(LS_OPERATOR) ?? ''; operator.placeholder = 'Your name';
    const qty = el('input'); qty.type = 'number'; qty.inputMode = 'numeric'; qty.min = '1'; qty.value = '1';
    const qtyRow = el('div', 'qtyrow');
    const minus = el('button', '', '−'), plus = el('button', '', '+');
    minus.onclick = () => { qty.value = String(Math.max(1, Number(qty.value || 1) - 1)); };
    plus.onclick = () => { qty.value = String(Number(qty.value || 0) + 1); };
    qtyRow.append(minus, qty, plus);

    let reasonId = '';
    const chips = el('div', 'chips');
    const chipEls = new Map<string, HTMLButtonElement>();
    const setReason = (id: string) => {
      reasonId = id;
      chipEls.forEach((b, k) => b.classList.toggle('on', k === id));
    };
    for (const r of REASONS) {
      const b = el('button', 'chip', `${r.en} · ${r.hi}`);
      b.onclick = () => setReason(r.id);
      chipEls.set(r.id, b); chips.append(b);
    }

    const apply = (text: string) => {
      const p = parseSpeech(text);
      if (p.partNumber) part.value = p.partNumber;
      if (p.station) station.value = p.station;
      if (p.operator) operator.value = p.operator;
      if (p.quantity) qty.value = String(p.quantity);
      if (p.reasonId) setReason(p.reasonId);
    };

    // Push to talk: hold to record, release to stop. Using pointer events so touch and mouse both work.
    const startTalk = (e: Event) => {
      e.preventDefault();
      if (recording) return;
      mic.classList.add('live'); mic.textContent = '🎙 Listening… release when done';
      heard.textContent = '';
      recording = listen(lang, {
        onText: (t, final) => { transcript = t; heard.textContent = `Heard: ${t}`; if (final) apply(t); },
        onError: (m) => { heard.textContent = m; },
        onEnd: () => { if (transcript) apply(transcript); recording = null; mic.classList.remove('live'); mic.textContent = '🎤 Hold to speak'; },
      });
    };
    const stopTalk = () => recording?.stop();
    mic.addEventListener('pointerdown', startTalk);
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel'] as const) mic.addEventListener(ev, stopTalk);
    mic.addEventListener('contextmenu', (e) => e.preventDefault());

    const err = el('div', 'error');
    const save = el('button', 'primary reject', 'Save as Rejected');
    const cancel = el('button', '', 'Cancel');
    cancel.onclick = () => close(false);
    save.onclick = async () => {
      if (!reasonId) { err.textContent = 'Choose a defect reason.'; return; }
      if (!part.value.trim()) { err.textContent = 'Enter or scan the part number.'; return; }
      save.disabled = true;
      const reason = REASONS.find((r) => r.id === reasonId)!;
      localStorage.setItem(LS_OPERATOR, operator.value.trim());
      localStorage.setItem(LS_STATION, station.value.trim());
      try {
        await addReport({
          createdAt: Date.now(), status: 'Rejected', partNumber: part.value.trim().toUpperCase(), reasonId, reason: reason.en,
          quantity: Math.max(1, Number(qty.value) || 1), station: station.value.trim(), operator: operator.value.trim(),
          module: moduleName, transcript, photo,
        });
        close(true);
      } catch (e) { err.textContent = `Could not save: ${(e as Error).message}`; save.disabled = false; }
    };

    card.append(voiceRow, heard, hint, field('Part number', part), el('div', 'label', 'Defect reason'), chips,
      field('Quantity', qtyRow), field('Station / line', station), field('Operator', operator), err,
      (() => { const r = el('div', 'actions'); r.append(cancel, save); return r; })());
    document.body.append(sheet);

    void scanBarcode(frame).then((code) => { if (code && !part.value) { part.value = code.toUpperCase(); hint.textContent = `Barcode scanned: ${code}. ${hint.textContent}`; } });
  });
}
