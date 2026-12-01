import { el } from './dom';
import { addReport } from '../core/reports';
import { listen, voiceSupported, type Listener, type VoiceLang } from '../core/voice';
import { dictate, parseSpeech, REASONS, type DictationField } from '../core/voiceParse';

const LS_OPERATOR = 'visionkit.operator';
const LS_STATION = 'visionkit.station';
const LS_LANG = 'visionkit.voiceLang';

export interface Shot {
  /** Full-size photo (about 8 MP) saved with the report. */
  blob: Blob;
  /** Small version for the strips and lists. */
  thumb: Blob;
  /** Frame without overlays, used to look for a barcode. */
  frame: HTMLCanvasElement;
}

/** What the operator typed or said so far, kept while they go back to take more photos. */
export interface Draft { part: string; reasonIds: string[]; qty: string; station: string; operator: string; transcript: string; }

export interface Face { blob: Blob; thumb: Blob; }
interface Options {
  shots: Shot[]; moduleName: string; draft?: Draft;
  /** Switches to the front camera, takes the operator's photo and switches back. Null if it could not be taken. */
  captureOperator?: () => Promise<Face | null>;
}
export interface FormResult { result: 'saved' | 'cancel' | 'more'; shots: Shot[]; draft: Draft; }

async function scanBarcode(frame: HTMLCanvasElement): Promise<string | null> {
  const BD = (window as unknown as { BarcodeDetector?: new () => { detect(i: CanvasImageSource): Promise<{ rawValue: string }[]> } }).BarcodeDetector;
  if (!BD) return null;
  try { return (await new BD().detect(frame))[0]?.rawValue ?? null; } catch { return null; }
}

/** Opens the rejection form. Resolves with how it was closed. */
export function openRejectForm({ shots: initialShots, moduleName, draft, captureOperator }: Options): Promise<FormResult> {
  return new Promise((resolve) => {
    const shots = [...initialShots];
    const sheet = el('div', 'sheet');
    const card = el('div', 'sheetcard');
    sheet.append(card);
    let recording: Listener | null = null;
    const close = (result: FormResult['result']) => {
      recording?.stop(); sheet.remove();
      resolve({ result, shots, draft: { part: part.value, reasonIds: [...reasonIds], qty: qty.value, station: station.value, operator: operator.value, transcript: notes.value } });
    };

    // ----- Photos -----
    const strip = el('div', 'photostrip');
    const photoCount = el('div', 'label');
    const renderPhotos = () => {
      strip.replaceChildren();
      shots.forEach((sh, i) => {
        const w = el('div', 'ph');
        const img = el('img'); const url = URL.createObjectURL(sh.thumb); img.src = url; img.onload = () => URL.revokeObjectURL(url);
        const x = el('button', 'phx', '×'); x.setAttribute('aria-label', `Remove photo ${i + 1}`);
        x.onclick = () => { shots.splice(i, 1); renderPhotos(); };
        w.append(img, x); strip.append(w);
      });
      photoCount.textContent = `Photos (${shots.length})`;
    };
    const addMore = el('button', '', '＋ Add more photos');
    addMore.onclick = () => close('more');
    card.append(el('h2', '', 'Reject part'), photoCount, strip, addMore);

    // ----- Voice -----
    let lang = (localStorage.getItem(LS_LANG) as VoiceLang) || 'hi-IN';
    const voiceRow = el('div', 'voicerow');
    const mic = el('button', 'mic', '🎤 Tap or hold to speak');
    const langBtn = el('button', 'lang', lang === 'hi-IN' ? 'हिंदी' : 'English');
    langBtn.onclick = () => {
      lang = lang === 'hi-IN' ? 'en-IN' : 'hi-IN';
      localStorage.setItem(LS_LANG, lang);
      langBtn.textContent = lang === 'hi-IN' ? 'हिंदी' : 'English';
    };
    voiceRow.append(mic, langBtn);
    const heard = el('div', 'heard');
    const hint = el('div', 'hint', voiceSupported()
      ? 'Say: "part number 4521, scratch and dent, quantity 3, station 5, operator Ramesh". Hindi, English or mixed. Tap a field first to speak into just that field. Speak close to the mic. Voice uses your browser\'s speech service (audio goes to Google/Apple); the photo stays on this device.'
      : 'Voice input is not available in this browser. Fill the form by tapping.');
    if (!voiceSupported()) mic.disabled = true;

    // ----- Fields -----
    const field = (label: string, input: HTMLElement) => { const w = el('label', 'field'); w.append(el('span', '', label), input); return w; };
    /** Wraps a text input with a ✕ button that clears it. */
    const clearable = (input: HTMLInputElement | HTMLTextAreaElement) => {
      const w = el('div', 'inputwrap'); const x = el('button', 'clearbtn', '✕');
      x.type = 'button'; x.setAttribute('aria-label', 'Clear');
      x.onmousedown = (e) => e.preventDefault();
      x.onclick = () => { input.value = ''; input.focus(); };
      w.append(input, x); return w;
    };
    const part = el('input'); part.value = draft?.part ?? ''; part.placeholder = 'Scan, speak or type'; part.autocapitalize = 'characters';
    const station = el('input'); station.value = draft?.station ?? localStorage.getItem(LS_STATION) ?? ''; station.placeholder = 'e.g. Line 2 / Stn 5';
    const operator = el('input'); operator.value = draft?.operator ?? localStorage.getItem(LS_OPERATOR) ?? ''; operator.placeholder = 'Your name';
    const notes = el('textarea'); notes.rows = 3; notes.value = draft?.transcript ?? ''; notes.placeholder = 'Anything else about the defect. Each voice recording is added here.';
    const qty = el('input'); qty.type = 'number'; qty.inputMode = 'numeric'; qty.min = '1'; qty.value = draft?.qty ?? '1';
    const qtyRow = el('div', 'qtyrow');
    const minus = el('button', '', '−'), plus = el('button', '', '+');
    minus.onclick = () => { qty.value = String(Math.max(1, Number(qty.value || 1) - 1)); };
    plus.onclick = () => { qty.value = String(Number(qty.value || 0) + 1); };
    qtyRow.append(minus, qty, plus);

    // Several reasons can apply to one part, so the chips toggle on and off.
    const reasonIds = new Set<string>();
    const chips = el('div', 'chips');
    const chipEls = new Map<string, HTMLButtonElement>();
    const paintChips = () => chipEls.forEach((b, k) => { const on = reasonIds.has(k); b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); });
    const toggleReason = (id: string) => { if (!reasonIds.delete(id)) reasonIds.add(id); paintChips(); };
    const addReasons = (ids: string[]) => { ids.forEach((id) => reasonIds.add(id)); paintChips(); };
    for (const r of REASONS) {
      const b = el('button', 'chip', `${r.en} · ${r.hi}`);
      b.onclick = () => toggleReason(r.id);
      chipEls.set(r.id, b); chips.append(b);
    }

    const apply = (text: string) => {
      const p = parseSpeech(text);
      if (p.partNumber) part.value = p.partNumber;
      if (p.station) station.value = p.station;
      if (p.operator) operator.value = p.operator;
      if (p.quantity) qty.value = String(p.quantity);
      if (p.reasonIds) addReasons(p.reasonIds); // adds to what is already selected
    };

    // Two ways to talk: tap once to start and tap again to stop, or hold the button and release.
    // A press longer than HOLD_MS counts as "hold", so releasing it stops; a short tap keeps listening.
    const HOLD_MS = 600, MAX_MS = 25000;
    let pressedAt = 0, stoppedByThisPress = false, maxTimer = 0;
    const idleLabel = '🎤 Tap or hold to speak';
    mic.textContent = idleLabel;
    const stopTalk = () => recording?.stop();
    const appendNote = (text: string) => { notes.value = notes.value ? `${notes.value}\n${text}` : text; };
    // Which field was selected when the mic was pressed: speech then goes into that field only.
    const targets = new Map<Element, { name: string; field: DictationField | 'notes' }>([
      [part, { name: 'Part number', field: 'part' }], [station, { name: 'Station', field: 'station' }],
      [operator, { name: 'Operator', field: 'operator' }], [qty, { name: 'Quantity', field: 'qty' }], [notes, { name: 'Notes', field: 'notes' }],
    ]);
    const putInto = (t: { field: DictationField | 'notes' }, text: string) => {
      if (t.field === 'notes') { appendNote(text); return; }
      const v = dictate(t.field, text);
      if (!v) return;
      if (t.field === 'qty') qty.value = v;                                   // a number: replace
      else if (t.field === 'part') part.value += v;                           // add to what is there
      else { const el2 = t.field === 'station' ? station : operator; el2.value = el2.value ? `${el2.value} ${v}` : v; }
    };
    const startTalk = () => {
      let spoken = '';
      const target = targets.get(document.activeElement as Element) ?? null; // read before the tap moves focus
      mic.classList.add('live'); mic.textContent = '🎙 Listening… tap to stop';
      heard.textContent = target ? `Speaking into: ${target.name}` : '';
      recording = listen(lang, {
        onText: (t) => { spoken = t; heard.textContent = `Heard${target ? ` (into ${target.name})` : ''}: ${t}`; },
        onError: (m) => { heard.textContent = m; },
        onEnd: () => {
          clearTimeout(maxTimer);
          // Apply exactly once, when the recording ends. Earlier text is never replaced.
          if (spoken) { if (target) putInto(target, spoken); else { apply(spoken); appendNote(spoken); } }
          recording = null; mic.classList.remove('live'); mic.textContent = idleLabel;
        },
      });
      maxTimer = window.setTimeout(stopTalk, MAX_MS); // never get stuck listening
    };
    mic.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      pressedAt = Date.now();
      if (recording) { stoppedByThisPress = true; stopTalk(); } else { stoppedByThisPress = false; startTalk(); }
    });
    const release = () => {
      if (stoppedByThisPress) { stoppedByThisPress = false; return; }
      if (recording && Date.now() - pressedAt > HOLD_MS) stopTalk();
    };
    mic.addEventListener('pointerup', release);
    mic.addEventListener('pointercancel', release);
    mic.addEventListener('contextmenu', (e) => e.preventDefault());

    const err = el('div', 'error');
    const save = el('button', 'primary reject', 'Save as Rejected');
    const cancel = el('button', '', 'Cancel');
    cancel.onclick = () => close('cancel');
    save.onclick = async () => {
      if (!shots.length) { err.textContent = 'Add at least one photo.'; return; }
      if (!reasonIds.size) { err.textContent = 'Choose at least one defect reason.'; return; }
      if (!part.value.trim()) { err.textContent = 'Enter or scan the part number.'; return; }
      err.textContent = '';
      save.disabled = true;
      recording?.stop();
      // Operator photo with the front camera (the app switches cameras and back).
      let face: Face | null = null;
      if (captureOperator) {
        face = await captureOperator();
        if (!face && !confirm('The operator photo could not be taken (front camera unavailable or blocked). Save the rejection without it?')) {
          save.disabled = false; return;
        }
      }
      const picked = REASONS.filter((r) => reasonIds.has(r.id)); // in list order
      localStorage.setItem(LS_OPERATOR, operator.value.trim());
      localStorage.setItem(LS_STATION, station.value.trim());
      try {
        await addReport({
          createdAt: Date.now(), status: 'Rejected', partNumber: part.value.trim().toUpperCase(), reasonIds: picked.map((r) => r.id), reasons: picked.map((r) => r.en), reason: picked.map((r) => r.en).join(', '),
          quantity: Math.max(1, Number(qty.value) || 1), station: station.value.trim(), operator: operator.value.trim(),
          module: moduleName, transcript: notes.value.trim(), photos: shots.map((x) => x.blob), thumbs: shots.map((x) => x.thumb),
          ...(face ? { operatorPhoto: face.blob, operatorThumb: face.thumb } : {}),
        });
        void navigator.storage?.persist?.(); // ask the browser not to evict saved reports
        close('saved');
      } catch (e) { err.textContent = `Could not save: ${(e as Error).message}`; save.disabled = false; }
    };

    card.append(voiceRow, heard, hint, field('Part number', clearable(part)), el('div', 'label', 'Defect reasons (select all that apply)'), chips,
      field('Quantity', qtyRow), field('Station / line', clearable(station)), field('Operator', clearable(operator)), field('Notes', notes),
      ...(captureOperator ? [el('div', 'hint', 'When you save, the front camera takes a photo of the operator for the record. It is stored on this device with the report.')] : []), err,
      (() => { const r = el('div', 'actions'); r.append(cancel, save); return r; })());
    document.body.append(sheet);
    renderPhotos();
    if (draft?.reasonIds?.length) addReasons(draft.reasonIds);

    // Look for a barcode in the photos (only where the browser supports it) if the part number is still empty.
    void (async () => {
      for (const sh of shots) {
        if (part.value) return;
        const code = await scanBarcode(sh.frame);
        if (code && !part.value) { part.value = code.toUpperCase(); hint.textContent = `Barcode scanned: ${code}. ${hint.textContent}`; return; }
      }
    })();
  });
}
