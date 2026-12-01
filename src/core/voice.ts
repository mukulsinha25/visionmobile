/**
 * Push-to-talk speech input using the browser's built-in speech recognition
 * (Chrome/Android: Google, Safari/iOS: Apple). The audio is processed by that service, so it needs internet.
 */
export type VoiceLang = 'hi-IN' | 'en-IN';

interface SRResult { isFinal: boolean; 0: { transcript: string }; }
interface SREvent { results: ArrayLike<SRResult>; }
interface SRInstance {
  lang: string; interimResults: boolean; continuous: boolean; maxAlternatives: number;
  onresult: ((e: SREvent) => void) | null; onerror: ((e: { error: string }) => void) | null; onend: (() => void) | null;
  start(): void; stop(): void; abort(): void;
}
type SRCtor = new () => SRInstance;

const Ctor = (): SRCtor | undefined => {
  const w = window as unknown as { SpeechRecognition?: SRCtor; webkitSpeechRecognition?: SRCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition;
};

export const voiceSupported = () => !!Ctor();

const ERRORS: Record<string, string> = {
  'not-allowed': 'Microphone permission was denied. Allow the microphone in your browser settings.',
  'service-not-allowed': 'Speech recognition is turned off on this device (on iPhone, enable Siri & Dictation).',
  'no-speech': 'No speech heard. Hold the button, speak close to the microphone, then release.',
  'audio-capture': 'No microphone found.',
  network: 'Speech recognition needs an internet connection.',
  aborted: '',
};

export interface Listener { stop(): void; }

export function listen(lang: VoiceLang, cb: {
  onText(text: string, final: boolean): void; onError(msg: string): void; onEnd(): void;
}): Listener {
  const C = Ctor();
  if (!C) { cb.onError('Voice input is not supported in this browser.'); cb.onEnd(); return { stop() {} }; }
  const rec = new C();
  rec.lang = lang;
  rec.interimResults = true;
  rec.continuous = true; // keep listening while the button is held, even through pauses
  rec.maxAlternatives = 1;
  rec.onresult = (e) => {
    let text = '', final = true;
    for (let i = 0; i < e.results.length; i++) { text += e.results[i][0].transcript + ' '; if (!e.results[i].isFinal) final = false; }
    cb.onText(text.trim(), final);
  };
  rec.onerror = (e) => { const m = ERRORS[e.error] ?? `Voice error: ${e.error}`; if (m) cb.onError(m); };
  rec.onend = () => cb.onEnd();
  try { rec.start(); } catch { cb.onEnd(); }
  return { stop: () => { try { rec.stop(); } catch { /* already stopped */ } } };
}
