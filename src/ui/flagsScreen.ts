import { el, download } from './dom';
import { deleteFlag, flagPhotoName, flagsToCsv, listFlags, type SwitchFlag } from '../core/switchFlags';
/** Which module a flag came from. Flags saved before Light existed have no module and are all switch parts. */
const TABS = [
  { id: 'switch', label: 'Switch Rejection', module: 'Switch parts', file: 'switch-rejections', empty: 'No switch parts flagged yet. In Switch parts, a photo is taken automatically when a part looks different from the good ones.' },
  { id: 'light', label: 'Light Rejection', module: 'Light', file: 'light-rejections', empty: 'No lamps flagged yet. In Light, a photo is taken automatically when a washer, grey cap or white pin is missing.' },
] as const;
type TabId = (typeof TABS)[number]['id'];
export async function flagsScreen(show: (...n: Node[]) => void, back: () => void, tabId: TabId = 'switch') {
  const root = el('div', 'landing');
  const top = el('div', 'toprow');
  const bBack = el('button', '', '‹ Back'); bBack.onclick = back;
  top.append(bBack);
  root.append(top, el('h1', '', 'Flagged parts'));
  const all = await listFlags();
  const tab = TABS.find((t) => t.id === tabId) ?? TABS[0];
  const tabs = el('div', 'tabs');
  for (const t of TABS) {
    const n = all.filter((f) => (f.module ?? 'Switch parts') === t.module).length;
    const b = el('button', t.id === tab.id ? 'tab active' : 'tab', `${t.label} (${n})`);
    b.setAttribute('aria-pressed', String(t.id === tab.id));
    b.onclick = () => void flagsScreen(show, back, t.id);
    tabs.append(b);
  }
  root.append(tabs);
  const list = all.filter((f) => (f.module ?? 'Switch parts') === tab.module);
  if (!list.length) { root.append(el('p', 'sub', tab.empty)); show(root); return; }
  const bCsv = el('button', 'primary', `⬇ Export CSV (${list.length})`);
  bCsv.onclick = () => download(flagsToCsv(list), `visionkit-${tab.file}-${new Date().toISOString().slice(0, 10)}.csv`);
  root.append(el('p', 'sub', 'Saved on this device only.'), bCsv);
  const wrap = el('div', 'reportlist');
  for (const f of list) wrap.append(row(f, () => flagsScreen(show, back, tab.id)));
  root.append(wrap);
  show(root);
}
function row(f: SwitchFlag, refresh: () => void): HTMLElement {
  const card = el('div', 'report');
  const img = el('img', 'rthumb');
  const url = URL.createObjectURL(f.thumb); img.src = url; img.onload = () => URL.revokeObjectURL(url);
  img.onclick = () => {
    const box = el('div', 'lightbox'); const big = el('img'); const u = URL.createObjectURL(f.photo); big.src = u; box.append(big);
    box.onclick = () => { URL.revokeObjectURL(u); box.remove(); };
    document.body.append(box);
  };
  const info = el('div', 'rinfo');
  info.append(
    el('div', 'rtitle', `Bad part · ${f.module ?? 'Switch parts'}`),
    el('div', 'meta', new Date(f.createdAt).toLocaleString()),
    el('div', 'meta', `${f.reason ? `Missing: ${f.reason}` : `Score ${f.score?.toFixed(2)} (limit ${f.threshold?.toFixed(2)})`} · ${f.width}×${f.height}`),
  );
  const actions = el('div', 'ractions');
  const bPhoto = el('button', '', '⬇ Photo'); bPhoto.onclick = () => download(f.photo, flagPhotoName(f));
  const bClean = el('button', '', '⬇ Plain'); bClean.onclick = () => download(f.clean, flagPhotoName(f, true));
  const bDel = el('button', '', '🗑 Delete');
  bDel.onclick = async () => { if (confirm('Delete this flagged part?')) { await deleteFlag(f.id!); refresh(); } };
  actions.append(bPhoto, bClean, bDel);
  info.append(actions);
  card.append(img, info);
  return card;
}
