import { el, download } from './dom';
import { deleteViolation, listViolations, violationPhotoName, violationsToCsv, type Violation } from '../core/violations';

const CLARITY: Record<Violation['faceClarity'], string> = {
  clear: 'Face clear',
  zoomed: 'Zoomed on face',
  unclear: 'Face not clear',
};

export async function violationsScreen(show: (...n: Node[]) => void, back: () => void) {
  const root = el('div', 'landing');
  const top = el('div', 'toprow');
  const bBack = el('button', '', '‹ Back'); bBack.onclick = back;
  top.append(bBack);
  root.append(top, el('h1', '', 'PPE violations'));
  const list = await listViolations();
  if (!list.length) {
    root.append(el('p', 'sub', 'No violations yet. In PPE Compliance, a photo is taken automatically when someone is missing required PPE.'));
    show(root); return;
  }
  const bCsv = el('button', 'primary', `⬇ Export CSV (${list.length})`);
  bCsv.onclick = () => download(violationsToCsv(list), `visionkit-ppe-violations-${new Date().toISOString().slice(0, 10)}.csv`);
  root.append(el('p', 'sub', 'Saved on this device only.'), bCsv);
  const wrap = el('div', 'reportlist');
  for (const v of list) wrap.append(row(v, () => violationsScreen(show, back)));
  root.append(wrap);
  show(root);
}

function row(v: Violation, refresh: () => void): HTMLElement {
  const card = el('div', 'report');
  const img = el('img', 'rthumb');
  const url = URL.createObjectURL(v.thumb); img.src = url; img.onload = () => URL.revokeObjectURL(url);
  img.onclick = () => {
    const box = el('div', 'lightbox'); const big = el('img'); const u = URL.createObjectURL(v.photo); big.src = u; box.append(big);
    box.onclick = () => { URL.revokeObjectURL(u); box.remove(); };
    document.body.append(box);
  };
  const info = el('div', 'rinfo');
  info.append(
    el('div', 'rtitle', `Missing: ${v.missing.join(', ')}`),
    el('div', 'meta', `${new Date(v.createdAt).toLocaleString()} · ${CLARITY[v.faceClarity]}`),
    el('div', 'meta', `Required: ${v.required.join(', ')} · ${v.width}×${v.height}`),
  );
  const actions = el('div', 'ractions');
  const bPhoto = el('button', '', '⬇ Photo'); bPhoto.onclick = () => download(v.photo, violationPhotoName(v));
  const bDel = el('button', '', '🗑 Delete');
  bDel.onclick = async () => { if (confirm('Delete this violation?')) { await deleteViolation(v.id!); refresh(); } };
  actions.append(bPhoto, bDel);
  info.append(actions);
  card.append(img, info);
  return card;
}
