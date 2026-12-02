import { el, download } from './dom';
import { deleteFlag, flagPhotoName, flagsToCsv, listFlags, type SwitchFlag } from '../core/switchFlags';
export async function flagsScreen(show: (...n: Node[]) => void, back: () => void) {
  const root = el('div', 'landing');
  const top = el('div', 'toprow');
  const bBack = el('button', '', '‹ Back'); bBack.onclick = back;
  top.append(bBack);
  root.append(top, el('h1', '', 'Flagged parts'));
  const list = await listFlags();
  if (!list.length) {
    root.append(el('p', 'sub', 'Nothing flagged yet. In Switch parts or Light, a photo is taken automatically when a part looks different from the good ones.'));
    show(root); return;
  }
  const bCsv = el('button', 'primary', `⬇ Export CSV (${list.length})`);
  bCsv.onclick = () => download(flagsToCsv(list), `visionkit-flagged-parts-${new Date().toISOString().slice(0, 10)}.csv`);
  root.append(el('p', 'sub', 'Saved on this device only.'), bCsv);
  const wrap = el('div', 'reportlist');
  for (const f of list) wrap.append(row(f, () => flagsScreen(show, back)));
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
