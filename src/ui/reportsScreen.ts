import { el, download } from './dom';
import { deleteReport, listReports, operatorPhotoName, photoNames, reportsToCsv, type Report } from '../core/reports';

export async function reportsScreen(show: (...n: Node[]) => void, back: () => void) {
  const root = el('div', 'landing');
  const top = el('div', 'toprow');
  const bBack = el('button', '', '‹ Back'); bBack.onclick = back;
  top.append(bBack);
  root.append(top, el('h1', '', 'Object Rejection'));
  const reports = await listReports();
  if (!reports.length) {
    root.append(el('p', 'sub', 'No rejected parts yet. Use "Reject part" on the camera screen.'));
    show(root); return;
  }
  const bCsv = el('button', 'primary', `⬇ Export CSV (${reports.length})`);
  bCsv.onclick = () => download(reportsToCsv(reports), `visionkit-rejections-${new Date().toISOString().slice(0, 10)}.csv`);
  root.append(el('p', 'sub', 'Saved on this device only. Export to share or import into your system.'), bCsv);
  const list = el('div', 'reportlist');
  for (const r of reports) list.append(row(r, () => reportsScreen(show, back)));
  root.append(list);
  show(root);
}

function lightbox(blob: Blob) {
  const box = el('div', 'lightbox');
  const img = el('img'); const url = URL.createObjectURL(blob); img.src = url;
  box.append(img);
  box.onclick = () => { URL.revokeObjectURL(url); box.remove(); };
  document.body.append(box);
}

function row(r: Report, refresh: () => void): HTMLElement {
  const card = el('div', 'report');
  const info = el('div', 'rinfo');
  info.append(
    el('div', 'rtitle', `${r.partNumber} · ${r.reasons.join(', ')} · ×${r.quantity}`),
    el('div', 'meta', `${new Date(r.createdAt).toLocaleString()} · ${r.status} · ${r.photos.length} photo${r.photos.length === 1 ? '' : 's'}`),
    el('div', 'meta', [r.station && `Station: ${r.station}`, r.operator && `Operator: ${r.operator}`].filter(Boolean).join(' · ')),
  );
  if (r.transcript) info.append(el('div', 'meta', `Notes: ${r.transcript}`));
  // Thumbnails of every photo; tap one to view it full size.
  // Small thumbnails are shown (older reports have none, so they fall back to the full photo); tapping opens the full photo.
  const thumbs = el('div', 'rthumbs');
  r.photos.forEach((full, i) => {
    const img = el('img'); const small = r.thumbs?.[i] ?? full;
    const url = URL.createObjectURL(small); img.src = url; img.onload = () => URL.revokeObjectURL(url);
    img.onclick = () => lightbox(full);
    thumbs.append(img);
  });
  if (r.operatorPhoto) {
    const face = el('img', 'faceimg'); const small = r.operatorThumb ?? r.operatorPhoto;
    const url = URL.createObjectURL(small); face.src = url; face.onload = () => URL.revokeObjectURL(url);
    face.title = 'Operator photo'; face.onclick = () => lightbox(r.operatorPhoto!);
    thumbs.append(face);
  }
  const actions = el('div', 'ractions');
  const bPhoto = el('button', '', `⬇ Photos (${r.photos.length + (r.operatorPhoto ? 1 : 0)})`);
  bPhoto.onclick = async () => {
    const names = photoNames(r);
    for (let i = 0; i < r.photos.length; i++) { download(r.photos[i], names[i]); await new Promise((res) => setTimeout(res, 300)); }
    if (r.operatorPhoto) download(r.operatorPhoto, operatorPhotoName(r));
  };
  const bDel = el('button', '', '🗑 Delete');
  bDel.onclick = async () => { if (confirm('Delete this report?')) { await deleteReport(r.id!); refresh(); } };
  actions.append(bPhoto, bDel);
  info.append(thumbs, actions);
  card.append(info);
  return card;
}
