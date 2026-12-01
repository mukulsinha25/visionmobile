import { el, download } from './dom';
import { deleteReport, listReports, photoName, reportsToCsv, type Report } from '../core/reports';

export async function reportsScreen(show: (...n: Node[]) => void, back: () => void) {
  const root = el('div', 'landing');
  const top = el('div', 'toprow');
  const bBack = el('button', '', '‹ Back'); bBack.onclick = back;
  top.append(bBack);
  root.append(top, el('h1', '', 'Rejected parts'));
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

function row(r: Report, refresh: () => void): HTMLElement {
  const card = el('div', 'report');
  const img = el('img', 'rthumb');
  const url = URL.createObjectURL(r.photo); img.src = url; img.onload = () => URL.revokeObjectURL(url);
  const info = el('div', 'rinfo');
  info.append(
    el('div', 'rtitle', `${r.partNumber} · ${r.reason} · ×${r.quantity}`),
    el('div', 'meta', `${new Date(r.createdAt).toLocaleString()} · ${r.status}`),
    el('div', 'meta', [r.station && `Station: ${r.station}`, r.operator && `Operator: ${r.operator}`].filter(Boolean).join(' · ')),
  );
  if (r.transcript) info.append(el('div', 'meta', `Voice: ${r.transcript}`));
  const actions = el('div', 'ractions');
  const bPhoto = el('button', '', '⬇ Photo'); bPhoto.onclick = () => download(r.photo, photoName(r));
  const bDel = el('button', '', '🗑 Delete');
  bDel.onclick = async () => { if (confirm('Delete this report?')) { await deleteReport(r.id!); refresh(); } };
  actions.append(bPhoto, bDel);
  info.append(actions);
  card.append(img, info);
  return card;
}
