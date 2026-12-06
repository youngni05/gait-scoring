import reportLogo from '../../brand/happywalk-icon.svg?inline';
import { displayDay, fmtDate, type Subject, type ResultRecord } from './data/mock';
import { reportAnalysisDay, reportExamDay as examDay, reportHistory, reportMeasurements as measurements } from './report-pdf-data.mjs';
export { reportFilename } from './report-pdf-data.mjs';

const finite = (n: unknown): n is number => typeof n === 'number' && Number.isFinite(n);
const number = (n: unknown, digits = 1) => finite(n) ? n.toFixed(digits) : '—';

let reportFont: Promise<FontFace> | undefined;
async function loadReportFont() {
  if (!reportFont) {
    const base = new URL(import.meta.env.BASE_URL, document.baseURI);
    const url = new URL('fonts/wanted-sans/WantedSansVariable.woff2', base);
    // A failed CSS FontFace cannot be loaded again. A fresh report face lets the
    // download retry recover after a transient network failure without reloading.
    reportFont = new FontFace('HappyWalk Report', `url("${url.href}")`, {weight: '100 900'}).load()
      .then(face => { document.fonts.add(face); return face; })
      .catch(error => { reportFont = undefined; throw error; });
  }
  await reportFont;
}

// A single portrait page in the reference design’s proportions with a JPEG image XObject. Offsets are PDF byte offsets.
async function pdfPage(canvas: HTMLCanvasElement) {
  const jpg = await new Promise<Blob>((resolve,reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(Error('JPEG encoding failed')), 'image/jpeg', 0.95));
  const parts: BlobPart[] = [];
  const offsets = [0];
  let length = 0;
  function append(value: string | Blob) {
    parts.push(value);
    length += typeof value === 'string' ? value.length : value.size; // PDF syntax below is ASCII
  }
  function object(id: number, body: string) {
    offsets[id] = length;
    append(id + ' 0 obj\n' + body + '\nendobj\n');
  }
  append('%PDF-1.4\n');
  object(1,'<< /Type /Catalog /Pages 2 0 R >>');
  object(2,'<< /Type /Pages /Kids [3 0 R] /Count 1 >>');
  object(3,'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 930.38] /Resources << /XObject << /Im 4 0 R >> >> /Contents 5 0 R >>');
  offsets[4] = length;
  append('4 0 obj\n<< /Type /XObject /Subtype /Image /Width ' + canvas.width + ' /Height ' + canvas.height +
    ' /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ' + jpg.size + ' >>\nstream\n');
  append(jpg);
  append('\nendstream\nendobj\n');
  const draw = 'q 595.28 0 0 930.38 0 0 cm /Im Do Q\n';
  object(5,'<< /Length ' + draw.length + ' >>\nstream\n' + draw + 'endstream');
  const start = length;
  append('xref\n0 6\n0000000000 65535 f \n');
  offsets.slice(1).forEach(offset => append(String(offset).padStart(10,'0') + ' 00000 n \n'));
  append('trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n' + start + '\n%%EOF\n');
  return new Blob(parts, {type:'application/pdf'});
}


export async function createReportPdf(subject: Subject, record: ResultRecord, records: ResultRecord[] | null) {
  const history = reportHistory(subject.id, record, records);
  // Rasterize with the app's bundled Korean font, then embed the image in the PDF.
  // PDF viewers do not need Korean fonts installed and no remote font service is used.
  await loadReportFont();
  const canvas = document.createElement('canvas');
  canvas.width = 1588;
  canvas.height = 2482;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw Error('Canvas unavailable');
  ctx.scale(2, 2);
  const ink = '#111827', muted = '#6b7280', blue = '#2563eb', green = '#10b981', purple = '#a855f7';
  function box(x: number, y: number, w: number, h: number, color: string, border = false) {
    ctx!.beginPath();
    ctx!.roundRect(x, y, w, h, 8);
    ctx!.fillStyle = color;
    ctx!.fill();
    if (border) { ctx!.strokeStyle = '#e5e7eb'; ctx!.stroke(); }
  }
  function label(value: string, x: number, y: number, size = 16, bold = false, color = ink, width = 700) {
    ctx!.font = (bold ? '700 ' : '400 ') + size + 'px "HappyWalk Report", sans-serif';
    ctx!.fillStyle = color;
    ctx!.fillText(value, x, y, width);
  }
  const day = examDay(record);
  const rows = history.map(r => ({date: reportAnalysisDay(r), ...measurements(r)}));
  const now = rows[rows.length - 1]!;
  ctx.fillStyle = '#fff';
  ctx.fillRect(0, 0, 794, 1241);
  box(18, 12, 758, 1212, '#fff', true);
  box(19, 13, 756, 53, '#f9fafb');
  const logo = new Image();
  logo.src = reportLogo;
  try {
    await logo.decode();
    ctx.drawImage(logo, 39, 24, 30, 30);
  } catch { /* Keep the wordmark visible if image decoding fails. */ }
  ctx.fillStyle = blue;
  for (const top of [85, 238, 391]) ctx.fillRect(32, top, 3, 20);
  label('해피워크', 78, 50, 21, true);
  label('REPORT ID  ' + record.id, 410, 49, 14, false, muted, 334);
  label('대상자 정보', 42, 103, 22, true);
  box(32, 115, 730, 105, '#f9fafb');
  const fields = [
    ['이름', subject.name], ['성별', subject.sex ?? '미확인'], ['생년월일', subject.birth || '미확인'],
    [record.dateBasis === 'analysis_start' ? '분석 시작일 기준 나이' : '촬영 당시 나이', finite(record.ageAtCapture) ? '만 '+record.ageAtCapture+'세' : '미확인'],
    ['신장', finite(record.heightAtCapture) ? record.heightAtCapture+' cm' : '미확인'], ['검사일자', fmtDate(day)]
  ];
  fields.forEach(([key, value], i) => {
    const x = 48 + i % 3 * 242, y = 134 + Math.floor(i / 3) * 49;
    label(key!, x, y, 13, false, muted);
    label(value!, x, y+23, 17, true, ink, 219);
  });
  label('종합 지표 요약', 42, 256, 22, true);
  const bilateral = finite(now.left) || finite(now.right);
  const cards = [
    ['GDI 점수', bilateral ? '좌 '+number(now.left)+'  /  우 '+number(now.right) : number(now.gdi), '예측 GDI · 점', blue],
    ['분당 걸음 수', number(now.cadence, 0), '걸음/분', green],
    ['좌우 걸음 시간 차이', finite(now.gap) ? number(now.gap, 2)+'초' : '—',
      finite(now.gap) ? '시간 차이의 크기 · 초' : '미산출', purple]
  ];
  cards.forEach(([title, value, unit, color], i) => {
    const x = 32+i*247;
    box(x, 270, 236, 98, '#fff', true);
    ctx.fillStyle = ['#eff6ff', '#ecfdf5', '#faf5ff'][i]!;
    ctx.beginPath(); ctx.arc(x+212, 291, 15, 0, Math.PI*2); ctx.fill();
    label(['◕','●','↔'][i]!, x+205, 297, 16, true, color, 17);
    label(title!, x+15, 295, 16, true);
    label(value!, x+15, 332, 27, true, ink, 205);
    label(unit!, x+15, 355, 13, false, muted);
  });
  label('검사 결과 변화 추이', 42, 409, 22, true);
  box(455, 384, 307, 31, '#f3f4f6');
  label(records ? '최근 검사 '+rows.length+'회' : '이전 기록 조회 실패 · 이번 검사만 표시', 465, 406, 14, false, muted, 280);
  type Metric = 'left' | 'right' | 'gdi' | 'cadence' | 'gap';
  function chart(title: string, top: number, keys: Metric[], colors: string[], legend: string) {
    box(32, top, 730, 239, '#fff', true);
    ctx!.fillStyle = colors[0]!;
    ctx!.beginPath(); ctx!.arc(52, top+20, 5, 0, Math.PI*2); ctx!.fill();
    label(title, 65, top+26, 17, true);
    label(legend, 550, top+26, 13, false, muted, 194);
    const values = rows.flatMap(row => keys.map(k => row[k]).filter(finite));
    if (!values.length) {
      label('표시할 측정값이 없습니다.', 280, top+130, 17, false, muted);
      return;
    }
    const step = keys.includes('gap') ? 0.01 : 1;
    const lo = Math.max(0, (Math.floor(Math.min(...values)/step)-1)*step);
    const hi = (Math.ceil(Math.max(...values)/step)+1)*step;
    const x = (i: number) => rows.length === 1 ? 409 : 92+637*i/(rows.length-1);
    const y = (v: number) => top+188-131*(v-lo)/(hi-lo);
    ctx!.fillStyle='#f4f7fa';
    rows.forEach((_,i) => ctx!.fillRect(x(i), top+57, 1, 132));
    for (const v of [lo, (lo+hi)/2, hi]) {
      label(String(Number(v.toFixed(step === 1 ? 1 : 3))), 47, y(v)+4, 12, false, muted, 40);
      ctx!.fillStyle='#f4f7fa'; ctx!.fillRect(91,y(v),639,1);
    }
    keys.forEach((key,j) => {
      ctx!.strokeStyle = colors[j]!; ctx!.lineWidth = 2;
      ctx!.beginPath();
      let connected = false;
      rows.forEach((row,i) => {
        const v = row[key];
        if (finite(v)) {
          if (connected) ctx!.lineTo(x(i),y(v)); else ctx!.moveTo(x(i),y(v));
        }
        connected = finite(v);
      });
      ctx!.stroke(); ctx!.lineWidth = 1;
      rows.forEach((row,i) => {
        const v = row[key];
        if (!finite(v)) return;
        ctx!.beginPath(); ctx!.arc(x(i),y(v),3,0,Math.PI*2);
        ctx!.fillStyle=colors[j]!; ctx!.fill();
      });
    });
    rows.forEach((row,i) => label(row.date ? displayDay(row.date).slice(2).replaceAll('-','.') : '일자 미확인',
      x(i)-23,top+218,12,false,muted,54));
  }
  const hasSides = rows.some(r => finite(r.left) || finite(r.right));
  chart('GDI 점수 변화', 423, hasSides ? ['left','right'] : ['gdi'], [blue,'#ef4444'], hasSides ? '파랑  좌측   /   빨강  우측' : '종합 GDI');
  chart('분당 걸음 수 변화', 675, ['cadence'], [green], '걸음/분');
  chart('좌우 걸음 시간 차이 변화', 927, ['gap'], [purple], '시간 차이의 크기 (초)');
  box(19, 1180, 756, 43, '#1f2937');
  label('해피워크   |   보행 분석 보고서', 49, 1207, 13, false, '#9ca3af');
  label('1 / 1', 709, 1207, 13, false, '#9ca3af');
  return pdfPage(canvas);
}
