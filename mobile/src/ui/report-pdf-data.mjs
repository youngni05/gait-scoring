import { visitSummary } from './data/visit-summary.mjs';

const finite = n => typeof n === 'number' && Number.isFinite(n);
export const reportExamDay = r => r.captureDay || (r.dateBasis === 'analysis_start' ? '' : r.measuredAt);
export const reportAnalysisDay = r => r.analysisStartedAt || r.measuredAt || reportExamDay(r);
export function reportFilename(subject, record) {
  const name = subject.name.trim().replace(/[<>:"/\\|?*\x00-\x1f]/g, '').replace(/[. ]+$/, '') || '대상자';
  const value = reportAnalysisDay(record);
  const day = timestamp(value) === null ? '' : /(?:Z|[+-]\d{2}:\d{2})$/i.test(value)
    ? new Intl.DateTimeFormat('sv-SE', {timeZone: 'Asia/Seoul'}).format(new Date(value)) : value.slice(0, 10);
  return `해피워크_${name}_${day.replaceAll('-', '') || '날짜미확인'}.pdf`;
}

export function reportMeasurements(record) {
  const summary = record.live ? visitSummary(record.live) : null;
  // Legacy symmetry percentages are not step-time differences.
  const gap = summary ? summary.gap.value : record.stepTimeGapSeconds;
  return {
    left: summary?.gdi.left ?? null,
    right: summary?.gdi.right ?? null,
    gdi: summary ? summary.gdi.value : record.gdi,
    cadence: summary ? summary.walking.cadence : record.cadence,
    gap: finite(gap) ? Math.abs(gap) : null,
  };
}

const timestamp = value => {
  const time = Date.parse(value || '');
  return Number.isFinite(time) ? time : null;
};
const moment = r => timestamp(reportAnalysisDay(r)) ?? timestamp(reportExamDay(r));
const complete = r => r.serverState !== 'pending' && r.serverState !== 'failed';

/** Latest completed analysis, regardless of the result previously opened in the UI. */
export function latestReportRecord(subjectId, records) {
  let latest = null;
  for (const record of records) {
    if (record.subjectId !== subjectId || !complete(record)) continue;
    if (!latest || (moment(record) ?? -Infinity) > (moment(latest) ?? -Infinity)) latest = record;
  }
  return latest;
}

/** Oldest first, ending at the selected exam. The API's newest-first order breaks timestamp ties. */
export function reportHistory(subjectId, selected, records) {
  if (selected.subjectId !== subjectId || !complete(selected)) throw Error('선택한 검사 결과를 확인할 수 없습니다.');
  const rows = records ?? [];
  const anchor = rows.findIndex(r => r.id === selected.id && r.subjectId === subjectId);
  const cutoff = moment(selected);
  const selectedTime = timestamp(reportAnalysisDay(selected));
  const seen = new Set([selected.id]);
  const earlier = rows.map((record, index) => ({record, index, time: moment(record)})).filter(({record, index, time}) => {
    if (seen.has(record.id) || record.subjectId !== subjectId || !complete(record)) return false;
    seen.add(record.id);
    if (cutoff === null || time === null) return anchor >= 0 && index > anchor;
    if (time !== cutoff) return time < cutoff;
    const measured = timestamp(reportAnalysisDay(record));
    if (selectedTime !== null && measured !== null && measured !== selectedTime) return measured < selectedTime;
    // Without the selected row, equal date-only values cannot establish which exam came first.
    return anchor >= 0 && index > anchor;
  });
  earlier.sort((a, b) => {
    if (a.time !== null && b.time !== null && a.time !== b.time) return b.time - a.time;
    const at = timestamp(reportAnalysisDay(a.record)), bt = timestamp(reportAnalysisDay(b.record));
    if (at !== null && bt !== null && at !== bt) return bt - at;
    return a.index - b.index;
  });
  return [...earlier.slice(0, 9).reverse().map(r => r.record), selected];
}
