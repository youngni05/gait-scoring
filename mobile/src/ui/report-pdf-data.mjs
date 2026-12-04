import { visitSummary } from './data/visit-summary.mjs';

const finite = n => typeof n === 'number' && Number.isFinite(n);
export const reportFilename = () => '보행 검사 결과 보고서.pdf';
export const reportExamDay = r => r.captureDay || (r.dateBasis === 'analysis_start' ? '' : r.measuredAt);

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
const moment = r => timestamp(reportExamDay(r)) ?? timestamp(r.measuredAt);
const complete = r => r.serverState !== 'pending' && r.serverState !== 'failed';

/** Oldest first, ending at the selected exam. The API's newest-first order breaks timestamp ties. */
export function reportHistory(subjectId, selected, records) {
  if (selected.subjectId !== subjectId || !complete(selected)) throw Error('선택한 검사 결과를 확인할 수 없습니다.');
  const rows = records ?? [];
  const anchor = rows.findIndex(r => r.id === selected.id && r.subjectId === subjectId);
  const cutoff = moment(selected);
  const selectedTime = timestamp(selected.measuredAt);
  const seen = new Set([selected.id]);
  const earlier = rows.map((record, index) => ({record, index, time: moment(record)})).filter(({record, index, time}) => {
    if (seen.has(record.id) || record.subjectId !== subjectId || !complete(record)) return false;
    seen.add(record.id);
    if (cutoff === null || time === null) return anchor >= 0 && index > anchor;
    if (time !== cutoff) return time < cutoff;
    const measured = timestamp(record.measuredAt);
    if (selectedTime !== null && measured !== null && measured !== selectedTime) return measured < selectedTime;
    // Without the selected row, equal date-only values cannot establish which exam came first.
    return anchor >= 0 && index > anchor;
  });
  earlier.sort((a, b) => {
    if (a.time !== null && b.time !== null && a.time !== b.time) return b.time - a.time;
    const at = timestamp(a.record.measuredAt), bt = timestamp(b.record.measuredAt);
    if (at !== null && bt !== null && at !== bt) return bt - at;
    return a.index - b.index;
  });
  return [...earlier.slice(0, 9).reverse().map(r => r.record), selected];
}
