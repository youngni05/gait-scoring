import assert from 'node:assert/strict';
import test from 'node:test';
import { latestReportRecord, reportAnalysisDay, reportExamDay, reportFilename, reportHistory, reportMeasurements } from '../mobile/src/ui/report-pdf-data.mjs';

const record = (id, day, extra = {}) => ({
  id, subjectId: 'person', measuredAt: day, captureDay: day.slice(0, 10), serverState: 'ready',
  gdi: null, cadence: null, symmetry: null, ...extra,
});
const ids = rows => rows.map(r => r.id);

test('다운로드 파일명은 해피워크_대상자이름_최신분석일.pdf', () => {
  assert.equal(reportFilename({name:'김영은'}, record('a', '2026-12-04')), '해피워크_김영은_20261204.pdf');
});

test('파일명은 촬영일 대신 한국 날짜의 분석일을 쓰고 파일명 금지 문자를 제거', () => {
  const r = record('a', '2026-11-01', {analysisStartedAt:'2026-12-03T15:30:00Z'});
  assert.equal(reportAnalysisDay(r), '2026-12-03T15:30:00Z');
  assert.equal(reportFilename({name:' 김/영:은? '}, r), '해피워크_김영은_20261204.pdf');
  assert.equal(reportFilename({name:'김영은'}, record('a', '')), '해피워크_김영은_날짜미확인.pdf');
});

test('이전에 열었던 검사와 무관하게 최신 완료 분석을 포함한 최대 10회 선택', () => {
  const rows = Array.from({length: 24}, (_, i) => record(String(24-i), `2026-11-${String(24-i).padStart(2, '0')}`));
  const latest = latestReportRecord('person', rows);
  assert.equal(latest.id, '24');
  assert.deepEqual(ids(reportHistory('person', latest, rows)), ['15','16','17','18','19','20','21','22','23','24']);
});

test('촬영일 순서와 달라도 최신 분석일로 선택하며 미완료·다른 대상자는 제외', () => {
  const rows = [record('pending','2026-12-05',{serverState:'pending'}),
    record('failed','2026-12-05',{serverState:'failed'}), record('other','2026-12-05',{subjectId:'other'}),
    record('older','2026-12-03',{analysisStartedAt:'2026-12-03T00:00:00+09:00'}),
    record('latest','2026-11-01',{analysisStartedAt:'2026-12-04T00:00:00+09:00'})];
  const latest = latestReportRecord('person', rows);
  assert.equal(latest.id, 'latest');
  assert.deepEqual(ids(reportHistory('person', latest, rows)), ['older','latest']);
  assert.equal(latestReportRecord('person', []), null);
  assert.equal(latestReportRecord('person', rows.slice(0,3)), null);
});
test('촬영일을 모르는 예전 기록에 분석 시작일을 촬영일로 쓰지 않음', () => {
  assert.equal(reportExamDay(record('a', '2026-11-01', {captureDay: null, dateBasis: 'analysis_start'})), '');
  assert.equal(reportExamDay(record('a', '2026-11-01', {captureDay: '2026-10-01'})), '2026-10-01');
});
test('검사 1회와 이력 조회 실패는 선택한 실제 기록만 포함', () => {
  const a = record('a', '2026-11-01');
  for (const rows of [[a], [], null]) assert.deepEqual(reportHistory('person', a, rows), [a]);
});
test('10회 미만이면 실제 개수만 표시하고 선택한 검사 이후는 제외', () => {
  const rows = [5, 4, 3, 2, 1].map(n => record(String(n), `2026-11-0${n}`));
  assert.deepEqual(ids(reportHistory('person', rows[2], rows)), ['1', '2', '3']);
  assert.deepEqual(ids(rows), ['5', '4', '3', '2', '1']);
});
test('오래된 검사 선택 시에도 그 시점까지 최근 최대 10회', () => {
  const rows = Array.from({length: 20}, (_, i) => record(String(20-i), `2026-11-${String(20-i).padStart(2, '0')}`));
  assert.deepEqual(ids(reportHistory('person', rows[3], rows)), ['8','9','10','11','12','13','14','15','16','17']);
});
test('같은 날 시각이 있는 검사는 선택한 시각까지 포함', () => {
  const rows = [12, 11, 10].map(h => record(String(h), `2026-11-01T${h}:00:00+09:00`));
  assert.deepEqual(ids(reportHistory('person', rows[1], rows)), ['10','11']);
});
test('날짜만 같으면 API 목록의 검사 순서로 선택한 시점을 구분', () => {
  const rows = ['newer', 'selected', 'earlier'].map(id => record(id, '2026-11-01'));
  assert.deepEqual(ids(reportHistory('person', rows[1], rows)), ['earlier', 'selected']);
});
test('API 목록에 선택한 검사가 없으면 앞선 시점만 포함', () => {
  const a = record('selected', '2026-11-02');
  assert.deepEqual(ids(reportHistory('person', a, [record('future','2026-11-03'),record('same','2026-11-02'),record('past','2026-11-01')])), ['past','selected']);
});
test('실패·대기·다른 대상자·중복을 제외하고 최신 상세값으로 선택 기록 교체', () => {
  const a = record('a', '2026-11-04', {gdi: 82});
  const rows = [{...a,gdi:99}, record('pending','2026-11-03',{serverState:'pending'}),
    record('failed','2026-11-03',{serverState:'failed'}),record('other','2026-11-03',{subjectId:'other'}),
    record('past','2026-11-02'),record('past','2026-11-02')];
  const history = reportHistory('person', a, rows);
  assert.deepEqual(ids(history), ['past','a']);
  assert.equal(history.at(-1).gdi, 82);
});
test('촬영일·시각 미확인 기록은 API의 선택 위치로 한정하며 날짜를 만들지 않음', () => {
  const rows = ['newer','selected','earlier'].map(id => record(id, '', {captureDay:null,dateBasis:'analysis_start'}));
  assert.deepEqual(ids(reportHistory('person', rows[1], rows)), ['earlier','selected']);
  assert.equal(reportExamDay(rows[2]), '');
});
test('선택한 검사의 대상자 불일치와 분석 미완료는 PDF 생성 거절', () => {
  assert.throws(() => reportHistory('other', record('a','2026-11-01'), []));
  for (const serverState of ['pending','failed']) assert.throws(() => reportHistory('person', record('a','2026-11-01',{serverState}), []));
});
test('누락값을 0으로 채우지 않고 실제 0은 유지하며 대칭 백분율은 시간 차로 쓰지 않음', () => {
  assert.deepEqual(reportMeasurements(record('a','2026-11-01',{symmetry:88.5})), {left:null,right:null,gdi:null,cadence:null,gap:null});
  assert.deepEqual(reportMeasurements(record('a','2026-11-01',{gdi:0,cadence:0,stepTimeGapSeconds:0})), {left:null,right:null,gdi:0,cadence:0,gap:0});
});
test('좌우 걸음 시간 차는 같은 구간에서 관측된 걸음의 차이', () => {
  let clock = 0;
  const steps = ['left','right','left','right'].map(landing_side => {
    const start_ms = clock;
    clock += landing_side === 'left' ? 600 : 500;
    return {landing_side, start_ms, stop_ms: clock};
  });
  const live = {analysis:{segments:[{segment_id:'walk', direction:'image_left',start_ms:0,stop_ms:4000,
    gait:{quality_reasons:[],steps},gdi:{models:{normal100:{status:'available',value:{left:82,right:78}}}}}],
    current_report:{segments:[{segment_id:'walk',metrics:[{id:'rhythm',evidence:{tracking:{status:'ok',
      checked_transitions:1,possible_transitions:1,transitions:[],contact_radius_ms:75}}}]}]}}};
  const result = reportMeasurements(record('a','2026-11-01',{live,gdi:999,cadence:999,symmetry:99}));
  assert.equal(result.left,82);
  assert.equal(result.right,78);
  assert.equal(result.gdi,80);
  assert.ok(Math.abs(result.gap-.1)<1e-9);
  assert.ok(Math.abs(result.cadence-60/.55)<1e-9);
  live.analysis.segments[0].gait.steps=[];
  assert.equal(reportMeasurements({live,cadence:999}).cadence,null);
  assert.equal(reportMeasurements({live,stepTimeGapSeconds:0.7}).gap,null);
});
