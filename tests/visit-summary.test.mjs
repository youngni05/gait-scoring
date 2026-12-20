import assert from 'node:assert/strict';
import test from 'node:test';
import { compareVisits, describeVisit, directionGdi, gdiWindowDescription, segmentGdi, stepGap, subjectOverview, visitGdi, visitHistory, visitSummary }
  from '../mobile/src/ui/data/visit-summary.mjs';

// 직접 만든 가상 방문 기록. 실제 측정값이 아니라 계산 규칙을 확인하기 위한 값이다.
function seg(id, direction, start, stop, gdi, opts = {}) {
  const steps = (opts.steps ?? ['left', 'right', 'left', 'right']).map((landing_side, j) => ({
    landing_side, start_ms: start + j * (opts.step ?? 500) + (landing_side === 'left' ? 0 : 0),
    stop_ms: start + (j + 1) * (opts.step ?? 500) + (landing_side === 'left' ? (opts.leftExtra ?? 0) : 0),
  }));
  const tracking = { status: 'ok', checked_transitions: 1, possible_transitions: 1, transitions: [], contact_radius_ms: 75 };
  const side = n => ({ valid_frames: n, first_source_ms: start, last_source_ms: start + (n - 1) * 33 });
  const frames = opts.frames ?? 60;
  return {
    segment: { segment_id: id, direction, start_ms: start, stop_ms: stop, gait: { quality_reasons: [], steps },
      gdi: gdi ? { models: { normal100: { status: 'available', value: { left: gdi[0], right: gdi[1] } } } } : { models: {} } },
    report: { segment_id: id, metrics: [
      { id: 'rhythm', evidence: { tracking } },
      { id: 'knee', evidence: { source_frames_contiguous: true, source_frame_count: frames,
        coverage: { left: side(frames), right: side(frames) }, supported_range_deg: { left: opts.knee?.[0] ?? 55, right: opts.knee?.[1] ?? 55 } } },
    ] },
  };
}
function visit(id, date, parts) {
  return { id, subject_id: 's', captured_at: date + 'T00:00:00+09:00', capture_mode: 'guided', tracking_policy_id: 'p',
    source_sha256: id, analysis: { source_id: id, provenance: { extractor: { name: 'MediaPipe', delegate: 'GPU' } },
      segments: parts.map(p => p.segment), current_report: { segments: parts.map(p => p.report) } } };
}

test('A+B는 측면 구간이 없어도 영상 평균을 표시하고 같은 버전끼리 비교한다', () => {
  const a = visit('a', '2026-12-20', []);
  const b = visit('b', '2026-12-19', []);
  a.analysis.gdi = { method: 'ab-walk-d/1', model_version: 'ab-d-20261220', status: 'available',
    window_count: 3, value: { left: 83, right: 89 } };
  b.analysis.gdi = { ...a.analysis.gdi, value: { left: 76, right: 80 } };
  assert.equal(visitSummary(a).gdi.value, 86);
  assert.equal(visitSummary(a).gdi.windowCount, 3);
  assert.equal(subjectOverview([a, b]).visits[0].gdi, 86);
  assert.deepEqual(compareVisits(a, b).rows.map(r => [r.key, r.delta]), [['gdi', 8]]);
  b.analysis.gdi.model_version = 'other';
  assert.equal(compareVisits(a, b), null);
  a.analysis.gdi.status = 'unavailable';
  assert.equal(visitGdi(a).value, null);
});

test('A+B 보류 시 과거 방향별 점수로 대체하지 않는다', () => {
  const a = visit('a', '2026-12-20', [seg('x', 'image_right', 0, 3000, [90, 80])]);
  a.analysis.gdi = { method: 'ab-walk-d/1', model_version: 'ab-d-20261220', status: 'unavailable', window_count: 0 };
  assert.equal(visitGdi(a).value, null);
  assert.equal(visitGdi(a).windowCount, 0);
});

const n8Version = 'n8-native62-package-20261207';
const oldN8Version = 'n8-native-package-20261206';
function withN8(part, length, value = null, version = n8Version) {
  part.segment.gdi.models.n8_s0 = {
    status: value ? 'available' : 'unavailable', model_version: version, frames_used: length,
    value: { left: value?.[0] ?? null, right: value?.[1] ?? null },
  };
  return part;
}

test('방향 안에서는 구간 길이 비중, 겹치는 구간은 먼저 나온 것만 사용', () => {
  const v = visit('a', '2026-11-01', [
    seg('long', 'image_left', 0, 6000, [80, 70]),
    seg('short', 'image_left', 6000, 8000, [90, 90]),
    seg('overlap', 'image_left', 5000, 7000, [0, 0]),
  ]);
  const d = directionGdi(v, 'image_left');
  assert.equal(d.left, 82.5);
  assert.equal(d.right, 75);
  assert.deepEqual(d.segments.map(s => [s.segmentId, s.share]), [['long', 0.75], ['short', 0.25]]);
});

test('두 방향은 같은 비중, 마지막에 좌우 평균으로 하나의 GDI', () => {
  const v = visit('a', '2026-11-01', [
    seg('l1', 'image_left', 0, 6000, [80, 70]), seg('l2', 'image_left', 6000, 8000, [90, 90]),
    seg('r1', 'image_right', 9000, 12000, [100, 100]),
  ]);
  const g = visitGdi(v);
  assert.deepEqual([g.left, g.right, g.value], [91.25, 87.5, 89.375]);
  const one = visitGdi(v, ['image_right']);
  assert.deepEqual([one.value, one.directions], [100, ['image_right']]);
  assert.equal(visitGdi(visit('b', '2026-11-01', [seg('x', 'image_left', 0, 3000, null)])).value, null);
});

test('새 모델의 좌우 점수와 사용 길이를 보존하고 길이별로 집계 비중을 바꾸지 않는다', () => {
  const v = visit('a', '2026-12-06', [
    withN8(seg('l1', 'image_left', 0, 6000, [0, 0]), 124, [80, 70]),
    withN8(seg('l2', 'image_left', 6000, 9000, [0, 0]), 62, [86, 76]),
    withN8(seg('r1', 'image_right', 10000, 11800, [0, 0]), 48, [96, 92]),
  ]);
  const g = visitGdi(v);
  assert.deepEqual([g.left, g.right, g.value], [89, 82, 85.5]);
  assert.equal(g.modelVersion, n8Version);
  assert.deepEqual(g.frameLengths, [124, 62, 48]);
  assert.deepEqual(g.byDirection.map(d => d.segments.map(s => s.framesUsed)), [[124, 62], [48]]);
  assert.match(gdiWindowDescription(g.modelVersion), /124·62·48프레임/);
});

test('이전 n8 기록은 저장된 64프레임 점수와 길이 설명을 사용한다', () => {
  const short = withN8(seg('old', 'image_right', 0, 4000, null), 64, [80, 82], oldN8Version);
  const g = visitGdi(visit('old', '2026-12-06', [short]));
  assert.deepEqual(segmentGdi(short.segment), { left: 80, right: 82, modelVersion: oldN8Version, framesUsed: 64 });
  assert.deepEqual([g.value, g.modelVersion, g.frameLengths], [81, oldN8Version, [64]]);
  assert.match(gdiWindowDescription(g.modelVersion), /124·64·48프레임/);
});

test('새 모델에서 보류한 구간은 과거 점수로 채우지 않으며, 과거 기록은 원래 점수를 쓴다', () => {
  const held = withN8(seg('hold', 'image_right', 0, 1550, [82, 84]), null);
  const old = seg('old', 'image_right', 0, 4500, [82, 84]);
  assert.deepEqual(segmentGdi(held.segment), { left: null, right: null, modelVersion: n8Version, framesUsed: null });
  const latest = visitGdi(visit('new', '2026-12-06', [held]));
  assert.deepEqual([latest.value, latest.modelVersion, latest.frameLengths], [null, n8Version, []]);
  const historical = visitGdi(visit('old', '2026-12-01', [old]));
  assert.deepEqual([historical.value, historical.modelVersion, historical.frameLengths], [83, null, []]);
});

test('자동으로 찾은 구간이 없어도 새 분석의 모델 버전은 남는다', () => {
  const empty = visit('empty', '2026-12-06', []);
  empty.analysis.gdi = { model_version: n8Version };
  const g = visitGdi(empty);
  assert.deepEqual([g.value, g.modelVersion, g.frameLengths], [null, n8Version, []]);
});

test('과거 모델과 새 모델 사이에서는 GDI 변화만 보류한다', () => {
  const old = visit('old', '2026-12-01', [seg('r', 'image_right', 0, 4500, [80, 82])]);
  const oldN8 = visit('old-n8', '2026-12-06', [withN8(seg('r', 'image_right', 0, 4500, null), 124, [82, 84], oldN8Version)]);
  const latest = visit('new', '2026-12-08', [withN8(seg('r', 'image_right', 0, 4500, null), 124, [89, 91])]);
  const earlierNew = visit('earlier-new', '2026-12-07', [withN8(seg('r', 'image_right', 0, 4500, null), 124, [83, 85])]);
  for (const prior of [old, oldN8]) {
    const different = compareVisits(latest, prior);
    assert.ok(different.rows.some(r => r.key === 'cadence'));
    assert.ok(!different.rows.some(r => r.key === 'gdi'));
    assert.ok(different.notes.some(note => note.includes('GDI 모델 버전이 달라')));
  }
  assert.equal(compareVisits(latest, earlierNew).rows.find(r => r.key === 'gdi').delta, 6);
});

test('좌우 걸음 시간 차이는 양발이 함께 관측된 같은 구간 안에서만 만든다', () => {
  const v = visit('a', '2026-11-01', [
    seg('onlyLeft', 'image_left', 0, 3000, [90, 90], { steps: ['left', 'left'] }),
    seg('onlyRight', 'image_left', 4000, 7000, [90, 90], { steps: ['right', 'right'] }),
  ]);
  assert.equal(stepGap(visitSummary(v).walking).value, null);
  const both = visit('b', '2026-11-01', [seg('both', 'image_left', 0, 3000, [90, 90], { leftExtra: 100 })]);
  assert.ok(Math.abs(stepGap(visitSummary(both).walking).value - 0.1) < 1e-9);
});

test('지난 기록과는 공통 방향만으로 다시 계산해 비교하고, 예시 기준 안이면 비슷함', () => {
  const prior = visit('p', '2026-11-01', [seg('l', 'image_left', 0, 4000, [80, 80], { knee: [50, 55] })]);
  const current = visit('c', '2026-11-08', [
    seg('l', 'image_left', 0, 4000, [86, 85], { knee: [44, 58] }),
    seg('r', 'image_right', 5000, 9000, [40, 40]),
  ]);
  const cmp = compareVisits(current, prior);
  assert.deepEqual(cmp.directions, ['image_left']);
  assert.deepEqual(cmp.skipped, ['image_right']);
  const row = key => cmp.rows.find(r => r.key === key);
  assert.equal(row('gdi').delta, 5.5);           // 공통 방향만: 85.5 − 80, 오른쪽 방향 40점은 섞이지 않음
  assert.equal(row('gdi').verdict, 'better');
  assert.equal(row('kneeLeft').verdict, 'worse'); // −6°
  assert.equal(row('kneeRight').verdict, 'similar'); // +3°
  assert.equal(compareVisits(current, visit('q', '2026-11-01', [seg('r', 'image_right', 0, 4000, [80, 80])])).directions[0], 'image_right');
});

test('최근 비교를 문장으로 해설하고, 세 번 이상 같은 방향으로 움직이면 추이로 알린다', () => {
  const at = (id, date, g) => visit(id, date, [seg('l', 'image_left', 0, 4000, [g, g])]);
  const h = visitHistory(at('c', '2026-11-15', 90), [at('b', '2026-11-08', 84), at('a', '2026-11-01', 78)]);
  assert.equal(h.recent.previousId, 'b');
  assert.match(h.lines[0], /^지난 기록\(2026\.11\.08\)과 비교하면 GDI\(\+6\.0점\)가 좋아졌습니다\.$/);
  assert.match(h.lines.join(' '), /분당 걸음 수, 좌우 걸음 시간 차이, 왼쪽 무릎 움직임 폭, 오른쪽 무릎 움직임 폭은 비슷합니다/);
  assert.match(h.lines.join(' '), /GDI는 최근 3번의 기록에서 계속 늘었습니다/);
  const gdi = h.trends.find(t => t.key === 'gdi');
  assert.deepEqual(gdi.points.map(p => p.value), [78, 84, 90]);
  assert.deepEqual([gdi.since.delta, gdi.since.verdict], [12, 'better']);
  assert.equal(visitHistory(at('c', '2026-11-15', 90), []).recent, null);
});

test('기록 하나의 해설은 GDI 정의와 좌우 차이만, 항목·짧은 결론으로', () => {
  const v = visit('a', '2026-11-01', [seg('l', 'image_left', 0, 4000, [88, 82], { knee: [48, 56] })]);
  const items = describeVisit(visitSummary(v)).map(i => [i.label, i.text, i.notice]);
  assert.deepEqual(items, [
    ['GDI', '정상 평균보다 15.0점 낮음 (약 1.5표준편차)', true],
    ['GDI 좌우', '오른쪽 다리가 6.0점 낮음', true],
    ['걸음 시간', '좌우 차이 없음 (측정 오차 범위)', false],
    ['무릎 움직임 폭', '왼쪽이 8.0° 작음', true],
  ]);
});

test('해설 간소화: GDI가 1표준편차 안이면 생략, 0.07초 차이는 차이 없음', () => {
  const v = visit('a', '2026-11-01', [
    seg('l', 'image_left', 0, 4000, [94, 94], { leftExtra: 70, knee: [59, 30] }),
    seg('r', 'image_right', 5000, 9000, [94, 94], { leftExtra: 70, knee: [30, 56] }),
  ]);
  v.analysis.current_report.segments[0].metrics[1].evidence.coverage.right.valid_frames = 1;
  v.analysis.current_report.segments[1].metrics[1].evidence.coverage.left.valid_frames = 1;
  assert.deepEqual(describeVisit(visitSummary(v)).map(i => i.label + ': ' + i.text),
    ['걸음 시간: 좌우 차이 없음 (측정 오차 범위)', '무릎 움직임 폭: 같은 구간의 양쪽 무릎 관측 부족 · 좌우 비교 보류']);
});

test('부분 관측한 왼쪽 무릎은 기록 해석에서 제외하고 충분히 보인 오른쪽은 비교한다', () => {
  const prior = visit('p', '2026-11-01', [seg('r', 'image_right', 0, 5800, null, { frames: 169, knee: [60, 47] })]);
  const current = visit('c', '2026-11-08', [seg('r', 'image_right', 0, 5800, null, { frames: 173, knee: [19, 48] })]);
  current.analysis.current_report.segments[0].metrics[1].evidence.coverage.left = {
    valid_frames: 21, first_source_ms: 0, last_source_ms: 667,
  };
  current.local_observations_by_segment = { r: [{ segment_id: 'r', direction: 'image_right', side: 'left',
    status: 'limited_local_observation', unit: 'deg', valid_count: 21, value: 19, start_ms: 0, stop_ms: 667 }] };
  assert.equal(visitSummary(current).knee.left.value, 19);
  const comparison = compareVisits(current, prior);
  assert.ok(!comparison.rows.some(r => r.key === 'kneeLeft'));
  assert.equal(comparison.rows.find(r => r.key === 'kneeRight').delta, 1);
  assert.ok(!subjectOverview([prior, current]).trends.some(r => r.key === 'kneeLeft'));
});

test('전체 기록 해석: 가장 최근 방문 기준, 처음 기록 대비 변화와 연속 변화를 문장으로', () => {
  const at = (id, date, g, knee) => visit(id, date, [seg('l', 'image_left', 0, 4000, [g, g], { knee })]);
  // 입력 순서와 관계없이 촬영일로 정렬한다. 촬영일 없는 기록은 빼고 개수만 센다.
  const undated = at('x', '2026-11-20', 50);
  undated.captured_at = null;
  const o = subjectOverview([at('a', '2026-11-01', 78, [50, 55]), at('c', '2026-11-15', 84, [44, 55]), undated, at('b', '2026-11-08', 81, [47, 55])]);
  assert.equal(o.latest.id, 'c');
  assert.equal(o.undated, 1);
  assert.deepEqual(o.visits.map(v => [v.id, v.gdi]), [['c', 84], ['b', 81], ['a', 78]]);
  const gdi = o.trends.find(t => t.key === 'gdi');
  assert.deepEqual([gdi.fromFirst.delta, gdi.fromFirst.verdict, gdi.verdict], [6, 'better', 'similar']); // 직전 +3은 비슷함, 처음 대비 +6은 좋아짐
  assert.deepEqual(o.lines.slice(0, 2), ['2026.11.01 대비 GDI 6.0점 증가', '2026.11.01 대비 왼쪽 무릎 움직임 폭 6.0° 감소']);
  assert.ok(o.lines.includes('GDI는 최근 3번의 기록에서 계속 늘었습니다.'));
  assert.ok(o.lines.includes('왼쪽 무릎 움직임 폭은 최근 3번의 기록에서 계속 줄었습니다.'));
});

test('전체 기록 해석: 지난 기록이 하나면 그 기록이 처음 기록, 기록 하나면 안내 문장만', () => {
  const at = (id, date, g) => visit(id, date, [seg('l', 'image_left', 0, 4000, [g, g])]);
  const two = subjectOverview([at('a', '2026-11-01', 80), at('b', '2026-11-08', 70)]);
  const gdi = two.trends.find(t => t.key === 'gdi');
  assert.deepEqual([gdi.since, gdi.fromFirst.delta, gdi.fromFirst.verdict], [null, -10, 'worse']);
  assert.equal(two.lines[0], '2026.11.01 대비 GDI 10.0점 감소');
  const one = subjectOverview([at('a', '2026-11-01', 80)]);
  assert.deepEqual([one.trends.length, one.lines], [0, ['기록이 2회 이상 쌓이면 방문 사이의 변화를 보여 드립니다.']]);
  assert.equal(subjectOverview([]).latest, null);
  const fixed = at('a', '2026-11-01', 80);
  fixed.capture_mode = 'fixed';
  assert.deepEqual(subjectOverview([fixed, at('b', '2026-11-08', 70)]).notes, ['2026.11.01 기록 — 촬영 방식 · 이전 고정 촬영 / 이번 따라가며 촬영']);
});

test('좌우 걸음 시간 차이가 줄면 전체 기록 요약에 감소로 표시한다', () => {
  const timed = (id, day, leftExtra) => visit(id, day, [seg('s', 'image_left', 0, 4000, [80, 80], { leftExtra })]);
  const overview = subjectOverview([timed('a', '2026-11-01', 200), timed('b', '2026-11-08', 0)]);
  const gap = overview.trends.find(t => t.key === 'stepGap');
  assert.equal(gap.fromFirst.verdict, 'better');
  assert.ok(overview.lines.includes('2026.11.01 대비 좌우 걸음 시간 차이 0.20초 감소'));
});
