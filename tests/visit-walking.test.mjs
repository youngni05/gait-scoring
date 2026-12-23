import assert from 'node:assert/strict';
import test from 'node:test';
import { directionHistory, walkingEstimate } from '../mobile/src/ui/data/visit-walking.mjs';
import { cardMetric } from '../mobile/src/ui/data/report-values.mjs';

test('show a short segment only with quality-reviewed evidence and counts for both feet', () => {
  const gait = {events:[{side:'left'}, {side:'right'}, {side:'left'}], metrics:{
    step_time:{left:{valid_count:1, value:null}, right:{valid_count:1, value:null}},
    left_minus_right_step_time:{value:null, unit:'s'}
  }};
  const segment = {segment_id:'a', direction:'image_left', gait};
  const note = {id:'step_time',status:'limited',evidence:{reference_difference_s:.125},
    reasons:['single_interval_reference']};
  const report = {segments:[{segment_id:'a', metrics:[note]}]};
  const read = () => cardMetric(segment, report, 'difference');
  assert.equal(read().sentence, '참고값 · 관측된 차이 0.13초 · 왼발 1회, 오른발 1회');
  note.status = 'withheld';
  assert.equal(read().value, null);
  note.status = 'limited';
  gait.metrics.step_time.left.valid_count = 0;
  assert.equal(read().value, null);
  gait.metrics.step_time.left.valid_count = 1;
  delete note.evidence.reference_difference_s;
  assert.equal(read().value, null);
  gait.metrics.step_time = {left:{valid_count:2, value:.45}, right:{valid_count:2, value:.55}};
  gait.metrics.left_minus_right_step_time.value = -.1;
  assert.equal(read().sentence, '관측된 차이 0.10초 · 왼발 2회, 오른발 2회');
});

function visit(id, date, directions) {
  const reports = [];
  const segments = directions.map((direction, i) => {
    const start_ms = i * 4000;
    const tracking = {status:'no_signal_in_checked_transitions', checked_transitions:99,
      possible_transitions:99, transitions:[], contact_radius_ms:75};
    reports.push({segment_id:String(i), metrics:[{id:'rhythm', evidence:{tracking}}]});
    const steps = ['left','right','left'].map((landing_side, j) => ({
      landing_side, start_ms:start_ms+j*500, stop_ms:start_ms+(j+1)*500
    }));
    return {segment_id:String(i), direction, start_ms, stop_ms:start_ms+3000, gait:{quality_reasons:[], steps}};
  });
  return {id, subject_id:'s', captured_at:date, capture_mode:'guided', tracking_policy_id:'gpu',
    source_sha256:id, analysis:{source_id:id, current_report:{segments:reports}, segments}};
}

test('use actual intervals without spanning passes, remove only intervals near a switch', () => {
  const v = visit('a','2026-01-03',['image_left','image_right']);
  v.analysis.current_report.segments[0].metrics[0].evidence.tracking.transitions.push({source_time_ms:970});
  const r = walkingEstimate(v);
  assert.deepEqual([r.count,r.cadence,r.left.count,r.right.count],[4,120,3,1]);
  assert.equal(walkingEstimate(v,'image_left').cadence,null);
  assert.equal(walkingEstimate(v,'image_left').left.value,.5);
});

test('a rejected pass requires locally reprocessed intervals; old records can stay unavailable', () => {
  const v = visit('a','2026-01-03',['image_left']);
  v.analysis.segments[0].gait.quality_reasons.push('pose_absent');
  assert.equal(walkingEstimate(v).count,0);
  v.local_step_intervals_by_segment = {'0':v.analysis.segments[0].gait.steps.slice(1)};
  assert.equal(walkingEstimate(v).count,2);
});

test('two disconnected left landings do not imply 189 steps/min; continuous fast steps remain measurable', () => {
  const v = visit('p','2026-01-03',['image_right']);
  const steps = [{ start_ms: 1833, stop_ms: 2133, landing_side: 'left' },
    { start_ms: 2300, stop_ms: 2633, landing_side: 'left' }];
  v.local_step_intervals_by_segment = { '0': steps };
  assert.equal(walkingEstimate(v).cadence, null);
  assert.equal(walkingEstimate(v).left.count, 2);
  steps[1] = { start_ms: 2133, stop_ms: 2466, landing_side: 'right' };
  assert.equal(Math.round(walkingEstimate(v).cadence), 190);
});

test('timing recovered across a label switch contributes to cadence only', () => {
  const v = visit('p','2026-01-03',['image_right']);
  const gait = v.analysis.segments[0].gait;
  gait.steps.forEach(s => { s.landing_side = 'unknown'; });
  v.analysis.current_report.segments[0].metrics[0].evidence.tracking.transitions.push({source_time_ms:500});
  assert.equal(walkingEstimate(v).count,0);
  gait.method_id = 'bilateral-foot-separation/native-pts-1';
  const timing = walkingEstimate(v);
  assert.deepEqual([timing.cadence,timing.cadenceCount,timing.left.count,timing.right.count],[120,3,0,0]);
  assert.ok(timing.intervals.every(s => s.side === 'unknown'));
});

test('saved review feeds side times without breaking timing-only cadence at an unknown foot', () => {
  const v = visit('reviewed','2026-01-03',['image_right']);
  const gait = v.analysis.segments[0].gait;
  gait.method_id = 'bilateral-foot-separation/native-pts-1';
  gait.steps.forEach(s => { s.landing_side='unknown'; });
  v.side_review = {segments:{'0':{steps:gait.steps.map((s,i)=>({...s, landing_side:['left','unknown','right'][i]}))}}};
  const timing = walkingEstimate(v);
  assert.deepEqual([timing.cadenceCount,timing.cadence,timing.left,timing.right],[3,120,{count:1,value:.5},{count:1,value:.5}]);
  v.side_review.segments['0'].steps.splice(1,1);
  assert.equal(walkingEstimate(v).cadence,null);
});

test('group by travel direction across different segment counts, capture modes and extractors', () => {
  const current = visit('c','2026-01-03',['image_left','image_left','image_right']);
  const previous = visit('b','2026-01-02',['image_left','image_right','image_right']);
  previous.tracking_policy_id = 'cpu';
  previous.capture_mode = 'fixed';
  const duplicate = {...previous,id:'duplicate',source_sha256:'c'};
  const unrelated = {...previous,id:'other',subject_id:'other'};
  const groups = directionHistory(current,[duplicate,unrelated,previous]).groups;
  assert.deepEqual(groups.map(g => [g.direction,g.previousId,g.currentSegments,g.previousSegments,g.rows[0].currentCount,g.rows[0].previousCount,g.notes.length]),
    [['image_left','b',2,1,6,3,2],['image_right','b',1,2,3,6,2]]);
  assert.equal(directionHistory(current,[duplicate]).groups.length,0);
  assert.equal(directionHistory(previous,[current]).groups.length,0);
});
