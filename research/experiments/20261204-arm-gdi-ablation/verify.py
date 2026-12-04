"""Replay every checkpoint on CPU and reconstruct paired, person-weighted OOF errors."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from calibration import metrics
from train import ARMS, DIGEST, MODES, inputs, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('received', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == DIGEST
    torch.set_num_threads(2)
    with np.load(args.data, allow_pickle=False) as z:
        x, y, fold, people, videos = [z[k] for k in ('x', 'y', 'fold', 'person_id', 'video_id')]
    ids = np.unique(people)
    assert len(ids) == 695 and len(set(videos)) == 1064
    assert all(len(set(fold[people == p])) == 1 for p in ids)
    conf = x[:, :, ARMS, 2]
    coverage = (conf > 0).mean(1)
    per_person = np.stack([coverage[people == p].mean(0) for p in ids])
    visible = per_person.min(1) >= .75
    predictions, errors, replay = {}, {}, {}
    variants = {m: inputs(x, m) for m in MODES}
    full, vis, removed = [variants[m].reshape(-1, 17, 3, 124) for m in MODES[::-1]]
    shared = np.setdiff1d(np.arange(17), ARMS)
    assert np.array_equal(full[:, shared], removed[:, shared])
    assert np.array_equal(full[:, shared], vis[:, shared])
    assert np.all(removed[:, ARMS] == 0) and np.all(vis[:, ARMS, :2] == 0)
    assert np.array_equal(full[:, ARMS, 2], vis[:, ARMS, 2])
    for mode in MODES:
        predictions[mode] = np.full(y.shape, np.nan)
        for f in range(5):
            test = np.flatnonzero(fold == f)
            root = args.received / ('first' if f < 3 else 'second')
            stem = '{}-{}'.format(mode, f)
            state = torch.load(root / (stem + '.pt'), map_location='cpu', weights_only=True)
            assert (state['fold'], state['mode']) == (f, mode)
            for op, key in [(np.mean, 'mean'), (np.std, 'scale')]:
                np.testing.assert_allclose(op(y[fold != f], axis=0), state[key], rtol=1e-6)
            net = model().eval()
            net.load_state_dict(state['net'], strict=True)
            with torch.inference_mode():
                raw = net(torch.from_numpy(variants[mode][test])).numpy()
            current = raw * np.array(state['scale']) + state['mean']
            with np.load(root / (stem + '.npz'), allow_pickle=False) as result:
                assert np.array_equal(test, result['index'])
                reference = result['prediction']
                gap = np.max(abs(current - reference))
                assert gap < .001, (stem, gap)
                replay[stem] = float(gap)
                predictions[mode][test] = reference
        assert np.isfinite(predictions[mode]).all()
        e = abs(predictions[mode] - y)
        errors[mode] = np.stack([e[people == p].mean(0) for p in ids])
        for side in range(2):
            weights = np.array([1 / (people == p).sum() for p in people])
            np.testing.assert_allclose(np.average(e[:, side], weights=weights),
                                       errors[mode][:, side].mean(), atol=1e-10)
    results = {}
    for sub, mask in [('all', np.ones(len(ids), bool)), ('well_observed', visible),
                      ('less_observed', ~visible)]:
        results[sub] = {a + '_vs_' + b: metrics(errors[a], errors[b], mask)
                        for a, b in [('no_arm', 'no_arm'), ('confidence', 'no_arm'),
                                     ('trajectory', 'no_arm'), ('trajectory', 'confidence')]}
    summary = dict(people=len(ids), records=len(people), frames=len(people) * 124,
                   joint_order=['left_elbow','left_wrist','right_elbow','right_wrist'],
                   observation=coverage.mean(0).tolist(), all_missing_records=(coverage == 0).sum(0).tolist(),
                   people_with_all_four_at_least_75pct=int(visible.sum()), finite_predictions_each=int(len(people)),
                   folds=[dict(people=len(set(people[fold == f])), records=int((fold == f).sum())) for f in range(5)],
                   max_cpu_replay_error_by_checkpoint=replay, errors=results)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
