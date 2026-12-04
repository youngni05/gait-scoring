"""Cross-fit a second-stage regression within each original held-out fold."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def regress(x, y, train, test):
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0
                    for c in x[train].T])
    x = np.where(np.isfinite(x), x, med)
    centered = x - x[train].mean(0)
    sd = x[train].std(0)
    z = centered / np.where(sd > 1e-10, sd, 1)
    mean = y[train].mean(0)
    coef = np.linalg.solve(z[train].T @ z[train] + np.eye(x.shape[1]),
                           z[train].T @ (y[train] - mean))
    result = mean + z[test] @ coef
    # Independent augmented least-squares solution, including unpenalized intercept.
    design = np.column_stack([np.ones(len(z)), z])
    penalty = np.column_stack([np.zeros(x.shape[1]), np.eye(x.shape[1])])
    augmented = np.vstack([design[train], penalty])
    response = np.vstack([y[train], np.zeros((x.shape[1], y.shape[1]))])
    independently_fit = np.linalg.lstsq(augmented, response, rcond=None)[0]
    np.testing.assert_allclose(result, design[test] @ independently_fit, rtol=0, atol=1e-8)
    return result


def arm_features(x):
    xy, c = x[..., :2], x[..., 2]
    legs = [np.linalg.norm(xy[:, hip] - xy[:, knee], axis=1) +
            np.linalg.norm(xy[:, ankle] - xy[:, knee], axis=1)
            for hip, knee, ankle in [(1, 2, 3), (4, 5, 6)]]
    scale = np.median(legs)
    coverage, motion = [], []
    for shoulder, wrist, opposite in [(11, 13, 3), (14, 16, 6)]:
        valid = (c[:, [shoulder, wrist, opposite]] > 0).all(1)
        coverage.append(np.mean(valid))
        swing = (xy[valid, wrist, 0] - xy[valid, shoulder, 0]) / scale
        ankle = (xy[valid, opposite, 0] - xy[valid, 0, 0]) / scale
        good = valid.sum() >= 62
        width = np.ptp(np.percentile(swing, [5, 95])) if good else np.nan
        corr = np.corrcoef(swing, ankle)[0, 1] if good and min(swing.std(), ankle.std()) > 1e-8 else np.nan
        motion.extend([width, corr])
    return coverage, motion


def metrics(errors, baseline, mask):
    subset = errors[mask]
    if not len(subset):
        return {'n': 0}
    change = subset - baseline[mask]
    change = np.column_stack([change, change.mean(1)])
    indices = np.random.default_rng(20261204).integers(len(change), size=(2000, len(change)))
    return dict(n=len(change), mae=[*subset.mean(0), subset.mean()],
                delta=change.mean(0).tolist(),
                ci=np.quantile(change[indices].mean(1), [.025, .975], axis=0).T.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    parser.add_argument('people', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    assert hashlib.sha256(args.data.read_bytes()).hexdigest() == '8d146d1f11d401de7653a2369d49096750722adf9a0b70f8b65cf6462c0d5fc4'
    with np.load(args.data, allow_pickle=False) as z:
        x, y, videos, persons = [z[k] for k in ['x', 'y', 'video_id', 'person_id']]
    by_video = {v: i for i, v in enumerate(videos)}
    with args.people.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    ix = [by_video[r['video_id']] for r in rows]
    assert len(set(ix)) == len(rows) == len(set(persons[ix])) == 692
    assert all(persons[i] == r['source_person_id'] for i, r in zip(ix, rows))
    truth = np.array([[float(r['true_left']), float(r['true_right'])] for r in rows])
    assert np.max(abs(truth-y[ix])) < 1e-5
    gdi = np.array([[float(r['baseline_left']), float(r['baseline_right'])] for r in rows])
    speed = np.array([float(r['speed']) for r in rows])
    age = np.array([float(r['age']) for r in rows])
    fold = np.array([int(r['fold']) for r in rows])
    coverage, motion = map(np.array, zip(*(arm_features(x[i]) for i in ix)))
    complete = np.isfinite(motion).all(1)
    pairs = []
    for f in range(5):
        group = np.flatnonzero(fold == f)
        halves = np.array_split(np.random.default_rng(20261204 + f).permutation(group), 2)
        pairs.extend([halves, halves[::-1]])
    assert np.array_equal(np.sort(np.concatenate([test for _, test in pairs])), np.arange(692))
    result = dict(n=692, complete=int(complete.sum()), age_range=[age.min(), age.max()],
                  age_median=float(np.median(age)), under18=int((age < 18).sum()),
                  half_sizes=[len(test) for _, test in pairs], observed_per_feature=np.isfinite(motion).sum(0).tolist())
    errors_by_speed = {}
    for adjusted in [False, True]:
        common = np.column_stack([gdi, speed]) if adjusted else gdi
        errors = {}
        for name, values in [('gdi', common), ('visibility', np.column_stack([common, coverage])),
                             ('trajectory', np.column_stack([common, coverage, motion]))]:
            pred = np.full(truth.shape, np.nan)
            for train, test in pairs:
                assert set(fold[train]) == set(fold[test]) and len(set(fold[test])) == 1
                assert not set(persons[np.array(ix)[train]]) & set(persons[np.array(ix)[test]])
                pred[test] = regress(values, truth, train, test)
            assert np.isfinite(pred).all()
            errors[name] = abs(pred - truth)
        errors_by_speed[str(adjusted)] = {sub: {**{
            key: metrics(errors[key], errors[ref], mask)
            for key, ref in [('gdi', 'gdi'), ('visibility', 'gdi'), ('trajectory', 'visibility')]},
            'trajectory_vs_gdi': metrics(errors['trajectory'], errors['gdi'], mask)}
            for sub, mask in [('all', np.ones(692, bool)), ('complete', complete), ('incomplete', ~complete)]}
    result['with_speed'] = errors_by_speed
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
