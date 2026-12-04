"""Build paired crop-first app inputs from already verified development windows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('workspace', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[3]
    study = args.workspace / 'gdi-research-harness/studies/20261030-gpu-motionbert-study/cnn-multiwindow695'
    sys.path.insert(0, str(repo / 'ai-module'))
    import preprocess
    sources = study / 'bundle/sources'
    for name, fingerprint in [('video_process_utils.py','0dab14d35b2bc3eaabad8901c7d02a9ec08fa2bb8d3077a2866b57579a6ae1ac'),
                              ('process_raw_videos.ipynb','34188bf66081858b2395b173375b87f510543a5d8d6ff7093bcd52299d8b1b1e')]:
        assert digest(sources / name) == fingerprint
    process = preprocess.source_functions(sources)
    pool = study / 'bundle/data.npz'
    assert digest(pool) == json.loads((study / 'input_audit.json').read_text())['data_sha256']
    with np.load(pool, allow_pickle=False) as meta:
        pid, vid, rows, y, fold = [meta[k] for k in ['person_id','video_id','original_row_index','y','fold']]
    base, arm, observed, ids, kept = [], [], [], [], []
    for i, row in enumerate(rows):
        path = study / 'records' / ('%04d.npz' % row)
        proof = json.loads(path.with_suffix('.json').read_text())
        assert (proof['person_id'], proof['video_id']) == (pid[i], vid[i])
        assert digest(path) == proof['artifact_sha256']
        with np.load(path, allow_pickle=False) as z:
            raw, frames = z['source_raw_matched'], z['frame_ids']
        assert raw.shape == (124, 75) and np.array_equal(frames, np.arange(proof['canonical_frame_start'],proof['canonical_frame_end']+1))
        lower = np.full_like(raw.reshape(124,25,3), np.nan)
        raw = raw.reshape(124,25,3)
        j = [9,10,11,12,13,14,19,22]
        lower[:,j] = raw[:,j]
        if process['max_pct_nan_or_zero_given_cols'](process['drop_confidence_cols'](lower.reshape(124,75)),preprocess.REQUIRED) > .25:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            old = process['process_video_and_add_cols'](lower.reshape(124,75),swap_orientation=False)
            with_arm = lower.copy()
            aj = [6,7,3,4]
            with_arm[:,aj] = raw[:,aj]
            new = process['process_video_and_add_cols'](with_arm.reshape(124,75),swap_orientation=False)
        sides = [preprocess.LEFT, preprocess.RIGHT]
        xb = np.stack([old[:,s] for s in sides]).astype('float32')
        if not np.isfinite(xb).all():
            continue
        np.testing.assert_array_equal(xb, np.stack([new[:,s] for s in sides]).astype('float32'))
        xa = np.stack([new[:,[12,13,14,15]],new[:,[6,7,8,9]]]).astype('float32')
        valid = (raw[:,aj,2] > 0) & np.isfinite(raw[:,aj,:2]).all(2) & (raw[:,aj,:2] != 0).all(2)
        assert not np.isinf(xa).any()
        base.append(xb)
        arm.append(np.nan_to_num(xa))
        observed.append(valid.mean(0))
        kept.append(i)
        ids.append(frames)
    kept = np.array(kept)
    persons = np.unique(pid, return_inverse=True)[1][kept]
    assert len(base) and all(len(set(fold[kept][persons==p])) == 1 for p in np.unique(persons))
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/'inputs.npz', base=base, arms=arm, y=y[kept], fold=fold[kept],
                        person=persons, row=rows[kept], frames=ids, visibility=observed)
    print(json.dumps(dict(eligible=len(kept), total=len(rows), people=len(set(persons)), observation=np.mean(observed,0).tolist(),
                          input_sha256=digest(args.out/'inputs.npz'))))


if __name__ == '__main__':
    main()
