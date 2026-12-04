"""Matched arm trajectory experiment on the development-only 695-person capsule."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


ARMS = [12, 13, 15, 16]
MODES = ('no_arm', 'confidence', 'trajectory')
DIGEST = '8d146d1f11d401de7653a2369d49096750722adf9a0b70f8b65cf6462c0d5fc4'


def inputs(x, mode):
    # Original square normalization is affine on detected joints. Recover
    # body-relative scale with lower limbs only; retain both shoulders.
    xy = x[..., :2]
    leg = np.stack([np.linalg.norm(xy[:, :, hip] - xy[:, :, knee], axis=-1)
                    + np.linalg.norm(xy[:, :, ankle] - xy[:, :, knee], axis=-1)
                    for hip, knee, ankle in [(1, 2, 3), (4, 5, 6)]], axis=-1)
    scale = np.median(leg, axis=(1, 2))
    assert np.min(scale) > 0 and np.all(x[:, :, 1:7, 2] > 0)
    v = x.copy()
    v[..., :2] = (xy - xy[:, :, :1]) / scale[:, None, None, None]
    v[..., :2] *= (v[..., 2:] > 0)
    if mode != 'trajectory':
        v[:, :, ARMS, :2] = 0
    if mode == 'no_arm':
        v[:, :, ARMS, 2] = 0
    assert np.isfinite(v).all()
    return np.ascontiguousarray(v.reshape(len(v), 124, 51).transpose(0, 2, 1))


class TemporalMeans(nn.Module):
    def forward(self, x):
        assert x.shape[-1] == 62
        return torch.stack([x[..., a:b].mean(-1) for a, b in
                            [(0, 16), (15, 31), (31, 47), (46, 62)]], dim=-1)


def model():
    return nn.Sequential(nn.Conv1d(51, 48, 7, padding=3), nn.ReLU(),
                         nn.AvgPool1d(2), nn.Conv1d(48, 64, 5, padding=2),
                         nn.ReLU(), TemporalMeans(), nn.Flatten(),
                         nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 2))


def save_state(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    os.replace(temp, path)


def train(data, out, mode, fold, pilot):
    seed = 20261204 + fold
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    test = np.flatnonzero(data['fold'] == fold)
    tr = np.flatnonzero(data['fold'] != fold)
    assert not set(data['person_id'][test]) & set(data['person_id'][tr])
    x = torch.from_numpy(inputs(data['x'], mode)).cuda()
    y = data['y']
    mean, scale = y[tr].mean(0), y[tr].std(0)
    target = torch.from_numpy(((y - mean) / scale).astype('float32')).cuda()
    net = model().cuda()
    opt = torch.optim.Adam(net.parameters(), lr=.001)
    if pilot:
        tr = tr[:64]
    for epoch in range(2 if pilot else 20):
        for batch in np.array_split(rng.permutation(tr), np.arange(32, len(tr), 32)):
            opt.zero_grad()
            loss = (net(x[batch]) - target[batch]).square().mean()
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()
        if pilot and epoch == 0:
            resume = out / 'pilot-resume.pt'
            save_state(resume, dict(net=net.state_dict(), opt=opt.state_dict()))
            before = net(x[tr[:8]]).detach()
            net = model().cuda()
            opt = torch.optim.Adam(net.parameters(), lr=.001)
            restored = torch.load(resume)
            net.load_state_dict(restored['net'])
            opt.load_state_dict(restored['opt'])
            assert torch.equal(before, net(x[tr[:8]]).detach())
    net.eval()
    ix = tr[:8] if pilot else test
    with torch.no_grad():
        pred = net(x[ix]).cpu().numpy() * scale + mean
    assert np.isfinite(pred).all()
    stem = 'pilot' if pilot else '{}-{}'.format(mode, fold)
    save_state(out / (stem + '.pt'), {'net': net.cpu().state_dict(),
               'mean': mean.tolist(), 'scale': scale.tolist(), 'fold': fold, 'mode': mode})
    np.savez_compressed(out / (stem + '.npz'), index=ix, prediction=pred)
    print(stem, len(ix), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('part', choices=['pilot', 'first', 'second'])
    parser.add_argument('--data', default='../gdi-cnn695-20261030/data.npz')
    args = parser.parse_args()
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    path = Path(args.data)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
    with np.load(path, allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    assert len(data['x']) == 1064 and len(np.unique(data['person_id'])) == 695
    out = Path(args.part)
    out.mkdir(exist_ok=False)
    if args.part == 'pilot':
        train(data, out, 'trajectory', 0, True)
    else:
        assert Path('pilot/done.json').exists()
        for fold in ([0, 1, 2] if args.part == 'first' else [3, 4]):
            for mode in MODES:
                train(data, out, mode, fold, False)
    (out / 'done.json').write_text(json.dumps(dict(seconds=time.monotonic() - start,
        job=os.environ['SLURM_JOB_ID'], device=torch.cuda.get_device_name(),
        torch=torch.__version__, input_sha256=DIGEST)))


if __name__ == '__main__':
    main()
