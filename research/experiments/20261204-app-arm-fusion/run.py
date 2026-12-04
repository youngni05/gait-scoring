"""Paired training of all published baseline ensemble members on development crops."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from network import MODELS, stock_replay


def read(p):
    return json.loads(Path(p).read_text(encoding='utf8'))


def checkpoint(path, value):
    temp = path.with_suffix('.tmp')
    torch.save(value,temp)
    os.replace(temp,path)


def partition(data, member):
    fold, tag = member['fold'], member['tag']
    train = data['fold'] != fold
    if tag.startswith('inner'):
        train &= data['fold'] != int(tag[5:])
    test = data['fold'] == fold
    assert not set(data['person'][train]) & set(data['person'][test])
    return np.flatnonzero(train), np.flatnonzero(test)


def raw_prediction(net,x,rows,lo,span):
    net.eval()
    with torch.no_grad():
        raw = torch.cat([net(x[ix]).reshape(-1,2) for ix in np.array_split(rows,np.arange(32,len(rows),32))])
    return raw.cpu().numpy().astype('float64')*span+lo


def fit(x,data,m,mode,folder,pilot=False):
    fam,tag,f = m['family'],m['tag'],m['fold']
    name = '{}-{}-{}-{}'.format(fam,f,tag,mode)
    dest = folder / (name + '.pt')
    if dest.exists() and not pilot:
        return
    tr,te = partition(data,m)
    seed = 20261028 + 100*f + (50 if tag=='refit' else int(tag[5:]))
    torch.manual_seed(seed)
    net = MODELS[fam]().to(x.device)
    is_cnn = fam == 'CNN'
    if is_cnn:
        opt = torch.optim.RMSprop(net.parameters(),lr=.001,alpha=.9,eps=1e-8)
    else:
        opt = torch.optim.Adam(net.parameters(),lr=.0003)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=40,eta_min=.00008)
    if pilot:
        tr,te = tr[:128],tr[128:144]
    y = data['y']
    lo,span = float(y[tr].min()),float(y[tr].max()-y[tr].min())
    target = torch.as_tensor((y-lo)/span,dtype=torch.float32,device=x.device)
    if fam != 'bilateral':
        items = (2*tr[:,None] + np.arange(2)).ravel()
        values = x.flatten(0,1)
        truth = target.flatten()
    else:
        items,values,truth = tr,x,target
    batch_size = 32 if is_cnn else (64 if fam == 'bilateral' else 128)
    for epoch in range(2 if pilot else 20):
        net.train()
        if is_cnn:
            opt.param_groups[0]['lr'] = .001 * .8 ** ((epoch+1)//10)
        batch = np.random.default_rng(seed+epoch).permutation(items)
        for start in range(0,len(batch),batch_size):
            ix=batch[start:start+batch_size]
            opt.zero_grad(set_to_none=True)
            pred = net(values[ix])
            loss = (pred-truth[ix].reshape(-1)).square().mean()
            if is_cnn:
                loss = loss + .00031622776601683794 * net.penalty()
            loss.backward()
            opt.step()
        if not is_cnn:
            scheduler.step()
        if pilot and epoch==0:
            net.eval()
            with torch.no_grad():
                before = net(x[te]).detach()
            path = folder / ('resume-'+name+'.pt')
            checkpoint(path,dict(model=net.state_dict(),opt=opt.state_dict(),
                                 scheduler=None if is_cnn else scheduler.state_dict()))
            saved = torch.load(path,weights_only=True)
            net.load_state_dict(saved['model'])
            opt.load_state_dict(saved['opt'])
            if not is_cnn:
                scheduler.load_state_dict(saved['scheduler'])
            with torch.no_grad():
                torch.testing.assert_close(before,net(x[te]),rtol=0,atol=0)
                if mode=='base':
                    torch.testing.assert_close(before,stock_replay(net,fam,x[te]),rtol=1e-4,atol=1e-5)
    raw = raw_prediction(net,x,tr,lo,span)
    coef = np.linalg.lstsq(np.column_stack([raw.ravel(),np.ones(raw.size)]),y[tr].ravel(),rcond=None)[0]
    ev = raw_prediction(net,x,te,lo,span)
    p = ev*coef[0]+coef[1]
    assert np.isfinite(p).all()
    np.savez_compressed(folder/(name+'.npz'),tr=tr,te=te,raw_train=raw,pred=p,raw=ev,coef=coef)
    checkpoint(dest,dict(net=net.cpu().state_dict(),lo=lo,span=span,coef=coef.tolist(),seed=seed))
    print(name,len(tr),len(te),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('part',choices=['pilot','first','second'])
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    for line in Path('bundle.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    with np.load('inputs.npz',allow_pickle=False) as z:
        data={k:z[k] for k in z.files}
    members=[m for m in read('models.json')['members'] if
             (m['tag']=='refit' if m['family']=='bilateral' else not m['excluded_from_bag'])]
    assert len(members)==54 and len(np.unique(data['person']))==692
    folder=Path(args.part)
    folder.mkdir(exist_ok=True)
    if args.part!='pilot':
        assert Path('pilot/done.json').exists()
    xs={mode:torch.as_tensor(np.concatenate([data['base'], data['arms'] if mode=='arm'
                    else np.zeros_like(data['arms'])],axis=-1),device=args.device) for mode in ['base','arm']}
    timing={}
    for m in members:
        if args.part=='pilot' and (m['fold']!=0 or m['tag']!='refit'):
            continue
        if args.part=='first' and m['fold']>2 or args.part=='second' and m['fold']<3:
            continue
        for mode,x in xs.items():
            start=time.monotonic()
            fit(x,data,m,mode,folder,args.part=='pilot')
            key='{}-{}-{}-{}'.format(m['family'],m['fold'],m['tag'],mode)
            timing[key]=time.monotonic()-start
    (folder/'done.json').write_text(json.dumps(dict(job=os.environ.get('SLURM_JOB_ID'),timing=timing,
        torch=torch.__version__,device=torch.cuda.get_device_name() if args.device=='cuda' else 'cpu'),indent=2))


if __name__=='__main__':
    main()
