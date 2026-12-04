"""Replay all held-out predictions and calibrations and assemble the paired OOF comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def summarize(y, base, arm, person, select):
    ids = np.unique(person[select])
    errors = []
    for pred in (base,arm):
        e = np.abs(y-pred)
        sides = np.stack([e[person == pid].mean(0) for pid in ids])
        errors.append(np.column_stack([sides,sides.mean(1)]))
    delta = errors[1]-errors[0]
    sample = np.random.default_rng(20261204).integers(len(ids),size=(2000,len(ids)))
    return dict(people=len(ids),records=int(np.isin(person,ids).sum()),base=errors[0].mean(0).tolist(),
                arm=errors[1].mean(0).tolist(),delta=delta.mean(0).tolist(),
                ci95=np.quantile(delta[sample].mean(1),[.025,.975],axis=0).T.tolist(),
                fewer_errors=(delta<0).sum(0).tolist())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('data_root',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    root=args.data_root.resolve()
    repo=Path(__file__).resolve().parents[3]
    sys.path[:0]=[str(root),str(repo/'research/selected/frozen-gdi')]
    from network import MODELS, stock_replay
    from predict import combine
    from run import raw_prediction
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    for line in (root/'bundle.sha256').read_text().splitlines():
        h,p = line.split('  ',1)
        assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h
    manifest=json.loads((root/'models.json').read_text())
    assert (root/'models.json').read_bytes()==(repo/'research/selected/frozen-gdi/models.json').read_bytes()
    members=[m for m in manifest['members'] if
             (m['tag']=='refit' if m['family']=='bilateral' else not m['excluded_from_bag'])]
    with np.load(root/'inputs.npz') as z:
        base,arm,y,person,fold,frames,visibility=[z[k] for k in ('base','arms','y','person','fold','frames','visibility')]
    assert len(np.unique(person))==692 and len(y)==1061 and np.all(np.diff(frames,axis=1)==1)
    full=np.concatenate([base,arm],axis=-1)
    masked=full.copy()
    masked[...,12:]=0
    x={'base':torch.from_numpy(masked),'arm':torch.from_numpy(full)}
    pred={key:np.full(y.shape,np.nan,dtype=float) for key in x}
    families={key:{f:pred[key].copy() for f in MODELS} for key in x}
    gap=stock_gap=0.
    count=0
    state_digests={}
    for f in range(5):
        part=root/('first' if f<3 else 'second')
        assert (part/'done.json').exists()
        te=np.flatnonzero(fold==f)
        outputs={mode:{family:[] for family in MODELS} for mode in x}
        selection=manifest['selections'][f]
        assert selection['outer']==f and selection['outer_evaluation_used'] is False
        for m in [m for m in members if m['fold']==f]:
            family,tag=m['family'],m['tag']
            tr=np.flatnonzero((fold!=f) & ((fold!=int(tag[5:])) if tag.startswith('inner') else True))
            assert not np.intersect1d(person[tr],person[te]).size
            for mode,values in x.items():
                name='{}-{}-{}-{}'.format(family,f,tag,mode)
                path=part/(name+'.pt')
                state_digests[name]=hashlib.sha256(path.read_bytes()).hexdigest()
                state=torch.load(path,map_location='cpu',weights_only=True)
                net=MODELS[family]().eval()
                net.load_state_dict(state['net'],strict=True)
                assert state['lo']==float(y[tr].min()) and state['span']==float(y[tr].max()-y[tr].min())
                rt=raw_prediction(net,values,tr,state['lo'],state['span'])
                ev=raw_prediction(net,values,te,state['lo'],state['span'])
                coef=np.linalg.lstsq(np.c_[rt.ravel(),np.ones(rt.size)],y[tr].ravel(),rcond=None)[0]
                np.testing.assert_allclose(coef,state['coef'],rtol=0,atol=2e-4)
                replay=ev*coef[0]+coef[1]
                with np.load(part/(name+'.npz')) as z:
                    np.testing.assert_array_equal(z['te'],te)
                    np.testing.assert_array_equal(z['tr'],tr)
                    np.testing.assert_allclose(z['raw_train'],rt,rtol=0,atol=.0002)
                    err=np.max(abs(replay-z['pred']))
                    assert err<.001,(name,err)
                    outputs[mode][family].append(z['pred'])
                if mode=='base':
                    with torch.inference_mode():
                        sample=values[te[:3]]
                        stock_gap=max(stock_gap,float((net(sample)-stock_replay(net,family,sample)).abs().max()))
                gap=max(gap,err)
                count+=1
        for mode in x:
            parts={fam:np.mean(v,axis=0) for fam,v in outputs[mode].items()}
            for fam,v in parts.items():
                families[mode][fam][te]=v
            w,b=selection['cnn_weight'],selection['fraction']
            ensemble=combine(parts['CNN'],parts['STT'],parts['bilateral'],w,b)
            side=w*parts['CNN']+(1-w)*parts['STT']
            half_diff=(parts['bilateral'][:,0]-parts['bilateral'][:,1]-side[:,0]+side[:,1])*b/2
            np.testing.assert_allclose(ensemble,side+np.column_stack([half_diff,-half_diff]),rtol=0,atol=1e-10)
            pred[mode][te]=ensemble
    assert count==108 and stock_gap<.0001 and all(np.isfinite(v).all() for v in pred.values())
    complete=np.array([np.min(visibility[person==p].mean(0))>=.75 for p in np.unique(person)])
    allrows=np.ones(len(y),bool)
    high=np.isin(person,np.unique(person)[complete])
    result=dict(people=len(np.unique(person)),records=len(y),checkpoints=count,per_arm_members=54,
                stock_raw_max_error=stock_gap,checkpoint_GDI_max_error=gap,
                metrics_order=['left','right','both'], all=summarize(y,pred['base'],pred['arm'],person,allrows),
                folds=[summarize(y,pred['base'],pred['arm'],person,fold==f) for f in range(5)],
                visibility_high=summarize(y,pred['base'],pred['arm'],person,high),
                visibility_lower=summarize(y,pred['base'],pred['arm'],person,~high),
                family={f:summarize(y,families['base'][f],families['arm'][f],person,allrows) for f in MODELS},
                input_sha256=hashlib.sha256((root/'inputs.npz').read_bytes()).hexdigest(),
                checkpoint_sha256=state_digests)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(result['all']))


if __name__=='__main__':
    main()
