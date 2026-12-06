"""Quantify selection bias with identical classifiers and trial-block permutations."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from emoeeg_crosscontext import CONTEXTS, CS, design, labels, load


def fit(x, y, penalty, c, tol, iterations):
    model = LinearSVC(penalty=penalty, C=c, dual=False, tol=tol, max_iter=iterations, random_state=5)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y)
    return model, int(model.n_iter_), any(issubclass(w.category, ConvergenceWarning) for w in captured)


def transform(data, order, pid, left, right, train, held):
    x, z = data[pid:pid+1,left,train], data[pid:pid+1,right,held]
    if CONFIG['representation'] in ('source_lds','adaptive_lds'):
        return design(x,z,order[pid:pid+1,left,train],order[pid:pid+1,right,held],
                      CONFIG['representation']=='adaptive_lds')
    if CONFIG['representation']=='trial_mean':
        x,z=x.mean(axis=-2),z.mean(axis=-2)
    x,z=x.reshape(-1,320),z.reshape(-1,320)
    if CONFIG['representation']=='raw':
        return x,z
    scale=StandardScaler().fit(x)
    return scale.transform(x),scale.transform(z)


def compute(key):
    pid, source, classes, fold = key
    data, order = DATA
    keep, target = labels(classes)
    slot = keep%3
    train, test = slot!=fold, slot==fold
    dst = source if CONFIG['context']=='within' else 1-source
    nwin=1 if CONFIG['representation']=='trial_mean' else 30
    train_y, test_y = np.repeat(target[train],nwin), np.repeat(target[test],nwin)
    x,z = transform(data,order,pid,source,dst,keep[train],keep[test])
    inner = []
    for inner_fold in sorted(set(slot)-{fold}):
        u,v = train & (slot!=inner_fold), slot==inner_fold
        xx, zz = transform(data,order,pid,source,source,keep[u],keep[v])
        inner.append((xx,np.repeat(target[u],nwin),zz,np.repeat(target[v],nwin)))
    cfgs, predictions = [], []
    for c in CS:
        clock=perf_counter()
        result=[]
        for a,b,d,e in inner:
            model,count,warning=fit(a,b,CONFIG['penalty'],c,CONFIG['tol'],CONFIG['max_iter'])
            result.append((float(model.score(d,e)),count,warning))
        model,n,itwarning=fit(x,train_y,CONFIG['penalty'],c,CONFIG['tol'],CONFIG['max_iter'])
        pred=model.predict(z)
        predictions.append(pred.reshape(-1,nwin))
        cfgs.append(dict(c=float(c), train_accuracy=float(model.score(x,train_y)),
                         accuracy=float(np.mean(pred==test_y)),inner_accuracy=float(np.mean([r[0] for r in result])),
                         outer_iterations=n,inner_iterations=[r[1] for r in result],
                         outer_warning=itwarning,inner_warnings=[r[2] for r in result],
                         elapsed_s=perf_counter()-clock))
    rng=np.random.default_rng(np.random.SeedSequence([2026,pid,source,classes,fold]))
    trial_y=target[test]
    shuffled=np.array([rng.permutation(trial_y) for _ in range(CONFIG['permutations'])])
    null=(np.array(predictions)[None,:,:,:]==shuffled[:,None,:,None]).mean(axis=(2,3))
    result=dict(id=pid+1,source=CONTEXTS[source],target=CONTEXTS[dst],classes=classes,fold=fold,
                trial_indices=keep[test].tolist(), configurations=cfgs)
    for key, indices in [('complete',list(range(len(CS)))),
                        ('converged_only',[i for i,d in enumerate(cfgs)
                                          if not d['outer_warning'] and not any(d['inner_warnings'])])]:
        if not indices:
            result[key]=None
            continue
        nested=max(indices,key=lambda i:cfgs[i]['inner_accuracy'])
        oracle=max(indices,key=lambda i:cfgs[i]['accuracy'])
        fixed=2 if 2 in indices else None
        result[key]=dict(
            fixed=cfgs[fixed]['accuracy'] if fixed is not None else None,
            nested=cfgs[nested]['accuracy'],oracle=cfgs[oracle]['accuracy'],
            nested_c=float(CS[nested]), oracle_c=float(CS[oracle]),
            null_nested=float(null[:,nested].mean()),
            null_oracle=float(null[:,indices].max(axis=1).mean()),
            oracle_inflation=cfgs[oracle]['accuracy']-cfgs[nested]['accuracy'])
    return result


def summarize(rows):
    aggregate={}
    for arm in ('complete','converged_only'):
        for cls in (2,7):
            records=[dict(id=r['id'],**r[arm]) for r in rows if r['classes']==cls and r[arm] is not None]
            if not records:
                continue
            frame=pd.DataFrame(records)
            method={}
            rng=np.random.default_rng(2026)
            for key in ('fixed','nested','oracle','null_nested','null_oracle','oracle_inflation'):
                subject=frame.groupby('id')[key].mean().dropna().to_numpy()
                if len(subject):
                    boot=rng.choice(subject,(5000,len(subject)),replace=True).mean(axis=1)
                    method[key]=dict(mean=float(subject.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),ids=len(subject))
            aggregate[f'{arm}/{cls}']=dict(folds=len(records),metrics=method,
                outer_warnings=sum(c['outer_warning'] for r in rows if r['classes']==cls for c in r['configurations']),
                inner_warnings=sum(sum(c['inner_warnings']) for r in rows if r['classes']==cls for c in r['configurations']))
    return aggregate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--penalty',choices=('l1','l2'),required=True)
    p.add_argument('--feature',choices=('de','psd'),default='de')
    p.add_argument('--representation',choices=('scaled','raw','trial_mean','source_lds','adaptive_lds'),default='scaled')
    p.add_argument('--context',choices=('within','cross'),default='cross')
    p.add_argument('--sample',choices=('choice','permutation','all'),default='choice')
    p.add_argument('--permutations',type=int,default=200)
    p.add_argument('--tol',type=float,default=.001)
    p.add_argument('--max-iter',type=int,default=1000)
    p.add_argument('--workers',type=int,default=6)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    global DATA, CONFIG
    root=Path(__file__).resolve().parents[1]
    phase2=root/'reports/reproduction_v2'
    DATA=load(root/'reports/habs_architecture_baselines/emoeeg_derivatives',
              phase2/'emoeeg_mc/derivative_manifest.json',phase2/'sources/EmoEEG-MC/Readme.md',args.feature)[:2]
    CONFIG={k:v for k,v in vars(args).items() if k not in ('out','workers')}
    CONFIG['seed']=2026
    rng=np.random.default_rng(2026)
    if args.sample=='all':
        ids=np.arange(54)
    elif args.sample=='choice':
        ids=np.sort(rng.choice(54,12,replace=False))
    else:
        ids=np.sort(rng.permutation(54)[:12])
    CONFIG['participants']=(ids+1).tolist()
    lock=args.out/'config.json'
    if lock.exists() and json.loads(lock.read_text())!=CONFIG:
        raise ValueError('Output binds a different experiment')
    lock.write_text(json.dumps(CONFIG,indent=2))
    jobs=[(int(i),s,c,f) for i in ids for s in range(2) for c in (2,7) for f in range(3)]
    folder=args.out/'folds'
    folder.mkdir(exist_ok=True)
    names={key:folder/('_'.join(map(str,key))+'.json') for key in jobs}
    pending=[key for key in jobs if not names[key].exists()]
    t=perf_counter()
    print(json.dumps(dict(pending=len(pending),total=len(jobs))),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        future={pool.submit(compute,key):key for key in pending}
        for i, f in enumerate(as_completed(future),1):
            path=names[future[f]]
            temp=path.with_suffix('.tmp')
            temp.write_text(json.dumps(f.result(),allow_nan=False))
            temp.replace(path)
            if i%24==0 or i==len(pending):
                print(json.dumps(dict(new_folds=i,elapsed_s=perf_counter()-t)),flush=True)
    rows=[json.loads(names[key].read_text()) for key in jobs]
    (args.out/'results.json').write_text(json.dumps(dict(config=CONFIG,elapsed_s=perf_counter()-t,
                                                         results=summarize(rows)),indent=2))
    pd.DataFrame([dict(id=r['id'],source=r['source'],target=r['target'],classes=r['classes'],fold=r['fold'],
                       **c) for r in rows for c in r['configurations']]).to_csv(args.out/'configurations.csv',index=False)


if __name__=='__main__':
    main()
