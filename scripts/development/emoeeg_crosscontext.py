"""Reconstruct the EmoEEG-MC paper design and compare a source-only evaluation."""
import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC

CS = np.logspace(-3, 3, 7)
CONTEXTS = ('ima', 'vid')
TRIALS = ['sad4','sad5','sad8','dis4','dis5','dis8','fear4','fear5','fear8',
          'neu4','neu5','neu8','joy4','joy5','joy8','ten4','ten5','ten8','ins4','ins5','ins8']
REFERENCE = {('within',2):.667,('within',7):.289,('cross',2):.605,('cross',7):.215}


class FeatureUnpickler(pickle.Unpickler):
    """Read the pinned object-array release with only NumPy reconstruction allowed."""
    def find_class(self, module, name):
        if (module, name) in {('numpy','ndarray'),('numpy','dtype'),
                              ('numpy.core.multiarray','_reconstruct'),
                              ('numpy._core.multiarray','_reconstruct')}:
            return super().find_class(module,name)
        raise pickle.UnpicklingError(f'Unsupported feature global {module}.{name}')


def feature(path, kind, metadata):
    with path.open('rb') as stream:
        if path.stat().st_size != metadata['size'] or hashlib.file_digest(stream,'sha256').hexdigest() != metadata['sha256']:
            raise ValueError(f'Derivative integrity check failed: {path.name}')
        stream.seek(0)
        if np.lib.format.read_magic(stream) != (1,0):
            raise ValueError('Unexpected NumPy file format')
        shape, order, dtype = np.lib.format.read_array_header_1_0(stream)
        if dtype.hasobject:
            array = FeatureUnpickler(stream).load().item()[kind]
        else:
            stream.seek(0)
            array = np.load(stream, allow_pickle=False)
    return np.asarray(array).squeeze()


def load(root, inventory, readme, kind):
    manifest = json.loads(inventory.read_text())
    if manifest['git_commit'] != '83b5b7f28dea9964a5389509548219a27b755cc4':
        raise ValueError('Unexpected OpenNeuro commit')
    docs = readme.read_text()
    chronological = {int(i):ast.literal_eval(s) for i,s in
                     re.findall(r'^([0-9]+)\. `(\[.+\])`', docs, flags=re.M)}
    special = [ast.literal_eval(s) for s in re.findall(r'\*\*sub54 (?:Imagery|Video) sequence\*\*:.*?\n\s*`(\[.+\])`', docs)]
    data, order = np.empty((54,2,21,30,320),dtype='float32'), np.empty((54,2,21),dtype=int)
    excluded = {}
    for row in manifest['files']:
        if row['kind'] != kind:
            continue
        match = re.search(r'sub-(\d+)_ses-(ima|vid)_task',row['path'])
        pid, ctx = int(match[1]), CONTEXTS.index(match[2])
        array = feature(root/row['path'], kind, row)
        if pid > 54:
            excluded[f'sub-{pid:02d}/{match[2]}'] = dict(shape=list(array.shape),
                                                       nonfinite=int((~np.isfinite(array)).sum()))
            continue
        if array.shape != (64,630,5) or not np.isfinite(array).all():
            raise ValueError(f'Incomplete derivative in the author-documented complete cohort: {row["path"]}')
        data[pid-1,ctx] = array.transpose(1,0,2).reshape(21,30,320)
        chronology = chronological[pid] if pid != 54 else special[ctx]
        if set(chronology) != set(TRIALS):
            raise ValueError('Unexpected chronology')
        order[pid-1,ctx] = [chronology.index(trial) for trial in TRIALS]
    return data, order, excluded


def lds(x, initial_sequence_mean):
    # Released scalar state model, across seconds within one trial. Starting
    # the mean at zero after source normalization yields the causal variant.
    mean = x.mean(axis=-2) if initial_sequence_mean else np.zeros_like(x[...,0,:])
    variance = .01
    y = np.empty_like(x)
    for i in range(x.shape[-2]):
        gain = variance/(variance+1.)
        mean = mean + gain*(x[...,i,:]-mean)
        y[...,i,:] = mean
        variance = (1-gain)*variance+.0001
    return y


def normalize(x, chronology, mean, variance, reconstruction):
    if not reconstruction:
        return lds((x-mean)/np.sqrt(variance+1e-5),False)
    idx = np.argsort(chronology,axis=1)
    x_sorted = np.take_along_axis(x,idx[:,:,None,None],axis=1)
    n = np.arange(1,x.shape[1]+1)[None,:,None,None]
    run_mean = np.cumsum(x_sorted,axis=1)/n
    run_var = np.maximum(np.cumsum(x_sorted**2,axis=1)/n-run_mean**2,0)
    weight = .99**(n-1)
    x_sorted = (x_sorted-(weight*mean+(1-weight)*run_mean))/np.sqrt(weight*variance+(1-weight)*run_var+1e-5)
    normalized = np.take_along_axis(x_sorted,np.argsort(idx,axis=1)[:,:,None,None],axis=1)
    return lds(normalized.astype(np.float32),True)


def design(train, other, train_order, other_order, reconstruction):
    flat = train.reshape(-1,320)
    mean, variance = flat.mean(axis=0), flat.var(axis=0)
    tr = normalize(train,train_order,mean,variance,reconstruction)
    ot = normalize(other,other_order,mean,variance,reconstruction)
    return np.ascontiguousarray(tr.reshape(-1,320)), np.ascontiguousarray(ot.reshape(-1,320))


def classifier(c, x, y):
    model = LinearSVC(penalty=PENALTY,dual=False, C=c, random_state=5, tol=1e-3,max_iter=1000)
    with warnings.catch_warnings(record=True) as result:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x,y)
    return model, bool(result)


def tune(prepared):
    scores = []
    warnings_total = 0
    for c in CS:
        measured = []
        for x,y,val,target in prepared:
            model, failed = classifier(c,x,y)
            warnings_total += int(failed)
            measured.append(model.score(val,target))
        scores.append(np.mean(measured))
    return float(CS[np.argmax(scores)]), float(max(scores)), warnings_total


def outcome(model, x, y):
    correct = model.predict(x) == y
    return float(correct.mean()), int(correct.sum()), len(y)


def labels(classes):
    all_ = np.repeat(np.arange(7),3)
    use = np.flatnonzero(all_ != 3) if classes == 2 else np.arange(21)
    return use, (all_[use]>3).astype(int) if classes == 2 else all_


def within(data, order, src, classes, protocol, ids):
    reconstruction = protocol == 'paper_reconstruction'
    candidates, y = labels(classes)
    slot = candidates%3
    output = []
    for subject in ids:
        for fold in range(3):
            start = perf_counter()
            train = candidates[slot != fold]
            held = candidates[slot == fold]
            prepared = []
            for inner in sorted(set(slot)-{fold}):
                ti = candidates[(slot != fold)&(slot != inner)]
                vi = candidates[slot == inner]
                a,b = design(data[subject:subject+1,src,ti], data[subject:subject+1,src,vi],
                             order[subject:subject+1,src,ti],order[subject:subject+1,src,vi],reconstruction)
                prepared.append((a,np.repeat(y[(slot != fold)&(slot != inner)],30),b,np.repeat(y[slot == inner],30)))
            c, val, count = tune(prepared)
            x,z = design(data[subject:subject+1,src,train], data[subject:subject+1,1-src,held],
                         order[subject:subject+1,src,train],order[subject:subject+1,1-src,held],reconstruction)
            model, warning = classifier(c,x,np.repeat(y[slot != fold],30))
            accuracy,n_correct,n = outcome(model,z,np.repeat(y[slot == fold],30))
            output.append(dict(id=subject+1,fold=fold,accuracy=accuracy,n_correct=n_correct,windows=n,
                               C=c,inner_accuracy=val,convergence_warnings=count+int(warning),
                               nonzero_weights=int(np.count_nonzero(model.coef_)),elapsed_s=perf_counter()-start))
    return output


def cross(data, order, src, classes, protocol, ids):
    reconstruction = protocol == 'paper_reconstruction'
    keep,y = labels(classes)
    y = np.repeat(y,30)
    a, b = data[:,src][:,keep], data[:,1-src][:,keep]
    ao, bo = order[:,src][:,keep], order[:,1-src][:,keep]
    other = np.setdiff1d(np.arange(len(data)),ids)
    # Share inner selection across a block only when no member of that block is
    # used to select C. Each final outer model still excludes exactly one ID.
    valid = other[::5]
    train = np.setdiff1d(other,valid)
    x,z = design(a[train],a[valid],ao[train],ao[valid],reconstruction)
    c, val, count = tune([(x,np.tile(y,len(train)),z,np.tile(y,len(valid)))])
    output = []
    for subject in ids:
        start = perf_counter()
        fit = np.flatnonzero(np.arange(len(a)) != subject)
        x,z = design(a[fit],b[subject:subject+1],ao[fit],bo[subject:subject+1],reconstruction)
        model, warning = classifier(c,x,np.tile(y,len(fit)))
        accuracy,n_correct,n = outcome(model,z,y)
        output.append(dict(id=subject+1,fold=0,accuracy=accuracy,n_correct=n_correct,windows=n,
                           C=c,inner_accuracy=val,convergence_warnings=int(warning),
                           shared_inner_convergence_warnings=count,nonzero_weights=int(np.count_nonzero(model.coef_)),
                           elapsed_s=perf_counter()-start))
    return output


def dispatch(spec):
    scope,src,classes,protocol,ids = spec
    prepared, order = DATA
    train = within if scope=='within' else cross
    return [dict(scope=scope,direction=CONTEXTS[src]+'→'+CONTEXTS[1-src],classes=classes,
                 protocol=protocol,**r) for r in train(prepared,order,src,classes,protocol,ids)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--derivatives',type=Path,required=True)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--readme',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--kind',choices=['de','psd'],required=True)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--scope',choices=['within','cross','both'],default='both')
    parser.add_argument('--penalty',choices=['l1','l2'],default='l1')
    parser.add_argument('--resume-folds',type=Path)
    parser.add_argument('--last-blocks',type=int)
    args = parser.parse_args()
    os.umask(0o077)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    started = perf_counter()
    data, order, excluded = load(args.derivatives,args.manifest,args.readme,args.kind)
    global DATA, PENALTY
    DATA = data, order
    PENALTY = args.penalty
    scopes = ('within','cross') if args.scope == 'both' else (args.scope,)
    specs = [(scope,src,c,p,block) for scope in scopes for c in (2,7)
             for src in (0,1) for p in ('paper_reconstruction','source_only')
             for block in np.array_split(np.random.default_rng(2026).permutation(54),6)]
    records = []
    resumed = 0
    if args.resume_folds:
        saved = pd.read_csv(args.resume_folds)
        complete_specs = []
        for spec in specs:
            scope, src, classes, protocol, ids = spec
            match = saved.loc[saved.scope.eq(scope) & saved.direction.eq(CONTEXTS[src]+'→'+CONTEXTS[1-src]) &
                              saved.classes.eq(classes) & saved.protocol.eq(protocol) & saved.id.isin(ids+1)]
            expected = {(int(i)+1,f) for i in ids for f in range(1 if scope == 'cross' else 3)}
            if not match.duplicated(['id','fold']).any() and set(zip(match.id,match.fold)) == expected:
                records.extend(match.to_dict('records'))
                complete_specs.append(spec)
        resumed = len(complete_specs)
        complete_keys = {(*spec[:-1],tuple(spec[-1])) for spec in complete_specs}
        specs = [spec for spec in specs if (*spec[:-1],tuple(spec[-1])) not in complete_keys]
        print(json.dumps(dict(kind=args.kind,resumed_blocks=resumed,resumed_folds=len(records),
                              remaining_blocks=len(specs))),flush=True)
    if args.last_blocks:
        specs = specs[-args.last_blocks:]
        records = []
        resumed = 0
    import multiprocessing
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        tasks = [pool.submit(dispatch, spec) for spec in specs]
        for j, future in enumerate(as_completed(tasks),1):
            records.extend(future.result())
            if j%2==0 or j==len(tasks):
                print(json.dumps(dict(kind=args.kind,blocks=j+resumed,total_blocks=len(tasks)+resumed,
                                      outer_folds=len(records),elapsed_s=round(perf_counter()-started,2))),flush=True)
            temporary = args.out_dir/f'{args.kind}_folds_partial.tmp'
            pd.DataFrame(records).to_csv(temporary,index=False)
            temporary.replace(args.out_dir/f'{args.kind}_folds_partial.csv')
    folds = pd.DataFrame(records).sort_values(['protocol','scope','classes','direction','id','fold'])
    folds.to_csv(args.out_dir/f'{args.kind}_folds.csv',index=False)
    if args.last_blocks:
        return
    meta = dict(kind=args.kind,penalty=args.penalty,participants=54,excluded_incomplete=excluded,elapsed_s=perf_counter()-started,
                windows=30,channels=64,bands=5,resumed_blocks=resumed)
    report = []
    for (protocol,scope,cls),group in folds.groupby(['protocol','scope','classes']):
        subjects = group.groupby('id').accuracy.mean()
        rng = np.random.default_rng(2026)
        boot = rng.choice(subjects.to_numpy(),(6000,len(subjects)),replace=True).mean(axis=1)
        report.append(dict(kind=args.kind,protocol=protocol,scope=scope,classes=int(cls),
                           accuracy=float(subjects.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                           paper_de_reference=REFERENCE[scope,cls] if args.kind=='de' and args.penalty=='l1' else None,
                           folds=len(group),direction_accuracy=group.groupby('direction').accuracy.mean().to_dict(),
                           folds_with_recorded_solver_warning=int((group.convergence_warnings>0).sum())))
    (args.out_dir/f'{args.kind}_results.json').write_text(json.dumps(dict(meta=meta,results=report),indent=2))
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    main()
