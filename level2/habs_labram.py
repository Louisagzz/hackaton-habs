"""Extract pinned author LaBraM representations from native HABS EEG."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from math import gcd
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from crossday_full_design import sha256
from habs_architecture_data import bdf_samples, digital_window, files_for
from pilot import audit_header
from signals import sample_window

FS=200


def recording(out, selection, names, windows):
    file, record_map, segment=files_for(selection)
    mapping=json.loads(record_map.read_text())
    slots=np.array([t[0] for t in windows])
    signals=np.empty((len(windows),len(names),1600),dtype=np.float32)
    with pyedflib.EdfReader(str(file)) as reader:
        _, mapped=audit_header(reader,file,mapping,segment,{})
        channels={r['name']:r for r in mapped if r['modality']=='EEG' and r['header_ok'] and r['map_unit']=='uV'}
        disk,offsets,counts=bdf_samples(file,reader)
        for j,name in enumerate(names):
            c=channels[name]
            i,rate=c['index'],int(c['fs'])
            starts,ends=np.array([sample_window(a,b,rate,[c['valid']]) for _,a,b in windows]).T
            if not np.all(ends-starts==rate*8):
                raise ValueError('Unexpected duration in frozen window')
            d=digital_window(disk,offsets,counts,i,starts[:,None]+np.arange(rate*8))
            dlow,dhigh=reader.getDigitalMinimum(i),reader.getDigitalMaximum(i)
            plow,phigh=reader.getPhysicalMinimum(i),reader.getPhysicalMaximum(i)
            values=(d-dlow)*((phigh-plow)/(dhigh-dlow))+plow
            divisor=gcd(FS,rate)
            signals[:,j]=resample_poly(values,FS//divisor,rate//divisor,axis=-1,padtype='line')
    signals=sosfiltfilt(butter(4,[.1,75],btype='bandpass',fs=FS,output='sos'),signals,axis=-1)
    nb,na=iirnotch(50,Q=30,fs=FS)
    signals=filtfilt(nb,na,signals,axis=-1)
    array=np.lib.format.open_memmap(out/'native_200hz.npy',mode='r+')
    array[slots]=signals.astype(np.float32)
    return len(windows)


def extract(data,out):
    if (out/'native_complete.json').is_file():
        return
    started=perf_counter()
    manifest=json.loads((data/'manifest.json').read_text())
    rows=pd.read_csv(data/'rows.csv')
    names=json.loads((data/'complete.json').read_text())['channels']
    if not np.load(data/'available.npy').all() or len(names)!=62:
        raise ValueError('Foundation inference requires the matched complete EEG corpus')
    sessions=manifest['participants']
    if len(sessions)!=226 or {s['split'] for s in sessions}!={'train','validation'}:
        raise ValueError('Manifest includes sessions outside development')
    shape=(len(rows),len(names),1600)
    array=np.lib.format.open_memmap(out/'native_200hz.npy',mode='w+',dtype='float32',shape=shape)
    del array
    jobs=[]
    columns=['slot','window_relative_start_s','window_relative_end_s']
    for s in sessions:
        query=rows.loc[rows.participant_id.eq(s['participant_id'])&rows.day.eq(s['day']),columns]
        jobs.append(list(query.itertuples(index=False,name=None)))
    if len(rows)!=sum(map(len,jobs)) or rows.slot.duplicated().any():
        raise ValueError('Invalid trial tensor routing')
    count=0
    with ProcessPoolExecutor(max_workers=6) as pool:
        for i,done in enumerate(as_completed([pool.submit(recording,out,s,names,w) for s,w in zip(sessions,jobs)]),1):
            count+=done.result()
            if i%30==0:
                print(json.dumps(dict(sessions=i,trials=count,elapsed_s=perf_counter()-started)),flush=True)
    if count!=len(rows):
        raise ValueError('Extraction did not cover all frozen trials')
    (out/'native_complete.json').write_text(json.dumps(dict(shape=list(shape),channels=names,
        rows_sha256=sha256(data/'rows.csv'),elapsed_s=perf_counter()-started,
        bandpass_hz=[.1,75],notch_hz=50,units='microvolts',native_sampling_verified=True),indent=2))


def infer(data,out,gpu):
    import torch

    sys.path.insert(0,str(out))
    from electrodes import standard_1020
    from modeling_finetune import labram_base_patch200_200
    state=json.loads((out/'native_complete.json').read_text())
    if state['rows_sha256']!=sha256(data/'rows.csv'):
        raise ValueError('Foundation row order changed')
    channels=[0]+[standard_1020.index(n.upper())+1 for n in state['channels']]
    if len(set(channels))!=len(channels):
        raise ValueError('Ambiguous foundation channel positions')
    target=out/'labram-base.pth'
    with torch.serialization.safe_globals([
        (np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,
        np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,argparse.Namespace,
    ]):
        raw=torch.load(target,map_location='cpu',weights_only=True)['model']
    weights={k.removeprefix('student.'):v for k,v in raw.items() if k.startswith('student.')}
    model=labram_base_patch200_200(num_classes=0,use_mean_pooling=False,init_values=.1,
                                   qkv_bias='blocks.0.attn.q_bias' in weights)
    expected=set(model.state_dict())
    if expected-set(weights):
        raise ValueError(f'Missing pretrained parameters: {sorted(expected-set(weights))}')
    model.load_state_dict({k:weights[k] for k in expected},strict=True)
    device=torch.device(f'cuda:{gpu}')
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.set_num_threads(2)
    model.eval().to(device)
    bf16=torch.cuda.is_bf16_supported()
    raw_x=np.load(out/'native_200hz.npy',mmap_mode='r')
    slots=np.array_split(np.arange(len(raw_x)),3)[gpu]
    started=perf_counter()
    samples=[]
    result=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=bf16):
        for i,idx in enumerate(np.array_split(slots,max(1,(len(slots)+23)//24))):
            x=torch.from_numpy(np.array(raw_x[idx])).to(device)/100.
            output=model.forward_features(x.reshape(len(x),len(channels)-1,8,200),
                                          input_chans=channels,return_patch_tokens=True)
            result.append(output.float().mean(dim=1).cpu().numpy())
            if i%25==0:
                s=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=utilization.gpu',
                                           '--format=csv,noheader,nounits'],text=True)
                samples.append(int(s.strip()))
    emb=np.concatenate(result)
    if emb.shape!=(len(slots),200) or not np.isfinite(emb).all():
        raise ValueError('Nonfinite or incomplete embedding')
    np.save(out/f'labram_shard_{gpu}.npy',emb)
    (out/f'shard_{gpu}.json').write_text(json.dumps(dict(gpu=gpu,start=int(slots[0]),end=int(slots[-1])+1,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,elapsed_s=perf_counter()-started,
        parameters=sum(p.numel() for p in model.parameters()),bf16=bf16,utilization_samples=samples),indent=2))


def combine(data,out):
    started=0
    ids=[]
    shards=[]
    for gpu in range(3):
        m=json.loads((out/f'shard_{gpu}.json').read_text())
        if started!=m['start']:
            raise ValueError('Foundation shard routing differs')
        started=m['end']
        shards.append(np.load(out/f'labram_shard_{gpu}.npy'))
        ids.append(m)
    whole=np.concatenate(shards)
    if len(whole)!=len(pd.read_csv(data/'rows.csv')):
        raise ValueError('Foundation embeddings have missing rows')
    np.save(out/'labram_author_embeddings.npy',whole)
    (out/'foundation_provenance.json').write_text(json.dumps(dict(
        author_commit='c431221e6cfd23dbfa9950e0180682fb322b0548',license='MIT',
        weights_sha256=sha256(out/'labram-base.pth'),representation='author student encoder, pooled normalized patch tokens',
        embeddings_sha256=sha256(out/'labram_author_embeddings.npy'),shape=list(whole.shape),shards=ids),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['extract','infer','combine'])
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=[0,1,2],default=0)
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(exist_ok=True,parents=True)
    if a.stage=='infer':
        infer(a.data,a.out,a.gpu)
    elif a.stage=='extract':
        extract(a.data,a.out)
    else:
        combine(a.data,a.out)


if __name__=='__main__':
    main()
