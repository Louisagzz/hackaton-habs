"""Cache pinned LaBraM intermediate tokens and strictly pre-video rest embeddings."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import gcd
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import pyedflib
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

from crossday_full_design import sha256
from habs_architecture_data import LABELS, bdf_samples, digital_window
from pilot import audit_header
from signals import sample_window


def encoder(source):
    import torch
    sys.path.insert(0,str(source))
    from modeling_finetune import labram_base_patch200_200
    from electrodes import standard_1020

    checkpoint=source/'labram-base.pth'
    pinned=json.loads((source/'foundation_provenance.json').read_text())
    if sha256(checkpoint)!=pinned['weights_sha256']:
        raise ValueError('Author checkpoint changed')
    with torch.serialization.safe_globals([
        (np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),
        np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType,np.dtypes.Int64DType,argparse.Namespace,
    ]):
        raw=torch.load(checkpoint,map_location='cpu',weights_only=True)['model']
    weights={k.removeprefix('student.'):v for k,v in raw.items() if k.startswith('student.')}
    model=labram_base_patch200_200(num_classes=0,use_mean_pooling=False,init_values=.1,
                                   qkv_bias='blocks.0.attn.q_bias' in weights)
    model.load_state_dict({k:weights[k] for k in model.state_dict()},strict=True)
    meta=json.loads((source/'native_complete.json').read_text())
    names=meta['channels']
    return model,names,[0]+[standard_1020.index(n.upper())+1 for n in names]


def prepare_tokens(model, x, channels, depth):
    import torch
    batch,n,width=x.shape
    steps=width//200
    x=model.patch_embed(x.reshape(batch,n,steps,200))
    x=torch.cat([model.cls_token.expand(batch,-1,-1),x],dim=1)
    pp=model.pos_embed[:,channels]
    pos=pp[:,1:].unsqueeze(2).expand(batch,-1,steps,-1).flatten(1,2)
    x=x+torch.cat([pp[:,:1].expand(batch,-1,-1),pos],dim=1)
    time=model.time_embed[:,:steps].unsqueeze(1).expand(batch,n,-1,-1).flatten(1,2)
    x[:,1:]+=time
    for block in model.blocks[:depth]:
        x=block(x,rel_pos_bias=None)
    return x


def task(source,data,out,device):
    import torch
    started=perf_counter()
    model,names,channels=encoder(source)
    model.eval().to(device)
    rows=pd.read_csv(data/'rows.csv')
    rows=rows.loc[rows.participant_split.eq('train')]
    slots=rows.slot.to_numpy()
    if len(slots)!=7953 or rows.participant_id.nunique()!=87:
        raise ValueError('Task cache must contain only the frozen 87 training participants')
    x=np.load(source/'native_200hz.npy',mmap_mode='r')
    width=1+len(names)*8
    hidden=np.lib.format.open_memmap(out/'task_block10.npy',mode='w+',dtype='float16',shape=(len(slots),width,200))
    patches=np.lib.format.open_memmap(out/'task_patch_pool.npy',mode='w+',dtype='float16',shape=(len(slots),8,200))
    frozen=np.empty((len(slots),200),dtype=np.float32)
    quality=np.empty((len(slots),2),dtype=np.float32)
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(slots),32):
            raw=np.array(x[slots[start:start+32]])
            signal=torch.from_numpy(raw).to(device)/100.
            tokens=prepare_tokens(model,signal,channels,10)
            hidden[start:start+len(raw)]=tokens.half().cpu().numpy()
            for block in model.blocks[10:]:
                tokens=block(tokens,rel_pos_bias=None)
            rep=model.norm(tokens[:,1:]).float().reshape(len(raw),len(names),8,200)
            patches[start:start+len(raw)]=rep.mean(dim=1).half().cpu().numpy()
            frozen[start:start+len(raw)]=rep.mean(dim=(1,2)).cpu().numpy()
            quality[start:start+len(raw)]=np.stack((np.log1p(np.sqrt(np.mean(raw**2,axis=(1,2)))),
               np.log1p(np.sqrt(np.mean(np.diff(raw,axis=-1)**2,axis=(1,2))))),axis=1)
    hidden.flush()
    patches.flush()
    np.save(out/'task_mean.npy',frozen)
    np.save(out/'task_quality.npy',quality)
    np.save(out/'task_slots.npy',slots)
    reference=np.load(source/'labram_author_embeddings.npy')[slots]
    (out/'task_complete.json').write_text(json.dumps(dict(trials=len(slots),transformer_tokens=width,
          max_abs_cached_vs_phase4=float(np.max(np.abs(reference-frozen))),
          mean_abs_cached_vs_phase4=float(np.mean(np.abs(reference-frozen))),
          elapsed_s=perf_counter()-started,peak_mib=torch.cuda.max_memory_allocated(device)/2**20),indent=2))


def rest_signal(selection,names):
    path=LABELS.parent/selection['metadata_path']
    meta=json.loads(path.read_text())['dataset_export']
    rs,ts=meta['segments']['resting-state'],meta['segments']['emotion-video']
    if rs['metadata_time_origin_s']+rs['duration_s']>ts['metadata_time_origin_s']:
        raise ValueError('Rest is not before the task segment')
    file=path.parent/rs['file']
    mapping=json.loads((path.parent/rs['record_map']).read_text())
    raw=np.empty((len(names),3200),dtype=np.float32)
    with pyedflib.EdfReader(str(file)) as reader:
        _,mapped=audit_header(reader,file,mapping,rs,{})
        channels={c['name']:c for c in mapped if c['modality']=='EEG' and c['header_ok'] and c['map_unit']=='uV'}
        buf,offsets,counts=bdf_samples(file,reader)
        for j,n in enumerate(names):
            c=channels[n]
            i,rate=c['index'],int(c['fs'])
            a,b=sample_window(5.,21.,rate,[c['valid']])
            d=digital_window(buf,offsets,counts,i,np.arange(a,b))
            low,high=reader.getDigitalMinimum(i),reader.getDigitalMaximum(i)
            if ((d<=low)|(d>=high)).mean()>.01 or (np.diff(d)==0).mean()>=.99:
                raise ValueError('Rest channel failed rail/flat QC')
            plow,phigh=reader.getPhysicalMinimum(i),reader.getPhysicalMaximum(i)
            x=(d-low)*((phigh-plow)/(high-low))+plow
            g=gcd(rate,200)
            raw[j]=resample_poly(x,200//g,rate//g,padtype='line')
    return raw


def rest(source,data,out,device):
    import torch
    started=perf_counter()
    m,names,channels=encoder(source)
    manifest=json.loads((data/'manifest.json').read_text())
    sessions=[s for s in manifest['participants'] if s['split']=='train']
    if len(sessions)!=181:
        raise ValueError('Unexpected resting-state training scope')
    with ProcessPoolExecutor(max_workers=4) as pool:
        x=np.stack(list(pool.map(rest_signal,sessions,[names]*len(sessions))))
    x=x.reshape(len(x),len(names),2,1600).transpose(0,2,1,3).reshape(-1,len(names),1600)
    x=sosfiltfilt(butter(4,[.1,75],btype='bandpass',fs=200,output='sos'),x,axis=-1)
    b,a=iirnotch(50,Q=30,fs=200)
    x=filtfilt(b,a,x,axis=-1)
    m.eval().to(device)
    chunks=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for batch in np.array_split(x,20):
            wave=torch.tensor(np.ascontiguousarray(batch),dtype=torch.float32,device=device)/100.
            patch=m.forward_features(wave.reshape(len(wave),len(names),8,200),input_chans=channels,return_patch_tokens=True)
            chunks.append(patch.float().mean(dim=1).cpu().numpy())
    embedding=np.concatenate(chunks).reshape(len(sessions),2,200).mean(axis=1)
    q=np.log1p(np.sqrt(np.mean(x**2,axis=(1,2)))).reshape(len(sessions),2)
    table=pd.DataFrame(sessions)[['participant_id','day']]
    table.to_csv(out/'rest_sessions.csv',index=False)
    np.save(out/'rest_embeddings.npy',embedding)
    np.save(out/'rest_quality.npy',q)
    (out/'rest_complete.json').write_text(json.dumps(dict(sessions=len(sessions),
          elapsed_s=perf_counter()-started,peak_mib=torch.cuda.max_memory_allocated(device)/2**20,
          window_s=[5,21],samples_per_window=1600,patches_per_session=16),indent=2))


def patches(source,data,out,device):
    import torch
    if (out/'patches_complete.json').is_file():
        return
    begin=perf_counter()
    model,_,_=encoder(source)
    model.eval().to(device)
    hidden=np.load(out/'task_block10.npy',mmap_mode='r')
    f=np.lib.format.open_memmap(out/'task_patch_full.npy',mode='w+',dtype='float16',
                                shape=(len(hidden),hidden.shape[1]-1,hidden.shape[2]))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for start in range(0,len(hidden),32):
            x=torch.tensor(np.array(hidden[start:start+32]),dtype=torch.float32,device=device)
            for block in model.blocks[10:]:
                x=block(x,rel_pos_bias=None)
            f[start:start+len(x)]=model.norm(x[:,1:]).half().cpu().numpy()
    f.flush()
    (out/'patches_complete.json').write_text(json.dumps(dict(shape=list(f.shape),
         elapsed_s=perf_counter()-begin,peak_mib=torch.cuda.max_memory_allocated(device)/2**20),indent=2))


def main():
    import torch
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['task','rest','patches'])
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    a.out.mkdir(parents=True,exist_ok=True)
    device=torch.device(f'cuda:{a.gpu}')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    if not (a.out/f'{a.stage}_complete.json').exists():
        {'task':task,'rest':rest,'patches':patches}[a.stage](a.source,a.data,a.out,device)


if __name__=='__main__':
    main()
