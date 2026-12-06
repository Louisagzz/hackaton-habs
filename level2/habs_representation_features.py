"""Build fixed HABS EEG ablation and connectivity representations."""
import argparse
from itertools import combinations_with_replacement
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import dpss

from habs_rest_covariance import correlation, matrix_function
from signals import BANDS

REGIONS = {
    'frontal': ('Fp','AF','F'),
    'central': ('FC','C','CP'),
    'temporal': ('FT','T','TP'),
    'posterior': ('P','PO','O'),
}
CONNECTIVITY_CHANNELS = {
    'frontal': ('Fp1','Fp2','F3','F4','Fz'),
    'central': ('C3','C4','FCz','CP1','CP2'),
    'temporal': ('FT7','FT8','T7','T8','TP7','TP8'),
    'posterior': ('P3','P4','Pz','O1','O2'),
}


def region_indices(names):
    groups = dict(zip(REGIONS,[[] for _ in REGIONS]))
    for i,name in enumerate(names):
        prefix=name.rstrip('0123456789z')
        found=[r for r,prefixes in REGIONS.items() if prefix in prefixes]
        if len(found)!=1:
            raise ValueError(f'Unmapped electrode {name}')
        groups[found[0]].append(i)
    return groups


def synchrony(x, frequencies, a, b):
    # Frequency-averaged cross-spectrum per nonoverlapping window and taper.
    z=x[...,frequencies]
    cross=(z[:,:,a,:]*z[:,:,b,:].conj()).imag.mean(axis=-1)
    aggregate=cross.sum(axis=1)
    squares=np.square(cross).sum(axis=1)
    denom=np.square(np.abs(cross).sum(axis=1))-squares
    return np.divide(np.square(aggregate)-squares,denom,out=np.zeros_like(aggregate),
                     where=denom>np.finfo(cross.dtype).tiny)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    meta=json.loads((args.data/'complete.json').read_text())
    names=meta['channels']
    fs=meta['sampling_hz']
    groups=region_indices(names)
    selectors=[(k,np.array(v)) for k,v in groups.items()]
    wave=np.load(args.data/'wave.npy',mmap_mode='r')
    available=np.load(args.data/'available.npy')
    if not available.all():
        raise ValueError('Channel coverage differs from the frozen 62-EEG panel')
    spectral=np.load(args.data/'spectral.npy',mmap_mode='r').reshape(len(wave),len(names),8,10)
    features={}
    full=spectral.mean(axis=2)
    features['spectral_all']=full.reshape(len(wave),-1)
    for i, band in enumerate(BANDS):
        remaining=[j for j in range(10) if j not in (i,i+5)]
        features[f'band_{band}']=full[:,:,[i,i+5]].reshape(len(wave),-1)
        features[f'without_{band}']=full[:,:,remaining].reshape(len(wave),-1)
    for region,idx in selectors:
        others=np.setdiff1d(np.arange(len(names)),idx)
        features[f'region_{region}']=full[:,idx,:].reshape(len(wave),-1)
        features[f'without_{region}']=full[:,others,:].reshape(len(wave),-1)
    selected=[c for electrodes in CONNECTIVITY_CHANNELS.values() for c in electrodes]
    mapping={n:r for r,chs in CONNECTIVITY_CHANNELS.items() for n in chs}
    channel_idx=[names.index(c) for c in selected]
    ea,eb=np.triu_indices(len(selected),1)
    edge_group=[tuple(sorted((mapping[selected[i]],mapping[selected[j]]))) for i,j in zip(ea,eb)]
    labels=[tuple(sorted(pair)) for pair in combinations_with_replacement(REGIONS,2)]
    edge_masks=[np.array([k==group for k in edge_group]) for group in labels]
    tapers=dpss(fs,2,Kmax=3).astype(np.float32)
    freqs=np.fft.rfftfreq(fs,1./fs)
    spectral_links, covariance=[],[]
    # Summarize within- and between-region edges per band, unlike Phase 3's broadband log covariance.
    covariance_pairs=list(combinations_with_replacement(range(len(selectors)),2))
    covariance_masks=[(selectors[a][1],selectors[b][1]) for a,b in covariance_pairs]
    filters=[butter(3,list(lim),btype='bandpass',fs=fs,output='sos') for lim in BANDS.values()]
    for start_row in range(0,len(wave),64):
        x=wave[start_row:start_row+64]
        y=x[:,channel_idx].reshape(len(x),len(selected),8,fs).transpose(0,2,1,3)
        fft=np.fft.rfft((y[:,:,None,:,:]*tapers[None,None,:,None,:]),axis=-1)
        fft=fft.reshape(len(x),24,len(selected),-1)
        linked=[]
        for lo,hi in BANDS.values():
            v=synchrony(fft,(freqs>=lo)&(freqs<hi),ea,eb)
            linked.extend(v[:,mask].mean(axis=1) for mask in edge_masks)
        spectral_links.append(np.stack(linked,axis=1))
        band_parts=[]
        for sos in filters:
            filtered=sosfiltfilt(sos,x,axis=-1)
            log=matrix_function(correlation(filtered),np.log)
            # Non-diagonal, region-pair means plus dispersion retain weak
            # long-range association without fitting a data-dependent graph.
            for a,b in covariance_masks:
                block=log[:,a[:,None],b]
                values=block[:,np.triu_indices(len(a),1)[0],np.triu_indices(len(a),1)[1]] if np.array_equal(a,b) else block.reshape(len(x),-1)
                band_parts.extend([values.mean(axis=1),values.std(axis=1)])
        covariance.append(np.stack(band_parts,axis=1).astype('float32'))
        if start_row%2048==0:
            print(json.dumps(dict(processed=min(len(wave),start_row+64),elapsed_s=perf_counter()-start)),flush=True)
    features['dwpli_regional']=np.concatenate(spectral_links)
    features['band_logcov_regional']=np.concatenate(covariance)
    for name,x in features.items():
        if not np.isfinite(x).all():
            raise ValueError(f'Nonfinite representation {name}')
        np.save(args.out/f'{name}.npy',x)
    (args.out/'features.json').write_text(json.dumps(dict(shapes={k:list(v.shape) for k,v in features.items()},
        region_channels={k:[names[i] for i in v] for k,v in groups.items()},bands=BANDS,
        connectivity_channels=CONNECTIVITY_CHANNELS,covariance_shrinkage=.1,
        connectivity_region_pairs=labels,tapers=3,seconds=8,elapsed_s=perf_counter()-start),indent=2))


if __name__=='__main__':
    main()
