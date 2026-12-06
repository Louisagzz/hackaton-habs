"""Extract the frozen TSMMF EEG representation on the existing development corpus."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from crossday_full_design import sha256
from habs_architecture_train import MODELS, load_inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'embeddings_provenance.json').exists():
        return
    source=Path(__file__).resolve().parents[1]/'reports/habs_architecture_baselines'
    data=source/'data'
    directory=source/'results/tsmmf_residual'
    checkpoint=directory/'model.pt'
    original=json.loads((directory/'metrics.json').read_text())
    if sha256(checkpoint)!=original['checkpoint_sha256']:
        raise ValueError('Frozen encoder has changed')
    dev=torch.device(f'cuda:{args.gpu}')
    torch.cuda.set_device(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    started=perf_counter()
    rows,x,_,mean,scale=load_inputs(data,False,dev)
    trained=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if not np.array_equal(mean,trained['mean'].numpy()) or not np.array_equal(scale,trained['scale'].numpy()):
        raise ValueError('Input normalization differs from checkpoint')
    if set(rows.participant_split)!={'train','validation'}:
        raise ValueError('Unexpected recording population')
    model=MODELS['tsmmf'](x.shape[2]).to(dev)
    model.load_state_dict(trained['state_dict'])
    model.eval()
    result=[]
    def save_input(module, inputs):
        result.append(inputs[0].float().cpu().numpy())
    hook=model.head[0].register_forward_pre_hook(save_input)
    gpu_samples=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=original['bf16']):
        for i,batch in enumerate(x.split(64)):
            model(batch)
            if i%16==0:
                u=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=utilization.gpu',
                                           '--format=csv,noheader,nounits'],text=True)
                gpu_samples.append(int(u.strip()))
    hook.remove()
    embedded=np.concatenate(result)
    np.save(args.out/'embeddings_internal.npy',embedded)
    provenance=dict(shape=list(embedded.shape),model='frozen TSMMF-inspired residual',gpu=args.gpu,
        parameters=sum(q.numel() for q in model.parameters()),training_epochs=0,
        inference_elapsed_s=perf_counter()-started,peak_allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20,
        utilization_percent_samples=gpu_samples,weights_sha256=sha256(checkpoint),
        row_index_sha256=sha256(data/'rows.csv'),embedding_sha256=sha256(args.out/'embeddings_internal.npy'))
    (args.out/'embeddings_provenance.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps(provenance),flush=True)


if __name__=='__main__':
    main()
