"""Fit independent Phase 5 LaBraM adaptation tracks inside training participants."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
from types import MethodType

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from crossday_full_design import sha256
from habs_crossday_baseline import stimulus_predictions
from habs_phase5_cache import encoder
from habs_phase5_protocol import SEEDS, TRACKS


def participant_metric(y, pred, groups):
    err=(y-pred.clamp(1,9)).abs()
    return (torch.zeros(len(groups.bincount()),device=y.device)
            .scatter_add_(0,groups,err)/groups.bincount()).mean().item()


def attention_fast(self,x,rel_pos_bias=None,**_):
    b,n,d=x.shape
    assert rel_pos_bias is None and self.relative_position_bias_table is None
    bias=None if self.q_bias is None else torch.cat((self.q_bias,torch.zeros_like(self.v_bias),self.v_bias))
    q,k,v=F.linear(x,self.qkv.weight,bias).reshape(b,n,3,self.num_heads,-1).permute(2,0,3,1,4)
    q=self.q_norm(q).type_as(v)
    k=self.k_norm(k).type_as(v)
    hd=q.shape[-1]
    if hd%8:
        pad=8-hd%8
        q,k,v=(F.pad(a,(0,pad)) for a in (q,k,v))
    z=F.scaled_dot_product_attention(q,k,v,scale=self.scale,dropout_p=0.)[...,:hd]
    return self.proj_drop(self.proj(z.transpose(1,2).reshape(b,n,-1)))


class LowRank(nn.Module):
    """Rank-four weight delta on an otherwise frozen author projection."""
    def __init__(self,weight):
        super().__init__()
        self.a=nn.Parameter(torch.empty(4,weight.shape[1]))
        self.b=nn.Parameter(torch.zeros(weight.shape[0],4))
        nn.init.kaiming_uniform_(self.a,a=5**.5)

    def forward(self,weight):
        return weight+self.b@self.a


class Predictor(nn.Module):
    def __init__(self,name,input_dim,source):
        super().__init__()
        self.name=name
        if name in ('patch_attention','patch_attention_full'):
            self.token_score=nn.Sequential(nn.Linear(200,32),nn.Tanh(),nn.Linear(32,1))
        if name in ('last_two','lora'):
            model,_,_=encoder(source)
            self.blocks=nn.ModuleList(model.blocks[10:] if name=='last_two' else model.blocks[10:])
            self.last_norm=model.norm
            for block in self.blocks:
                block.attn.forward=MethodType(attention_fast,block.attn)
            if name=='lora':
                self.blocks.requires_grad_(False)
                self.last_norm.requires_grad_(False)
                for projection in (self.blocks[-1].attn.qkv,self.blocks[-1].attn.proj):
                    parametrize.register_parametrization(projection,'weight',LowRank(projection.weight))
        if name=='film':
            self.film=nn.Linear(200,400)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
        if name=='quality':
            self.gate=nn.Linear(4,1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        self.project=nn.Sequential(nn.Linear(input_dim,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.2))
        self.head=nn.Linear(64,2)

    def forward(self,x,rest,quality):
        if self.name in ('patch_attention','patch_attention_full'):
            x=(x*self.token_score(x).softmax(dim=1)).sum(dim=1)
        elif self.name in ('last_two','lora'):
            for block in self.blocks:
                x=block(x,rel_pos_bias=None)
            x=self.last_norm(x[:,1:]).float().mean(dim=1)
        elif self.name=='rest_difference':
            x=x-rest
        elif self.name in ('rest_concat','quality'):
            x=torch.cat((x,rest),dim=-1)
        elif self.name=='film':
            scale,bias=self.film(rest).chunk(2,dim=-1)
            x=x*(1+.25*scale.tanh())+.25*bias.tanh()
        z=self.project(x)
        result=self.head(z)
        if self.name=='quality':
            result=torch.cat((result[:,:1],result[:,1:]*self.gate(quality).sigmoid()),dim=-1)
        return result.float(),z.float()


def standard(x,fit):
    data=x[fit]
    if x.ndim==3:
        data=data.reshape(-1,x.shape[-1])
    mean=data.mean(dim=0)
    scale=data.std(dim=0).clamp_min(.01)
    return ((x-mean)/scale).clamp(-8,8),dict(mean=mean.cpu(),scale=scale.cpu())


def crossfit(rows, fit, fold):
    y=np.full(len(rows),np.nan)
    seed=np.random.default_rng(9120+fold)
    ids=rows.iloc[fit].participant_id.unique()
    for ids_valid in np.array_split(seed.permutation(ids),3):
        match=rows.iloc[fit].participant_id.isin(ids_valid)
        a,b=fit[~match],fit[match]
        prior,_=stimulus_predictions(rows.iloc[a],rows.iloc[b])
        y[b]=rows.target.to_numpy()[b]-prior
    return y


def order_inputs(rows, x):
    out=x.copy()
    chronology=rows.sort_values(['participant_id','day','window_relative_start_s'])
    for _,part in chronology.groupby(['participant_id','day']):
        ix=part.index.to_numpy()
        for j in range(1,len(ix)):
            changes=x[ix[max(0,j-10):j]].mean(axis=0)
            out[ix[j]]-=changes
    return out


def older_trials(rows, fit):
    source=rows.iloc[fit].copy()
    result=np.full(len(rows),-1,dtype=int)
    for _,ids in source.groupby('participant_id',sort=True):
        first=ids[ids.day.eq(ids.day.min())].sort_values('window_relative_start_s').index.to_numpy()
        for j,ix in enumerate(ids.index):
            if rows.iloc[ix].day>ids.day.min():
                result[ix]=first[j%min(10,len(first))]
    return result


def other_loss(name, z,y,idx,metadata):
    day,cohort,pid,video=metadata
    if name=='invariant':
        code=torch.cat([F.one_hot(day[idx],4),F.one_hot(cohort[idx],int(cohort.max())+1)],dim=1).float()
        code=code-code.mean(dim=0)
        y=y-y.mean()
        z=z-z.mean(dim=0)
        z=z-y[:,None]*(y@z)[None,:]/(y.square().sum()+1.e-6)
        return .05*(code.T@z/len(idx)).square().mean()
    if name=='contrastive':
        dist=(y[:,None]-y[None,:]).abs()
        valid=(day[idx,None]!=day[idx][None,:])&(pid[idx,None]!=pid[idx][None,:])&(video[idx,None]!=video[idx][None,:])
        positive=valid & (dist<.5)
        negative=valid & (dist>1.75)
        sim=F.normalize(z,dim=1) @ F.normalize(z,dim=1).T
        pos=((1-sim)*positive).sum()/positive.sum().clamp_min(1)
        neg=(F.relu(sim-.15)*negative).sum()/negative.sum().clamp_min(1)
        return .02*(pos+neg)
    return z.sum()*0.


def run_fit(name,tensors,metadata,rows,fold,seed,protocol,source,device,output):
    out=output/name/f"fold_{fold['fold']}_seed_{seed}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').is_file():
        return
    clock=perf_counter()
    torch.manual_seed(seed)
    def ids(part):
        return np.flatnonzero(rows.participant_id.isin(fold[part]))
    fit,inner,held=(ids(p) for p in ('fit','inner','outer'))
    if len(fit)==0 or any(set(a)&set(b) for a,b in ((fit,inner),(fit,held),(inner,held))):
        raise ValueError('Participant routing overlap')
    x,r,q=tensors
    if name not in ('last_two','lora'):
        x,xscale=standard(x,fit)
    else:
        xscale=None
    # For subtraction, both task and rest are mapped through the fit-only task scaler.
    if name=='rest_difference':
        r=((r-xscale['mean'].to(device))/xscale['scale'].to(device)).clamp(-8,8)
        rscale=xscale
    else:
        r,rscale=standard(r,fit)
    q,qscale=standard(q,fit)
    if name in ('rest_concat','quality'):
        in_dim=x.shape[-1]+r.shape[-1]
    else:
        in_dim=x.shape[-1]
    is_cuda=device.type=='cuda'
    before=torch.cuda.memory_allocated(device) if is_cuda else 0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    model=Predictor(name,in_dim,source).to(device)
    fit_prior,global_mean=stimulus_predictions(rows.iloc[fit],rows)
    residual=crossfit(rows,fit,fold['fold'])
    if not np.isfinite(residual[fit]).all():
        raise ValueError('Missing cross-fitted outcomes')
    yt=torch.as_tensor(rows.target.to_numpy(),device=device,dtype=torch.float32)
    residual=torch.as_tensor(residual,device=device,dtype=torch.float32)
    prior=torch.as_tensor(fit_prior,device=device,dtype=torch.float32)
    val_labels=torch.tensor(pd.factorize(rows.iloc[inner].participant_id)[0],device=device)
    train_t=torch.tensor(fit,device=device)
    prior_ix=torch.tensor(older_trials(rows,fit),device=device) if name=='episodic' else None
    lr=.0002 if name=='last_two' else .001
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr,weight_decay=.03,fused=is_cuda)
    best=np.inf
    best_epoch=0
    checkpoint=out/'model.pt'
    hist=[]
    def outputs(index):
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=is_cuda):
            return model(x[index],r[index],q[index])
    for epoch in range(1,protocol['max_epochs']+1):
        begin=perf_counter()
        model.train()
        total=torch.zeros((),device=device)
        for idx in train_t[torch.randperm(len(train_t),device=device)].split(protocol['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            pred,z=outputs(idx)
            training_prediction=pred[:,1]
            if name=='episodic':
                peers=prior_ix[idx]
                use=peers>=0
                if use.any():
                    old,_=outputs(peers[use])
                    training_prediction=training_prediction.clone()
                    training_prediction[use]+=.3*(residual[peers[use]]-old[:,1])
            loss=.5*(F.smooth_l1_loss(pred[:,0],yt[idx]-global_mean)+
                     F.smooth_l1_loss(training_prediction,residual[idx]))
            loss+=other_loss(name,z,residual[idx],idx,metadata)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
            optimizer.step()
            total+=loss.detach()*len(idx)
        model.eval()
        with torch.inference_mode():
            pred=torch.cat([outputs(j)[0] for j in np.array_split(inner,max(1,(len(inner)+95)//96))])
            metric=participant_metric(yt[inner],pred[:,1]+prior[inner],val_labels)
        speed=perf_counter()-begin
        used=subprocess.check_output(['nvidia-smi','-i',str(device.index),'--query-gpu=utilization.gpu',
                                      '--format=csv,noheader,nounits'],text=True) if is_cuda else None
        hist.append(dict(epoch=epoch,inner_macro_residual_mae=metric,train_loss=float(total.item()/len(fit)),
                         epoch_s=speed,train_trials_per_s=len(fit)/speed,gpu_util_pct=int(used.strip()) if used is not None else None))
        pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
        if metric<best:
            best,best_epoch=metric,epoch
            torch.save(dict(model={k:p.detach().cpu() for k,p in model.state_dict().items()},
                            feature=xscale,rest=rscale,quality=qscale,global_mean=global_mean,epoch=epoch,
                            recipe=name,seed=seed,fold=fold['fold']),out/'model.tmp')
            (out/'model.tmp').replace(checkpoint)
        if epoch>=protocol['min_epochs'] and epoch-best_epoch>=protocol['patience']:
            break
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state['model'])
    model.eval()
    with torch.inference_mode():
        output_p=torch.cat([outputs(j)[0] for j in np.array_split(held,max(1,(len(held)+95)//96))]).cpu().numpy()
    table=pd.DataFrame(dict(row_id=rows.iloc[held].row_id,prior=fit_prior[held],global_mean=global_mean,
                            direct=output_p[:,0]+global_mean,correction=output_p[:,1]))
    table.to_csv(out/'outer_predictions.csv',index=False)
    meta=dict(recipe=name,epoch_selected=best_epoch,epochs=len(hist),inner_best=best,
              train_ids=len(fold['fit']),inner_ids=len(fold['inner']),outer_ids=len(fold['outer']),
              training_trials=len(fit),outer_trials=len(held),wall_s=perf_counter()-clock,
              gpu=device.index,device=str(device),parameters=sum(p.numel() for p in model.parameters()),
              trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
              peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20 if is_cuda else None,
              marginal_peak_mib=(torch.cuda.max_memory_allocated(device)-before)/2**20 if is_cuda else None,
              checkpoint_sha256=sha256(checkpoint),rows_sha256=sha256(out/'outer_predictions.csv'))
    (out/'complete.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps({**meta,'fold':fold['fold'],'seed':seed}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('track',choices=TRACKS)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--recipes',nargs='+')
    p.add_argument('--gpu',type=int,required=True)
    a=p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(2)
    device=torch.device(f'cuda:{a.gpu}' if a.gpu>=0 else 'cpu')
    if device.type=='cuda':
        torch.cuda.set_device(device)
    root=a.root
    protocol=json.loads((root/'protocol/frozen_internal.json').read_text())
    source_rows=root/'protocol/source_internal.csv'
    if sha256(source_rows)!=protocol['source_rows_sha256']:
        raise ValueError('Frozen development row table differs')
    rows=pd.read_csv(source_rows)
    rows['rating_arousal']=rows.target
    if set(rows.participant_split)!={'train'} or len(rows)!=7953:
        raise ValueError('Training route outside development corpus')
    parent=root.parent
    src=parent/'research_phase4/foundation'
    cache=root/'cache'
    slots=rows.slot.to_numpy()
    mean=np.load(src/'labram_author_embeddings.npy')[slots]
    meta=tuple(torch.tensor(x,device=device) for x in (
        rows.day.to_numpy(dtype='int64'),pd.factorize(rows.cohort)[0],pd.factorize(rows.participant_id)[0],
        pd.factorize(rows.video)[0]))
    as_gpu=lambda x:torch.tensor(x,device=device)
    r=as_gpu(np.zeros_like(mean))
    q=as_gpu(np.zeros((len(mean),4),np.float32))
    if a.track=='rest':
        task_slots=np.load(cache/'task_slots.npy')
        if not np.array_equal(slots,task_slots):
            raise ValueError('Task cache row order changed')
        sessions=pd.read_csv(cache/'rest_sessions.csv').reset_index().set_index(['participant_id','day'])
        indices=sessions.loc[list(rows[['participant_id','day']].itertuples(index=False,name=None))]['index'].to_numpy()
        r=as_gpu(np.load(cache/'rest_embeddings.npy')[indices])
        q=as_gpu(np.column_stack([np.load(cache/'task_quality.npy'),np.load(cache/'rest_quality.npy')[indices]]).astype(np.float32))
    recipes=a.recipes or TRACKS[a.track]
    extra={'patch_attention_full'} if a.track=='transfer' and (root/'protocol/full_patch_addendum.json').is_file() else set()
    if not set(recipes)<=(set(TRACKS[a.track])|extra):
        raise ValueError('Unknown recipe for this track')
    out=root/'training'/a.track
    out.mkdir(parents=True,exist_ok=True)
    for name in recipes:
        x=mean
        if name=='past_session_norm':
            x=order_inputs(rows,mean)
        elif name=='frozen_tsmmf':
            x=np.load(parent/'research_phase3/habs/embeddings_internal.npy')[slots]
        elif name in ('patch_attention','patch_attention_full','last_two','lora'):
            key={'patch_attention':'task_patch_pool.npy','patch_attention_full':'task_patch_full.npy'}.get(name,'task_block10.npy')
            x=np.load(cache/key)
            if name in ('patch_attention','patch_attention_full'):
                x=x.astype(np.float32)
        tensor=as_gpu(x)
        for fold in protocol['folds']:
            for seed in SEEDS:
                run_fit(name,(tensor,r,q),meta,rows,fold,seed,protocol,src,device,out)
        del tensor


if __name__=='__main__':
    main()
