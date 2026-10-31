"""Isolated checkpoint/actual Split-loader fitting bridge.

This does not alter connectome/, score B, authorize a competition submission, or
certify teacher provenance. Default two-update run is a throughput/gradient smoke.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from latent_filter import EventBeliefAdapter


class FrozenBackboneAdapter(nn.Module):
    def __init__(self, backbone, clock='price'):
        super().__init__()
        cfg=backbone.cfg
        if (cfg.hidden!=128 or cfg.rnn!='gru' or cfg.layers!=2 or cfg.n_feat!=224
                or cfg.head_hidden or not hasattr(backbone,'head') or backbone.head.in_features!=128
                or cfg.extra.get('hist_readout')):
            raise ValueError('bridge only supports plain GRU128x2, raw+difference, linear two-output head')
        self.backbone=backbone.eval().requires_grad_(False)
        self.adapter=EventBeliefAdapter(transition_clock=clock).to(backbone.feat_mean.device)
        with torch.no_grad():
            self.adapter.feature_mean.copy_(backbone.feat_mean)
            self.adapter.feature_std.copy_(backbone.feat_std)

    def forward(self,x,state=None):
        base_state,filter_state=(None,None) if state is None else state
        captured=[]
        hook=self.backbone.head.register_forward_pre_hook(lambda _module,args: captured.append(args[0].detach()))
        try:
            with torch.no_grad():
                p,base_state=self.backbone(x,base_state)
        finally:
            hook.remove()
        if len(captured)!=1:
            raise RuntimeError('expected one backbone output-head call')
        out,filter_state,trace=self.adapter(x,captured[0],p,filter_state,parallel=True,trace=False)
        return out,(base_state,filter_state),p


def _detach(state):
    if isinstance(state,torch.Tensor): return state.detach()
    if isinstance(state,dict): return {k:_detach(v) for k,v in state.items()}
    if isinstance(state,(tuple,list)): return type(state)(_detach(v) for v in state)
    return state


def fit_probe(*,repo,checkpoint,data_root,fit_ids,out,teacher,clock='price',alpha=.5,
              batch=8,chunk=1000,epochs=1,max_updates=2,device='cpu',seed=0,p_name='P3'):
    if alpha not in (.5,1.) or clock not in ('price','row'):
        raise ValueError('fixed 2x2 pilot: alpha in {.5,1}; clock in {price,row}')
    if min(batch,chunk,epochs)<1 or max_updates<0:
        raise ValueError('invalid fit budgets')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(Path(repo).resolve()))
    import connectome.data as data_module
    from connectome.model import ModelConfig,SeqModel
    torch.set_num_threads(1);torch.manual_seed(seed)
    ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
    backbone=SeqModel(ModelConfig.from_json(ck['config']))
    backbone.load_state_dict(ck['state_dict'],strict=True)
    wrapped=FrozenBackboneAdapter(backbone.to(device),clock)
    previous_root=data_module.ROOT
    data_module.ROOT=Path(data_root)
    try:
        split=data_module.Split('train',p_name=p_name,t_name=teacher)
    finally:
        data_module.ROOT=previous_root
    ids=np.load(fit_ids,allow_pickle=False)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or len(ids)==0 or len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=split.n:
        raise ValueError('fit IDs must be distinct valid positional training indices')
    if split.Pa is None or split.Ta is None:
        raise ValueError('explicit P3 weights and audited teacher cache required')
    optimizer=torch.optim.AdamW(wrapped.adapter.parameters(),lr=.001,weight_decay=0)
    rng=np.random.default_rng(seed);updates=0;rows_seen=0;losses=[];elapsed=[]
    for epoch in range(epochs):
        order=rng.permutation(ids)
        for start in range(0,len(order),batch):
            raw,labels,_mask,prob,teach=split.batch(order[start:start+batch],with_p=True,with_t=True)
            state=None
            for lo in range(0,raw.shape[1],chunk):
                hi=min(raw.shape[1],lo+chunk)
                x=torch.as_tensor(raw[:,lo:hi],device=device)
                y=torch.as_tensor(labels[:,lo:hi],device=device).float().clamp(-2,2)
                teacher_y=torch.as_tensor(teach[:,lo:hi],device=device).float().clamp(-2,2)
                target=alpha*teacher_y+(1-alpha)*y
                row_w=torch.as_tensor(prob[:,lo:hi],device=device).float()+.05
                row_w=row_w.clone();row_w[:,:max(0,99-lo)]=0
                if device.startswith('cuda'): torch.cuda.synchronize()
                begin=time.perf_counter();optimizer.zero_grad()
                prediction,state,base=wrapped(x,state)
                if updates==0 and not torch.equal(prediction,base):
                    raise RuntimeError('zero-initialized adapter must exactly preserve raw backbone')
                rows_seen+=x.shape[0]*x.shape[1]
                if row_w.sum()>0:
                    w=y.abs()*row_w[...,None]
                    loss=((w*(prediction-target).square()).sum((0,1))/w.sum((0,1)).clamp_min(1e-6)).mean()
                    if not torch.isfinite(loss): raise RuntimeError('nonfinite training objective')
                    loss.backward();torch.nn.utils.clip_grad_norm_(wrapped.adapter.parameters(),1.)
                    optimizer.step();updates+=1;losses.append(float(loss.detach()))
                state=_detach(state)
                if device.startswith('cuda'): torch.cuda.synchronize()
                elapsed.append(time.perf_counter()-begin)
                if max_updates and updates>=max_updates: break
            if max_updates and updates>=max_updates: break
        if max_updates and updates>=max_updates: break
    receipt=dict(kind='synthetic_or_user_data_fitting_receipt_not_score_evidence',
        metric_gain_measured=False,checkpoint=str(Path(checkpoint).resolve()),
        checkpoint_sha256=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
        fit_ids_sha256=hashlib.sha256(Path(fit_ids).read_bytes()).hexdigest(),fit_positions=ids.tolist(),
        teacher=teacher,p_name=p_name,row_weight_path=str((Path(data_root)/'train'/f'{p_name}.npy').resolve()),
        clock=clock,alpha=alpha,batch=batch,chunk=chunk,epochs_requested=epochs,
        max_updates=max_updates,updates=updates,rows_seen=rows_seen,device=device,seed=seed,
        objective=f'mean target-wise normalized |clip(y)|*({p_name}+.05) MSE; row 0:98 weight zero',
        losses=losses,chunk_seconds=elapsed,fit_only=True,
        gate_coefficients=(.25*torch.tanh(wrapped.adapter.gate)).detach().cpu().tolist(),
        gate_fraction_of_cap=torch.tanh(wrapped.adapter.gate).abs().detach().cpu().tolist(),
        gate_saturated_gt_0_95=bool((torch.tanh(wrapped.adapter.gate).abs()>.95).any()),
        limitations=['teacher lineage not certified','no B or transfer evaluation',
                     'no integrated competition export','training IDs must be chain-isolated externally'])
    torch.save(dict(state_dict=wrapped.adapter.state_dict(),clock=clock,alpha=alpha,
                    checkpoint_sha256=receipt['checkpoint_sha256']),out/'adapter.pt')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('repo','checkpoint','data-root','fit-ids','out','teacher'): p.add_argument('--'+name,required=True)
    p.add_argument('--p-name',default='P3',help='explicit row-probability cache stem; default P3')
    p.add_argument('--clock',choices=['price','row'],default='price')
    p.add_argument('--alpha',type=float,choices=[.5,1.],default=.5)
    p.add_argument('--batch',type=int,default=8);p.add_argument('--chunk',type=int,default=1000)
    p.add_argument('--epochs',type=int,default=1);p.add_argument('--max-updates',type=int,default=2)
    p.add_argument('--device',default='cpu');p.add_argument('--seed',type=int,default=0)
    print(json.dumps(fit_probe(**vars(p.parse_args())),indent=2))

if __name__=='__main__': main()
