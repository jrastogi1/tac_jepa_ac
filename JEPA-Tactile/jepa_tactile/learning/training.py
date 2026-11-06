# Copyright (c) Meta Platforms, Inc. and affiliates.
# Objective adapted from the MIT-licensed app/vjepa_droid/train.py.
# Replay orchestration and observable supervision are local additions.
"""Local staged training around official frozen-target AC prediction losses."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from .representation import Representation
from .world_model import WorldModel,normalize_q
from .upstream import COMMIT,cosine_schedule


def encode_batch(representation,batch):
    b,t=batch['history'].shape[:2]
    with torch.no_grad():
        out=representation(batch['history'].flatten(0,1),batch['proprio'].flatten(0,1),batch['domain'])
        out['z']=F.layer_norm(out['z'],(out['z'].shape[-1],))
    return {k:v.reshape(b,t,-1)for k,v in out.items()}


def replay_manifest(replay):
    return [{'episode_id':e['metadata']['episode_id'],
        'split_group':e['metadata'].get('split_group',e['metadata']['episode_id']),
        'domain':e['metadata']['domain'],'task':e['metadata']['task'],'transitions':len(e['actions'])}
        for e in replay.episodes]


def world_update(model,representation,batch,optimizer=None):
    out=encode_batch(representation,batch)
    bounds=batch['bounds'];q=normalize_q(batch['proprio'][...,:22],bounds[:,None])
    from .robot_prior import finger_contact
    fingers=finger_contact(batch['history'])if model.cfg.get('finger_contact_heads',False)else None
    losses=model.losses(out['z'],batch['actions'],q,out['proprio'],out['tactile_signature'],batch['contact'],bounds,finger_contact=fingers)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True);losses['loss'].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    if not all(torch.isfinite(v)for v in losses.values()):raise RuntimeError('Nonfinite world-model loss')
    return {k:float(v.detach())for k,v in losses.items()}


def save_checkpoint(path,cfg,representation,model=None,optimizer=None,stage='fusion',steps=0,data_manifest=None):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    torch.save({'format':'tactile-ac-v1','upstream_commit':COMMIT,'config':cfg,
        'representation':representation.state_dict(),'world_model':None if model is None else model.state_dict(),
        'optimizer':None if optimizer is None else optimizer.state_dict(),'stage':stage,'steps':steps,
        'data_manifest':data_manifest},path)


def load_checkpoint(path,device='cpu',require_world=False):
    ckpt=torch.load(path,map_location=device,weights_only=False)
    if ckpt['format']!='tactile-ac-v1' or ckpt['upstream_commit']!=COMMIT:raise ValueError('Incompatible checkpoint provenance')
    representation=Representation(ckpt['config']['model']).to(device)
    representation.load_state_dict(ckpt['representation'],strict=True)
    representation.eval()
    model=None
    if ckpt['world_model'] is not None:
        model=WorldModel(ckpt['config']['model']).to(device);model.load_state_dict(ckpt['world_model'],strict=True)
        model.eval()
    if require_world and model is None:raise ValueError('Checkpoint has no trained predictor')
    return ckpt,representation,model


def pretrain(cfg,replay,steps,device,output):
    if (cfg['model']['encoder_mode']=='pretrained_magnetic'and not cfg['model'].get('calibration_path')
            and any(e['metadata']['domain']=='force'for e in replay.episodes)):
        raise RuntimeError('Primary pretrained encoder requires measured force-to-magnetic calibration; none is configured. Select force_native only as an explicit development alternative.')
    if not cfg.get('development_smoke',False):
        import numpy as np
        contact_windows=sum(int((np.linalg.norm(e['history'],axis=-1).max(axis=(1,2))>.01).sum())
            for e in replay.episodes if e['metadata']['domain']=='force')
        if all(e['metadata']['domain']=='force'for e in replay.episodes) and contact_windows<2:
            raise ValueError('Training replay has no meaningful tactile contact coverage. Collect contact-rich trajectories; pipeline-smoke.json explicitly permits contact-free plumbing tests.')
    representation=Representation(cfg['model']).to(device).train()
    trainable=[p for p in representation.parameters()if p.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=cfg['training']['lr'],weight_decay=.01)
    schedule=cosine_schedule(opt,warmup_steps=min(10,steps//5),start_lr=1e-5,
        ref_lr=cfg['training']['lr'],T_max=max(steps,1),final_lr=1e-5)
    records=[]
    for step in range(steps):
        h,p,domain=replay.contrastive(cfg['training']['batch_size'],device)
        schedule.step();loss=representation.info_nce(h,p,domain)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite InfoNCE')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.);opt.step()
        records.append({'step':step+1,'info_nce':float(loss.detach())})
        if step==0 or (step+1)%10==0 or step+1==steps:print(json.dumps({'stage':'fusion',**records[-1]}),flush=True)
    save_checkpoint(output,cfg,representation,optimizer=opt,stage='fusion',steps=steps,data_manifest=replay_manifest(replay))
    Path(output).with_suffix('.json').write_text(json.dumps(records,indent=2)+'\n')
    return representation


def train_world(cfg,replay,checkpoint,steps,device,output,validation=None):
    ckpt,representation,model=load_checkpoint(checkpoint,device)
    if cfg['model']!=ckpt['config']['model']:raise ValueError('Model configuration differs from representation checkpoint')
    representation.eval().requires_grad_(False)
    model=WorldModel(cfg['model']).to(device) if model is None else model
    model.train();opt=torch.optim.AdamW(model.parameters(),lr=cfg['training']['lr'],weight_decay=.01)
    schedule=cosine_schedule(opt,warmup_steps=min(10,steps//5),start_lr=1e-5,
        ref_lr=cfg['training']['lr'],T_max=max(steps,1),final_lr=1e-5)
    records=[]
    for step in range(steps):
        schedule.step();batch=replay.sample(cfg['training']['batch_size'],cfg['training']['horizon'],device)
        metrics=world_update(model,representation,batch,opt);records.append({'step':step+1,**metrics})
        if step==0 or (step+1)%10==0 or step+1==steps:print(json.dumps({'stage':'world_model',**records[-1]}),flush=True)
    if validation is not None:
        model.eval()
        with torch.no_grad():metrics=world_update(model,representation,validation.sample(cfg['training']['batch_size'],cfg['training']['horizon'],device))
        records.append({'held_out_episode_validation':metrics})
    save_checkpoint(output,cfg,representation,model,opt,'world_model',steps,data_manifest=replay_manifest(replay))
    Path(output).with_suffix('.json').write_text(json.dumps(records,indent=2)+'\n')
    return representation,model
