"""Resume matched tactile dynamics and goal-conditioned behavior cloning fits."""
import argparse
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from jepa_tactile.tactile_gawm.model import World,Proposal,matrix,distance,HORIZONS,WEIGHTS,gaussian_projection,quaternion_matrix

OBJECTIVES={
    "M0":dict(latent=False,physics=True,multi=True,imagined=True,inverse=0.,sigreg=False),
    "M1":dict(latent=True,physics=False,multi=True,imagined=False,inverse=0.,sigreg=True),
    "M2":dict(latent=True,physics=True,multi=False,imagined=False,inverse=1.,sigreg=False),
    "M3":dict(latent=True,physics=True,multi=True,imagined=True,inverse=.25,sigreg=False),
    "M4":dict(latent=True,physics=True,multi=True,imagined=True,inverse=0.,sigreg=False),
    "shuffled":dict(latent=True,physics=True,multi=True,imagined=True,inverse=.25,sigreg=False),
    "actionless":dict(latent=True,physics=True,multi=True,imagined=True,inverse=.25,sigreg=False),
    "sensory-idm":dict(latent=True,physics=True,multi=True,imagined=True,inverse=.25,sigreg=False),
}
FIELDS=("touch","previous","teacher","action","goal","state","alive","termination")


def split_id(reset):
    key=int.from_bytes(hashlib.blake2s(str(int(reset)).encode(),digest_size=4).digest(),"little")%10
    return "train" if key<8 else ("dev" if key==8 else "test")


class Corpus:
    def __init__(self,root):
        meta=json.loads((root/"complete.json").read_text())
        self.files=[Path(row["path"]) for row in meta["shards"]]
        self.indices={mode:{} for mode in ("train","dev","test")}
        self.cache=OrderedDict()
        all_ids=set()
        for path in self.files:
            with np.load(path) as pack:
                ids=pack["reset_id"]
            for index,key in enumerate(ids.tolist()):
                if key in all_ids:
                    raise ValueError(f"Duplicate reset {key}")
                all_ids.add(key)
                self.indices[split_id(key)].setdefault(path,[]).append(index)

    def read(self,path):
        if path not in self.cache:
            with np.load(path) as pack:
                self.cache[path]={key:pack[key] for key in FIELDS}
            if len(self.cache)>3:
                self.cache.popitem(last=False)
        self.cache.move_to_end(path)
        return self.cache[path]

    def sample(self,rng,mode,lanes,width,device,update):
        paths=list(self.indices[mode])
        path=paths[(update//16)%len(paths)]
        raw=self.read(path)
        selected=rng.choice(self.indices[mode][path],lanes)
        alive=raw["alive"][:,selected]
        # End before the longest supervised imagined horizon.
        max_t=max(0,min(len(alive)-width-16,int(np.median(alive.sum(0)))-4))
        start=0 if update%5==0 else int(rng.integers(max_t+1))
        stop=min(len(alive),start+width+16)
        values={}
        for key,data in raw.items():
            values[key]=torch.as_tensor(np.swapaxes(data[:stop,selected],0,1),device=device)
        return values,start,min(width,stop-start-16)

    def fit_norm(self,model):
        path_list=list(self.indices["train"])
        rng=np.random.default_rng(65107)
        forces=[]
        states=[]
        for path in path_list:
            block=self.read(path)
            indices=np.array(self.indices["train"][path])
            times=rng.integers(len(block["touch"]),size=512)
            subset=rng.choice(indices,len(times))
            keep=block["alive"][times,subset]
            t=block["touch"][times[keep],subset[keep]].reshape(-1,4)
            forces.append(t[t[:,3]>.5,:3].astype(np.float32))
            states.append(block["state"][times[keep],subset[keep],6:])
        f=np.concatenate(forces,axis=0)
        if not len(f):
            raise ValueError("No valid contacts in training data")
        scale=np.maximum(np.quantile(np.abs(f),.5,axis=0),.001)
        f=np.sign(f)*np.log1p(np.abs(f)/scale)
        s=np.concatenate(states)
        for tensor,array in ((model.force_scale,scale),(model.force_mean,f.mean(0)),(model.force_std,f.std(0)),
                             (model.state_mean,s.mean(0)),(model.state_std,s.std(0))):
            tensor.copy_(torch.as_tensor(array,device=tensor.device,dtype=tensor.dtype))
        model.force_std.clamp_(min=.05)
        model.state_std.clamp_(min=.01)


def save(path,payload):
    destination=Path(path)
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix(".pending")
    torch.save(payload,tmp)
    tmp.replace(destination)


def physical_loss(pred,state,contact,model):
    out=WEIGHTS[0]*distance(matrix(pred[...,:6]),matrix(state[...,:6])).square().mean()
    indices=(0,3,6,9,25,41)
    target=(state[...,6:]-model.state_mean)/model.state_std
    for i,(lo,hi) in enumerate(zip(indices,indices[1:])):
        out=out+WEIGHTS[i+1]*F.smooth_l1_loss(pred[...,6+lo:6+hi],target[...,lo:hi])
    return out+WEIGHTS[-1]*F.binary_cross_entropy_with_logits(pred[...,47:63],contact.float())


def encode(model,data,start,width):
    # The prefix belongs to the same reset. It is reconstructed under the
    # current model and detached at the explicit truncated-BPTT boundary.
    touch=data["touch"]
    action=data["previous"].float()
    extra=None
    if model.information not in ("strict","slots-zero"):
        s=data["state"]
        extra=torch.cat((s[...,15:47],s[...,:6]),-1)
    begin=max(0,start-1)
    with torch.no_grad():
        _,h=model.observe(touch[:,:begin],action[:,:begin],extra=None if extra is None else extra[:,:begin]) if begin else (None,None)
    features=model.tactile(touch[:,begin:])
    inputs=model.step_inputs(features,action[:,begin:],None if extra is None else extra[:,begin:])
    raw,_=model.gru(inputs,h)
    return model.belief(raw),raw,features,begin


def objectives(model,data,start,width,mode):
    cfg=OBJECTIVES[mode]
    z,raw,features,begin=encode(model,data,start,width)
    rel=start-begin
    actions=data["action"][:,begin:].float()
    alive=data["alive"][:,begin:]
    state=data["state"][:,begin:]
    contact=data["touch"][:,begin:].unflatten(-1,(16,9,4))[...,3].any(-1)
    b,t=torch.where(alive[:,rel:rel+width])
    t=t+rel
    if not len(t):
        raise RuntimeError("Sample contains no valid frames")
    prior=z[b,(t-1).clamp_min(0)]
    current=z[b,t]
    dec=model.physical(prior if cfg["physics"] else prior.detach(),current if cfg["physics"] else current.detach())
    align=physical_loss(dec,state[b,t],contact[b,t],model)
    risk_data=data["termination"][:,begin:]
    risk=risk_data.unfold(1,15,1).any(-1)
    failed=risk[b,t]
    risk_loss=F.binary_cross_entropy_with_logits(dec[...,-1],failed.float())
    next_valid=alive[b,t+1]
    b,t=b[next_valid],t[next_valid]
    total=align+.2*risk_loss
    if not len(t):
        return total,{"alignment":align.detach(),"future_drop":risk_loss.detach()},len(current)
    # Use the same context shape for early true transitions and all treatments.
    ctx=torch.stack(((t-2).clamp_min(0),(t-1).clamp_min(0),t),-1)
    context=z[b[:,None],ctx]
    conditioning=actions[b[:,None],ctx]
    padding=(t[:,None]-t.new_tensor([2,1,0]))<0
    conditioning=conditioning.masked_fill(padding[...,None],0)
    if mode=="shuffled":
        perm=torch.randperm(len(conditioning),device=conditioning.device)
        conditioning=conditioning[perm]
    if mode=="actionless":
        conditioning=torch.zeros_like(conditioning)
    prediction=model.transition(context,conditioning)
    one=F.mse_loss(prediction,z[b,t+1]) if cfg["latent"] else prediction.new_zeros(())
    total=total+one
    phys=prediction.new_zeros(())
    if cfg["imagined"]:
        predicted=model.physical(z[b,t],prediction)
        phys=physical_loss(predicted,state[b,t+1],contact[b,t+1],model)
        total=total+phys
    inv=prediction.new_zeros(())
    if cfg["inverse"]:
        inv=F.mse_loss(model.inverse_prediction(raw[b,t],z[b,t],features[b,t+1],
             sensory=mode=="sensory-idm",tactile_current=features[b,t]),actions[b,t])
        total=total+cfg["inverse"]*inv
    charge=prediction.new_zeros(())
    if cfg["sigreg"]:
        charge=.1*gaussian_projection(current)
        total=total+charge
    multi=prediction.new_zeros(())
    if cfg["multi"]:
        # Multiple disjoint start positions avoid making the unroll dominate memory.
        choose=torch.arange(0,len(t),max(1,len(t)//64),device=t.device)[:64]
        lane,anchor=b[choose],t[choose]
        history=context[choose]
        act=conditioning[choose]
        shifted=lane.roll(1) if mode=="shuffled" else lane
        for step in range(1,16):
            imagined=model.transition(history,act)
            k=anchor+step
            mask=alive[lane,k]
            if step in HORIZONS and step!=1 and mask.any():
                if cfg["latent"]:
                    multi=multi+HORIZONS[step]*F.mse_loss(imagined[mask],z[lane,k][mask])
                if cfg["imagined"]:
                    dec=model.physical(history[mask,-1],imagined[mask])
                    multi=multi+HORIZONS[step]*physical_loss(dec,state[lane,k][mask],contact[lane,k][mask],model)
            history=torch.cat((history[:,1:],imagined[:,None]),1)
            act_next=actions[shifted,k] if mode!="actionless" else torch.zeros_like(act[:,-1])
            act=torch.cat((act[:,1:],act_next[:,None]),1)
        total=total+.5*multi/3.
    measures=dict(alignment=align.detach(),future_drop=risk_loss.detach(),latent=one.detach(),imagined=phys.detach(),
                  inverse=inv.detach(),multistep=multi.detach(),sigreg=charge.detach(),
                  latent_variance=current.detach().var(0,unbiased=False).mean())
    return total,measures,len(current)


def load_world(path,device):
    saved=torch.load(path,map_location=device,weights_only=True)
    model=World(**saved["model_config"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval()


def fit(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    data=Corpus(a.dataset)
    a.output.mkdir(parents=True,exist_ok=True)
    path=a.output/"checkpoint.pt"
    if a.world:
        model=load_world(a.world,a.device).requires_grad_(False)
        proposal=Proposal().to(a.device)
        net=proposal
    else:
        model=World(a.depth,a.information).to(a.device)
        if a.initialize is None:
            data.fit_norm(model)
        net=model
    online=Corpus(a.online_dataset) if a.online_dataset else None
    if a.initialize:
        saved=torch.load(a.initialize,map_location=a.device,weights_only=True)
        net.load_state_dict(saved["model"])
    if a.predictor_only:
        model.requires_grad_(False)
        for module in (model.action,model.blocks,model.predict,model.align):
            module.requires_grad_(True)
        model.position.requires_grad_(True)
    opt=torch.optim.AdamW([param for param in net.parameters() if param.requires_grad],lr=a.lr,weight_decay=1e-5 if a.world else 1e-4)
    first=0
    examined=0
    if path.exists():
        resume=torch.load(path,map_location=a.device,weights_only=True)
        if (resume["mode"],resume["seed"],resume["source_world"])!=(a.mode,a.seed,str(a.world)):
            raise ValueError("Checkpoint belongs to a different experiment")
        net.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        rng.bit_generator.state=json.loads(resume["numpy_rng"])
        torch.set_rng_state(resume["rng"].cpu())
        if a.device=="cuda":
            torch.cuda.set_rng_state(resume["device_rng"].cpu())
        first=resume["updates"]
        examined=resume["supervised_frames"]
    for update in range(first+1,a.updates+1):
        width=32 if update<=1000 else (128 if update%128==0 else 64)
        lanes=16 if a.world else 8
        multiplier=math.ceil((2048 if a.world else 1024)/(lanes*width))
        opt.zero_grad(set_to_none=True)
        for i in range(multiplier):
            source=online if online and (multiplier*update+i)%2 else data
            batch,start,size=source.sample(rng,"train",lanes,width,a.device,update+i)
            if a.world:
                with torch.no_grad():
                    z,_,_,begin=encode(model,batch,start,size)
                    t=torch.arange(start,start+size,device=a.device)
                    rel=t-begin
                    state=model.physical(z[:,(rel-1).clamp_min(0)],z[:,rel])
                    goal=quaternion_matrix(batch["goal"][:,t])
                elapsed=t.float().view(1,-1,1).expand(lanes,-1,1)/600
                pred=proposal(z[:,rel],state,goal,batch["previous"][:,t].float(),elapsed)
                mask=batch["alive"][:,t]
                loss=F.mse_loss(pred[mask],batch["teacher"][:,t].float()[mask])
                measures={}
                count=int(mask.sum())
            else:
                loss,measures,count=objectives(model,batch,start,size,a.mode)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite objective at update {update}")
            (loss/multiplier).backward()
            examined+=count
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        fraction=min(1.,update/1000)
        cosine=.1+.9*(1+math.cos(math.pi*update/a.updates))/2
        for group in opt.param_groups:
            group["lr"]=a.lr*(cosine if a.world else min(cosine,fraction))
        opt.step()
        if update%25==0 or update in (1,a.updates):
            record=dict(updates=update,loss=float(loss.detach()),grad_norm=float(norm.detach()),
                        supervised_frames=examined,**{k:float(v) for k,v in measures.items()})
            with (a.output/"training.jsonl").open("a") as log:
                log.write(json.dumps(record,allow_nan=False)+"\n")
            print(record,flush=True)
        if update%100==0 or update==a.updates:
            payload=dict(model=net.state_dict(),optimizer=opt.state_dict(),updates=update,mode=a.mode,seed=a.seed,
                         supervised_frames=examined,model_config=dict(depth=a.depth,information=a.information),
                         source_world=str(a.world),numpy_rng=json.dumps(rng.bit_generator.state),
                         rng=torch.get_rng_state(),device_rng=torch.cuda.get_rng_state() if a.device=="cuda" else None)
            save(path,payload)
            if update in (1000,5000,10000,25000):
                save(a.output/f"update-{update}.pt",payload)
    out=a.output/"complete.json"
    tmp=out.with_suffix(".pending")
    tmp.write_text(json.dumps(dict(updates=a.updates,checkpoint=str(path),mode=a.mode,seed=a.seed,
                                   supervised_frames=examined,source_world=str(a.world)),indent=2))
    tmp.replace(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--mode",choices=tuple(OBJECTIVES),default="M3")
    p.add_argument("--seed",type=int,default=84201)
    p.add_argument("--depth",type=int,default=6)
    p.add_argument("--information",choices=("strict","joint","orient","full","slots-zero"),default="strict")
    p.add_argument("--world",type=Path)
    p.add_argument("--online-dataset",type=Path)
    p.add_argument("--initialize",type=Path)
    p.add_argument("--predictor-only",action="store_true")
    p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--device",default="cuda")
    fit(p.parse_args())
