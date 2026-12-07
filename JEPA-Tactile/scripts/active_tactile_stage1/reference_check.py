"""Read-only Stage 1 data verification and numerical gates for the reference teachers."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from model import chord, degrees, matrix, rotation
from reference_model import ReferenceTeacher, combined, mask_tensors, masks, reduce_losses
from stage1_paths import atomic, read, sha


def verify(dataset, output):
    manifest=read(dataset/"complete.json")
    expected={"train":1640,"validation":200,"test":208}
    seen=set()
    seeds=set()
    transitions=0
    hashes={}
    source={r["episode"]:r for r in manifest["shards"]}
    for split,count in expected.items():
        path=dataset/f"{split}-split.json"
        rows=read(path)
        assert len(rows)==count
        current_seeds={r["reset_seed"] for r in rows}
        assert not seeds.intersection(current_seeds)
        seeds.update(current_seeds)
        hashes[split]=sha(path)
        for r in rows:
            assert r["episode"] not in seen and r==source[r["episode"]]
            seen.add(r["episode"])
            assert sha(Path(r["path"]))==r["sha256"]
            with np.load(r["path"]) as d:
                n=r["frames"]
                assert n<=600 and d["valid"].all() and np.array_equal(d["reset"],np.arange(n)==0)
                assert np.array_equal(d["tick"],np.arange(n)) and np.array_equal(d["tick"],d["rgb_tick"])
                assert np.array_equal(d["previous"][1:],d["action"][:-1])
                assert not d["terminal"][:-1].any() and not d["drop"][:-1].any()
                q,acc,delta=[Rotation.from_quat(d[key],scalar_first=True) for key in ("world","accum","increment")]
                assert (acc.inv()*(q*q[0].inv())).magnitude().max()<2e-5
                if n>1:
                    assert (delta[1:].inv()*(q[1:]*q[:-1].inv())).magnitude().max()<2e-5
            transitions+=n
        print(split,len(rows),"verified",flush=True)
    assert len(seen)==2048 and transitions==1212386
    atomic(output,dict(episodes=len(seen),transitions=transitions,splits=expected,verified=True,
                       split_sha256=hashes,stats_sha256=sha(dataset/"stats.json"),
                       manifest_sha256=sha(dataset/"complete.json")))


def check(dataset, output):
    torch.set_num_threads(2)
    torch.manual_seed(78212)
    info=read(dataset/"stats.json")
    baseline=ReferenceTeacher(info)
    torch.manual_seed(78212)
    model=ReferenceTeacher(info,True)
    for name, weight in baseline.state_dict().items():
        torch.testing.assert_close(weight,model.state_dict()[name],atol=0,rtol=0)
    b=dict(rgb=torch.randint(0,255,(2,8,2,128,128,3),dtype=torch.uint8),f6=torch.randn(2,8,576),
           joint_pos=torch.randn(2,8,16),joint_vel=torch.randn(2,8,16),previous=torch.randn(2,8,16),
           valid=torch.ones(2,8,dtype=torch.bool),reset=torch.zeros(2,8,dtype=torch.bool))
    b["reset"][:,0]=True
    b["valid"][1,-2:]=False
    for name in ("accum","geometric","increment"):
        b[name]=torch.randn(2,8,4)
        b[name][:,0]=torch.tensor([1.,0.,0.,0.])
    for name in ("position","angular","linear"): b[name]=torch.randn(2,8,3)
    def slice_(chunk):
        return {k:x[:,chunk] for k,x in b.items()}
    ref=slice_(slice(0,1)); h={k:torch.zeros(2,1,256) for k in ("clean","masked","target")}
    for mode in ("spatial","temporal","cross","single_camera","visual_dropout","tactile_dropout","exteroceptive_dropout"):
        vv,tt=masks(b["valid"].numpy(),b["reset"].numpy(),np.random.default_rng(125),mode)
        assert not vv[:,0].any() and not tt[:,0].any() and not vv[1,-2:].any() and not tt[1,-2:].any()
        assert vv.any() or tt.any()
    vm,tm=mask_tensors(b["valid"].numpy(),b["reset"].numpy(),np.random.default_rng(21),"cpu","exteroceptive_dropout")
    different={k:v.clone() for k,v in b.items()}
    pixels=vm.repeat_interleave(32,-2).repeat_interleave(32,-1)
    different["rgb"][pixels]=255-different["rgb"][pixels]
    different["f6"].unflatten(-1,(16,36))[tm]=100.
    future={k:v.clone() for k,v in b.items()}
    future["rgb"][:,3:]=0
    future["f6"][:,3:]=100.
    with torch.no_grad():
        for encoder,visual,touch in ((model.online,None,None),(model.online,vm,tm),(model.target,None,None)):
            ref_features=encoder.initialize_reference(ref)
            full=encoder.encode(b,ref_features,h["clean"],visual,touch)[0]
            changed=encoder.encode(future,ref_features,h["clean"],visual,touch)[0]
            torch.testing.assert_close(full[:,:3],changed[:,:3],atol=1e-6,rtol=1e-5)
            c1,h1,*_=encoder.encode(slice_(slice(0,4)),ref_features,h["clean"],
                                       visual[:,:4] if visual is not None else None,touch[:,:4] if touch is not None else None)
            c2,*_=encoder.encode(slice_(slice(4,None)),ref_features,h1,
                                    visual[:,4:] if visual is not None else None,touch[:,4:] if touch is not None else None)
            torch.testing.assert_close(full,torch.cat((c1,c2),1),atol=1e-6,rtol=1e-5)
        a=model.encode(b,ref_features,h["clean"],vm,tm)[0]
        other=model.encode(different,ref_features,h["clean"],vm,tm)[0]
        torch.testing.assert_close(a,other,atol=0,rtol=0)
        fresh=model.initialize_reference({k:v.flip(0) for k,v in ref.items()})
        torch.testing.assert_close(fresh,ref_features.flip(0))
        boundary=model.predict_physical_state(a,b["reset"])["accum"][:,0]
        torch.testing.assert_close(boundary,torch.eye(3).expand_as(boundary),atol=0,rtol=0)
    totals,after=model(b,ref,h,vm,tm)
    losses=reduce_losses(totals)
    assert totals["accum"][0,1].item()==12 and totals["increment"][0,1].item()==12
    with torch.no_grad():
        pieces=[]
        for i in range(2):
            lane=slice(i,i+1)
            part,state=model({k:v[lane] for k,v in b.items()},{k:v[lane] for k,v in ref.items()},
                             {k:v[lane] for k,v in h.items()},vm[lane],tm[lane])
            pieces.append(part)
            for k,value in state.items():
                torch.testing.assert_close(value,after[k][lane],atol=1e-6,rtol=1e-5)
        reduced=reduce_losses({k:torch.cat([p[k] for p in pieces]) for k in totals})
        for k,value in losses.items(): torch.testing.assert_close(reduced[k],value)
    assert all(not v.requires_grad for v in after.values()) and not torch.equal(after["clean"],after["masked"])
    assert not any(p.requires_grad for p in model.target.parameters())
    combined(losses,800).backward()
    branches={name:float(sum(x.grad.square().sum() for x in mod.parameters() if x.grad is not None))
              for name,mod in {**dict(model.online.named_children()),"heads":model.heads,"shared":model.shared_predictor,
                               "dense":model.visual_predictor,"tactile":model.tactile_predictor}.items()}
    assert all(v>0 and np.isfinite(v) for v in branches.values()) and all(p.grad is None for p in model.target.parameters())
    online=next(model.online.parameters())
    target=next(model.target.parameters())
    original=target.clone()
    with torch.no_grad(): online.add_(.1)
    model.update_target(.996)
    torch.testing.assert_close(target,original*.996+online*.004)
    q=torch.tensor([[1.,0,0,0],[0.,1,0,0],[.5,.5,.5,.5]])
    torch.testing.assert_close(rotation(q),rotation(-q))
    torch.testing.assert_close(degrees(torch.eye(3),rotation(q)),torch.tensor([0.,180.,120.]),atol=.03,rtol=1e-5)
    torch.testing.assert_close(chord(torch.eye(3),rotation(q)[1],model.cube_symmetries),torch.tensor(0.))
    a,bm=rotation(q)[1:]
    torch.testing.assert_close((a@bm)@bm.T,a)
    assert torch.isfinite(matrix(torch.zeros(6))).all()
    # Restore optimizer, model/EMA, RNG and all three recurrent streams, then compare
    # the next real forward/backward/update of this deterministic fixture.
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0003)
    opt.step()
    model.update_target(.996)
    rng=np.random.default_rng(392)
    output.parent.mkdir(parents=True,exist_ok=True)
    checkpoint=output.with_suffix(".resume.pt")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),states=after,
                    rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()),checkpoint)
    def continuation(net,optimizer,state,generator):
        v,t=mask_tensors(b["valid"].numpy(),b["reset"].numpy(),generator,"cpu")
        optimizer.zero_grad()
        out,h1=net(b,ref,state,v,t)
        loss=combined(reduce_losses(out),801)
        loss.backward()
        optimizer.step()
        net.update_target(.996)
        return loss.detach(),h1
    value,states=continuation(model,opt,after,rng)
    restored=ReferenceTeacher(info,True)
    saved=torch.load(checkpoint,weights_only=True)
    restored.load_state_dict(saved["model"])
    newopt=torch.optim.AdamW((p for p in restored.parameters() if p.requires_grad),lr=.0003)
    newopt.load_state_dict(saved["optimizer"])
    rng.bit_generator.state=saved["rng"]
    torch.set_rng_state(saved["torch_rng"])
    replay,replayed=continuation(restored,newopt,saved["states"],rng)
    torch.testing.assert_close(replay,value,atol=0,rtol=0)
    for k in states: torch.testing.assert_close(replayed[k],states[k],atol=0,rtol=0)
    for k,t in model.state_dict().items(): torch.testing.assert_close(restored.state_dict()[k],t,atol=0,rtol=0)
    checkpoint.unlink()
    atomic(output,dict(verified=True,matched_initialization=True,masking=True,causality=True,recurrent_continuity=True,
                       reference_replacement=True,reset_identity=True,ema=True,rotation=True,resume_bitwise_cpu=True,
                       uneven_shard_reduction=True,
                       gradient_squared_norms=branches))
    print(read(output),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("verify","check"))
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    {"verify":verify,"check":check}[args.mode](args.dataset,args.output)
