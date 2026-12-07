"""Matched BC heads on frozen tactile/proprioceptive JEPA encoders."""

import argparse
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist

from .evaluate import make_goal
from .fair_baselines import BehavioralCloning, ChunkPolicy, histories, sensory_arrays
from .followup import read
from .generalization import controllers, lock
from .generalization_rollout import errors, evaluate_episode
from .source import save_json
from .teacher_cache import digest
from .train import save_checkpoint

UPDATES=(250,500,1000,2000,4000,8000,12000)


def encoder_hash(model):
    h=hashlib.sha256()
    for key,tensor in model.state_dict().items():
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class PackedWindows:
    """Identical start/goal enumeration as CloningWindows, without repeated encoding."""

    def __init__(self, history, goals, actions):
        length=[len(x) for x in actions]
        self.history=torch.cat(history).cuda()
        self.goals=torch.cat(goals).cuda()
        self.actions=torch.cat([torch.cat((a,torch.zeros_like(a[:1]))) for a in actions]).cuda()
        starts,offsets=[],[]
        base=0
        for n in length:
            count=np.minimum(25,n-np.arange(n))
            starts.append(np.repeat(np.arange(n)+base,count))
            offset=np.arange(count.sum())-np.repeat(count.cumsum()-count,count)+1
            offsets.append(offset)
            base+=n+1
        self.starts=torch.as_tensor(np.concatenate(starts),device="cuda")
        self.offsets=torch.as_tensor(np.concatenate(offsets),device="cuda")
        self.arange=torch.arange(25,device="cuda")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self,indices):
        index=indices.to("cuda")
        start=self.starts[index]
        distance=self.offsets[index]
        valid=self.arange[None]<distance[:,None]
        # Invalid entries point at the last valid command, then are excluded from the loss.
        action_index=start[:,None]+torch.minimum(self.arange[None],distance[:,None]-1)
        return torch.cat((self.history[start],self.goals[start+distance]),-1),self.actions[action_index],valid


class Pilot:
    def __init__(self,args):
        self.args,self.root,self.out=args,args.root.resolve(),args.output.resolve()
        self.rank=dist.get_rank()
        self.cfg=read(Path(__file__).with_name("config.json"))
        self.spec=self.cfg["model"]
        self.source=h5py.File(args.source,"r",rdcc_nbytes=48*1024**2)
        self.replay=self.root/"replay"
        manifest=read(self.replay/"validation.json")
        self.stats=manifest["normalization"]
        self.base=self.root/"baseline-comparison"
        self.bc=self.base/"behavioral-cloning"
        training=read(self.bc/"training.json")
        assert {key:training[key] for key in ("global_batch","rank_batch","updates","seed","lr","weight_decay","optimizer")}=={
            "global_batch":64,"rank_batch":32,"updates":12000,"seed":42,"lr":1e-4,"weight_decay":.01,"optimizer":"AdamW"}
        self.episodes={s:manifest["episodes"][s][:(4 if args.smoke else (500 if s=="train" else None))]
                       for s in ("train","validation")}
        assert args.smoke or len(self.episodes["train"])==500
        self.teacher=self.root/"teacher-joint/best.pt"
        self.embeddings=self.base/"embeddings"
        cache_info=read(self.embeddings/"metadata.json")
        assert cache_info["teacher"]==digest(self.teacher)
        assert cache_info["replay_manifest"]==digest(self.replay/"validation.json")
        assert cache_info["model"]==self.spec
        refs=controllers(self.root)
        refs.update(controllers(self.root,extended=True))
        self.checkpoints={"random":(None,None)}
        self.checkpoints.update({k:(refs[k][0],refs[k][3]) for k in (
            "curriculum-12k","curriculum-21k","abrupt-12k","abrupt-21k")})
        self.checkpoints["scratch"]=(self.root/"scratch-42/latest.pt",12000)
        self.encoder_metadata={}
        for name,(path,step) in self.checkpoints.items():
            if path:
                assert torch.load(path,map_location="cpu",weights_only=True,mmap=True)["step"]==step
            self.encoder_metadata[name]={"path":str(path) if path else None,"sha256":digest(path) if path else None,"update":step}
        self.goal_cache={}
        self.banks={name:read(self.base/"banks"/f"{name}.json") for name in ("validation","final")}
        assert len(self.banks["validation"])==50 and len(self.banks["final"])==100
        if args.smoke:
            self.banks={k:v[:2] for k,v in self.banks.items()}

    def policy(self,name,head=None):
        torch.manual_seed(self.cfg["seed"])
        model=BehavioralCloning(self.spec,self.stats,25)
        if name=="standard-bc":
            model.load_state_dict(torch.load(head,map_location="cpu",weights_only=True)["model"])
        else:
            path,_=self.checkpoints[name]
            if path:
                data=torch.load(path,map_location="cpu",weights_only=True,mmap=True)["model"]
                # Only the full causal sensory encoder and fusion are loaded.
                # No visual backbone, dynamics predictor or CEM is instantiated.
                weights={name:data[name] for name in model.encoder.state_dict()}
                model.encoder.load_state_dict(weights)
            if head:
                model.head.load_state_dict(torch.load(head,map_location="cpu",weights_only=True)["model"])
            model.encoder.eval().requires_grad_(False)
        return model.eval().cuda()

    @torch.inference_mode()
    def cache_encoder(self,name,model):
        started=time.perf_counter()
        folder=self.out/"encoder-cache"/name
        folder.mkdir(parents=True,exist_ok=True)
        digest_before=encoder_hash(model.encoder)
        lock(folder/"provenance.json",{"encoder":self.encoder_metadata[name],"encoder_parameters":digest_before,
                "replay_manifest":digest(self.replay/"validation.json"),"model":self.spec,
                "dtype":"float32", "history":"original causal tactile, proprio and action history"})
        out={}
        action=self.stats["action"]
        for split,episodes in self.episodes.items():
            hidden,teacher,commands=[],[],[]
            for ep in episodes:
                with h5py.File(self.replay/f"episode-{ep}.h5") as replay:
                    sensory=replay["sensory"]
                    actions=sensory["action"][:]
                    path=folder/f"{ep}.pt"
                    if not path.exists() or ep==episodes[0]:
                        frames=sensory_arrays(sensory)
                        ends=np.arange(len(actions)+1) if not path.exists() else np.array([min(8,len(actions))])
                        inputs=histories(frames,actions,ends,self.spec,action)
                        batches=[{k:torch.as_tensor(v[i:i+256],device="cuda") for k,v in inputs.items()}
                                 for i in range(0,len(ends),256)]
                        embeddings=torch.cat([model.encoder.encode(batch).cpu() for batch in batches])
                        if not path.exists():
                            save_checkpoint(path,{"latent":embeddings})
                        else:
                            torch.testing.assert_close(embeddings,torch.load(path,weights_only=True)["latent"][ends],
                                                       rtol=3e-4,atol=3e-5)
                    hidden.append(torch.load(path,weights_only=True)["latent"])
                target=torch.load(self.embeddings/f"{ep}.pt",weights_only=True)["teacher"]
                assert len(target)==len(hidden[-1])==len(actions)+1
                teacher.append(target)
                commands.append(torch.from_numpy(((actions-np.asarray(action["mean"],np.float32))/
                                                   np.asarray(action["scale"],np.float32)).astype(np.float32)))
            out[split]=PackedWindows(hidden,teacher,commands)
        assert encoder_hash(model.encoder)==digest_before
        save_json(folder/"timing.json",{"wall_seconds":time.perf_counter()-started,"encoder_sha256":digest_before})
        return out

    def train(self,name):
        policy=self.policy(name)
        frozen=encoder_hash(policy.encoder)
        folder=self.out/"training"/name
        folder.mkdir(parents=True,exist_ok=True)
        steps=(1,3) if self.args.smoke else UPDATES
        if (folder/"complete.json").exists():
            assert read(folder/"complete.json")["encoder_sha256"]==frozen
            return
        data=self.cache_encoder(name,policy)
        head=policy.head.train()
        optimizer=torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer,factor=1.)
        batch=8 if self.args.smoke else 64
        step=0
        elapsed=0.
        latest=folder/"latest.pt"
        if latest.exists():
            state=torch.load(latest,map_location="cpu",weights_only=True)
            assert state["encoder_sha256"]==frozen
            head.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.random.set_rng_state(state["cpu_rng"])
            torch.cuda.set_rng_state(state["cuda_rng"])
            step,elapsed=state["step"],state["wall_seconds"]
        train,validation=data["train"],data["validation"]
        if not self.args.smoke:
            ref=read(self.bc/"training.json")
            assert len(train)==ref["training_windows"] and len(validation)==ref["validation_windows"]
        started=time.perf_counter()
        steps_per_epoch=len(train)//batch
        order=None
        while step<steps[-1]:
            epoch,position=divmod(step,steps_per_epoch)
            if order is None or position==0:
                # Interleaving the original two DistributedSampler streams is
                # the global seeded permutation with only full batches kept.
                order=torch.randperm(len(train),generator=torch.Generator().manual_seed(42+epoch))
            x,actions,valid=train[order[position*batch:(position+1)*batch]]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                error=(head(x).reshape(-1,25,2).float()-actions).square().masked_fill(~valid[...,None],0)
                loss=error.sum()/(2*valid.sum())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            optimizer.step()
            scheduler.step()
            step+=1
            if step in steps:
                with torch.no_grad():
                    indices=torch.as_tensor(np.linspace(0,len(validation)-1,
                                                       min(1024,len(validation)),dtype=int))
                    total,count=0.,0
                    head.eval()
                    for ind in indices.split(batch):
                        x,y,mask=validation[ind]
                        errors=(head(x).reshape(-1,25,2)-y).square()
                        total+=float(errors.masked_fill(~mask[...,None],0).sum())
                        count+=int(2*mask.sum())
                    head.train()
                wall=elapsed+time.perf_counter()-started
                assert encoder_hash(policy.encoder)==frozen and all(p.grad is None for p in policy.encoder.parameters())
                save_checkpoint(folder/f"step-{step}.pt",{"model":head.state_dict(),"step":step,"encoder_sha256":frozen})
                save_json(folder/"metrics"/f"{step:05}.json",{"step":step,"train_mse":loss.item(),
                          "validation_mse":total/count,"wall_seconds":wall,"gpu_hours":wall/3600,
                          "examples":step*batch,"global_batch":batch,
                          "head_parameters":sum(p.numel() for p in head.parameters())})
                save_checkpoint(latest,{"model":head.state_dict(),"optimizer":optimizer.state_dict(),
                     "scheduler":scheduler.state_dict(),"step":step,"wall_seconds":wall,"encoder_sha256":frozen,
                     "cpu_rng":torch.random.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state()})
                print(f"{name} training update {step}/{steps[-1]}",flush=True)
        save_json(folder/"complete.json",{"updates":steps[-1],"encoder_sha256":frozen})

    @torch.inference_mode()
    def goals(self,bank):
        folder=self.out/"goal-cache"
        folder.mkdir(exist_ok=True)
        # Build archived goal embeddings once using the original visual goal helper.
        missing=[row for row in self.banks[bank][self.rank::2] if not (folder/f"{row['goal_row']}.pt").exists()]
        if missing:
            from .train import load_model
            teacher=load_model(self.args.runtime,self.cfg,self.stats,"cuda",self.teacher).eval()
            for row in missing:
                goal=make_goal(self.source,row,teacher,self.cfg,self.stats["action"],"full",self.replay)
                save_checkpoint(folder/f"{row['goal_row']}.pt",{"teacher":goal.cpu()})
        dist.barrier()
        for row in self.banks[bank]:
            self.goal_cache[row["goal_row"]]=torch.load(folder/f"{row['goal_row']}.pt",weights_only=True)["teacher"].cuda()

    def evaluation_rows(self,bank):
        rows=[]
        for item in self.banks[bank]:
            rows.append({**item,"start":item["step"],"budget":50,
                         "seed":42+item["episode"],"goals":[{"row":item["goal_row"],"state":item["goal_state"]}]})
        return rows

    @torch.inference_mode()
    def evaluate(self,bank,name,checkpoint,step,execute):
        folder=self.out/"evaluation"/bank/name/f"step-{step}-e{execute}"
        folder.mkdir(parents=True,exist_ok=True)
        rows=self.evaluation_rows(bank)
        if self.rank==0:
            lock(folder/"resolved.json",{"bank":rows,"checkpoint":str(checkpoint),"controller":name,"execute":execute})
        dist.barrier()
        policy=self.policy(name,checkpoint)
        if name!="standard-bc":
            assert torch.load(checkpoint,map_location="cpu",weights_only=True)["encoder_sha256"]==encoder_hash(policy.encoder)
            assert policy.encoder.backbone is None
        for i in range(len(rows)*self.rank//2,len(rows)*(self.rank+1)//2):
            path=folder/f"row-{i:03}.json"
            if path.exists():
                continue
            row=rows[i]
            planner=ChunkPolicy(policy,execute,self.stats["action"])
            initial={}
            result=evaluate_episode(self.source,policy,[self.goal_cache[row["goal_row"]]],planner,
                                    self.cfg,self.stats,row,{},"blind",initial_audit=initial)
            assert len(planner.latencies)==int(np.ceil(50/execute))
            e=errors(np.asarray(initial["state"]),np.asarray(row["goals"][0]["state"]))
            object_steps=[j for j,t in enumerate(result["trace"]) if t[1]<20 and t[2]<np.pi/9]
            official_steps=[j for j,t in enumerate(result["trace"]) if t[-1]]
            if official_steps:
                failure="left-official-success" if any(not t[-1] for t in result["trace"][official_steps[0]+1:]) else "success"
            elif not object_steps:
                failure="no-object-success"
            elif any(t[0]<result["trace"][object_steps[0]][0] and (t[1]>=20 or t[2]>=np.pi/9)
                     for t in result["trace"][object_steps[0]+1:]):
                failure="pusher-closer-object-success-lost"
            else:
                failure="object-success-no-official-success"
            save_json(path,{**result,"initially_unsolved":bool(e[1]>=20 or e[2]>=np.pi/9),"failure_mode":failure})
        dist.barrier()
        if self.rank==0:
            measured=[read(folder/f"row-{i:03}.json") for i in range(len(rows))]
            assert [(r["episode"],r["initial_row"],r["goal_row"],r["seed"]) for r in measured]==[
                    (r["episode"],r["initial_row"],r["goal_row"],r["seed"]) for r in rows]
            save_json(folder/"measurements.json",{"episodes":measured,"step":step,"execute":execute})
            print(f"{bank} {name} step={step} E={execute}: {sum(r['success'] for r in measured)}/{len(rows)}",flush=True)
        dist.barrier()
        return read(folder/"measurements.json")

    def run(self):
        if self.rank==0:
            self.out.mkdir(parents=True,exist_ok=True)
            lock(self.out/"manifests/provenance.json",{"checkpoints":self.encoder_metadata,
                 "standard_bc":digest(self.bc/"step-12000.pt"),"teacher":digest(self.teacher),
                 "banks":self.banks,"seed":42,"config":self.cfg})
        dist.barrier()
        names=list(self.checkpoints)
        if self.args.smoke:
            names=names[:2]
        for name in names[self.rank::2]:
            self.train(name)
        dist.barrier()
        self.goals("validation")
        choices={}
        endpoints={}
        for name in ("standard-bc",*names):
            folder=self.bc if name=="standard-bc" else self.out/"training"/name
            paths={int(p.stem.split("-")[-1]):p for p in folder.glob("step-*.pt")}
            if self.args.smoke and name=="standard-bc":
                paths={12000:paths[12000]}
            endpoint=max(paths)
            eligible=[]
            for step,path in sorted(paths.items()):
                for execute in (10,25):
                    value=self.evaluate("validation",name,path,step,execute)
                    rows=value["episodes"]
                    eligible.append(((-sum(r["success"] for r in rows),-sum(r["object_only_success"] for r in rows),
                                      np.mean([r["final_combined_error"] for r in rows]),step,execute),step,execute))
            best=min(eligible)
            choices[name]={"step":best[1],"execute":best[2]}
            endpoints[name]={"step":endpoint,"execute":min(x for x in eligible if x[1]==endpoint)[2]}
        if self.rank==0:
            lock(self.out/"manifests/locked.json",{"selected":choices,"final-steps":endpoints})
        dist.barrier()
        self.goals("final")
        for name,choice in choices.items():
            folder=self.bc if name=="standard-bc" else self.out/"training"/name
            endpoint=endpoints[name]["step"]
            for step,execute in sorted({(choice["step"],choice["execute"]),(endpoint,10),(endpoint,25)}):
                self.evaluate("final",name,folder/f"step-{step}.pt",step,execute)
        if self.rank==0:
            from .frozen_jepa_report import render
            render(self.out,self.root)
        dist.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","source","root","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    assert torch.cuda.device_count()==2
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(hours=6),device_id=torch.device("cuda",rank))
    try:
        assert dist.get_world_size()==2
        Pilot(args).run()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    else:
        dist.destroy_process_group()

if __name__=="__main__":
    main()
