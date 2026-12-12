"""Replay windows matching LeWAM's native target, padding and horizon conventions."""

from collections import OrderedDict
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import torch

from benchmarks.tactile_pusht.fair_baselines import histories, sensory_arrays
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import save_checkpoint


class Replay:
    def __init__(self, root, model, split, smoke):
        self.root,self.model=root,model
        self.device=next(model.parameters()).device
        manifest=read(root/"validation.json")
        self.stats=manifest["normalization"]
        ids=manifest["episodes"][split]
        self.ids=ids[:(4 if smoke else {"train":500,"validation":100}[split])]
        if not smoke:
            assert len(self.ids)=={"train":500,"validation":100}[split]
        self.examples=[]
        self.frames={}
        self.rgb=OrderedDict()
        self.banks={}
        model_action={"mean":model.cfg["action_mean"],"scale":model.cfg["action_std"]}
        for ep in self.ids:
            with h5py.File(root/f"episode-{ep}.h5") as file:
                s=file["sensory"]
                actions=s["action"][:]
                sensors=histories(sensory_arrays(s),actions,np.arange(len(actions)+1),{"history":8},model_action)
                normalized=(actions-np.asarray(model_action["mean"],np.float32))/np.asarray(model_action["scale"],np.float32)
                self.frames[ep]=(sensors,normalized.astype(np.float32))
                self.examples.extend((ep,t) for t in range(len(actions)-4))

    def enable_rgb_store(self,folder):
        meta=read(folder/"manifest.json")
        assert meta["replay_sha256"]==digest(self.root/"validation.json")
        self.rgb_store=np.load(folder/"frames.npy",mmap_mode="r")
        self.offsets=meta["offsets"]
        self.prefetcher=ThreadPoolExecutor(max_workers=1)
        self.prefetched=None

    def prepare_rgb(self,n,seed,spatial,drop):
        if not spatial or drop>=1:
            return None
        rng=np.random.default_rng(seed)
        choices=rng.integers(len(self.examples),size=n)
        visible=rng.random(size=n)>=drop
        rows=[self.examples[index] for index in choices[visible]]
        if not rows:
            return None
        index=[self.offsets[str(ep)][0]+t for ep,step in rows for t in (step-5 if step>=5 else step,step)]
        return torch.from_numpy(self.rgb_store[index]).pin_memory()

    def prefetch(self,n,seed,spatial,drop):
        if hasattr(self,"prefetcher") and spatial and drop<1:
            self.prefetched=(seed,self.prefetcher.submit(self.prepare_rgb,n,seed,spatial,drop))

    def get_pixels(self,ep):
        if ep in self.rgb:
            self.rgb.move_to_end(ep)
        else:
            with h5py.File(self.root/f"episode-{ep}.h5") as file:
                self.rgb[ep]=file["sensory/pixels"][:]
            if len(self.rgb)>24:
                self.rgb.popitem(last=False)
        return self.rgb[ep]

    def set_cache(self, kind, folder):
        self.banks[kind]={ep:torch.load(folder/f"{ep}.pt",weights_only=True)["z"].numpy() for ep in self.ids}

    def batch(self,n,seed,spatial=0.,drop=0.,stage="student",teacher=True):
        rng=np.random.default_rng(seed)
        selections=rng.integers(len(self.examples),size=n)
        visible=rng.random(size=n)>=drop
        records=[]
        for j,index in enumerate(selections):
            ep,t=self.examples[index]
            frames,commands=self.frames[ep]
            end=len(commands)
            steps=[max(t-5,t if t<5 else 0),t,t+5]
            remaining=end-t
            h=min(int(rng.integers(1,11)),max(1,remaining//5))
            goal_step=t+min(5*h,remaining)
            limit=min(10,remaining)
            packed=np.zeros((10,2),np.float32)
            packed[:limit]=commands[t:t+limit]
            row={
                "sensors":{k:v[steps] for k,v in frames.items()},
                "actions":packed,"valid_actions":np.arange(10)<limit,
                "valid_state":np.ones(1,bool),"history_pad":np.asarray([t<5,False]),
                "goal":self.banks["visual"][ep][goal_step],"horizon":np.float32(h/10),
                "ep":ep,"steps":steps,"visible":bool(visible[j]),
            }
            if teacher:
                row["teacher"]=self.banks["teacher"][ep][steps]
            records.append(row)
        def stack(key):
            return torch.as_tensor(np.stack([r[key] for r in records]),device=self.device)
        batch={key:stack(key) for key in ("actions","valid_actions","valid_state","history_pad","goal","horizon")}
        batch["sensors"]={key:torch.as_tensor(np.stack([r["sensors"][key] for r in records]),device=self.device)
                          for key in records[0]["sensors"]}
        batch["visible"]=torch.as_tensor(visible,device=self.device)
        if teacher:
            batch["teacher"]=stack("teacher")
        before=time.perf_counter()
        visual=None
        if stage!="student":
            visual=torch.as_tensor(np.stack([self.banks["visual"][r["ep"]][r["steps"]] for r in records]),
                                   device=self.device).flatten(0,1)
        elif visible.any():
            visual=torch.zeros(n,2,192,device=self.device)
            chosen=[r for r in records if r["visible"]]
            if spatial:
                if hasattr(self,"rgb_store"):
                    pending=self.prefetched
                    frames=(pending[1].result() if pending and pending[0]==seed else
                            self.prepare_rgb(n,seed,spatial,drop))
                    images=frames.to(self.device,non_blocking=True)
                else:
                    images=torch.as_tensor(np.concatenate([self.get_pixels(r["ep"])[r["steps"][:2]] for r in chosen]),
                                           device=self.device)
                selected=self.model.visual(images,spatial)
                visual[batch["visible"]]=selected.reshape(-1,2,192)
            else:
                selected=np.stack([self.banks["visual"][r["ep"]][r["steps"][:2]] for r in chosen])
                visual[batch["visible"]]=torch.as_tensor(selected,device=self.device)
            visual=visual.flatten(0,1)
        batch["visual"]=visual
        batch["rgb_access_seconds"]=time.perf_counter()-before
        batch["records"]=[(r["ep"],r["steps"]) for r in records]
        return batch


@torch.no_grad()
def build_cache(model,root,folder,smoke,checkpoint=None):
    clock=time.perf_counter()
    folder.mkdir(parents=True,exist_ok=True)
    meta={"replay_sha256":digest(root/"validation.json"),"model":model.cfg,"dtype":"FP32",
          "teacher":digest(checkpoint) if checkpoint else None,
          "pixels":"deterministic ImageNet normalization and native centered ResNet crop",
          "targets":"replay endpoint and causal eight-step sensor history",
          "training_split_only":False}
    from benchmarks.tactile_pusht.generalization import lock
    lock(folder/"provenance.json",meta)
    model.eval()
    device=next(model.parameters()).device
    max_error=0.
    checks=0
    for split in ("train","validation"):
        dataset=Replay(root,model,split,smoke)
        normalized={"mean":model.cfg["action_mean"],"scale":model.cfg["action_std"]}
        for i,ep in enumerate(dataset.ids):
            path=folder/f"{ep}.pt"
            if path.exists() and i:
                continue
            with h5py.File(root/f"episode-{ep}.h5") as file:
                sensory=file["sensory"]
                frames=sensory_arrays(sensory)
                actions=sensory["action"][:]
                values=[]
                for start in range(0,len(actions)+1,64):
                    end=min(len(actions)+1,start+64)
                    pixels=torch.as_tensor(sensory["pixels"][start:end],device=device)
                    visual=model.visual(pixels)
                    if checkpoint:
                        sensors=histories(frames,actions,np.arange(start,end),{"history":8},normalized)
                        visual=model.fuse({k:torch.as_tensor(v,device=device) for k,v in sensors.items()},visual)[0]
                    values.append(visual.cpu().float())
            output=torch.cat(values)
            if not path.exists():
                save_checkpoint(path,{"z":output,"episode":ep,"split":split})
            if i==0:
                saved=torch.load(path,weights_only=True)
                torch.testing.assert_close(saved["z"],output,rtol=1e-5,atol=1e-6)
                max_error=max(max_error,float((saved["z"]-output).abs().max()))
                checks+=1
    previous=read(folder/"complete.json")["wall_seconds"] if (folder/"complete.json").exists() else 0
    save_json(folder/"complete.json",{"wall_seconds":previous+time.perf_counter()-clock,"checks":checks,
                                      "max_target_difference":max_error})
