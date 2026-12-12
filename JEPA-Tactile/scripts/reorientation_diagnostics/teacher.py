"""Pose-error sensitivity of the fixed qualified motor policy on paired resets."""
import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.active_tactile_stage1.stage1_paths import TEACHER
from scripts.progressive_masking_lewm.offline import atomic, read
from scripts.progressive_masking_lewm.online import summarize
from scripts.tactile_gawm.sim import FrozenTeacher, goal_bank, launch, reset_scene, sim, multiply, quat_conj


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    model=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    assert model.metadata["completed"]==20250
    count=64
    env,vec=sim(count,92113100,False,600)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    all_results={}
    for degree in (0,5,15,30):
        path=out/f"bias-{degree:02}.json"
        if path.exists():
            all_results[str(degree)]=read(path)["metrics"]
            continue
        trials=[]
        for seed in (92113100,92114600):
            rng=np.random.default_rng(seed)
            axis,angle=goal_bank(rng,count,"mixed")
            angle[32:]=180
            bias=rng.normal(size=(count,3))
            bias/=np.linalg.norm(bias,axis=-1,keepdims=True)
            bias=torch.tensor(bias,dtype=torch.float32,device=env.device)
            half=torch.full((count,1),np.deg2rad(degree/2),device=env.device)
            offset=torch.cat((half.cos(),bias*half.sin()),-1)
            reset_scene(env,vec,axis,angle,seed)
            live=torch.ones(count,dtype=torch.bool,device=env.device)
            frames=[]
            def capture(error,award,sat,tracking):
                failed=env.reset_terminated
                excursion=(env.object_pos-env.start_pos).norm(dim=-1)>=.1
                frames.append(torch.stack((error,award,failed,excursion,live),dim=-1))
            env.capture=capture
            for _ in range(600):
                policy=vec.get_observations()["policy"]
                if degree:
                    policy=policy.clone()
                    policy[:,35:39]=multiply(offset,policy[:,35:39])
                    policy[:,52:56]=multiply(policy[:,35:39],quat_conj(policy[:,48:52]))
                _,_,done,_=vec.step(model(policy))
                live &= ~done.bool()
                if not live.any():
                    break
            env.capture=None
            traces=torch.stack(frames).cpu().numpy()
            for lane in range(count):
                trace=traces[:,lane][traces[:,lane,4].astype(bool)]
                error=np.rad2deg(trace[:,0])
                hit=(error<=5)&~trace[:,2].astype(bool)
                strict=len(hit)>=3 and bool(np.convolve(hit,np.ones(3),"valid").max()>=3)
                trials.append(dict(seed=seed,lane=lane,kind="mixed" if lane<32 else "half-turn",
                    terminal=bool(len(hit)==600 and hit[-1]),strict=strict,drop=bool(trace[-1,2]),
                    excursion=bool(trace[:,3].any()),verified=bool(trace[:,1].any()),final_error=float(error[-1])))
        metrics=summarize(trials)
        atomic(path,dict(degrees=degree,metrics=metrics,episodes=trials))
        all_results[str(degree)]=metrics
        print(degree,metrics["all"],flush=True)
    atomic(out/"complete.json",all_results)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    launch(run,parser.parse_args())
