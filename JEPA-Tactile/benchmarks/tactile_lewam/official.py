"""Run the pinned official evaluator, with memory-bounded native World batches."""

import argparse
import importlib.util
import os
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_dir

from benchmarks.tactile_pusht.source import save_json


def serializable(x):
    if isinstance(x, dict):
        return {str(k):serializable(v) for k,v in x.items()}
    if isinstance(x, (tuple,list)):
        return [serializable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if hasattr(x,"item"):
        return x.item()
    return x


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--mode",choices=("direct","best_of_k","grad"),required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    os.environ["STABLEWM_HOME"]=str(args.runtime)
    upstream=args.runtime/"upstream"
    spec=importlib.util.spec_from_file_location("upstream_eval",upstream/"scripts/eval_lewam.py")
    native=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    original_sampler=native.sample_eval_episodes
    original_world=native.swm.World
    total=2 if args.smoke else 50
    chunk=2 if args.smoke else 5 if args.mode=="grad" else 10
    root=args.output/args.mode
    root.mkdir(parents=True,exist_ok=True)
    all_results=[]
    for start in range(0,total,chunk):
        end=min(start+chunk,total)
        result=root/f"{start:02}.json"
        if result.exists():
            from benchmarks.tactile_pusht.followup import read
            all_results.append(read(result))
            continue
        selected={}
        def sample(dataset,n,seed,offset,**kwargs):
            episodes,starts,horizons=original_sampler(dataset,total,seed,offset,**kwargs)
            selected.update(episodes=list(map(int,episodes[start:end])),starts=list(map(int,starts[start:end])))
            return episodes[start:end],starts[start:end],horizons[start:end] if horizons is not None else None

        class RecordingWorld(original_world):
            def evaluate(self,**kwargs):
                metrics=super().evaluate(**kwargs)
                selected["metrics"]=serializable(metrics)
                return metrics

        alias=f"lewam-pusht-{args.output.name}-{args.mode}-{start:02}"
        link=args.runtime/"checkpoints"/alias
        if not link.exists():
            link.symlink_to("lewam-pusht",target_is_directory=True)
        native.sample_eval_episodes=sample
        native.swm.World=RecordingWorld
        with initialize_config_dir(config_dir=str(upstream/"configs/eval"),version_base=None):
            cfg=compose(config_name="pusht",overrides=[
                f"policy={alias}", "seed=42",f"eval.num_eval={end-start}","eval.exec_actions=5",
                f"eval.mode={'lewam_policy' if args.mode=='direct' else 'lewam_plan'}",
                f"eval.plan_mode={args.mode if args.mode!='direct' else 'grad'}",
                "eval.grad_tr=0.01","eval.grad_all_k=true",
                *(("eval.num_proposals=2","eval.grad_steps=1") if args.smoke else ()),
            ])
        native.main.__wrapped__(cfg)
        save_json(result,selected)
        all_results.append(selected)
        native.swm.World=original_world
    save_json(root/"complete.json",{"seed":42,"episodes":total,"world_batch":chunk,
             "rng_note":"Native policy RNG restarts per batch to fit RTX A4000 memory",
             "mode":args.mode,"results":all_results})

if __name__=="__main__":
    main()
