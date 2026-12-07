"""R87 continuation with measured replay gradients and an optional reference objective."""
import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch

from r87 import R87, NoiseMix, launch
from adapt import main
from ppo_hook import ReplayAudit,install


class Reference:
    def __init__(self,policy,root,seed):
        self.policy=policy
        self.paths=json.loads((root/"complete.json").read_text())["shards"]
        self.cache=OrderedDict()
        self.rng=np.random.default_rng(seed)
        self.calls=0

    def __call__(self):
        path=self.paths[(self.calls//20)%len(self.paths)]
        self.calls+=1
        if path not in self.cache:
            with np.load(path) as archive:
                self.cache[path]={k:archive[k] for k in archive.files}
            if len(self.cache)>2:
                self.cache.popitem(last=False)
        block=self.cache[path]
        obs,ref,valid=block["observation"],block["reference"],block["valid"]
        start=int(self.rng.integers(0,560))
        width=32
        eligible=np.where(valid[start])[0]
        if not len(eligible):
            start=0
            eligible=np.where(valid[start])[0]
        ids=self.rng.choice(eligible,32)
        device=next(self.policy.parameters()).device
        input=torch.from_numpy(obs[:start+width,ids]).to(device)
        with torch.no_grad():
            if start:
                _,hidden=self.policy.memory_a.rnn(self.policy.memory_a.embedding(input[:start]))
            else:
                hidden=None
        state,_=self.policy.memory_a.rnn(self.policy.memory_a.embedding(input[start:]),hidden)
        output=self.policy.actor(state)
        target=torch.as_tensor(ref[start:start+width,ids],device=device)
        mask=torch.as_tensor(valid[start:start+width,ids],device=device)
        span=torch.as_tensor(block["half_span"][ids],device=device)
        return ((output-target)*span).square().mean(-1)[mask].mean()


def callback(a,algorithm):
    ref=Reference(algorithm.policy,a.reference,a.seed) if a.reference else None
    logger=ReplayAudit(algorithm.policy,ref,a.weight)
    install(algorithm,logger)
    return logger.take


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,default=R87)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--reference",type=Path)
    p.add_argument("--weight",type=float,default=0.)
    p.add_argument("--resume-wrapper",action="store_true")
    p.add_argument("--freeze",default="none")
    p.add_argument("--mixture",action="store_true")
    p.add_argument("--seed",type=int,default=8337)
    p.add_argument("--initial-offset",type=int,default=0)
    p.add_argument("--eval-offsets",type=int,nargs="*",default=[])
    a=p.parse_args()
    a.iterations=a.initial_offset+a.updates
    a.extra_save_updates=tuple(a.initial_offset+x for x in a.eval_offsets)
    a.envs,a.lr,a.initial_std=2048,3e-5,.03
    a.calibrate,a.ticks,a.noise,a.amount=0,600,"clean",0.
    a.method=None
    a.uncertainty=a.update_estimator=False
    a.fresh_critic=a.fixed_learning_rates=a.verify_warm_start=True
    a.ppo_diagnostic_setup=lambda alg:callback(a,alg)
    if a.mixture:
        a.noise_factory=lambda env,rng:NoiseMix(env.calibrated,a.seed+20001,"mixture")
    launch(main,a)
