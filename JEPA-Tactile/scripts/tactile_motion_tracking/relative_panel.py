"""Evaluate the frozen relative controllers on shared fresh reset banks."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from common_motion import R87,launch
import panel


def run(args):
    row=json.loads(args.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    cfg=dict(matrix=None,index=0,checkpoint=R87,kind='student',noise='clean',amount=0,
             hold='none',geometry='stock',tracker=None,palm=False,panel='distill',envs=128,ticks=600)
    cfg.update(row)
    cfg['checkpoint']=Path(cfg['checkpoint'])
    cfg['output']=Path(cfg['output'])
    scenario=panel.evaluation_scenario
    panel.evaluation_scenario=lambda row:scenario(dict(row,seed_offset=176000))
    base=panel.sim
    def scene(*a,**k):
        env,vec=base(*a,**k)
        env.excursion_limit=.1 if cfg.get('retention')=='10cm' else None
        return env,vec
    panel.sim=scene
    panel.main(SimpleNamespace(**cfg))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(run,p.parse_args())
