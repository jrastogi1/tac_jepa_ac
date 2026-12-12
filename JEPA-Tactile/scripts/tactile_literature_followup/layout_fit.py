"""Matched observer fits for equal-sized spatial tactile layouts."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spatial_tactile'))
from estimate import main


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    a=p.parse_args()
    spec=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    for key in ('data','output','site_selection'):
        spec[key]=Path(spec[key])
    if not (spec['output']/'complete.json').exists():
        main(SimpleNamespace(arch='persistent',seed=5501,tbptt=64,batch=24,fraction=1.,
                             encoder=None,device='cuda:0',**spec))
