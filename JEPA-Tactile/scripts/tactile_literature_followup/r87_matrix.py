"""Pass an immutable array case to the R87 CLI."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--matrix',type=Path,required=True)
a=p.parse_args()
case=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
program=Path(__file__).with_name('r87_ppo.py')
sys.argv=[str(program),*map(str,case)]
runpy.run_path(str(program),run_name='__main__')
