"""Dispatch one explicit offline study configuration."""
import json
import os
from pathlib import Path
import runpy
import sys

root=Path(__file__).resolve().parents[1]
program=Path(sys.argv[1])
conditions=json.loads(program.read_text())
job=conditions[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
filename=(root/job['script']).resolve()
sys.path.insert(0,str(filename.parent))
sys.argv=[str(filename),*job['args']]
runpy.run_path(str(filename),run_name='__main__')
