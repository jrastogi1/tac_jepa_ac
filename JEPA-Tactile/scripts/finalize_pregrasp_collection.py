"""Seal the BC starter set after enough verified demonstrations are available."""
import argparse,json,subprocess,time,sys,shutil,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--inputs',type=Path,nargs='+',required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--target',type=int,default=64)
p.add_argument('--jobs',nargs='+',required=True)
a=p.parse_args()
if a.output.exists():p.error('Output must be a new package directory')
# Only explicitly supplied Slurm job IDs are stopped.
if not all(j.isdigit()for j in a.jobs):raise ValueError('Expected numeric collection job IDs')
def active_jobs():
 result=subprocess.run(['squeue','-h','-u',os.environ.get('USER','shane10j'),'-o','%i %T'],capture_output=True,text=True,check=True)
 return [line for line in result.stdout.splitlines()if line.split()[0].split('_')[0]in a.jobs]
start=time.time();last=None
while True:
 count=0
 for root in a.inputs:
  for f in (root/'accepted').glob('*.json'):
   try:meta=json.loads(f.read_text())
   except (OSError,json.JSONDecodeError):continue
   if meta.get('valid')and f.with_suffix('.npz').exists():count+=1
 if count!=last:
  print(json.dumps(dict(accepted=count,target=a.target,elapsed_seconds=time.time()-start)),flush=True);last=count
 if count>=a.target:break
 if not active_jobs():
  print('Collection jobs ended before target; packaging all available validated data',flush=True);break
 if time.time()-start>2*3600:raise TimeoutError('Collection finalizer exceeded two hours')
 time.sleep(20)
# Validate the current completed files before stopping collection.
python=ROOT/'.venv-jai/bin/python'
def run(script,*args):
 result=subprocess.run([str(python),str(ROOT/'scripts'/script),*map(str,args)],cwd=ROOT,capture_output=True,text=True,check=True)
 print(result.stdout,flush=True);return result
run('validate_pregrasp_dataset.py',*a.inputs)
subprocess.run(['scancel',*a.jobs],check=True)
# Allow any final file writes/native teardown to finish.
for _ in range(30):
 if not active_jobs():break
 time.sleep(2)
# Interrupted saves without their completion JSON are never accepted data.
for root in a.inputs:
 for f in list((root/'accepted').glob('*.npz')):
  if not f.with_suffix('.json').exists():
   quarantine=root/'diagnostics/incomplete';quarantine.mkdir(parents=True,exist_ok=True);shutil.move(str(f),quarantine/f.name)
result=run('validate_pregrasp_dataset.py',*a.inputs)
validation=json.loads(result.stdout)
run('pack_pregrasp_bc.py',*a.inputs,'--output',a.output)
report=dict(target=a.target,target_met=validation['validated_demonstrations']>=a.target,validation=validation,inputs=[str(x)for x in a.inputs],stopped_collection_jobs=a.jobs,elapsed_seconds=time.time()-start)
(a.output/'collection-report.json').write_text(json.dumps(report,indent=2)+'\n')
print('DATASET_READY',a.output,flush=True)
