"""Create a fresh immutable-input manifest; refuse to overwrite a prior run."""
import argparse,json,hashlib,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from jepa_tactile.reorientation.progress_paths import progress_run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dry-run',action='store_true');a=p.parse_args();r=progress_run(ROOT);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=['data/reorientation-shared-v1/transitions.npz','data/reorientation-temporal-v1/index.npz','runs/reorientation-bootstrap-v2/stable-grasps.pt','data/reorientation-goals-v1/references.npz','data/reorientation-goals-v1/initial-states.pt','jepa_tactile/reorientation/env.py','jepa_tactile/reorientation/models.py','jepa_tactile/reorientation/planner.py','scripts/reorientation_evaluate.py','configs/reorientation-v1.json'];models={}
for seed in (1,2,3):
 for kind in ('raw','mae','jepa','random','action-k1'):
  f=Path(f'runs/action-temporal-jepa-v1/models/seed-{seed}/jepa_action_k1/model.pt')if kind=='action-k1'else Path(f'runs/reorientation-v3/size-20000/seed-{seed}/{kind}/model.pt');models[f'{seed}/{kind}']=dict(path=str(f),sha256=sha(ROOT/f))
report=dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),seeds=[1,2,3],protected_sha256={p:sha(ROOT/p)for p in paths},models=models,environment=json.loads((ROOT/'configs/reorientation-v1.json').read_text()),grasp_groups=json.loads((ROOT/'data/reorientation-shared-v1/report.json').read_text())['grasp_groups'],observation='Original tactile history, actual action history and explicit goal; proprioception is a separately marked diagnostic',progress_definition='Angular error before minus angular error after, to the fixed reset-relative goal',branch_history_fix='restore_causal restores genuine snapshot history after env.restore(warmup=0) clears it; physics is unchanged')
if a.dry_run:print(json.dumps(dict(output=str(r),protected_inputs=len(paths),frozen_models=len(models),dry_run=True)))
else:r.mkdir(parents=True,exist_ok=False);(r/'protocol.json').write_text(json.dumps(report,indent=2)+'\n');print(r)
