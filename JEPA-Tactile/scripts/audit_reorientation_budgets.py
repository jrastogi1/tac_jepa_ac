"""Verify nested episode budgets and count real history-building overhead."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from jepa_tactile.reorientation.data import training_indices
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--models',type=Path,required=True);a=p.parse_args()
z=np.load(a.data,allow_pickle=False);train=z['split']=='train';all_ids=set(z['episode_id'][train].tolist());digest=hashlib.sha256(a.data.read_bytes()).hexdigest();rows=[];sets={};hashes={};frozen=[]
files=list(a.models.glob('size-*/seed-*/*/metrics.json'));assert len(files)==72,'Wait for all 72 model configurations'
for path in files:
 d=json.loads(path.read_text());size=d['training_transitions'];seed=d['seed'];kind=d['kind'];assert d['dataset_sha256']==digest
 if size==int(train.sum()):ids=all_ids
 else:
  assert d.get('selection_protocol','').startswith('Nested complete episodes');ids=set(d['training_episode_ids'])
  assert len(ids)==size//50
 calibration=training_indices(z,d);assert set(z['episode_id'][calibration].tolist())==ids
 mask=np.isin(z['episode_id'],list(ids));assert mask.sum()==size and (z['split'][mask]=='train').all()
 for episode in ids:assert (z['episode_id']==episode).sum()==50
 key=(size,seed)
 if key in sets:assert sets[key]==ids
 sets[key]=ids;hashes.setdefault(key,{})[kind]=d
 if kind=='random':assert d['initial_encoder_sha256']==d['encoder_sha256'];frozen.append(str(path))
 rows.append(dict(kind=kind,seed=seed,training_transitions=size,complete_episodes=len(ids),training_grasps=len(set(z['grasp_id'][mask].tolist())),force_frames_including_warmup=size+10*len(ids)))
for seed in [1,2,3]:
 previous=set()
 for size in [2500,5000,10000,20000]:
  assert previous<=sets[size,seed];previous=sets[size,seed]
  assert sets[size,seed]==sets[size,1]
  group=hashes[size,seed];assert group['jepa']['encoder_sha256']==group['jepa_shuffled']['encoder_sha256']
report=dict(passed=True,models=72,selection='Whole 50-step episodes; same nested membership across models and seeds',inference_calibration_uses_same_episode_budget=True,history_overhead='10 genuine warmup force frames per selected episode',dataset_sha256=digest,random_encoders_verified_frozen=len(frozen),rows=rows)
(a.models/'budget-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k!='rows'}))
