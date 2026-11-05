"""Summarize a sealed, self-contained BC pregrasp dataset."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('dataset',type=Path);a=p.parse_args()
summary=json.loads((a.dataset/'summary.json').read_text());statistics={};family_counts={};reset_counts={};minimums=[];finals=[];palm_errors=[];drifts=[]
for split in ('train','validation'):
 path=a.dataset/f'{split}-manifest.json'
 if not path.exists():continue
 for record in json.loads(path.read_text()):
  with np.load(record['path'],allow_pickle=False)as z:
   meta=json.loads(str(z['metadata']));hold=meta.get('acceptance',{}).get('hold_steps',5)
   minimums.append(float(np.min(z['lift_heights'][-hold:])));finals.append(float(z['lift_heights'][-1]));drifts.append(float(np.max(z['relative_drift'][-hold:])))
   palm_errors.append(meta['diagnostics']['palm_error'])
   family=record['group'];family_counts[family]=family_counts.get(family,0)+1
   seed=str(meta['seed']);reset_counts[seed]=reset_counts.get(seed,0)+1
statistics=dict(demonstrations=len(finals),transitions=sum(summary[s]['transitions']for s in ('train','validation')),splits={s:summary[s]for s in ('train','validation')},family_counts=family_counts,reset_seed_counts=reset_counts,minimum_final_hold_lift_m=min(minimums),mean_final_lift_m=float(np.mean(finals)),mean_pregrasp_palm_error_m=float(np.mean(palm_errors)),maximum_final_hold_relative_drift_m=max(drifts),scope=summary['scope'])
(a.dataset/'statistics.json').write_text(json.dumps(statistics,indent=2)+'\n');print(json.dumps(statistics,indent=2))
