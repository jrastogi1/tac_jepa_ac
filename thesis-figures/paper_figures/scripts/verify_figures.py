"""Independent per-episode cross-check of main result aggregates and output files."""
from pathlib import Path
import json,math
import pandas as pd
import numpy as np
P=Path(__file__).resolve().parents[1]
R=Path('/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht');M=R/'final-multiseed-2026-12-09-N49EJH';Z=R/'abrupt-int2k-adapt3k-student12k-2gpu-txyxFV'
labels={'BC':'D','DAgger':'B','Offline LeWAM':'E','Prog. + Adapt.':'F','Abrupt + Adapt.':'G','Prog. − Adapt.':'A','Abrupt − Adapt.':'C'}
rows=pd.read_csv(P/'source_data/main_seed_values.csv');problems=[];checks=[]
for _,v in rows.iterrows():
 code=labels[v.label];bank=v.bank;mode='deterministic' if code in ('D','B') else 'best_of_k-e5'
 folder=(Z/f'seed-{v.seed}'/'evaluations'/('expert' if bank=='regular' else bank)/mode) if code=='G' else M/f'seed-{v.seed}'/code/'evaluations'/bank/mode
 files=sorted(folder.glob('episode-*.json'))
 if len(files)!=100:problems.append(f'{folder}: expected 100 episodes, got {len(files)}');continue
 a=[json.loads(f.read_text()) for f in files]
 if [x['episode'] for x in a]!=list(range(100)):problems.append(f'{folder}: episode IDs are incomplete or duplicated')
 values={'official':np.mean([x['success'] for x in a]),'object':np.mean([x['object_only_success'] for x in a]),'no_contact_fraction':np.mean([x.get('time_to_first_contact') is None for x in a])}
 for key,raw in values.items():
  delta=float(raw)-float(v[key]); checks.append({'method':v.label,'seed':int(v.seed),'bank':bank,'field':key,'raw':float(raw),'reported':float(v[key]),'difference':delta})
  if abs(delta)>1e-8:problems.append(f'{v.label} seed {v.seed} {bank} {key}: episode {raw} vs summary {v[key]}')
pd.DataFrame(checks).to_csv(P/'source_data/episode_crosschecks.csv',index=False)
ref=pd.read_csv(P/'source_data/reference_checks.csv');issues=ref[(ref.mean_difference.abs()>.051)|(ref.sd_difference.abs()>.051)]
if len(issues):problems.append(f'{len(issues)} reference means/SDs differ beyond one-decimal rounding; see reference_checks.csv')
manifest=json.loads((P/'figure_manifest.json').read_text());count=0
for name,entry in manifest.items():
 if name.startswith('_'):continue
 for ext in ('pdf','svg','png'):
  f=P/'figures'/entry['group']/ext/(name+'.'+ext);count+=1
  if not f.is_file() or f.stat().st_size==0:problems.append(f'Missing or empty: {f}')
qa={'episode_aggregate_checks':len(checks),'figure_exports_checked':count,'training_seeds':[42,123,456],'standard_deviation':'sample ddof=1','reference_rounding_issues':len(issues),'problems':problems}
(P/'source_data/quality_assurance.json').write_text(json.dumps(qa,indent=2)+'\n');print('QA:',json.dumps(qa))
if problems:raise SystemExit('Quality assurance found discrepancies; see source_data/quality_assurance.json')
