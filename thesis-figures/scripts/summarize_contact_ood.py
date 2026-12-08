"""Summarize and validate the paired 100-episode contact experiments."""
import json
from pathlib import Path
import numpy as np
ROOT=Path('/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht')
OUT=Path(__file__).resolve().parents[1]/'data/contact_ood_results.json'
EXP=ROOT/'thesis-contact-ood-2026-12-07/evaluations'
configs=[('LeWAM DAgger best-of-K 12k',ROOT/'lewam-curriculum-dagger-12k/evaluations/ood/best_of_k-e5',EXP/'contact/lewam-dagger-12k'),('LeWAM DAgger best-of-K 27k',ROOT/'lewam-curriculum-dagger-27k/evaluations/ood/best_of_k-e5',EXP/'contact/lewam-dagger-27k'),('LeWAM DAgger best-of-K init-2k 15k',ROOT/'lewam-curriculum-dagger-integration2k-15k/evaluations/ood/best_of_k-e5',EXP/'contact/lewam-dagger-integration-15k'),('Deterministic DAgger 26k',EXP/'original/deterministic-dagger-26k',EXP/'contact/deterministic-dagger-26k')]
bank=json.loads((ROOT/'truly-heldout-eval/bank.json').read_text()); rng=np.random.default_rng(42); result={}
for label,base,contact in configs:
 sets=[]
 for folder in (base,contact):
  paths=sorted(folder.glob('episode-*.json')); assert len(paths)==100,(str(folder),len(paths))
  a=[json.loads(p.read_text()) for p in paths]
  assert [x['episode'] for x in a]==list(range(100))
  assert all(x['goal_row']==b['goal_row'] for x,b in zip(a,bank))
  sets.append(a)
 base_rows,contact_rows=sets
 assert all(x.get('initialization_actions',0)==7 for x in contact_rows)
 a=np.array([int(x['success']) for x in base_rows]);b=np.array([int(x['success']) for x in contact_rows]);delta=b-a
 boot=delta[rng.integers(0,100,(5000,100))].mean(1)*100
 result[label]={'standard_percent':100*float(a.mean()),'contact_percent':100*float(b.mean()),'n':100,'difference_pp':100*float(delta.mean()),'paired_bootstrap_95_pp':[float(x) for x in np.quantile(boot,[.025,.975])],'standard_source':str(base.relative_to(ROOT)),'contact_source':str(contact.relative_to(ROOT)),'standard_episode_success':a.tolist(),'contact_episode_success':b.tolist()}
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
