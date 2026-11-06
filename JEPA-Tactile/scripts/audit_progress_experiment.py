"""Recompute physical outcomes, verify isolation and archive the completed run's sources."""
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from jepa_tactile.reorientation.progress_paths import progress_run
from jepa_tactile.reorientation.progress import angular_error
r=progress_run(ROOT);p=json.loads((r/'protocol.json').read_text())
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
for name,want in p['protected_sha256'].items():assert sha(ROOT/name)==want,name
for m in p['models'].values():assert sha(ROOT/m['path'])==m['sha256'],m['path']
train=set(p['grasp_groups']['train']);valid=set(p['grasp_groups']['validation']);test=set(p['grasp_groups']['test']);assert not(train&valid or train&test or valid&test)
counts={};core={};candidate=set()
for family in ('models','bc-models','bc-subset-models','bc-corrected-models'):
 paths=list((r/family).rglob('model.pt'));counts[family]=len(paths)
 for path in paths:
  m=json.loads(path.with_name('metrics.json').read_text());assert m['encoder_frozen'];assert m['encoder_source'] in p['models'].values()
  assert m['updates']==(3000 if family=='models'else 2000)
  key=('progress'if family=='models'else'bc',m['seed']);h=m.get('initial_core_sha256',m.get('core_initial_sha256'));core.setdefault(key,set()).add(h)
  if family=='models':candidate.add(m['candidate_actions_sha256']);assert m['train_states']==100;assert m['validation_states']==20
  else:assert set(m['grasp_ids'])<=train;assert len(m['grasp_ids'])==m['demonstrations']
assert counts=={'models':60,'bc-models':27,'bc-subset-models':18,'bc-corrected-models':9},counts
assert all(len(x)==1 for x in core.values());assert len(candidate)==1
for cohort,group,n in [('train',train,100),('validation',valid,20),('test',test,22),('unseen-large',test,22),('unseen-aspect',test,22)]:
 d=np.load(r/f'data/{cohort}/counterfactuals.npz');assert set(d['grasp_id'])<=group;assert len(d['grasp_id'])==n
for path in (r/'bc-data/demonstrations.npz',r/'bc-corrections/corrections.npz'):
 d=np.load(path);assert set(np.asarray(d['grasp_id']).ravel())<=train
folders=['control-h1','control-h3','control-h5','control-extra-h1','control-extra-h3','control-extra-h5','bc-control','bc-subset-control','bc-corrected-control','bc-constant-control'];outcomes={};matched=None
for folder in folders:
 rows=json.loads((r/folder/'results.json').read_text())['rows'];data=np.load(r/folder/'trajectories.npz');episodes=0
 for row in rows:
  key=f'{row["seed"]}__{row["method"]}__risk{row["risk_weight"]}'if'method'in row else f'{row["seed"]}__{row["kind"]}__demos{row["demonstrations"]}'
  s=data[key+'__states'];a=data[key+'__actions'];initial=data[key+'__initial'];goal=data[key+'__goal'];assert s.shape==(50,50,13)and a.shape==(50,50,4)
  assert np.isfinite(s).all()and np.isfinite(a).all()and np.max(np.abs(a))<=1.000001
  retained=np.linalg.norm(s[:,:,:3]-initial[None,:,:3],axis=2)<p['environment']['drop_distance'];dropped=(~retained).any(0);error=angular_error(s[-1,:,3:7],goal);success=(error<=5)&retained[-1]&~dropped
  assert abs(row['success_rate']-success.mean())<1e-12;assert abs(row['drop_rate']-dropped.mean())<1e-12;assert np.isclose(row['final_orientation_error_degrees'],error.mean(),atol=1e-8)
  ids=[e['grasp_id']for e in row['episodes']];assert set(ids)<=test
  if matched is None:matched=ids
  assert ids==matched
  for i,e in enumerate(row['episodes']):
   assert e['physical_actions']==50 and e['success']==bool(success[i])and e['dropped']==bool(dropped[i])and e['retained']==bool(retained[-1,i]);assert np.isclose(e['final_error_degrees'],error[i],atol=1e-8)
  if'method'in row:
   h=row['horizon'];assert all(e['planning_decisions']=={1:50,3:18,5:10}[h]for e in row['episodes'])
   for start in range(0,50-h+1,h):assert np.array_equal(a[start:start+h],np.broadcast_to(a[start],a[start:start+h].shape))
  if row.get('kind')=='constant-action':assert np.array_equal(a,np.broadcast_to(a[0],a.shape))
  episodes+=len(row['episodes'])
 outcomes[folder]={'conditions':len(rows),'episodes':episodes}
assert sum(v['episodes']for v in outcomes.values())==9150
source=r/'source';source.mkdir(exist_ok=True)
files=set(ROOT.glob('scripts/*progress*.py'))|set(ROOT.glob('scripts/*progress*.sbatch'))|set(ROOT.glob('jepa_tactile/reorientation/progress*.py'))
files|={ROOT/x for x in p['protected_sha256']if x.endswith(('.py','.json'))}
files|={ROOT/'docs/reorientation-progress-results.md',ROOT/'docs/reorientation-progress-protocol.md',ROOT/'docs/branch-history-erratum.md'}
files|={ROOT/'scripts/sim_python.sh',ROOT/'configs/physics-headless.kit',ROOT/'configs/diagnostic-unseen-large.json',ROOT/'configs/diagnostic-unseen-aspect.json'}
for path in sorted(files):
 dst=source/path.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst)
manifest={str(path.relative_to(ROOT)):sha(path)for path in sorted(files)}
for path in [r/'protocol.json',r/'environment.json',r/'report.json',r/'control-table.csv',r/'bc-table.csv']+list((ROOT/'docs/reorientation-progress-figures').glob('*')):manifest[str(path.relative_to(ROOT))]=sha(path)
for folder in ('models','bc-models','bc-subset-models','bc-corrected-models','data','bc-data','bc-corrections'):
 for path in sorted((r/folder).rglob('*')):
  if path.is_file()and path.suffix in('.pt','.npz','.json'):manifest[str(path.relative_to(ROOT))]=sha(path)
report=dict(passed=True,protected_inputs=len(p['protected_sha256']),unchanged_original_checkpoints=len(p['models']),learned_heads=counts,identical_core_initializations=True,identical_progress_candidates=True,disjoint_grasp_splits=True,training_only_demonstrations_and_corrections=True,recomputed_ordinary_physical_rollouts=outcomes,ordinary_episodes=9150,independent_control_grasps=sorted(set(matched)),source_files=len(files),source_snapshot_scope='Final reproduction implementation; configurable output paths were added after experimental runs. Historical job text is retained in Slurm logs.',oracle_scope='90 privileged episodes have per-step source assertions and result logs but no independent saved full-state trajectory audit')
(r/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');(r/'final-audit.json').write_text(json.dumps(report,indent=2)+'\n');(r/'workflow.json').write_text(json.dumps(dict(status='complete',phases={str(i):'complete'for i in range(6)},remaining_experiments=[],final_audit='final-audit.json',report='report.md',protocol='../../docs/reorientation-progress-protocol.md'),indent=2)+'\n');print(json.dumps(report,indent=2))
