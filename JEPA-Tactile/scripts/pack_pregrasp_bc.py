"""Package successful pregrasp expert transitions with anchor-group train/val split."""
import argparse,json,hashlib,shutil
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
records=[];groups={};reference_bounds=None;source_configs={}
for root in a.inputs:
 config_path=root/'collection-config.json'
 if config_path.exists():source_configs[str(root.resolve())]=json.loads(config_path.read_text())
 for path in sorted((root/'accepted').glob('*.npz')):
  if not path.with_suffix('.json').is_file():continue
  with np.load(path,allow_pickle=False)as z:
   meta=json.loads(str(z['metadata']));obs=z['observations'].copy();actions=z['actions'].copy()
   assert meta['valid'] and obs.shape==(len(actions),1173) and actions.shape[1:]==(22,) and np.isfinite(obs).all() and np.isfinite(actions).all() and (abs(actions)<=1.00001).all()
   if reference_bounds is None:reference_bounds=z['bounds'].copy()
   elif not np.allclose(reference_bounds,z['bounds']):raise ValueError('Joint bounds differ between sources')
   group=meta['candidate'].get('root_group')or str(root.resolve())+':'+meta['candidate'].get('root',meta['candidate'].get('parent')or meta['id'])
   groups.setdefault(group,[]).append((path,meta,obs,actions))
if not groups:raise RuntimeError('No valid demonstrations to package')
(a.output/'demonstrations').mkdir()
provenance=a.output/'provenance';provenance.mkdir()
project=Path(__file__).resolve().parents[1]
for name in ('dependencies.json','manipulation-robot.json','grasp-ppo-staged.json'):
 shutil.copy2(project/'configs'/name,provenance/name)
np.save(a.output/'joint_bounds.npy',reference_bounds)
(a.output/'source-configs.json').write_text(json.dumps(source_configs,indent=2)+'\n')
if source_configs:
 environments=[x['environment']for x in source_configs.values()]
 if not all(x==environments[0]for x in environments):raise ValueError('Source environments differ')
 (a.output/'collection-config.json').write_text(json.dumps(dict(environment=environments[0],scope='Aggregated validated pregrasp BC data; per-source settings in source-configs.json'),indent=2)+'\n')
keys=sorted(groups,key=lambda x:hashlib.sha256(x.encode()).hexdigest())
# With few families, choose the closest feasible holdout size rather than
# arbitrarily holding out the majority of the demonstrations.
target_count=sum(len(v)for v in groups.values())*.2
val=set()
remaining=keys.copy()
held=0
while len(remaining)>1:
 chosen=min(remaining,key=lambda k:abs(held+len(groups[k])-target_count))
 if val and abs(held+len(groups[chosen])-target_count)>=abs(held-target_count):break
 val.add(chosen);held+=len(groups[chosen]);remaining.remove(chosen)
summary={}
for split in ('train','validation'):
 selected=[(group,item)for group in keys if (group in val)==(split=='validation')for item in groups[group]]
 if not selected:summary[split]=dict(demonstrations=0,transitions=0);continue
 obs=np.concatenate([item[2]for _,item in selected]);actions=np.concatenate([item[3]for _,item in selected])
 ids=np.concatenate([np.full(len(item[3]),i,dtype=np.int32)for i,(_,item)in enumerate(selected)])
 np.savez_compressed(a.output/f'{split}.npz',observations=obs,actions=actions,episode_index=ids)
 manifest=[]
 for g,item in selected:
  original=item[0];name=hashlib.sha256(str(original.resolve()).encode()).hexdigest()[:12]+'-'+original.name
  destination=a.output/'demonstrations'/name;shutil.copy2(original,destination)
  if original.with_suffix('.json').exists():shutil.copy2(original.with_suffix('.json'),destination.with_suffix('.json'))
  manifest.append(dict(path=str(destination.resolve()),source_path=str(original.resolve()),group=g,metadata=item[1]))
 (a.output/f'{split}-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 summary[split]=dict(demonstrations=len(selected),transitions=len(actions),anchor_groups=len(set(g for g,_ in selected)))
summary['split_method']='Whole anchor families, closest feasible holdout to 20%; limited by number and sizes of independent families.'
summary['scope']='Pregrasp close/lift teacher demonstrations; no task-transport success claim. Privileged geometry for generation only; observations are current forces/proprioception.'
(a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))

spec=dict(observations=dict(shape=['N',1173],force_features='columns 0:1104, taxel-major XYZ, sign(force)*log1p(abs(force)/2), force in Newton',proprioception='columns 1104:1173: 22 joint positions, 22 velocities, 13 palm world-state values, 12 fingertip positions relative to palm'),actions=dict(shape=['N',22],type='absolute normalized joint position target',mapping='target=lower+(action+1)/2*(upper-lower)',bounds='joint_bounds.npy'),splits='Independent anchor families never cross train/validation')
(a.output/'feature-spec.json').write_text(json.dumps(spec,indent=2)+'\n')
(a.output/'README.md').write_text('# Validated can pregrasp BC starter set\n\nTrain and validation NPZ files contain observations, actions, and episode_index. Feature definitions are in feature-spec.json. Full successful demonstrations, reset snapshots and source provenance are retained under demonstrations/ and source-configs.json. All data uses privileged geometry only for generation; actor observations are tactile/proprioceptive. This covers close/lift from pregrasp initializations, not full transport or exploration.\n')
