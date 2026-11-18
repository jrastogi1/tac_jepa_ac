"""Lock the newly generated native grasp split and complete reproduction recipe."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
a=p.parse_args()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
bank=a.root/'bootstrap/stable-grasps.pt'
boot=json.loads((a.root/'bootstrap/report.json').read_text())
report=json.loads((a.root/'shared/report.json').read_text())
assert boot['config']['physics_source'].startswith('Native TacSL Isaac Gym')
assert boot['feasible_rotation'], 'Native grasp/rotation feasibility gate failed'
assert report['config']['physics_source'].startswith('Native TacSL Isaac Gym')
assert Path(report['source_bank']).resolve()==bank.resolve()
loaded=torch.load(bank,map_location='cpu',weights_only=False)
assert len(loaded['base'])==boot['stable_grasps']>=12
groups=report['grasp_groups']
assert all(len(set(v))==len(v)>0 for v in groups.values())
assert not set(groups['train'])&set(groups['validation'])
assert not set(groups['test'])&(set(groups['train'])|set(groups['validation']))
assert sorted(sum(groups.values(),[]))==list(range(boot['stable_grasps']))
assert report['splits']==dict(train=20000,validation=4000,test=4000)
recipe=dict(bootstrap_candidates=1024,bootstrap_seed=1101,collection_seed=1200,
            shared_train_transitions=20000,shared_validation_transitions=4000,shared_test_transitions=4000,
            pretraining=dict(seed=1,target='terminal',residual=True,updates=1500,batch=256,fresh_initialization=True),
            imitation=dict(seed=9200,action_scale=.15,candidates=32,search_iterations=1,decisions=10,steps_per_decision=5,goals=[15,-15,30,-30]),
            policy=dict(seed=1,environments=128,action_scale=.3,decision_interval=5,jepa_weight=.1,bc_updates=2000,bc_anchor=1.,warm_log_std=-1.8,
                        initial_iterations=200,continued_total_iterations=1000,frozen_iteration=550,fork_iterations=200))
protocol=dict(backend='native-isaacgym',grasp_groups=groups,recipe=recipe,
              hashes={str(path.relative_to(a.root)):sha(path) for path in [bank,a.root/'bootstrap/report.json',a.root/'shared/transitions.npz',a.root/'shared/report.json']},
              no_legacy_training_artifacts=True,
              interpretation='New native grasps and split; task/protocol comparison, not identical old initial states. Test excluded from fitting and selection.')
path=a.root/'protocol.json'
with path.open('x') as f:
    json.dump(protocol,f,indent=2);f.write('\n')
print(json.dumps(dict(protocol=str(path),grasps=boot['stable_grasps'],split_sizes={k:len(v) for k,v in groups.items()})),flush=True)
