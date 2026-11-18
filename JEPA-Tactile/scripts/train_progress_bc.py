"""Nested unique-grasp demonstration budgets, matched fixed-update BC policies."""
import argparse,json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.progress_bc import BCPolicy
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--subset-replicates',action='store_true');p.add_argument('--corrected',action='store_true');p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=2000);a=p.parse_args();torch.set_num_threads(2);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text());d=np.load(r/'bc-data/demonstrations.npz');order=np.random.default_rng(8201).permutation(len(d['grasp_id']));budgets=sorted(set([min(4,len(order)),min(8,len(order)),len(order)]));assert set(d['grasp_id'])<=set(protocol['grasp_groups']['train'])
assert not(a.corrected and a.subset_replicates)
if a.corrected:budgets=[len(order)]
elif a.subset_replicates:budgets=[b for b in budgets if b<len(order)]
for kind in ('action-k1','mae','raw'):
 source=protocol['models'][f'{a.seed}/{kind}'];encoder,_=load(ROOT/source['path'],'cuda:0');encoder.requires_grad_(False)
 with torch.no_grad():features=encoder.encode(torch.as_tensor(d['observations'].reshape(-1,10,16,3),device='cuda:0')).reshape(len(order),25,-1)
 for budget in budgets:
  out=r/('bc-corrected-models'if a.corrected else'bc-subset-models'if a.subset_replicates else'bc-models')/f'seed-{a.seed}'/kind/f'demos-{budget}';out.mkdir(parents=True,exist_ok=False);ix=(np.random.default_rng(8201+a.seed).permutation(len(order))if a.subset_replicates else order)[:budget];x=features[ix].flatten(0,1);goal=torch.as_tensor(np.repeat(d['goal'][ix,None],25,axis=1).reshape(-1,3),device='cuda:0');target=torch.as_tensor(d['actions'][ix].reshape(-1,4),device='cuda:0');
  correction_count=0
  if a.corrected:
   corrections=np.load(r/'bc-corrections/corrections.npz');assert set(corrections['grasp_id'])<=set(protocol['grasp_groups']['train'])
   with torch.no_grad():cx=encoder.encode(torch.as_tensor(corrections['observations'],device='cuda:0'))
   original_count=len(x);correction_count=len(cx);x=torch.cat((x,cx));goal=torch.cat((goal,torch.as_tensor(corrections['goal'],device='cuda:0')));target=torch.cat((target,torch.as_tensor(corrections['actions'],device='cuda:0')))
  policy=BCPolicy(x.shape[1],a.seed).to('cuda:0');rng=np.random.default_rng(8300+a.seed);opt=torch.optim.AdamW(policy.parameters(),lr=3e-4);history=[];started=time.monotonic();corehash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()for p in policy.core.parameters())).hexdigest()
  for step in range(a.updates):
   sample=np.r_[rng.integers(original_count,size=64),original_count+rng.integers(correction_count,size=64)]if a.corrected else rng.integers(len(x),size=128);batch=torch.as_tensor(sample,device='cuda:0');pred=policy(x[batch],goal[batch]);loss=F.mse_loss(pred,target[batch]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.parameters(),5);opt.step()
   if step%100==0 or step==a.updates-1:history.append(dict(step=step,loss=float(loss)))
  metrics=dict(demonstration_subset_seed=8201+a.seed if a.subset_replicates else 8201,corrective_states=correction_count,seed=a.seed,kind=kind,demonstrations=budget,training_transitions=budget*25+correction_count,demonstration_transitions=budget*25,grasp_ids=d['grasp_id'][ix].tolist(),demonstration_indices=ix.tolist(),encoder_source=source,encoder_frozen=True,updates=a.updates,batch=128,learning_rate=3e-4,core_initial_sha256=corehash,parameters=sum(p.numel()for p in policy.parameters()),selection='Final fixed update; no validation or test labels used for checkpoint selection',goal_scope='Only +15 degree goals present in existing successful reference demonstrations',history=history,total_seconds=time.monotonic()-started)
  torch.save(dict(policy=policy.state_dict(),dim=x.shape[1],metrics=metrics),out/'model.pt');(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({k:v for k,v in metrics.items()if k!='history'}),flush=True)
