"""Validate causal targets, action prefixes, gradients, EMA and checkpoint reuse."""
import copy,json,sys,tempfile,subprocess,ast
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import Encoder
from jepa_tactile.reorientation.temporal import ActionTemporalPredictor,pretraining_loss,regularization,update_ema,align_episode

torch.set_num_threads(2);torch.manual_seed(7)
# Observable chronology is recovered after shuffling, including repeated zero
# histories, using the logged action recipe; object state is never an input.
for zero in [False,True]:
 obs=np.zeros((6,10,16,3),dtype=np.float32)
 if not zero:
  for t in range(6):obs[t,-1,0,0]=t+1
 nxt=np.r_[obs[1:],obs[-1:]+1];actions=np.arange(24,dtype=np.float32).reshape(6,4);perm=np.array([3,0,5,2,4,1])
 order=align_episode(obs[perm],nxt[perm],actions[perm],np.arange(6),actions)
 assert np.array_equal(actions[perm][order],actions)
 assert np.array_equal(nxt[perm][order[:-1]],obs[perm][order[1:]])
encoder=Encoder();teacher=copy.deepcopy(encoder)
for p in teacher.parameters():p.requires_grad_(False)
predictor=ActionTemporalPredictor();context=torch.randn(8,10,16,3,requires_grad=True);targets={k:torch.randn(8,10,16,3,requires_grad=True)for k in [1,3,5]};actions=torch.randn(8,5,4,requires_grad=True);valid=torch.ones(8,5,dtype=torch.bool);valid[-2:,2:]=False;mask=torch.rand(8,10,16,1)>.5
seen=[];hook=encoder.register_forward_pre_hook(lambda m,args:seen.append(args[0].detach().clone()))
loss,details,z=pretraining_loss(encoder,teacher,predictor,context,targets,actions,valid,(1,3,5),mask)
assert torch.isfinite(loss) and len(seen)==1 and torch.equal(seen[0],context.detach()*mask)
manual=regularization(z)
for k in [1,3,5]:
 keep=valid[:,k-1]
 with torch.no_grad():target=teacher(targets[k][keep])
 manual=manual+F.mse_loss(predictor(z[keep],actions[keep,:k],k),target)
assert torch.allclose(loss,manual)
loss.backward();assert context.grad.abs().sum()>0 and actions.grad.abs().sum()>0
assert all(v.grad is None for v in targets.values());assert all(p.grad is None for p in teacher.parameters())
assert sum(p.grad.abs().sum()for p in encoder.parameters())>0 and sum(p.grad.abs().sum()for p in predictor.parameters())>0
before=[p.detach().clone()for p in teacher.parameters()];opt=torch.optim.AdamW(list(encoder.parameters())+list(predictor.parameters()),lr=3e-4);opt.step();update_ema(teacher,encoder)
for old,new,ema in zip(before,encoder.parameters(),teacher.parameters()):assert torch.allclose(ema,.99*old+.01*new,atol=1e-7)
hook.remove()
# Terminal contexts still contribute k=1, never an invalid longer horizon.
terminal=torch.zeros(8,5,dtype=torch.bool);terminal[:,0]=True
loss,details,_=pretraining_loss(encoder,teacher,predictor,context.detach(),targets,actions.detach(),terminal,(1,3,5),mask)
assert set(details)=={1}and torch.isfinite(loss)
# Action order matters; a k=1 prediction cannot read later actions.
with torch.no_grad():
 z=encoder(context.detach());altered=actions.detach().clone();altered[:,1:]+=2
 assert torch.equal(predictor(z,actions[:,:1],1),predictor(z,altered[:,:1],1))
 assert not torch.allclose(predictor(z,actions,5),predictor(z,altered,5))
# Shuffling preserves each complete, ordered prefix and only uses valid donors.
captured=[];h=predictor.register_forward_pre_hook(lambda m,args:captured.append((args[1].detach().clone(),args[2])))
pretraining_loss(encoder,teacher,predictor,context.detach(),targets,actions.detach(),valid,(1,3,5),mask,shuffle=True,shuffle_generator=torch.Generator().manual_seed(5))
for seq,k in captured:
 expected=actions.detach()[valid[:,k-1],:k]
 assert sorted(v.numpy().tobytes()for v in seq)==sorted(v.numpy().tobytes()for v in expected)
h.remove()
for file in ['scripts/pretrain_action_temporal_jepa.py','jepa_tactile/reorientation/temporal.py']:
 tree=ast.parse((ROOT/file).read_text());assert not any(isinstance(n,ast.Constant)and n.value in ('object_states','next_object_states','joint_positions','proprio')for n in ast.walk(tree)if isinstance(n,ast.Constant)and isinstance(n.value,str))
with tempfile.TemporaryDirectory()as td:
 td=Path(td);subprocess.run([sys.executable,str(ROOT/'scripts/pretrain_action_temporal_jepa.py'),'--data',str(ROOT/'data/reorientation-shared-v1/transitions.npz'),'--index',str(ROOT/'data/reorientation-temporal-v1/index.npz'),'--output',str(td/'pretrain'),'--variant','jepa_action_multi','--normalization-from',str(ROOT/'runs/reorientation-v3/size-20000/seed-1/jepa/model.pt'),'--updates','3','--batch','8'],check=True,stdout=subprocess.DEVNULL)
 subprocess.run([sys.executable,str(ROOT/'scripts/train_reorientation_models.py'),'--data',str(ROOT/'data/reorientation-shared-v1/transitions.npz'),'--output',str(td/'dynamics'),'--kind','jepa','--size','20000','--pretrained-encoder',str(td/'pretrain/pretraining.pt'),'--dynamics-updates','3','--batch','8'],check=True,stdout=subprocess.DEVNULL)
 pre=torch.load(td/'pretrain/pretraining.pt',map_location='cpu',weights_only=False);post=torch.load(td/'dynamics/model.pt',map_location='cpu',weights_only=False)
 for k,v in pre['model'].items():
  if k.startswith('encoder.'):assert torch.equal(v,post['model'][k])
 assert post['kind']=='jepa_action_multi'and post['metrics']['pretrain_updates']==3
print('PASS: chronological action/target alignment, terminal masks, no future context, finite loss, encoder/action gradients, stop-gradient teacher, EMA rule, valid sequence shuffling, frozen-encoder dynamics integration. Three-update smoke run is validation only.')
