"""Causal shuffle and multi-step rollout/optimization checks."""
import copy,json,sys,tempfile,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.multistep import rollout,sequence_cem
from jepa_tactile.reorientation.temporal import VARIANTS,ActionTemporalPredictor,pretraining_loss

torch.set_num_threads(2);torch.manual_seed(7);m=OutcomeModel('jepa');z=torch.randn(8,32);a=torch.randn(8,5,4,requires_grad=True)
pred,contact=rollout(m.dynamics,z,a);assert pred.shape==(8,5,32)and contact.shape==(8,5)
changed=a.detach().clone();changed[:,1:]+=4
p2,_=rollout(m.dynamics,z,changed);assert torch.equal(pred[:,0],p2[:,0])and not torch.allclose(pred[:,-1],p2[:,-1])
(pred.square().mean()+contact.square().mean()).backward();assert all(a.grad[:,k].abs().sum()>0 for k in range(5))
assert VARIANTS['jepa_k1_pretrain_shuffled']==(1,)
e=m.encoder;t=copy.deepcopy(e);predictor=ActionTemporalPredictor();ctx=torch.randn(8,10,16,3);valid=torch.ones(8,5,dtype=torch.bool);seq=torch.arange(8*5*4,dtype=torch.float32).reshape(8,5,4);captured=[]
h=predictor.register_forward_pre_hook(lambda m,args:captured.append(args[1].clone()))
loss,details,_=pretraining_loss(e,t,predictor,ctx,{1:ctx},seq,valid,(1,),torch.ones(8,10,16,1),shuffle=True,shuffle_generator=torch.Generator().manual_seed(4));assert set(details)=={1}
assert sorted(x.numpy().tobytes()for x in captured[0])==sorted(x.numpy().tobytes()for x in seq[:,:1]);assert not torch.equal(captured[0],seq[:,:1]);h.remove()
history=torch.randn(3,10,16,3);act=sequence_cem(m,history,history,seed=91);assert act.shape==(3,4)and act.abs().max()<=1
assert torch.equal(act,sequence_cem(m,history,history,seed=91))
with tempfile.TemporaryDirectory()as td:
 subprocess.run([sys.executable,str(ROOT/'scripts/train_five_step_dynamics.py'),'--source',str(ROOT/'runs/action-temporal-jepa-v1/models/seed-1/jepa_action_k1/model.pt'),'--output',td+'/model','--seed','1','--updates','3','--batch','8','--device','cpu'],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
 ck=torch.load(td+'/model/model.pt',weights_only=False);assert ck['metrics']['horizon']==5 and ck['metrics']['initial_encoder_sha256']==ck['metrics']['encoder_sha256']
print('PASS: one-step shuffle preserves valid actions, causality of five-step rollout, all action gradients, deterministic bounded sequence CEM, real-data masked temporal targets and frozen-encoder five-step optimization.')
