"""CPU checks for representation matching, tactile-only planning and data splits."""
import sys,tempfile,subprocess,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from jepa_tactile.reorientation.models import OutcomeModel,load
from jepa_tactile.reorientation.planner import cem
torch.set_num_threads(2);torch.manual_seed(4);x=torch.randn(3,10,16,3);goal=torch.randn_like(x)
for kind in ['raw','random','ae','mae','jepa','jepa_shuffled']:
 m=OutcomeModel(kind);pred,contact=m.predict(x,torch.zeros(3,4));assert pred.shape==(3,m.dim) and contact.shape==(3,)
 action=cem(m,x,goal,seed=4);assert action.shape==(3,4) and torch.isfinite(action).all() and action.abs().max()<=1
 assert torch.equal(action,cem(m,x,goal,seed=4))
 if kind!='raw':assert m.encode(x).shape==(3,32)
with tempfile.TemporaryDirectory()as d:
 d=Path(d);rng=np.random.default_rng(3);n=80;force=rng.normal(size=(n,10,16,3)).astype('float32');nxt=np.concatenate([force[:,1:],rng.normal(size=(n,1,16,3)).astype('float32')],axis=1)
 state=np.zeros((n,13),dtype=np.float32);state[:,3]=1
 arrays=dict(observations=force,next_observations=nxt,actions=rng.uniform(-1,1,(n,4)).astype('float32'),split=np.array(['train']*40+['validation']*20+['test']*20),grasp_id=np.repeat(np.arange(4),20),episode_id=np.repeat(np.arange(4),20),object_states=state)
 np.savez_compressed(d/'data.npz',**arrays)
 def train(kind,out,data='data.npz',size=40):
  subprocess.run([sys.executable,str(ROOT/'scripts/train_reorientation_models.py'),'--data',str(d/data),'--output',str(d/out),'--kind',kind,'--size',str(size),'--pretrain-updates','3','--dynamics-updates','3','--batch','16'],check=True,stdout=subprocess.DEVNULL)
 train('random','subset',size=20)
 subset=json.loads((d/'subset/metrics.json').read_text());assert subset['selected_training_episodes']==1 and len(subset['training_episode_ids'])==1
 train('jepa','jepa');train('jepa_shuffled','shuffled')
 m,_=load(d/'jepa/model.pt');s,_=load(d/'shuffled/model.pt')
 for x,y in zip(m.encoder.parameters(),s.encoder.parameters()):assert torch.equal(x,y),'Action ablation changed pretraining'
 arrays['object_states']=state.copy();arrays['object_states'][:,3:7]=[.7071068,0,.7071068,0];np.savez_compressed(d/'relabeled.npz',**arrays)
 train('jepa','relabeled','relabeled.npz');r,_=load(d/'relabeled/model.pt')
 for k,v in m.state_dict().items():assert torch.equal(v,r.state_dict()[k]),'Privileged orientation changed primary weights'
print('PASS: matched encoders, causal dynamics shapes, bounded repeatable CEM, identical action-ablation pretraining, orientation-label isolation. Fixture data is not experimental data.')
