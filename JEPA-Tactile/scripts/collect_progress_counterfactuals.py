"""Bounded, grasp-disjoint candidate progress pilot with causal pre-branch history."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['train','validation','test'],required=True);p.add_argument('--states',type=int,required=True);p.add_argument('--config',type=Path);p.add_argument('--repeats',type=int,default=2);p.add_argument('--seed',type=int,default=7100);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.progress import restore_causal,angular_error,relative_goal,signed_rotation,progress_labels
 torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic();protocol=json.loads((progress_run(ROOT)/'protocol.json').read_text());ids=np.array(protocol['grasp_groups'][a.split]);refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False)
 A=16;B=8;T=13;H=[1,3,5];G=[15.,-15.];N=a.states;grasp=np.resize(ids,N);length=np.minimum(np.arange(N)//len(ids),2)*6+1
 arrays=dict(prefix_observations=np.zeros((N,T,10,16,3),np.float32),prefix_actions=np.zeros((N,T,4),np.float32),prefix_proprio=np.zeros((N,T,32),np.float32),length=length.astype(np.int64),grasp_id=grasp,actions=np.zeros((N,A,5,4),np.float32),initial_quaternion=np.zeros((N,4),np.float32),current_quaternion=np.zeros((N,4),np.float32),current_position=np.zeros((N,3),np.float32),goal_degrees=np.array(G,np.float32),horizons=np.array(H),reference_used=np.zeros((N,A),bool),after_observations=np.zeros((N,a.repeats,A,3,10,16,3),np.float32),before_quaternion=np.zeros((N,a.repeats,A,4),np.float32),after_quaternion=np.zeros((N,a.repeats,A,3,4),np.float32),progress=np.zeros((N,a.repeats,A,3,2),np.float32),signed_rotation=np.zeros((N,a.repeats,A,3,3),np.float32),angular_change=np.zeros((N,a.repeats,A,3),np.float32),retained=np.ones((N,a.repeats,A,3),bool))
 env=ReorientationEnv(B*A,config=json.loads(a.config.read_text())if a.config else None);snapshots=[];max_restore_position_error=0.;state_ids=[]
 for start in range(0,N,B):
  take=np.arange(start,min(start+B,N));validn=len(take);batch=np.resize(take,B);source=np.repeat(grasp[batch],A);env.restore(bank,source)
  select=torch.arange(B,device='cuda:0')*A;initial_state=env.score_state()['state'][select].cpu().numpy();initial_q=initial_state[:,3:7];origin=initial_state[:,:3].copy();prefix_dropped=np.zeros(B,bool)
  # Prefixes are real chronological interaction episodes. Every available frame
  # and previous actually executed action is recorded before branching.
  prefix=np.zeros((B,12,4),np.float32)
  for b in range(B):
   for t in range(12):
    if t%3==0:command=rng.uniform(-.25,.25,4).astype(np.float32)
    prefix[b,t]=command
  for t in range(int(length[batch].max())):
   state=env.snapshot();obs=env.observe()[select].cpu().numpy();prop=torch.cat((env.hand.data.joint_pos[:,env.ids],env.hand.data.joint_vel[:,env.ids]),1)[select].cpu().numpy();position=state['object_state'][select,:3].cpu().numpy();prefix_dropped|=np.linalg.norm(position-origin,axis=1)>=env.cfg['drop_distance']
   for b,i in enumerate(take):
    if t<length[i]:
     arrays['prefix_observations'][i,t]=obs[b];arrays['prefix_proprio'][i,t]=prop[b]
     if t:arrays['prefix_actions'][i,t]=prefix[b,t-1]
    if t==length[i]-1:snapshots.append((int(i),{k:v[select[b]:select[b]+1].clone()for k,v in state.items()},initial_q[b].copy(),origin[b].copy(),bool(prefix_dropped[b])))
   if t+1<int(length[batch].max()):
    command=np.zeros((B,4),np.float32)
    for b in range(B):
     if t+1<length[batch[b]]:command[b]=prefix[b,t]
    env.step(np.repeat(command,A,axis=0))
  selected={i:(snap,iq,op,d)for i,snap,iq,op,d in snapshots if i in take}
  canonical={key:torch.cat([selected[int(i)][0][key]for i in batch])for key in bank.keys()}
  iq=np.stack([selected[int(i)][1]for i in batch]);orig=np.stack([selected[int(i)][2]for i in batch]);prior_drop=np.array([selected[int(i)][3]for i in batch]);before_q=canonical['object_state'][:,3:7].cpu().numpy()
  candidates=np.zeros((B,A,4),np.float32)
  for j in range(4):candidates[:,1+2*j,j]=.6;candidates[:,2+2*j,j]=-.6
  candidates[:,9:13]=rng.uniform(-.25,.25,(B,4,4));candidates[:,13:]=rng.uniform(-.7,.7,(B,3,4))
  for b,i in enumerate(take):
   if a.split=='train'and refs['valid'][grasp[i]]:
    candidates[b,14]=refs['action'][grasp[i]];candidates[b,15]=np.clip(refs['action'][grasp[i]]+rng.normal(0,.08,4),-1,1);arrays['reference_used'][i,14:]=True
   arrays['actions'][i]=np.repeat(candidates[b,:,None],5,axis=1);arrays['initial_quaternion'][i]=iq[b];arrays['current_quaternion'][i]=before_q[b];arrays['current_position'][i]=canonical['object_state'][b,:3].cpu().numpy()
  donor=torch.arange(B,device='cuda:0').repeat_interleave(A)
  for repeat in range(a.repeats):
   restore_causal(env,canonical,donor)
   current=env.score_state()['state'].cpu().numpy();expected=canonical['object_state'][donor].cpu().numpy();error=np.abs(current[:,:3]-expected[:,:3]).max();max_restore_position_error=max(max_restore_position_error,float(error));assert error<3e-5
   assert np.max(angular_error(current[:,3:7],expected[:,3:7]))<.1
   for b,i in enumerate(take):arrays['before_quaternion'][i,repeat]=current.reshape(B,A,13)[b,:,3:7]
   dropped=np.repeat(prior_drop,A)
   for step in range(1,6):
    history=env.step(candidates.reshape(B*A,4));score=env.score_state();st=score['state'].cpu().numpy();dropped|=np.linalg.norm(st[:,:3]-np.repeat(orig,A,axis=0),axis=1)>=env.cfg['drop_distance']
    if step in H:
     h=H.index(step);after=st[:,3:7].reshape(B,A,4)
     for b,i in enumerate(take):
      arrays['after_observations'][i,repeat,:,h]=history.cpu().numpy().reshape(B,A,10,16,3)[b];arrays['after_quaternion'][i,repeat,:,h]=after[b];arrays['signed_rotation'][i,repeat,:,h]=signed_rotation(np.broadcast_to(before_q[b],(A,4)),after[b]);arrays['angular_change'][i,repeat,:,h]=angular_error(np.broadcast_to(before_q[b],(A,4)),after[b]);arrays['retained'][i,repeat,:,h]=~dropped.reshape(B,A)[b]
      for gi,degrees in enumerate(G):arrays['progress'][i,repeat,:,h,gi]=progress_labels(np.broadcast_to(iq[b],(A,4)),np.broadcast_to(before_q[b],(A,4)),after[b],degrees)
  print(json.dumps(dict(states=min(start+B,N),total=N,split=a.split)),flush=True)
 np.savez_compressed(a.output/'counterfactuals.npz',**arrays);snapshots.sort(key=lambda x:x[0]);torch.save({key:torch.cat([x[1][key].cpu()for x in snapshots])for key in bank.keys()},a.output/'states.pt')
 meta=dict(split=a.split,states=N,actions=A,horizons=H,goals=G,repeats=a.repeats,seed=a.seed,grasp_ids=np.unique(grasp).tolist(),state_episode_ids=list(range(N)),feature_inputs=['prefix_observations','prefix_actions','explicit signed goal command','candidate actions','horizon'],proprioception='prefix_proprio is a separate privileged-robot diagnostic, never a tactile input',reference_actions='Training-grasp references only; never used for held-out candidate proposals',history_restoration='Recorded genuine snapshot history explicitly restored after warmup=0 clears it',max_restore_position_error_m=max_restore_position_error,physical_steps_per_candidate=5,prefix_lengths=length.tolist(),elapsed_seconds=time.monotonic()-started,config=env.cfg)
 (a.output/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
