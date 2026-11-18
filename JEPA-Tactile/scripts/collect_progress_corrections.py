"""Small train-only on-policy BC correction set from a privileged angular selector."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run;p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.progress_bc import BCPolicy
 from jepa_tactile.reorientation.progress import restore_causal,relative_goal,angular_error
 torch.set_num_threads(2);torch.manual_seed(8400);r=progress_run(ROOT);paths=list((r/'bc-models/seed-1/action-k1').rglob('model.pt'));path=max(paths,key=lambda p:int(p.parent.name.split('-')[-1]));ck=torch.load(path,map_location='cuda:0',weights_only=False);m=ck['metrics'];encoder,_=load(ROOT/m['encoder_source']['path'],'cuda:0');encoder.requires_grad_(False);student=BCPolicy(ck['dim'],1).to('cuda:0');student.load_state_dict(ck['policy']);student.eval().requires_grad_(False);ids=np.array(m['grasp_ids']);protocol=json.loads((r/'protocol.json').read_text());assert set(ids)<=set(protocol['grasp_groups']['train']);P=32;B=len(ids);source=np.repeat(ids,P);bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(B*P);env.restore(bank,source);first=torch.arange(B,device='cuda:0')*P;donor=torch.arange(B,device='cuda:0').repeat_interleave(P);snap=env.snapshot();current={k:v[first].clone()for k,v in snap.items()};initial=current['object_state'].cpu().numpy();origin=initial[:,:3];goalq=relative_goal(initial[:,3:7],15);goal=torch.zeros(B,3,device='cuda:0');goal[:,1]=1;arrays={k:[]for k in ('observations','actions','goal','grasp_id','student_action','teacher_progress','teacher_best_minus_second','step')};rng=np.random.default_rng(8400);pilot=json.loads((r/'data/train/audit.json').read_text());tie_tolerance=max(.25,2*pilot['rows'][0]['replay_absolute_progress_difference_degrees']['p90'])
 for step in range(1,21):
  with torch.no_grad():command=student(encoder.encode(current['history']),goal)
  if step in (5,10,15,20):
   candidates=rng.uniform(-.7,.7,(B,P,4)).astype(np.float32);candidates[:,0]=0;candidates[:,1]=command.cpu().numpy()
   for j in range(4):candidates[:,2+2*j,j]=.6;candidates[:,3+2*j,j]=-.6
   restore_causal(env,current,donor);env.step(candidates.reshape(B*P,4));score=env.score_state();state=score['state'].cpu().numpy();retained=np.linalg.norm(state[:,:3]-np.repeat(origin,P,axis=0),axis=1)<env.cfg['drop_distance'];cost=(angular_error(state[:,3:7],np.repeat(goalq,P,axis=0))+45*(~retained)).reshape(B,P);before=angular_error(current['object_state'][:,3:7].cpu().numpy(),goalq)
   for b in range(B):
    order=np.argsort(cost[b]);best=int(order[0]);margin=float(cost[b,order[1]]-cost[b,order[0]])
    # Prefer continuation when physically tied within the pilot's minimum
    # ranking tolerance rather than assigning arbitrary near-tie labels.
    if cost[b,1]<=cost[b,best]+tie_tolerance:best=1
    arrays['observations'].append(current['history'][b].cpu().numpy());arrays['actions'].append(candidates[b,best]);arrays['goal'].append(goal[b].cpu().numpy());arrays['grasp_id'].append(ids[b]);arrays['student_action'].append(command[b].cpu().numpy());arrays['teacher_progress'].append(before[b]-cost[b,best]);arrays['teacher_best_minus_second'].append(margin);arrays['step'].append(step)
  # The student continues along its own state distribution; oracle labels do
  # not intervene in or replace its executed trajectory.
  restore_causal(env,current,donor);env.step(command.repeat_interleave(P,0));snap=env.snapshot();current={k:v[first].clone()for k,v in snap.items()}
 np.savez_compressed(a.output/'corrections.npz',**{k:np.asarray(v)for k,v in arrays.items()});(a.output/'metadata.json').write_text(json.dumps(dict(student=str(path),student_seed=1,selection='Predeclared seed-1 action-JEPA policy at largest demonstration budget; never selected using test outcomes',states=len(arrays['actions']),training_grasps=ids.tolist(),candidate_actions=32,steps=[5,10,15,20],teacher='Measured one-step angular error +45-degree physical-retention penalty; continuation preferred within the training-pilot replay-noise tolerance',tie_tolerance_degrees=tie_tolerance,scope='Local action corrections, not certified successful full trajectories',privileged_labels_only=True),indent=2)+'\n');print('Collected correction states',len(arrays['actions']),flush=True);env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
