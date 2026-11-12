"""Export runtime properties and run crossed, frozen physics/policy comparisons.

Use the historical Isaac Lab container as a reference process only. No training,
package installation or checkpoint changes occur in either process.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend',choices=['lab','gym'],required=True)
p.add_argument('--project',type=Path,required=True)
p.add_argument('--audit-root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--asset',type=Path)
p.add_argument('--exclude-adjacent',action='store_true')
p.add_argument('--joint-friction',type=float)
p.add_argument('--modes',nargs='+',choices=['properties','open-loop','policies'],default=['properties','open-loop','policies'])
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'source.py').write_text(Path(__file__).read_text())
sys.path.insert(0,str(a.project))
if a.backend=='lab':
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(a.project/'configs/physics-headless.kit'))
else:
    from isaacgym import gymapi
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from jepa_tactile.reorientation.tactile_ppo import load_actor,goal_quaternion,quaternion_error

def serial(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().tolist()
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    if isinstance(value,(str,int,float,bool)) or value is None:return value
    return str(value)

def dump(path,value):
    path.write_text(json.dumps(serial(value),indent=2)+'\n')

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

torch.set_num_threads(2)
torch.manual_seed(1)
config=json.loads((a.project/'configs/reorientation-v1.json').read_text())
if a.backend=='lab':
    from jepa_tactile.reorientation.env import ReorientationEnv
    env=ReorientationEnv(128,config=dict(config))
else:
    from jepa_tactile.reorientation.gym_env import GymReorientationEnv
    if a.exclude_adjacent:
        import xml.etree.ElementTree as ET
        asset_path=a.asset or a.project/'assets/generated/gym-reorientation/allegro.urdf'
        robot=ET.parse(asset_path).getroot()
        adjacent=[(j.find('parent').get('link'),j.find('child').get('link')) for j in robot.findall('joint')]
        original_acquire=gymapi.acquire_gym
        real_gym=original_acquire()
        class AdjacentFilterProxy:
            def __getattr__(self,name):return getattr(real_gym,name)
            def set_asset_rigid_shape_properties(self,asset,shapes):
                if real_gym.get_asset_dof_count(asset)==16:
                    names=real_gym.get_asset_rigid_body_names(asset)
                    ranges=real_gym.get_asset_rigid_body_shape_indices(asset)
                    masks={name:0 for name in names}
                    for bit,(parent,child) in enumerate(adjacent):
                        masks[parent]|=1<<bit;masks[child]|=1<<bit
                    for name,shape_range in zip(names,ranges):
                        for index in range(shape_range.start,shape_range.start+shape_range.count):shapes[index].filter=masks[name]
                return real_gym.set_asset_rigid_shape_properties(asset,shapes)
        gymapi.acquire_gym=lambda:AdjacentFilterProxy()
    env=GymReorientationEnv(128,config=dict(config),asset=a.asset)
if a.backend=='gym' and a.joint_friction is not None:
    for space,handle in zip(env.envs,env.hand_handles):
        props=env.gym.get_actor_dof_properties(space,handle)
        props['friction'].fill(a.joint_friction)
        env.gym.set_actor_dof_properties(space,handle,props)
started=time.monotonic()
old_project=a.audit_root/'inputs'
bank_paths=dict(old=old_project/'old-grasps.pt',native=old_project/'native-grasps.pt')
protocol_paths=dict(old=old_project/'old-protocol.json',native=old_project/'native-protocol.json')
banks={name:{k:v.to(env.device) for k,v in torch.load(path,map_location='cpu',weights_only=False).items()} for name,path in bank_paths.items()}
protocols={name:json.loads(path.read_text()) for name,path in protocol_paths.items()}
manifest=dict(backend=a.backend,torch_version=torch.__version__,config=config,bank_sha256={k:digest(v) for k,v in bank_paths.items()},
              source_sha256=digest(Path(__file__)),asset=str(a.asset) if a.asset else None,exclude_adjacent=a.exclude_adjacent,joint_friction=a.joint_friction,training=False,policy_selection=False,seed=1,modes=a.modes)
dump(a.output/'manifest.json',manifest)

def state():return env.score_state()['state'].detach().cpu().clone()
def joints():
    if a.backend=='lab':return env.hand.data.joint_pos[:,env.ids].detach().cpu().clone()
    return env.dofs[:,env.ids,0].clone()
def forces():return env.observe()[:,-1].detach().cpu().clone()
def numpy(x):return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else x

def properties():
    env.reset_open()
    record=dict(joint_names=env.names,joint_bounds=numpy(env.bounds),synergies=numpy(env.synergies))
    if a.backend=='lab':
        record['body_names']=env.hand.body_names
        record['joint_native_order']=env.hand.joint_names
        for label,asset in [('hand',env.hand),('object',env.object)]:
            values={}
            methods=['get_masses','get_inertias','get_coms','get_material_properties','get_contact_offsets','get_rest_offsets',
                     'get_dof_limits','get_dof_max_velocities','get_dof_max_forces','get_dof_stiffnesses','get_dof_dampings',
                     'get_dof_friction_coefficients','get_dof_friction_properties','get_dof_armatures','get_disable_gravities']
            for method in methods:
                try:values[method]=getattr(asset.root_physx_view,method)()[0]
                except Exception as error:values[method]=dict(unavailable=str(error)[:250])
            record[label]=values
        record['simulation_cfg']=env.sim.cfg.to_dict()
    else:
        record['body_names']=env.gym.get_actor_rigid_body_names(env.envs[0],env.hand_handles[0])
        record['joint_native_order']=env.joint_names
        def vec(v):return [float(v.x),float(v.y),float(v.z)]
        for label,handle in [('hand',env.hand_handles[0]),('object',env.object_handles[0])]:
            bodies=[]
            for b in env.gym.get_actor_rigid_body_properties(env.envs[0],handle):
                bodies.append(dict(mass=b.mass,inertia=[vec(b.inertia.x),vec(b.inertia.y),vec(b.inertia.z)],
                  com_position=vec(b.com),flags=int(b.flags)))
            shapes=[{k:getattr(s,k) for k in ['friction','restitution','rolling_friction','torsion_friction','contact_offset','rest_offset','filter'] if hasattr(s,k)} for s in env.gym.get_actor_rigid_shape_properties(env.envs[0],handle)]
            record[label]=dict(bodies=bodies,shapes=shapes)
        dp=env.gym.get_actor_dof_properties(env.envs[0],env.hand_handles[0])
        record['hand']['dof_properties']={name:dp[name] for name in dp.dtype.names}
        sim=env.gym.get_sim_params(env.sim)
        record['physx']={k:getattr(sim.physx,k) for k in ['solver_type','num_position_iterations','num_velocity_iterations','bounce_threshold_velocity','contact_offset','rest_offset','friction_offset_threshold','friction_correlation_distance','max_depenetration_velocity'] if hasattr(sim.physx,k)}
    # Compare effective joint-space inertia and body-frame poses at the same
    # unloaded default joint configuration, avoiding COM-frame API ambiguity.
    free={k:v[:1].repeat((env.n,)+(1,)*(v.ndim-1)).clone() for k,v in banks['old'].items()}
    free['joint_pos'].zero_();free['joint_pos'][:,12]=.28
    free['joint_vel'].zero_();free['base']=free['joint_pos'].clone();free['targets']=free['base'].clone();free['history'].zero_()
    free['object_state'].zero_();free['object_state'][:,1]=-10;free['object_state'][:,2]=5;free['object_state'][:,3]=1
    env.restore(free,warmup=10)
    record['mechanics_joint_pos']=joints()[0]
    try:
        if a.backend=='lab':
            matrix=env.hand.root_physx_view.get_generalized_mass_matrices()[0]
            matrix=matrix[env.ids][:,env.ids]
            record['link_positions']=env.hand.data.body_link_pos_w[0]-env.scene.env_origins[0]
            record['link_quaternions_wxyz']=env.hand.data.body_link_quat_w[0]
        else:
            from isaacgym import gymtorch
            matrix=gymtorch.wrap_tensor(env.gym.acquire_mass_matrix_tensor(env.sim,'hand'))
            env.gym.refresh_mass_matrix_tensors(env.sim)
            matrix=matrix[0][env.ids][:,env.ids]
            body=env.gym.get_actor_rigid_body_states(env.envs[0],env.hand_handles[0],gymapi.STATE_POS)
            record['link_positions']=np.column_stack([body['pose']['p'][k] for k in ['x','y','z']])
            record['link_quaternions_wxyz']=np.column_stack([body['pose']['r'][k] for k in ['w','x','y','z']])
        record['canonical_joint_mass_matrix']=matrix.clone()
    except Exception as error:
        record['mechanics_error']=str(error)
    # Probe adjacent-link contact while curling an otherwise unloaded hand.
    try:
        if a.backend=='lab':
            pairs=[('index_link_0','index_link_1'),('index_link_1','index_link_2'),('middle_link_0','middle_link_1'),('palm_link','middle_link_0')]
            views={f'{x}/{y}':env.sensor._physics_sim_view.create_rigid_contact_view(
                f'/World/envs/env_*/Robot/{x}',filter_patterns=[f'/World/envs/env_*/Robot/{y}'],max_contact_data_count=128*128) for x,y in pairs}
        curl=np.zeros((env.n,4),np.float32);curl[:,0]=.8
        for _ in range(30):env.step(curl)
        record['free_curl_joint_pos']=joints()[0]
        if a.backend=='lab':
            record['adjacent_contact_probe']={name:float(view.get_contact_force_matrix(dt=env.cfg['physics_dt']).norm(dim=-1).max()) for name,view in views.items()}
        else:
            names=record['body_names'];pairs={}
            for c in env.gym.get_env_rigid_contacts(env.envs[0]):
                x,y=int(c['body0']),int(c['body1'])
                if x<len(names) and y<len(names) and x>=0 and y>=0:
                    key='/'.join(sorted([names[x],names[y]]));pairs[key]=pairs.get(key,0.)+abs(float(c['lambda']))
            record['self_contact_probe']=pairs
    except Exception as error:
        record['contact_probe_error']=str(error)
    dump(a.output/'runtime-properties.json',record)
    print('Runtime properties exported',flush=True)


def open_loop():
    rng=np.random.default_rng(72611)
    recipes={'zero':np.zeros((50,4),np.float32),'zero-repeat':np.zeros((50,4),np.float32)}
    for axis in range(4):
        for sign in [-1,1]:
            commands=np.zeros((50,4),np.float32);commands[:,axis]=.8*sign
            recipes[f'axis-{axis}-{sign}']=commands
    recipes['persistent-random']=np.repeat(rng.uniform(-1,1,(10,4)).astype(np.float32),5,axis=0)
    recipes['loss-recovery']=np.tile(np.array([-1,0,1,0],np.float32),(50,1));recipes['loss-recovery'][25:]=[.6,0,0,0]
    cases=[]
    for bank_name in banks:
        groups=protocols[bank_name]['grasp_groups']
        ids=list(groups['train'][:8])+list(groups['validation'])
        for warmup in [0,10]:
            for ix in ids:
                for recipe in recipes:cases.append((bank_name,int(ix),warmup,recipe))
    # Same q, action and free-fall checks without hand-object contact.
    free={k:v[:1].clone() for k,v in banks['old'].items()}
    free['joint_pos'].zero_();free['joint_pos'][:,12]=.28
    free['joint_vel'].zero_();free['base']=free['joint_pos'].clone();free['targets']=free['base'].clone();free['history'].zero_()
    free['object_state'].zero_();free['object_state'][:,1]=-10;free['object_state'][:,2]=5;free['object_state'][:,3]=1
    all_banks=dict(banks,free=free)
    for recipe in recipes:cases.append(('free',0,10,recipe))
    records=[]
    for offset in range(0,len(cases),env.n):
        batch=cases[offset:offset+env.n];count=len(batch);padded=batch+[batch[-1]]*(env.n-count)
        # Warmup must be shared within a scene call; partition each batch by its
        # reset condition by reconstructing one per-environment bank, then step
        # all and restore non-warmup rows exactly to eliminate unwanted drift.
        combined={k:torch.stack([all_banks[b][k][ix] for b,ix,w,r in padded]) for k in free}
        env.cfg['action_scale']=.15
        env.restore(combined,warmup=0)
        before=state()
        warm=np.array([w for b,ix,w,r in padded])
        if warm.any():
            for _ in range(10):env.step(np.zeros((env.n,4),np.float32))
            measured=env.snapshot()
            for k in measured:
                mask=torch.tensor(warm==0,device=env.device)
                measured[k][mask]=combined[k][mask]
            env.restore(measured,warmup=0)
        initial=state();ss=[numpy(initial)];qq=[numpy(joints())];ff=[numpy(forces())]
        actions=np.stack([recipes[r] for b,ix,w,r in padded])
        for step in range(50):
            env.step(actions[:,step])
            ss.append(numpy(state()));qq.append(numpy(joints()));ff.append(numpy(forces()))
        ss=np.stack(ss,axis=1);qq=np.stack(qq,axis=1);ff=np.stack(ff,axis=1)
        for i in range(count):records.append(dict(case=tuple(batch[i]),states=ss[i],joints=qq[i],forces=ff[i],prewarmup=numpy(before[i]),actions=actions[i]))
        print(json.dumps(dict(mode='open-loop',episodes=min(offset+env.n,len(cases)),total=len(cases))),flush=True)
    arrays={k:np.stack([r[k] for r in records]) for k in ['states','joints','forces','prewarmup','actions']}
    for j,key in enumerate(['bank','grasp_id','warmup','recipe']):arrays[key]=np.asarray([r['case'][j] for r in records])
    np.savez_compressed(a.output/'open-loop.npz',**arrays)


def policies():
    paths={name:a.audit_root/f'inputs/{file}' for name,file in [('old','old-policy.pt'),('native','native-policy.pt'),('native-fork','native-fork-policy.pt')]}
    actors={name:load_actor(path,'cuda:0') for name,path in paths.items()}
    rows=[]
    records=[]
    env.cfg['action_scale']=.3
    for repeat in range(2):
        for policy in actors:
            actor,settings=actors[policy]
            for bank_name in banks:
                valid=protocols[bank_name]['grasp_groups']['validation']
                ids=np.resize(np.repeat(valid,4),env.n)
                angles=np.resize(np.tile([15.,-15.,30.,-30.],len(valid)),env.n)
                env.restore(banks[bank_name],ids,warmup=10)
                initial=state();history0=numpy(env.observe()).copy()
                goal=torch.zeros(env.n,3,device='cuda:0');goal[:,1]=torch.tensor(angles/30,device='cuda:0',dtype=torch.float32)
                target=goal_quaternion(initial[:,3:7],goal.cpu())
                previous=torch.zeros(env.n,4,device='cuda:0');hidden=None;dropped=torch.zeros(env.n,dtype=torch.bool)
                ss=[];aa=[];ff=[]
                with torch.no_grad():
                    for step in range(50):
                        mean,hidden=actor(env.observe().to('cuda:0')[:,None],previous[:,None],goal[:,None],hidden)
                        if step%settings.get('decision_interval',1)==0:previous=mean[:,0]
                        env.step(previous.to(env.device))
                        s=state();dropped|=(s[:,:3]-initial[:,:3]).norm(dim=-1)>=.1
                        ss.append(numpy(s));aa.append(numpy(previous));ff.append(numpy(forces()))
                error=quaternion_error(s[:,3:7],target);success=(error<=5)&~dropped
                row=dict(policy=policy,bank=bank_name,repeat=repeat,success=float(success.float().mean()),drop_rate=float(dropped.float().mean()),mean_error=float(error.mean()))
                rows.append(row);print(json.dumps(row),flush=True)
                records.append(dict(states=np.stack(ss,axis=1),actions=np.stack(aa,axis=1),forces=np.stack(ff,axis=1),
                  initial=numpy(initial),initial_history=history0,target=numpy(target),grasp_id=ids,angles=angles,
                  success=numpy(success),dropped=numpy(dropped),error=numpy(error),policy=np.array([policy]*env.n),bank=np.array([bank_name]*env.n),repeat=np.full(env.n,repeat)))
    np.savez_compressed(a.output/'policies.npz',**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    dump(a.output/'policy-results.json',dict(rows=rows,checkpoints_sha256={k:digest(v) for k,v in paths.items()},selection=False,scope='Validation only; policies frozen; two physical repeats quantify residual solver/reset variation'))

try:
    if 'properties' in a.modes:properties()
    if 'open-loop' in a.modes:open_loop()
    if 'policies' in a.modes:policies()
    dump(a.output/'completion.json',dict(completed=True,seconds=time.monotonic()-started))
    env.close()
except BaseException:
    import traceback
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)
