"""Warm-start residual dynamics with train-only servo fitting and event-balanced replay."""
import argparse
import copy
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import numpy as np
    import torch
    from jepa_tactile.learning.replay import Replay
    from jepa_tactile.learning.robot_prior import finger_contact,RobotPrior
    from jepa_tactile.learning.training import load_checkpoint,save_checkpoint,train_world
    from jepa_tactile.learning.world_model import WorldModel
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda:0');p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--output',type=Path,default=ROOT/'runs/force-jepa-v2')
    p.add_argument('--detach-auxiliary-latents',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4);torch.manual_seed(20261101)
    args.output.mkdir(exist_ok=True,parents=True)
    if (args.output/'world.pt').exists():p.error('Refuse to overwrite a trained result')

    class EventReplay(Replay):
        def sample(self,batch_size,horizon,device='cpu'):
            eligible=[e for e in self.episodes if len(e['actions'])>=horizon]
            tasks=sorted({e['metadata']['task'] for e in eligible})
            rows=[]
            for _ in range(batch_size):
                task=tasks[int(self.rng.integers(len(tasks)))];pool=[e for e in eligible if e['metadata']['task']==task]
                e=pool[int(self.rng.integers(len(pool)))];n=len(e['actions'])-horizon+1
                if self.rng.random()<.5:
                    i=int(self.rng.integers(n))
                else:
                    motion=np.abs(np.diff(e['proprio'][:,:22],axis=0)).mean(1)
                    transitions=np.abs(np.diff(e['contact']))
                    weights=np.convolve(.05+np.minimum(motion/.01,10)+2*transitions,np.ones(horizon)/horizon,'valid')
                    i=int(self.rng.choice(n,p=weights/weights.sum()))
                rows.append({**{k:e[k][i:i+horizon+(k!='actions')] for k in ['history','proprio','contact','actions']},'bounds':e['bounds']})
            return {**{k:torch.as_tensor(np.stack([r[k] for r in rows]),device=device,dtype=torch.float32) for k in rows[0]},'domain':'force'}

    train=EventReplay(seed=20261101).load(ROOT/'data/proposal-v1/replay','train')
    augmentation=ROOT/'data/progress-v2'
    if list(augmentation.glob('*.npz')):
        extra=Replay(seed=1).load(augmentation,'train')
        for e in extra.episodes:train.add(e)
    validation=Replay(seed=17).load(ROOT/'data/proposal-v1/replay','validation')
    assert not {e['metadata']['split_group'] for e in train.episodes}&{e['metadata']['split_group'] for e in validation.episodes}
    ckpt,representation,old_model=load_checkpoint(ROOT/'runs/force-jepa-v1/world.pt',args.device,True)
    cfg=copy.deepcopy(ckpt['config']);cfg['training'].update(horizon=8,lr=1e-4,seed=20261101)
    commands=[];positions=[];velocities=[];deltas=[];contacts=[]
    for e in train.episodes:
        q=e['proprio'][:-1,:22];bounds=e['bounds']
        commands.append(bounds[:,0]+(e['actions']+1)*.5*(bounds[:,1]-bounds[:,0])-q)
        positions.append(q);velocities.append(e['proprio'][:-1,22:44]);deltas.append(np.diff(e['proprio'][:,:22],axis=0))
        contacts.append(finger_contact(torch.as_tensor(e['history'])).numpy())
    error=np.concatenate(commands);velocity=np.concatenate(velocities);delta=np.concatenate(deltas)
    cap=np.array([.1]*6+[.2]*16);gain=np.zeros(22);inertia=np.zeros(22);best=np.full(22,np.inf)
    for g in [.05,.1,.2,.4,.7,1.]:
        for v in [0.,.25,.5,.75,1.]:
            pred=np.clip(g*error+v*velocity*.1,-cap,cap)
            loss=np.abs(pred-delta).mean(0);improve=loss<best
            gain[improve]=g;inertia[improve]=v;best=np.minimum(best,loss)
    rates=np.concatenate(contacts).mean(0)
    cfg['model'].update(residual_dynamics=True,analytic_robot=True,finger_contact_heads=True,
        detach_auxiliary_latents=args.detach_auxiliary_latents,
        context_frames=16,servo_gain=gain.tolist(),servo_inertia=inertia.tolist(),robot_base_height=0.,
        finger_pos_weight=np.clip((1-rates)/np.maximum(rates,.01),1,20).tolist())
    cfg['planner'].update(horizon=12,samples=48,topk=6,iterations=2,initial_std=.10,momentum_std=.3,fix_tool_hand=True)
    from jepa_tactile.learning.search_prior import control_defaults
    cfg['objectives'].update(control_defaults())
    model=WorldModel(cfg['model']).to(args.device)
    missing,unexpected=model.load_state_dict(old_model.state_dict(),strict=False)
    assert not unexpected and all(k.startswith(('residual.','finger_contacts.','robot.')) for k in missing)
    representation.eval().requires_grad_(False)
    (args.output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    audit=dict(train_episodes=len(train.episodes),validation_episodes=len(validation.episodes),
        training_tasks={t:sum(e['metadata']['task']==t for e in train.episodes) for t in ['grasp','door','valve']},
        servo_train_joint_mae_rad=best.tolist(),finger_positive_rates=rates.tolist(),
        added_demonstrations=[e['metadata']['episode_id'] for e in train.episodes if e['metadata'].get('collection_policy')=='scripted_successful_pick_teacher'],
        sampling='Equal task probability; equal mixture of uniform and joint-motion/contact-transition weighted windows; minimum 8 actions',
        weights='v1 representation frozen; v1 predictor/observable head warm-start; zero-initialized latent residual and new finger-contact heads')
    (args.output/'training-design.json').write_text(json.dumps(audit,indent=2)+'\n')
    save_checkpoint(args.output/'initial.pt',cfg,representation,model,stage='residual_warm_start')
    del old_model,model
    if torch.cuda.is_available():torch.cuda.empty_cache()
    train_world(cfg,train,args.output/'initial.pt',args.steps,args.device,args.output/'world.pt',validation)


if __name__=='__main__':main()
