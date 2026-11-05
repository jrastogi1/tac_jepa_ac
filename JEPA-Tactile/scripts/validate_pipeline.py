"""Meaningful CPU checks of the full learning/MPC path; no task success claims."""
import json,sys,tempfile,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import numpy as np
import torch
from torch.nn import functional as F
from jepa_tactile.learning.upstream import COMMIT,verify_upstream
from jepa_tactile.learning.representation import Representation,FrozenXela
from jepa_tactile.learning.replay import Replay,make_episode,save_episode,load_episode,actor_packet,split_name
from jepa_tactile.learning.training import pretrain,train_world,world_update,load_checkpoint
from jepa_tactile.learning.world_model import WorldModel,normalize_q
from jepa_tactile.learning.controller import Controller
from jepa_tactile.learning.planning import TaskObjective


def synthetic_episode(seed=0,steps=5):
    rng=np.random.default_rng(seed);packets=[];bounds=np.tile([-2.,2.],(22,1)).astype(np.float32)
    for i in range(steps+1):
        h=rng.normal(0,.05,(10,368,3)).astype(np.float32)
        h[:,seed%368,2]+=1.+i*.01
        p=rng.normal(0,.1,69).astype(np.float32);p[47:51]=[1,0,0,0]
        packets.append({'history':h,'proprio':p,'contact':1.})
    metadata={'schema':'tactile-episode-v1','episode_id':f'synthetic-test-{seed}',
        'domain':'force','task':'valve','control_hz':10,'tactile_hz':100,'action_mode':'position','synthetic':True}
    actions=rng.uniform(-.1,.1,(steps,22)).astype(np.float32)
    return make_episode(packets,actions,[False]*steps,[False]*(steps-1)+[True],bounds,metadata)


def main():
    torch.set_num_threads(4);torch.manual_seed(0)
    cfg=json.loads((root/'configs/pipeline-smoke.json').read_text())
    original=torch.zeros(69);original[47]=1.;touch=original.clone();touch[46]=.5
    objective=TaskObjective('grasp',cfg['objectives'],original,torch.zeros(5))
    for _ in range(3):objective.observe(touch,True)
    assert objective.phase=='manipulate' and torch.equal(objective.reference,touch)
    lifted=touch.clone();lifted[46]+=.09;objective.observe(lifted,True)
    assert objective.phase=='transport','Lift phase must reference contact pose, not reset pose'
    assert verify_upstream()==COMMIT
    representation=Representation(cfg['model']);model=WorldModel(cfg['model'])
    from src.models.ac_predictor import VisionTransformerPredictorAC
    assert type(model.predictor)is VisionTransformerPredictorAC
    z=torch.randn(2,3,64);a=torch.randn(2,3,22);q=torch.randn(2,3,22)
    model.eval()
    with torch.no_grad():
        first=model.predict(z,a,q);changed=a.clone();changed[:,2]+=2
        second=model.predict(z,changed,q)
        assert torch.allclose(first[:,:2],second[:,:2],atol=1e-6),'Future action leaked through causal mask'
        assert not torch.allclose(first[:,2],second[:,2]),'Predictor ignored action conditioning'
        direct=F.layer_norm(model.predictor(z,a,q),(64,))
        assert torch.equal(first,direct),'Wrapper changed official predictor computation'
    replay=Replay(seed=0)
    for seed in range(8):replay.add(synthetic_episode(seed))
    batch=replay.sample(2,2)
    assert batch['history'].shape==(2,3,10,368,3)
    # Full staged optimization/checkpoint path on explicitly synthetic data.
    with tempfile.TemporaryDirectory(dir=root/'logs')as folder:
        folder=Path(folder);save_episode(folder/'episode.npz',replay.episodes[0])
        assert np.array_equal(load_episode(folder/'episode.npz')['actions'],replay.episodes[0]['actions'])
        bad={**replay.episodes[0],'terminated':np.array([True,False,False,False,False])}
        try:save_episode(folder/'bad.npz',bad);raise AssertionError('Accepted cross-episode windows')
        except ValueError:pass
        rep=pretrain(cfg,replay,2,'cpu',folder/'fusion.pt')
        rep,wm=train_world(cfg,replay,folder/'fusion.pt',4,'cpu',folder/'world.pt')
        checkpoint,loaded,loaded_wm=load_checkpoint(folder/'world.pt',require_world=True)
        assert len(checkpoint['data_manifest'])==8
        h=batch['history'][:,0];p=batch['proprio'][:,0]
        with torch.no_grad():
            assert torch.equal(rep(h,p)['z'],loaded(h,p)['z'])
        opt=torch.optim.AdamW(wm.parameters(),lr=.001)
        wm.train();before=world_update(wm,rep,batch)['loss']
        for _ in range(12):metrics=world_update(wm,rep,batch,opt)
        after=world_update(wm,rep,batch)['loss']
        assert after<before,(before,after)
        assert all(torch.isfinite(p.grad).all()for p in wm.parameters()if p.grad is not None)
        e=replay.episodes[0]
        obs={'tactile_history':e['history'][0],'tactile_force':e['history'][0,-1],
            'proprioception':e['proprio'][0],'history_ready':np.ones(1,dtype=np.float32),'task':np.array([.3,.3],dtype=np.float32)}
        hold=np.zeros(22,dtype=np.float32)
        controller=Controller(cfg,rep,wm,'valve',e['bounds'],seed=0)
        start=time.monotonic();action,diagnostics=controller.act(obs,hold);elapsed=time.monotonic()-start
        assert action.shape==(22,) and np.isfinite(action).all()
        plan=np.array(diagnostics['sequence']);increments=np.diff(np.concatenate([hold[None],plan]),axis=0)
        assert (np.abs(increments[:,:6])<=cfg['planner']['max_arm_delta']+1e-6).all()
        assert (np.abs(increments[:,6:])<=cfg['planner']['max_hand_delta']+1e-6).all()
        # Every imagined stability probe must have nonzero standardized size,
        # even when a candidate lies at a wrist joint limit.
        original_rollout=wm.rollout;recorded=[]
        def trace(z,q,a,bounds):
            recorded.append(a.detach().clone());return original_rollout(z,q,a,bounds)
        wm.rollout=trace
        near_limit=hold.copy();near_limit[5]=1.
        Controller(cfg,rep,wm,'valve',e['bounds']).act(obs,near_limit)
        expected=2*cfg['planner']['probe_radians']/(e['bounds'][5,1]-e['bounds'][5,0])
        for path in recorded:
            assert torch.allclose((path[:,cfg['planner']['horizon'],5]-path[:,cfg['planner']['horizon']-1,5]).abs(),torch.full((len(path),),expected),atol=1e-6)
        wm.rollout=original_rollout
        for task in ('grasp','door'):
            if task=='grasp':obs['task']=np.array([.2,-.25,.12,.3,.15],dtype=np.float32)
            else:obs['task']=np.array([.55,.2],dtype=np.float32)
            c=Controller(cfg,rep,wm,task,e['bounds']);act,_=c.act(obs,hold);assert np.isfinite(act).all()
        try:actor_packet({**obs,'privileged_valve_angle':1.});raise AssertionError('Privileged actor field accepted')
        except ValueError:pass
        primary=json.loads((root/'configs/pipeline-proposal.json').read_text())
        try:pretrain(primary,replay,1,'cpu',folder/'must-not-exist.pt');raise AssertionError('Missing calibration accepted by primary training')
        except RuntimeError as error:assert 'calibration' in str(error)
    # Released encoder loaded strictly and frozen; domain guard cannot be bypassed silently.
    xela=FrozenXela();xela.train();assert not xela.training and not any(p.requires_grad for p in xela.parameters())
    force=torch.zeros(2,10,368,3)
    try:xela(force,'force');raise AssertionError('Uncalibrated forces entered magnetic encoder')
    except RuntimeError:pass
    magnetic=xela.encoder.xela_mean+.1*xela.encoder.xela_std*torch.randn_like(force)
    with torch.no_grad():tokens=xela(magnetic,'magnetic')
    assert tokens.shape==(2,368,192) and torch.isfinite(tokens).all()
    report={'status':'passed','official_commit':COMMIT,'direct_official_predictor':True,
        'causal_mask_and_action_conditioning':'passed','staged_InfoNCE_training_checkpoint_reload':'passed',
        'fixed_batch_loss_before':before,'fixed_batch_loss_after':after,'all_three_task_planners':'passed',
        'CEM_cpu_seconds_small_config':elapsed,'22_joint_bounds_and_slew_constraints':'passed',
        'episode_boundaries_and_privileged_field_rejection':'passed','released_Xela_strict_frozen_load':'passed',
        'missing_magnetic_calibration_rejected':True,'scope':'Synthetic plumbing/optimization checks; no calibrated transfer or manipulation success claim'}
    (root/'logs/pipeline-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
