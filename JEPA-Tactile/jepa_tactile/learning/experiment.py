"""Local live collection, alternating model updates/MPC and evaluation harness."""
import hashlib,json,time,uuid
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .upstream import ROOT
from .replay import Replay,actor_packet,make_episode,save_episode,split_name
from .training import load_checkpoint,world_update,save_checkpoint,replay_manifest
from .controller import Controller


def create_env(task,path=None):
    # Import only after SimulationApp is running.
    if task=='grasp':
        from jepa_tactile.manipulation import GraspTransportConfig as Config
        from jepa_tactile.grasp_transport_env import GraspTransportEnv as Env
        default='grasp-transport.json'
    elif task=='door':
        from jepa_tactile.door import DoorConfig as Config
        from jepa_tactile.door_env import DoorEnv as Env
        default='door-xela.json'
    elif task=='valve':
        from jepa_tactile.valve import ValveConfig as Config
        from jepa_tactile.valve_env import ValveEnv as Env
        default='valve-xela.json'
    else:raise ValueError(task)
    cfg=Config.load(path or ROOT/'configs'/default)
    if cfg.observation_mode!='xela' or cfg.action_mode!='position':
        raise ValueError('Learning pipeline requires Xela observations and absolute normalized position actions')
    return Env(cfg)


def run_live(args,cfg):
    env=create_env(args.task,args.env_config)
    try:return _run_live(env,args,cfg)
    finally:env.close()


def _run_live(env,args,cfg):
    from jepa_tactile.manipulation import JOINT_NAMES
    rng=np.random.default_rng(args.seed)
    bounds=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
    model=representation=controller=optimizer=replay=None
    if args.command!='collect':
        ckpt,representation,model=load_checkpoint(args.checkpoint,args.device,require_world=True)
        if ckpt['config']['model']!=cfg['model']:raise ValueError('Checkpoint model configuration differs from --config')
        representation.eval().requires_grad_(False)
    if args.command=='online':
        replay=Replay(cfg['training']['max_replay_episodes'],args.seed).load(args.replay,'train')
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['training']['lr'])
    directory=Path(args.output);directory.mkdir(exist_ok=True,parents=True)
    (directory/'effective-config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    source_hashes={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
        for name in ('controller.py','planning.py','search_prior.py','robot_prior.py','world_model.py')}
    results=[];update_count=0;run_id=uuid.uuid4().hex[:12]
    env_hash=hashlib.sha256(json.dumps(asdict(env.cfg),sort_keys=True).encode()).hexdigest()[:12]
    for ep in range(args.episodes):
        seed=args.seed+ep;obs,_=env.reset(seed=seed);warmups=0
        while not obs['history_ready'][0]:
            obs,_,term,trunc,_=env.step(env.hold_action());warmups+=1
            if term or trunc:raise RuntimeError('Episode ended before a complete tactile history was available')
        packets=[actor_packet(obs)];actions=[];terminated=[];truncated=[];latencies=[];updates=[]
        first_contact=warmups if packets[0]['contact']else None
        success=False;last_action=env.hold_action();controller_diagnostics=[]
        if model is not None:
            controller=Controller(cfg,representation,model,args.task,bounds,seed,args.ablation)
        metadata={'schema':'tactile-episode-v1','episode_id':f'{args.task}-{run_id}-{seed}',
            'split_group':f'{args.task}-{env_hash}-{seed}',
            'task':args.task,'seed':seed,'domain':'force','control_hz':10,'tactile_hz':100,
            'action_mode':'position','joint_names':JOINT_NAMES,'warmup_control_steps':warmups,
            'environment_config':asdict(env.cfg),'magnetic_calibration_available':False,
            'encoder_mode':cfg['model']['encoder_mode'],'collection_policy':'random_walk'if model is None else('tactile_kinematic_prior'if cfg['planner'].get('prior_only',False)else'cem'),
            'ablation':args.ablation}
        for step in range(args.steps):
            if controller is None:
                delta=rng.uniform(-1,1,22)*np.array([.015]*6+[.06]*16)
                action=np.clip(last_action+delta,-1,1).astype(np.float32)
            else:
                model.eval();start=time.monotonic();action,diagnostic=controller.act(obs,env.hold_action())
                controller_diagnostics.append(diagnostic)
                latencies.append(time.monotonic()-start)
            obs,_,term,trunc,info=env.step(action)
            # info is consumed only below for evaluation, never by Controller.
            success=success or bool(info.get('success',False))
            actions.append(action);terminated.append(term);truncated.append(trunc)
            packet=actor_packet(obs);packets.append(packet);last_action=action
            if controller is not None and (step+1)%20==0:
                print(json.dumps({'task':args.task,'control_step':warmups+step+1,
                    'phase':diagnostic.get('phase'),'search_index':diagnostic.get('search_index'),
                    'observed_contact':packet['contact'],'palm_xyz':packet['proprio'][44:47].tolist()}),flush=True)
            if first_contact is None and packet['contact']:first_contact=warmups+step+1
            end=term or trunc or step+1==args.steps
            if args.command=='online' and len(actions)>=cfg['training']['horizon']:
                partial=make_episode(packets,actions,terminated,truncated,bounds,metadata)
                # Keep hashed validation episodes out of gradient updates.
                if split_name(metadata['split_group'])=='train':replay.add(partial)
                model.train()
                for _ in range(args.updates_per_step):
                    batch=replay.sample(cfg['training']['batch_size'],cfg['training']['horizon'],args.device)
                    updates.append(world_update(model,representation,batch,optimizer));update_count+=1
                model.eval()
            if end:break
        # A collection budget is a truncation, not a physical terminal success.
        if not terminated[-1] and not truncated[-1]:truncated[-1]=True
        episode=make_episode(packets,actions,terminated,truncated,bounds,metadata)
        if args.command in ('collect','online') or getattr(args,'save_replay',False):
            save_episode(directory/f'{metadata["episode_id"]}.npz',episode)
        total_steps=len(actions)+warmups
        result={'seed':seed,'success':success,'planned_or_random_steps':len(actions),'total_control_steps':total_steps,
            'warmup_control_steps':warmups,'steps_to_success':total_steps if success else None,
            'exploration_steps_to_first_contact':first_contact,'nominal_tactile_peak':float(np.abs(episode['history']).max()),
            'mpc_latency_seconds':latencies,'online_updates':updates,
            'controller_diagnostics':controller_diagnostics,
            'final_evaluator_diagnostics':json.loads(json.dumps(info,default=lambda v:v.tolist()if hasattr(v,'tolist')else float(v)))}
        results.append(result);print(json.dumps({'episode':ep,**{k:v for k,v in result.items()if k not in ('mpc_latency_seconds','online_updates','controller_diagnostics')}}),flush=True)
    if args.command=='online':
        save_checkpoint(directory/'online.pt',cfg,representation,model,optimizer,'online',update_count,data_manifest=replay_manifest(replay))
    env.export_snapshot(ROOT/f'assets/generated/pipeline-{args.task}-scene.usd')
    successes=sum(e['success']for e in results);n=len(results);rate=successes/n
    z=1.96;denom=1+z*z/n;center=(rate+z*z/(2*n))/denom
    half=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))/denom
    latency=[x for e in results for x in e['mpc_latency_seconds']]
    report={'task':args.task,'command':args.command,'episodes':results,'success_rate':rate,
        'success_rate_Wilson_95':[center-half,center+half],'online_updates':update_count,
        'latency_p50_seconds':float(np.median(latency))if latency else None,
        'latency_p95_seconds':float(np.percentile(latency,95))if latency else None,
        'encoder_mode':cfg['model']['encoder_mode'],'ablation':args.ablation,
        'controller_source_sha256':source_hashes,
        'research_validation':False,'complete_author_environment':False,
        'scope':'Development run; objective proxies and approximated environments do not establish DexTouch-equivalent performance'}
    (directory/f'{args.command}-{args.task}-{run_id}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k!='episodes'},indent=2),flush=True)
    if not getattr(args,'clean_shutdown',True):
        # A CLI worker owns one simulation. Replay, checkpoint, USD and report
        # writes above have completed; avoid native Kit/CUDA teardown deadlocks.
        # Library callers retain normal cleanup by default.
        import os,sys
        sys.stdout.flush();sys.stderr.flush();os._exit(0)
    return report
