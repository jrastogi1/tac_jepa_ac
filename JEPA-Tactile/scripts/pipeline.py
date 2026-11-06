"""Collect -> InfoNCE fusion -> official AC dynamics -> CEM/online evaluation."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',type=Path,default=root/'configs/pipeline-proposal.json')
p.add_argument('--device',default='cpu')
sub=p.add_subparsers(dest='command',required=True)
for name in ('collect','online','evaluate'):
    s=sub.add_parser(name);s.add_argument('--task',choices=['grasp','door','valve'],required=True)
    s.add_argument('--env-config',type=Path);s.add_argument('--episodes',type=int,default=4)
    s.add_argument('--steps',type=int,default=20);s.add_argument('--seed',type=int,default=0)
    s.add_argument('--output',type=Path,required=True)
    s.add_argument('--ablation',choices=['none','zero_tactile','shuffle_taxels'],default='none')
    s.add_argument('--save-replay',action='store_true',help='Keep evaluation actor-only replay for diagnosis; never train on evaluation folders')
    s.add_argument('--clean-shutdown',action='store_true',help='Use Kit cleanup instead of exiting the isolated worker after all artifacts are saved')
    if name!='collect':s.add_argument('--checkpoint',type=Path,required=True)
    if name=='online':
        s.add_argument('--replay',type=Path,required=True);s.add_argument('--updates-per-step',type=int,default=1)
for name in ('pretrain','train'):
    s=sub.add_parser(name);s.add_argument('--replay',type=Path,required=True)
    s.add_argument('--steps',type=int,default=100);s.add_argument('--output',type=Path,required=True)
    if name=='train':s.add_argument('--checkpoint',type=Path,required=True)
args=p.parse_args()
if args.steps<1 or (hasattr(args,'episodes')and args.episodes<1):p.error('steps/episodes must be positive')
cfg=json.loads(args.config.read_text())
if cfg['training']['horizon']>=cfg['model']['context_frames']:p.error('Training horizon exceeds predictor context')
if cfg['model']['encoder_mode']=='force_jepa' and args.command in ('online','evaluate'):
    status_path=args.output.parent/'status.json'
    if status_path.exists():
        status=json.loads(status_path.read_text())
        status.update(stage='online'if args.command=='online'else'cem_evaluate',task=args.task,completed=False)
        status_path.write_text(json.dumps(status,indent=2)+'\n')
app=None
if args.command in ('collect','online','evaluate'):
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},
        experience=str(root/'configs/physics-headless.kit'))
try:
    import torch
    torch.set_num_threads(4);torch.manual_seed(cfg['training']['seed'])
    if args.command in ('collect','online','evaluate'):
        from jepa_tactile.learning.experiment import run_live
        run_live(args,cfg)
    else:
        from jepa_tactile.learning.replay import Replay
        from jepa_tactile.learning.training import pretrain,train_world
        replay=Replay(cfg['training']['max_replay_episodes'],cfg['training']['seed']).load(args.replay,'train')
        if args.command=='pretrain':pretrain(cfg,replay,args.steps,args.device,args.output)
        else:
            try:validation=Replay(seed=1).load(args.replay,'validation')
            except ValueError:validation=None
            train_world(cfg,replay,args.checkpoint,args.steps,args.device,args.output,validation)
finally:
    if app is not None:
        if sys.exc_info()[0]is not None:
            import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
        sys.stdout.flush();sys.stderr.flush()
        app.close(wait_for_replicator=False,skip_cleanup=True)
