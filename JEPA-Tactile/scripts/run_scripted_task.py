"""Verify a full door/valve task using contact-only object-aware scripted control."""
import argparse,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--task',choices=['door','valve'],required=True);p.add_argument('--seed',type=int)
p.add_argument('--name');p.add_argument('--tilt',type=float)
p.add_argument('--valve-radius',type=float,default=.052);p.add_argument('--valve-depth',type=float,default=.008)
p.add_argument('--door-lever-radius',type=float,default=.12);p.add_argument('--door-press-depth',type=float,default=0.)
p.add_argument('--door-contact-x',type=float,default=-.085)
p.add_argument('--door-lead-degrees',type=float,default=2.)
p.add_argument('--door-turn-degrees',type=float,default=65.)
p.add_argument('--replay-dir',type=Path,default=root/'data/scripted')
args=p.parse_args();args.seed=args.seed if args.seed is not None else(0 if args.task=='door'else 2)
args.tilt=args.tilt if args.tilt is not None else(2.6 if args.task=='door'else 2.1)
args.name=args.name or f'scripted-{args.task}'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
error=None
try:
    from jepa_tactile.learning.experiment import create_env
    from jepa_tactile.scripted_tasks import ScriptedSession,TaskSuccess,run_door,run_valve
    env=create_env(args.task);session=ScriptedSession(env,args.task,args.seed,args.name)
    try:
        if args.task=='door':run_door(session,args.tilt,args.door_lever_radius,args.door_press_depth,turn_degrees=args.door_turn_degrees,contact_x=args.door_contact_x,lead_degrees=args.door_lead_degrees)
        else:run_valve(session,args.tilt,args.valve_radius,args.valve_depth)
    except TaskSuccess:pass
    assert session.success and session.last_info['success']
    assert session.contact_peak>.01 and session.tactile_peak>1e-4
except BaseException as exc:
    error=str(exc)
    import traceback;traceback.print_exc()
finally:
    if 'session'in locals():session.save(args.replay_dir,error,{k:str(v)if isinstance(v,Path)else v for k,v in vars(args).items()})
    if error is not None:
        import os;sys.stdout.flush();sys.stderr.flush();os._exit(1)
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)
