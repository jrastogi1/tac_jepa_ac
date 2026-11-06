"""Independent checks on continuous successful trajectories before imitation."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np


def audit(directories):
    entries=[];seen=set()
    for directory in directories:
        config=json.loads((directory/'config.json').read_text()) if (directory/'config.json').exists() else {}
        for path in sorted((directory/'accepted').glob('*.npz')):
            with np.load(path,allow_pickle=False) as z:
                m=json.loads(str(z['metadata']));key=(m['split'],m['seed'])
                if key in seen:raise ValueError(f'Duplicate episode {key}')
                seen.add(key)
                if not m['success'] or not m['transport_success']:raise ValueError(f'Unsuccessful BC episode: {path}')
                x,nx,action,executed=z['observations'],z['next_observations'],z['actions'],z['executed_actions']
                n=len(action)
                if x.shape!=(n,1176) or nx.shape!=x.shape or action.shape!=(n,22) or executed.shape!=action.shape:
                    raise ValueError(f'Invalid array shape: {path}')
                if not all(np.isfinite(v).all() for v in (x,nx,action,executed,z['object_states'])):
                    raise ValueError(f'Nonfinite data: {path}')
                if not np.array_equal(x[1:],nx[:-1]):raise ValueError(f'Broken observation continuity: {path}')
                if max(np.abs(action).max(),np.abs(executed).max())>1.00001:raise ValueError('Action bounds')
                expected={'explore','localize','grasp','lift','transport','place','release','withdraw','retract'}
                if not expected.issubset(set(z['phases'])):raise ValueError(f'Missing full task stages: {path}')
                states=z['object_states'];lift=float(states[:,2].max()-states[0,2])
                if lift<.1-1e-6:raise ValueError(f'No physical lift: {path}')
                cfg=config['environment'];goal=np.asarray(cfg['goal_position'])
                error=float(np.linalg.norm(states[-1,:3]-goal));speed=float(np.linalg.norm(states[-1,7:10]))
                if error>cfg['goal_tolerance']+1e-6 or speed>=.03:raise ValueError(f'Unstable final placement: {path}')
                if m.get('released',True) is not True:raise ValueError(f'Object still held: {path}')
                entries.append(dict(path=str(path),seed=m['seed'],split=m['split'],steps=n,beta=m['beta'],
                                    lift_m=lift,final_goal_error_m=error,final_speed_m_s=speed,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Partition identifiers are independently allocated and must not overlap.
    partitions={s:{e['seed'] for e in entries if e['split']==s} for s in ('train','validation','test')}
    if partitions['train']&partitions['validation'] or partitions['train']&partitions['test'] or partitions['validation']&partitions['test']:
        raise ValueError('Seed leakage between partitions')
    return dict(episodes=entries,counts={s:sum(e['split']==s for e in entries) for s in partitions},
                transitions=sum(e['steps'] for e in entries))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--min-train',type=int,default=20);p.add_argument('--min-validation',type=int,default=4)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();report=audit(a.data)
    report['passed']=report['counts']['train']>=a.min_train and report['counts']['validation']>=a.min_validation
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='episodes'}))
    if not report['passed']:raise SystemExit('Not enough successful independent demonstrations')


if __name__=='__main__':main()
