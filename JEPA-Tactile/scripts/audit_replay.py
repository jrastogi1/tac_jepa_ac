"""Report replay coverage; passing schema checks is not useful grasp coverage."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
import numpy as np
from jepa_tactile.learning.replay import load_episode,split_name
p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path)
p.add_argument('--output',type=Path,default=root/'logs/replay-audit.json');args=p.parse_args()
rows=[]
for path in sorted(args.directory.glob('*.npz')):
    e=load_episode(path);m=e['metadata'];windows=np.linalg.norm(e['history'],axis=-1).max(axis=(1,2))>.01
    rows.append({'file':path.name,'task':m['task'],'seed':m['seed'],'transitions':len(e['actions']),
        'split':split_name(m.get('split_group',m['episode_id'])),'domain':m['domain'],
        'contact_window_fraction':float(windows.mean()),'current_contact_fraction':float(e['contact'].mean()),
        'nominal_tactile_peak':float(np.abs(e['history']).max()),
        'joint_position_std_mean':float(e['proprio'][:,:22].std(axis=0).mean())})
report={'episodes':rows,'count':len(rows),'total_transitions':sum(r['transitions']for r in rows),
    'notice':'Short/random or contact-free episodes verify plumbing only; collect varied contact-rich grasps and held-out objects before research training.'}
args.output.parent.mkdir(exist_ok=True,parents=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
