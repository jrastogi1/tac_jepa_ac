"""Recover chronological action windows without reading simulator labels."""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from jepa_tactile.reorientation.temporal import build_temporal_index
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'data/reorientation-shared-v1/transitions.npz');p.add_argument('--output',type=Path,default=ROOT/'data/reorientation-temporal-v1');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
with np.load(a.data,allow_pickle=False)as f:data={k:f[k]for k in ['observations','next_observations','actions','episode_id','split']}
report=json.loads((a.data.parent/'report.json').read_text());rows,steps,alignment=build_temporal_index(data,report)
for k in [1,3,5]:
 valid=rows[:,k-1]>=0
 assert np.all(data['episode_id'][rows[valid,:k]]==data['episode_id'][valid,None])
 for j in range(k-1):assert np.array_equal(data['next_observations'][rows[valid,j]],data['observations'][rows[valid,j+1]])
 alignment[f'valid_train_contexts_k{k}']=int((valid&(data['split']=='train')).sum())
alignment.update(dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),transitions=len(rows),horizons=[1,3,5],terminal_policy='Every context contributes k=1; unavailable longer targets are masked, never taken from another episode')
np.savez_compressed(a.output/'index.npz',action_rows=rows,step=steps,episode_id=data['episode_id']);(a.output/'audit.json').write_text(json.dumps(alignment,indent=2)+'\n');print(json.dumps({k:v for k,v in alignment.items()if k not in ['aligned_episodes','ambiguous_episodes']},indent=2));print('Aligned episodes',len(alignment['aligned_episodes']),'ambiguous',len(alignment['ambiguous_episodes']))
