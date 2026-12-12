"""Freeze sensor placement using only the training trajectories."""
import argparse
import json
from pathlib import Path

from base import atomic
import numpy as np
from sensors import split


def main(a):
    totals=np.zeros(16*19,np.float64)
    counts=np.zeros_like(totals)
    for path in sorted(a.data.glob('*/shard-*/complete.json')):
        meta=json.loads(path.read_text())
        with np.load(path.parent/'transitions.npz') as data:
            x=data['F7'].reshape(meta['ticks'],meta['lanes'],-1,4)
            train=np.array([split(k)=='train' for k in meta['reset_ids']])
            active=data['active']&train[None]
            blocks=x[active]
            totals+=np.linalg.norm(blocks[...,:3].astype(np.float32),axis=-1).sum(0)
            counts+=blocks[...,3].sum(0,dtype=np.float64)
    if not totals.any():
        raise ValueError('Training corpus contains no spatial contacts')
    order=np.lexsort((np.arange(len(counts)),-totals,-counts))
    uniform=[l*19+i for l in range(16) for i in range(3)]+[15,15*19+15]
    atomic(a.output,dict(FS10=order[:10].tolist(),FS50=order[:50].tolist(),FU50=uniform,
                         ranking='training-only contact occupancy then cumulative normal-force magnitude',
                         occupancy=counts.tolist(),force_total_scaled=totals.tolist(),
                         candidate_order='16 fixed links, 19 collision-surface sites per link'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
