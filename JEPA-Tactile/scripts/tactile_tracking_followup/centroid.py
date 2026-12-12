"""Audit archived centroids and learn from centroids reconstructed from spatial bins."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from shared import PRIOR,RUN,atomic
import estimate


def inspect(root):
    totals={'shards':0,'active_decisions':0,'nonzero_normal_link_frames':0,'presence_flags':0,
            'nonzero_centroid_link_frames':0}
    examples=[]
    for path in sorted(root.glob('*/*/complete.json')):
        with np.load(path.parent/'transitions.npz') as f:
            active=f['active']
            raw=f['F2'][active].astype(np.float32)
        parts=raw[:,48:].reshape(-1,16,4)
        forces=raw[:,:48].reshape(-1,16,3)
        nforce=int((np.linalg.norm(forces,axis=-1)>5e-6).sum())
        present=int((parts[...,0]>0).sum())
        centroid=int((np.linalg.norm(parts[...,1:],axis=-1)>1e-6).sum())
        totals['shards']+=1
        totals['active_decisions']+=int(active.sum())
        totals['nonzero_normal_link_frames']+=nforce
        totals['presence_flags']+=present
        totals['nonzero_centroid_link_frames']+=centroid
        examples.append(dict(path=str(path),force=nforce,flags=present,centroids=centroid))
    atomic(RUN/'archived-centroid-audit.json',dict(**totals,by_shard=examples))
    print(totals,flush=True)


class Reconstructed(estimate.Corpus):
    @lru_cache(maxsize=2)
    def load(self,i):
        path=self.paths[i].parent
        with np.load(path/'transitions.npz') as f:
            common=f['common']
            aggregate=f['F1'].astype(np.float32)
            bins=f['F7'].reshape(*common.shape[:2],16,19,4)
            positions=np.asarray(json.loads((path/'layout.json').read_text())['F7'],dtype=np.float32)
            weight=np.linalg.norm(bins[...,:3].astype(np.float32),axis=-1)
            normal=weight.sum(-1)
            # For archived data this is a region-center approximation. Exact-contact
            # centroids require the new PhysX trace and a signed-force audit.
            centroids=np.einsum('tnlk,lkd->tnld',weight,positions,optimize=True)/np.maximum(normal[...,None],1e-8)
            features=np.concatenate(((normal>1e-8)[...,None],centroids/.05),axis=-1).reshape(*common.shape[:2],64)
            x=np.concatenate((common[...,:64],common[...,66:70],aggregate,features),-1)
            return x,f['state'],f['active']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--steps',type=int,default=25000)
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.audit:
        inspect(PRIOR/'data')
    else:
        if args.output is None:
            parser.error('training requires --output')
        estimate.Corpus=Reconstructed
        args.data=PRIOR/'data'
        args.sensor='F2'
        args.site_selection=args.encoder=None
        args.arch='persistent'
        args.tbptt=64
        args.fraction=1.
        args.batch=24
        args.seed=5501
        estimate.main(args)
