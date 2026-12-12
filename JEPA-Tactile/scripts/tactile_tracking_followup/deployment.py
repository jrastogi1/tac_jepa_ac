"""Use permitted reset calibration and tactile observations in the archived O2 interface."""
import json
from pathlib import Path

import torch
from contacts import ExactContacts,dimensions
from geometric import Hypotheses
from shared import PRIOR
from estimate import SpatialEstimate
from sensor import Contact
from common import estimator_input,public


class PoseTracker:
    def __init__(self,method,env,geometry,palm):
        self.method=method
        self.env=env
        self.model=None
        self.contact=None
        if method=='constant':
            return
        sensors={'proprio':'F0','aggregate':'F1','spatial':'F6'}
        if method in sensors:
            self.sensor=sensors[method]
            checkpoint=PRIOR/'estimates'/f'{self.sensor}-persistent'/'best.pt'
            payload=torch.load(checkpoint,map_location=env.device,weights_only=True)
            self.model=SpatialEstimate(payload['sensor'],payload['arch']).to(env.device)
            self.model.load_state_dict(payload['model'])
            self.model.eval()
            self.hidden=None
            if self.sensor!='F0':
                self.contact=Contact(env,{self.sensor})
            return
        self.contact=ExactContacts(env,palm=(palm and method!='no-palm'),quantized=method=='quantized')
        d,_=dimensions(env)
        self.dimensions=torch.tensor(d,device=env.device)/2
        self.hypotheses=None
        root=Path('runs/tactile-tracking-followup/contact-pilot')/geometry/'teacher'/'shard-000'/'complete.json'
        info=json.loads(root.read_text()) if root.exists() else {}
        fraction=info.get('fraction_negative_face_normals')
        self.sign=0 if fraction is None or .2<=fraction<=.8 else -1 if fraction>.8 else 1

    def step(self,done,obs):
        env=self.env
        q0=env.calibrated
        if self.method=='constant':
            return q0,q0.new_zeros(len(q0))
        if self.model is not None:
            common=public(obs,q0)
            force=None
            if self.contact:
                force=self.contact.sample()[self.sensor]
                force[done]=0
            x=torch.cat((common[:,:64],common[:,66:70],force if force is not None else common[:,:0]),-1)
            self.latest_input=x
            if self.hidden is not None:
                self.hidden[:,done]=0
            y,self.hidden,_=self.model(x[None],self.hidden)
            return y[0,:,:4],q0.new_zeros(len(q0))
        nominal=env.in_hand_pos
        if self.hypotheses is None:
            self.hypotheses=Hypotheses(q0,nominal,self.dimensions,8 if self.method=='multi' else 1,
                                        motion='velocity' if self.method=='multi' else 'pose',normal_sign=self.sign,steps=3)
        self.hypotheses.reset(done,q0,nominal)
        p,n,w,m,extra=self.contact.read()
        if self.method=='quantized':
            p=extra['snapped']
        m=m.flatten(1)&~done[:,None]
        count=max(1,int(m.sum(1).max()))
        ids=m.to(torch.int8).topk(count,dim=-1).indices
        index=ids[...,None].expand(-1,-1,3)
        result=self.hypotheses.step(p.flatten(1,2).gather(1,index),n.flatten(1,2).gather(1,index),
                                     w.flatten(1).gather(1,ids),m.gather(1,ids))
        return result[0],result[2]
