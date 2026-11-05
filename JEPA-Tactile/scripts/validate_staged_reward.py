"""Numerical checks for signed staged grasp rewards and relative lift success."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from jepa_tactile.manipulation import GraspTransportConfig,StagedGraspReward,TransportEvaluator
cfg=GraspTransportConfig.load(Path(__file__).resolve().parents[1]/'configs/grasp-ppo-staged.json')
obj=np.array([0.,0.,.7]);tips=np.tile(obj+[.1,0,0],(4,1));goal=np.array([1.,0.,.7]);v=np.zeros(22)
r=StagedGraspReward(cfg)
def reset():r.reset(tips,obj,goal)
def step(t=tips,p=obj,c=(False,)*4,l=False,s=False,vel=v):return r.update(t,p,goal,c,l,s,vel)
reset();assert step()[0]==0
reset();assert np.isclose(step(t=tips-[.01,0,0])[1]['reach'],.1)
assert np.isclose(step()[1]['reach'],-.1)
reset();assert step(c=(True,False,False,False))[1]['contact']==0
reset();assert step(c=(True,True,False,False))[1]['contact']==.1
reset();assert np.isclose(step(p=obj+[0,0,.05])[1]['height'],1.)
assert np.isclose(step()[1]['height'],-1.)
reset();assert step(p=obj+[.1,0,0])[1]['transport']==0
reset();assert np.isclose(step(p=obj+[.1,0,0],l=True)[1]['transport'],2.)
reset();assert step(s=True)[1]['success']==100
reset();assert step(vel=np.ones(22))[1]['velocity_penalty']==-.022
e=TransportEvaluator(cfg);e.reset(initial_height=.7)
assert not e.update(obj,.05,goal,.1)['ever_lifted']
assert e.update(obj+[0,0,.11],.05,goal,.1)['ever_lifted']
reset();assert step()[0]==0
print('PASS: stationary zero, signed progress/reversal, multi-finger contact, lift/goal gating, success, velocity, reset and relative lift')
