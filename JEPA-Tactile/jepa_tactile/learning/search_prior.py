"""Explicit tactile-gated geometric task priors; no simulator object poses.

Search is over nominal workspace cells. Manipulation paths use first-contact
robot fingertip positions plus declared task geometry, never true hinge state.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from ..manipulation import ArmKinematics


def control_defaults():
    return dict(robust_grasp=True,workspace_search=True,robot_base_height=0.,
        search_weight=8.,orientation_weight=1.,hand_weight=.5,contact_steps=3,
        contact_loss_steps=3,enclose_timeout=16,search_dwell_steps=16,force_threshold=.02,
        search_center=[.6,0.],search_palm_height=.79,search_pitch=np.pi/2,
        grasp_closed=[0,.7,.9,.8]*3+[.68031,.75955,.71648,1.22314],
        grasp_open=[0,.25,.25,.25]*3+[.3,0.,0.,0.],tool_hand=[0.]*12+[.28,0.,0.,0.])


class SearchPrior:
    def __init__(self,task,cfg,bounds):
        self.task=task;self.cfg=cfg;self.bounds=bounds;self.kin=ArmKinematics()
        self.last_phase='acquire';self.dwell=0;self.cache=None;self.solution=None;self.age=0;self.offset=None
        self.approach_stage=0;self.cell_index=None;self.approach_dwell=0
        self.cells=[(0,0),(0,.18),(0,-.18),(-.12,0),(.12,0),(-.12,.18),(.12,-.18),(0,.30),(0,-.30)]

    def reference(self,proprio,held,objective,fingers):
        p=np.asarray(proprio);task=self.task;phase=objective.phase
        rnow=Rotation.from_quat(p[[48,49,50,47]]).as_matrix()
        tips=p[57:69].reshape(4,3)
        if phase!=self.last_phase:
            if phase=='manipulate':
                self.contact_tip=p[44:47]+rnow@tips[0 if task=='door'else 1]
                self.contact_rotation=rnow.copy();self.age=0
                if task=='grasp':
                    active=np.flatnonzero(np.asarray(fingers)[1:]>0)
                    self.offset=(tips[3]+tips[active].mean(0))/2 if len(active)else tips.mean(0)
            self.last_phase=phase;self.cache=None
        if phase=='acquire':
            if self.cell_index!=objective.search_index:
                self.cell_index=objective.search_index;self.approach_stage=0;self.approach_dwell=0
            dx,dy=self.cells[objective.search_index%len(self.cells)]
            if task=='grasp':
                center=self.cfg.get('search_center',[.6,0.])
                xyz=np.array([center[0]-.015+dx,center[1]-.045+dy,self.cfg.get('search_palm_height',.79)])
                rotation=Rotation.from_euler('y',self.cfg.get('search_pitch',np.pi/2)).as_matrix()
                # Approach from above/back, then align outside the object before
                # reaching. A direct joint-space move sweeps the hand through
                # the table and can push the object out of the search cell.
                xyz+=np.array([[-.13,0,.15],[-.09,0,0],[0,0,0]])[self.approach_stage]
                if self.approach_stage<2:
                    self.approach_dwell=self.approach_dwell+1 if np.linalg.norm(p[44:47]-xyz)<.035 else 0
                    if self.approach_dwell>=2:
                        self.approach_stage+=1;self.approach_dwell=0
                objective.allow_contact=self.approach_stage==2
            elif task=='door':
                height=.65+([0.,-.12,.12][objective.search_index%3])
                rotation=Rotation.from_euler('y',2.6).as_matrix()
                xyz=np.array([.5475, -.045+2*dy,height])-rotation@tips[0]
            else:
                rotation=Rotation.from_euler('y',2.1).as_matrix()
                xyz=np.array([.652+dx,dy,.512])-rotation@tips[1]
            near=np.linalg.norm(p[44:47]-xyz)<.06
            self.dwell=self.dwell+1 if near and(task!='grasp'or self.approach_stage==2)else 0
            if self.dwell>self.cfg.get('search_dwell_steps',16)and not np.asarray(fingers).any():
                objective.search_index+=1;self.dwell=0;self.cache=None
        elif task=='grasp':
            reference=objective.reference.detach().cpu().numpy()
            rotation=Rotation.from_quat(reference[[48,49,50,47]]).as_matrix()
            xyz=reference[44:47].copy()
            if phase=='manipulate':xyz[2]+=.12
            elif phase in ('transport','place'):
                goal=objective.prior[:3].detach().cpu().numpy()
                xyz=goal-rotation@(self.offset if self.offset is not None else tips.mean(0))
                if phase=='transport':
                    xyz[2]=reference[46]+.12
                    if np.linalg.norm(p[44:46]-xyz[:2])<.05:objective.phase='place'
        elif task=='door':
            phi=min(self.age*.03,np.deg2rad(65.))
            psi=max(0.,self.age-40)*.02;psi=min(psi,np.deg2rad(55.))
            center=self.contact_tip+np.array([0,.12,0])
            tip=center+Rotation.from_euler('x',phi).apply([0,-.12,0])
            pivot=self.contact_tip+np.array([.1025,-.44,0])
            tip=pivot+Rotation.from_euler('z',psi).apply(tip-pivot)
            rotation=Rotation.from_euler('z',min(psi,np.deg2rad(25))).as_matrix()@self.contact_rotation
            xyz=tip-rotation@tips[0]
            if objective.goal is None or np.linalg.norm(p[44:47]-objective.goal.detach().cpu().numpy())<.035:self.age+=1
        else:
            theta=-min(self.age*.03,np.deg2rad(165.))
            center=self.contact_tip-np.array([.052,0,0])
            rotation=Rotation.from_euler('z',theta).as_matrix()@self.contact_rotation
            xyz=center+np.array([.052*np.cos(theta),.052*np.sin(theta),0])-rotation@tips[1]
            if objective.goal is None or np.linalg.norm(p[44:47]-objective.goal.detach().cpu().numpy())<.035:self.age+=1
        import torch
        objective.goal=objective.current.new_tensor(xyz)
        quat=Rotation.from_matrix(rotation).as_quat()
        objective.goal_quat=objective.current.new_tensor(quat[[3,0,1,2]])
        key=tuple(np.round(np.r_[xyz,quat],5))
        if key!=self.cache:
            pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=xyz
            try:
                solution=self.kin.solve(pose,self.solution if self.solution is not None else p[:6],self.cfg.get('robot_base_height',0.))
                for j in range(6):
                    choices=solution[j]+2*np.pi*np.arange(-2,3)
                    choices=choices[(choices>=self.bounds[j,0])&(choices<=self.bounds[j,1])]
                    if len(choices):solution[j]=choices[np.argmin(abs(choices-p[j]))]
                self.solution=solution;self.cache=key
            except ValueError:
                if phase=='acquire':objective.search_index+=1;self.cache=None
                return np.asarray(held,dtype=np.float32)
        q=p[:22].copy();q[:6]=self.solution
        if task=='grasp':q[6:]=self.cfg['grasp_open']if phase=='acquire'else self.cfg['grasp_closed']
        else:q[6:]=self.cfg.get('tool_hand',[0.]*12+[.28,0.,0.,0.])
        return np.clip(2*(q-self.bounds[:,0])/(self.bounds[:,1]-self.bounds[:,0])-1,-1,1).astype(np.float32)
