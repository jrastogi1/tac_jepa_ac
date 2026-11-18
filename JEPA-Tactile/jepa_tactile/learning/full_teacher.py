"""Observation-only stateful search teacher; simulator state is never an input."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from ..manipulation import ArmKinematics
from ..pregrasp import solve_bounded, fit_hand_to_cylinder
from ..layout import XelaLayout
from .tactile_grasp import fit_oriented_pinch

PHASES = ('explore', 'localize', 'grasp', 'lift', 'transport', 'place', 'release', 'pour', 'withdraw', 'retract')


def fit_touch_footprint(positive, negative, radius, prior):
    """Fit occupied AND empty tactile samples, never force interiors to edges."""
    positive=np.asarray(positive,dtype=float).reshape(-1,2)
    negative=np.asarray(negative,dtype=float).reshape(-1,2)
    prior=np.asarray(prior,dtype=float)
    if not len(positive):raise ValueError('No touch evidence for localization')
    def residual(center):
        hit=np.maximum(np.linalg.norm(positive-center,axis=1)-radius+.0005,0)/np.sqrt(len(positive))
        miss=np.maximum(radius-np.linalg.norm(negative-center,axis=1)+.0005,0)/np.sqrt(max(len(negative),1))
        return np.r_[hit,miss,.01*(center-prior)]
    return least_squares(residual,prior,loss='soft_l1',f_scale=.002,max_nfev=100).x


class FullTeacher:
    def __init__(self, bounds, cfg, half_extents, grasp_offset=None, grasp_plan=None):
        self.grasp_offset=np.asarray(grasp_offset if grasp_offset is not None else [-.025,-.035,.085],dtype=float)
        self.bounds = np.asarray(bounds)
        self.cfg = cfg
        self.radius = float(max(half_extents[:2]))
        self.half_height=float(half_extents[2])
        self.height = cfg.table_height + self.half_height
        self.kin = ArmKinematics()
        self.layout = XelaLayout()
        source=Path(__file__).resolve().parents[2]/'configs/xela-contact-surfaces.json'
        self.surface_positions={k:np.asarray(v['surface_positions_body_m']) for k,v in json.loads(source.read_text())['patches'].items()}
        self.rotation = Rotation.from_euler('y', np.pi / 2).as_matrix()
        self.open = np.array([0, .25, .25, .25] * 3 + [.3, 0, 0, 0])
        self.release_open = np.clip(np.array([.47,0,0,0,-.47,0,0,0,-.47,0,0,0,.3,0,0,0]),self.bounds[6:,0],self.bounds[6:,1])
        self.closed = np.array([0, .7, .9, .8] * 3 + [.68, .76, .72, 1.22])
        self.grasp_rotation=self.rotation.copy()
        self.grasp_plan=json.loads(Path(grasp_plan).read_text()) if grasp_plan is not None else None
        if self.grasp_plan is not None:
            self.grasp_offset=-np.asarray(self.grasp_plan['center'],dtype=float)
            self.grasp_rotation=Rotation.from_euler('y',self.grasp_plan['rotation'],degrees=True).as_matrix()
            self.grasp_open=np.clip(self.grasp_plan['open'],self.bounds[6:,0],self.bounds[6:,1])
            self.release_open=self.grasp_open.copy()
            self.lift_delta=np.array([0.,0.,.15]);self.carry_height_delta=.15
            self.withdraw_delta=np.array([0.,0.,.025])
        self.reset()

    def reset(self):
        self.closed = np.array([0,.45,.7,.7]*3+[.68,.76,.72,1.22])
        if self.grasp_plan is not None:self.closed=np.clip(self.grasp_plan['closed'],self.bounds[6:,0],self.bounds[6:,1])
        self.cartesian_command = None
        self.command_rotation = self.rotation.copy()
        self.phase = 'explore'
        self.age = self.stable = self.lost = self.recoveries = 0
        self.index = 0
        self.probe_open=np.array([0.,0.,0.,0.]*3+[.3,0.,0.,0.])
        self.axis=np.array([0.,0.,1.])
        self.probe_targets=None;self.probe_points=[];self.probe_index=0;self.tap_age=0
        self.positive_samples=[];self.negative_samples=[]
        self.localize_stage = 0
        self.localize_target = None
        self.points = []
        self.centers = []
        self.estimate = None
        self.nominal = None
        # An elbow/wrist branch that clears the shelf, from robot-only grasp
        # kinematics. This constant does not encode an episode object location.
        self.ik_seed = np.array([-.33,-1.60,.85,.77,1.25,-1.57])
        self.bias = np.zeros(6)
        self.search_center=np.asarray(self.cfg.spawn_center,dtype=float).copy()
        self._search_cells(False)

    def _search_cells(self, central_first):
        # Predetermined raster; only recovery recenters it from robot motion
        # since the last tactile localization, never from simulator object pose.
        cx,cy=self.search_center
        hx,hy=np.asarray(self.cfg.spawn_half_range)[list(self.cfg.spawn_axis_order)]
        cells=[]
        for i,x in enumerate(np.arange(cx-hx,cx+hx+.015,.025)):
            ys=np.arange(cy-hy,cy+hy+.015,.025)
            cells.extend((x,y) for y in ys[::1 if i%2==0 else -1])
        if central_first:cells.sort(key=lambda xy:(xy[0]-cx)**2+(xy[1]-cy)**2)
        self.cells=[]
        for x,y in cells:
            self.cells.extend([np.array([x-.015,y-.045,self.height+self.radius+.045])+d
                               for d in ([-.09,0,.12],[-.09,0,0],[0,0,0])])

    def transition(self, phase):
        self.phase = phase
        self.cartesian_command = None
        self.age = self.stable = self.lost = 0

    def contacts(self, obs):
        p = np.asarray(obs['proprioception'])
        force = np.linalg.norm(obs['tactile_force'], axis=-1)
        fk = self.layout.fk(p[6:22])
        rot = Rotation.from_quat(p[[48,49,50,47]]).as_matrix()
        points, fingers = [], set()
        self.latest_centers = []
        for patch in self.layout.patches:
            if not patch.body.startswith('link_'): continue
            active = force[patch.start:patch.stop] > .02
            if active.any():
                t = fk[patch.body]
                local = patch.positions_body[active] @ t[:3,:3].T + t[:3,3]
                world = local @ rot.T + p[44:47]
                normals = patch.rotations_body[active,:,2] @ t[:3,:3].T @ rot.T
                above = world[:,2] > self.cfg.table_height+.025
                radial = np.linalg.norm(normals[:,:2],axis=1)
                valid = above & (radial>.5)
                centers = world[valid,:2] + self.radius*normals[valid,:2]/radial[valid,None]
                self.latest_centers.extend(centers.tolist())
                # Ignore support-plane contacts using robot kinematics only.
                world = world[world[:,2] > self.cfg.table_height+.025]
                if len(world):
                    points.extend(world)
                    fingers.add(int(patch.body.split('_')[1]) // 4)
        return np.asarray(points).reshape(-1,3), fingers

    def record_map_evidence(self,obs):
        p=np.asarray(obs['proprioception']);fk=self.layout.fk(p[6:22])
        rotation=Rotation.from_quat(p[[48,49,50,47]]).as_matrix()
        normal=np.abs(obs['tactile_force'][:,2])
        reach=np.asarray(self.cfg.spawn_half_range)[list(self.cfg.spawn_axis_order)]+self.radius+.03
        for patch in self.layout.patches:
            if not patch.body.startswith('link_') or int(patch.body.split('_')[1])>=12:continue
            t=fk[patch.body]
            points=(self.surface_positions[patch.name]@t[:3,:3].T+t[:3,3])@rotation.T+p[44:47]
            hit=normal[patch.start:patch.stop]>.02
            # Empty points are evidence only below the known upright top
            # plane and above the support; points above the can are uninformative.
            usable=(points[:,2]>self.cfg.table_height+.025)&(hit|(points[:,2]<self.cfg.table_height+2*self.half_height-.006))
            usable &= (np.abs(points[:,:2]-self.search_center)<reach).all(axis=1)
            self.positive_samples.extend(points[usable&hit,:2].tolist())
            self.negative_samples.extend(points[usable&~hit,:2].tolist())


    def act(self, obs, goal):
        p = np.asarray(obs['proprioception']); palm = p[44:47]
        self.last_palm=palm.copy()
        grasp_rotation=self.rotation if self.grasp_plan is None else self.grasp_rotation
        desired_rotation=(self.rotation if self.phase=='explore' or (self.phase=='localize' and self.localize_stage<=5) else grasp_rotation).copy()
        points, fingers = self.contacts(obs)
        self.centers.extend(self.latest_centers)
        self.centers = self.centers[-128:]
        self.age += 1
        contact = len(points) > 0
        opposing = 3 in fingers and any(i in fingers for i in (0,1,2))
        if self.phase in ('lift','transport','place'):
            self.lost=self.lost+1 if not contact else 0
        if self.phase=='localize' and 1<=self.localize_stage<=4:self.record_map_evidence(obs)
        if self.phase == 'explore':
            if contact and self.index % 3 == 2:
                self.points.extend(points.tolist())
                self.stable += 1
                if self.stable >= 2:
                    self.transition('localize')
            else: self.stable = 0
            target = self.cells[self.index % len(self.cells)]
            if np.linalg.norm(palm-target) < .025 or self.age > 100:
                self.index += 1; self.age = 0
        elif self.phase == 'localize':
            if self.probe_targets is None:
                # Repeated vertical touches map the can's top footprint. A
                # single contact patch cannot distinguish an interior top
                # sample from a cylinder edge, so circle-fitting it is biased.
                self.probe_palm=palm.copy();self.clear_height=max(palm[2]+.12,self.cfg.table_height+.28)
                fk=self.layout.fk(self.probe_open)
                patch=next(p for p in self.layout.patches if p.body=='link_7' and 'aftc' in p.name)
                t=fk[patch.body];tip=self.rotation@(t[:3,:3]@patch.positions_body.mean(0)+t[:3,3])
                cloud=[]
                for patch in self.layout.patches:
                    if patch.body.startswith('link_') and int(patch.body.split('_')[1])<12:
                        t=fk[patch.body]
                        cloud.extend((patch.positions_body@t[:3,:3].T+t[:3,3])@self.rotation.T)
                lowest=float(np.asarray(cloud)[:,2].min())
                self.probe_safe_z=self.cfg.table_height+2*self.half_height-lowest+.025
                self.probe_low_z=self.cfg.table_height+2*self.radius-lowest-.004
                self.probe_targets=[]
                for i,dx in enumerate((-.045,0.,.045)):
                    for dy in ((-.045,0.,.045) if i%2==0 else (.045,0.,-.045)):
                        self.probe_targets.append(np.r_[self.search_center+[dx,dy]-tip[:2],self.probe_safe_z])
            if self.localize_stage==0:
                target=self.probe_palm.copy();target[2]=self.clear_height
                if np.linalg.norm(palm-target)<.015:self.localize_stage=1
            elif self.localize_stage==1:
                target=self.probe_targets[self.probe_index].copy()
                if np.linalg.norm(palm-target)<.009:self.localize_stage=2;self.tap_age=0
            elif self.localize_stage==2:
                target=self.probe_targets[self.probe_index].copy();target[2]=self.probe_low_z
                self.tap_age+=1
                if contact:
                    self.probe_points.extend(points.tolist());self.tap_target=palm.copy()-np.array([0.,0.,.001])
                    self.localize_stage=3;self.tap_age=0
                elif np.linalg.norm(palm-target)<.005 or self.tap_age>30:self.localize_stage=4
            elif self.localize_stage==3:
                target=self.tap_target.copy();self.tap_age+=1
                if contact:self.probe_points.extend(points.tolist())
                if self.tap_age>=3:self.localize_stage=4
            elif self.localize_stage==4:
                target=self.probe_targets[self.probe_index].copy()
                if np.linalg.norm(palm-target)<.009:
                    self.probe_index+=1
                    if self.probe_index<len(self.probe_targets):self.localize_stage=1
                    elif len(self.probe_points)>=8:
                        pts=np.asarray(self.probe_points)
                        center=fit_touch_footprint(self.positive_samples,self.negative_samples,self.radius,self.search_center)
                        top=float(pts[:,2].max())
                        if top<self.cfg.table_height+self.half_height+self.radius:
                            _,vectors=np.linalg.eigh(np.cov(pts[:,:2].T))
                            self.axis=np.r_[vectors[:,-1],0.]
                            height=self.cfg.table_height+self.radius
                        else:self.axis=np.array([0.,0.,1.]);height=self.height
                        self.estimate=np.r_[center,height]
                        self.localize_target=self.estimate+self.grasp_offset
                        self.probe_palm=palm.copy();self.localize_stage=5
                    else:self.recover()
            elif self.localize_stage==5:
                target=self.probe_palm.copy();target[2]=self.clear_height
                if np.linalg.norm(palm-target)<.015:self.localize_stage=6
            elif self.localize_stage==6:
                target=self.localize_target.copy();target[2]=self.clear_height
                if np.linalg.norm(palm-target)<.012 and np.linalg.norm(Rotation.from_matrix(self.command_rotation@grasp_rotation.T).as_rotvec())<.08:self.localize_stage=7
            else:
                target=self.localize_target.copy()
                if np.linalg.norm(palm-target)<.005:
                    if self.grasp_plan is None:
                        local=self.rotation.T@(self.estimate-palm)
                        self.closed=fit_oriented_pinch(self.layout,self.closed,local,
                            self.rotation.T@self.axis,self.rotation.T@np.array([1.,0.,0.]),self.radius,self.bounds[6:],penetration=.010)
                    self.grasp_palm=palm.copy();self.transition('grasp')
            if self.age>450:self.recover()
        else:
            target = self.grasp_palm.copy()
            if self.phase == 'grasp':
                if opposing: self.stable += 1
                else: self.stable = 0
                if self.stable>=4 and self.age>=30:
                    self.lift_start=palm.copy(); self.transition('lift')
                elif self.age>60: self.recover()
            elif self.phase == 'lift':
                target=self.lift_start+getattr(self,'lift_delta',np.array([0.,0.,.13]))
                if contact and np.linalg.norm(palm-target)<.015:
                    self.carry_offset=self.grasp_palm-self.estimate
                    self.transition('transport')
                elif self.lost>=5 and self.age>15: self.recover()
            elif self.phase == 'transport':
                target=np.asarray(goal)+self.carry_offset;target[2]=self.lift_start[2]+getattr(self,'carry_height_delta',.13)
                if np.linalg.norm(palm-target)<.015 and contact: self.transition('place')
                elif self.lost>=5 and self.age>10: self.recover()
            elif self.phase == 'place':
                target=np.asarray(goal)+self.carry_offset
                if np.linalg.norm(palm-target)<.015 and contact:
                    self.release_palm=target.copy();self.transition('release')
                elif self.lost>=5 and self.age>15:self.recover()
            elif self.phase == 'release':
                target=self.release_palm
                opened=np.max(np.abs(p[6:22]-self.release_open))<.2
                if self.age>12 and opened and (np.linalg.norm(palm-target)<.015 or self.age>40):
                    self.pour_hand=self.release_open.copy()
                    if not contact:
                        self.release_rotation=grasp_rotation.copy()
                        self.withdraw_start=target.copy();self.transition('withdraw')
                    else:
                        self.pour_start=palm.copy();self.pour_hand[12:]=self.closed[12:]
                        self.transition('pour')
            elif self.phase == 'pour':
                # Tilt the open finger backs toward the goal to unload a can
                # resting on a proximal link. Pivot uses the commanded goal,
                # never the simulator's object pose. Fold the thumb clear of
                # the support before rolling the wrist.
                u=min(1.,max(0,self.age-8)/40)
                delta_rotation=Rotation.from_rotvec(np.array([-np.deg2rad(80)*u,0.,0.])).as_matrix()
                desired_rotation=delta_rotation@grasp_rotation
                target=np.asarray(goal)+delta_rotation@(self.pour_start-np.asarray(goal))
                self.release_rotation=desired_rotation.copy()
                if self.age>53 and (not contact or self.age>75):
                    self.withdraw_start=target.copy();self.transition('withdraw')
            elif self.phase == 'withdraw':
                desired_rotation=self.release_rotation
                target=self.withdraw_start+getattr(self,'withdraw_delta',np.array([-.12,0.,.025]))
                if np.linalg.norm(palm-target)<.012:
                    self.retract_base=target.copy();self.transition('retract')
            elif self.phase == 'retract':
                desired_rotation=self.release_rotation
                target=self.retract_base+[0,0,.12]
        hand=self.probe_open if self.phase=='localize' and self.localize_stage<=5 else getattr(self,'grasp_open',self.open) if self.phase=='localize' and self.localize_stage>=6 else self.open if self.phase in ('explore','localize') else self.release_open if self.phase=='release' else self.pour_hand if self.phase in ('pour','withdraw','retract') else self.closed
        if self.phase == 'grasp':
            opened=getattr(self,'grasp_open',self.open)
            hand=opened+(self.closed-opened)*min(1,self.age/16)
        # Cap Cartesian travel to 5 cm/s at the 10 Hz control rate. Large
        # joint-space jumps can sweep fingers through the can before feedback.
        if self.cartesian_command is None:self.cartesian_command=palm.copy()
        delta=np.asarray(target)-self.cartesian_command
        self.cartesian_command += delta*min(1.,.005/max(np.linalg.norm(delta),1e-8))
        target=self.cartesian_command.copy()
        rotation_error=Rotation.from_matrix(desired_rotation@self.command_rotation.T).as_rotvec()
        angle=np.linalg.norm(rotation_error)
        self.command_rotation=Rotation.from_rotvec(rotation_error*min(1.,.035/max(angle,1e-8))).as_matrix()@self.command_rotation
        pose=np.eye(4);pose[:3,:3]=self.command_rotation;pose[:3,3]=target
        try:
            arm=solve_bounded(self.kin,pose,self.ik_seed,
                              self.bounds[:6],self.cfg.robot_base_height)
        except ValueError:
            self.index+=1
            return self.normalize(p[:22])
        self.ik_seed=arm.copy()
        # Same bounded integral servo compensation as the existing collectors.
        if self.nominal is not None:self.bias=np.clip(self.bias+.35*(self.nominal-p[:6]),-.18,.18)
        arm=p[:6]+np.clip(arm-p[:6],-.12,.12)
        self.nominal=arm.copy()
        q=np.r_[arm+self.bias,hand]
        return self.normalize(q)

    def recover(self):
        self.recoveries+=1
        if self.estimate is not None:
            center=self.estimate[:2].copy()
            if self.phase in ('lift','transport','place'):
                center+=self.last_palm[:2]-self.grasp_palm[:2]
            low=np.asarray(self.cfg.table_center_xy)-np.asarray(self.cfg.table_size_xy)/2+.06
            high=np.asarray(self.cfg.table_center_xy)+np.asarray(self.cfg.table_size_xy)/2-.06
            self.search_center=np.clip(center,low,high)
        self._search_cells(True)
        self.points=[];self.centers=[];self.estimate=None
        self.localize_target=None;self.localize_stage=0
        self.probe_targets=None;self.probe_points=[];self.probe_index=0;self.tap_age=0
        self.positive_samples=[];self.negative_samples=[]
        self.closed=np.array([0,.45,.7,.7]*3+[.68,.76,.72,1.22])
        self.index=0;self.transition('explore')

    def normalize(self,q):
        return np.clip(2*(q-self.bounds[:,0])/(self.bounds[:,1]-self.bounds[:,0])-1,-1,1).astype(np.float32)
