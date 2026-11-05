"""Privileged can pregrasp proposals and conservative physical acceptance tests."""
import numpy as np
from scipy.spatial.transform import Rotation


def candidate(rng, index, radius, anchor=None, position_sigma=.003, angle_sigma=3., closure_sigma=.03):
    if anchor is not None:
        c={k:np.array(v,copy=True) if isinstance(v,list) else v for k,v in anchor.items()}
        c['offset']=np.asarray(c['offset'])+rng.normal(0,position_sigma,3)
        c['angles']=np.asarray(c['angles'])+rng.normal(0,angle_sigma,3)
        c['closure']=float(np.clip(c['closure']+rng.normal(0,closure_sigma),.6,1.3))
        c['parent']=anchor['id']
        return c
    # Can axis is vertical. Local palm X is the inward normal, local Z
    # follows the long fingers; 90deg about Y points the fingers sideways.
    offsets=[[-.015,-.045,radius+.055],[-.005,-.035,radius+.045],
             [-.025,-.045,radius+.045],[.005,-.045,radius+.055],
             [-.015,-.055,radius+.035],[-.015,-.025,radius+.055],
             [-.025,-.035,radius+.065],[-.005,-.055,radius+.065]]
    n=index%len(offsets)
    c=dict(offset=np.array(offsets[n]),angles=np.array([0.,90.,0.]),
           closure=[1.,1.15,.85,1.05][(index//8)%4],thumb=np.array([.68,.76,.72,1.22]),parent=None)
    if index>=32:
        c['offset']+=rng.uniform(-.015,.015,3)
        c['angles']+=rng.uniform([-15,-15,-35],[15,15,35])
        c['thumb']+=rng.uniform(-.18,.18,4)
    return c


def pose(position,angles):
    t=np.eye(4);t[:3,3]=position;t[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();return t


def solve_bounded(kin,target,initial,bounds,base_height):
    q=kin.solve(target,initial,base_height)
    for j in range(6):
        equivalent=q[j]+2*np.pi*np.arange(-3,4)
        valid=equivalent[(equivalent>=bounds[j,0])&(equivalent<=bounds[j,1])]
        if not len(valid):raise ValueError('IK solution outside joint limits')
        q[j]=valid[np.argmin(abs(valid-initial[j]))]
    actual=kin.palm(q,base_height)
    pe=float(np.linalg.norm(actual[:3,3]-target[:3,3]))
    re=float(np.linalg.norm(Rotation.from_matrix(actual[:3,:3]@target[:3,:3].T).as_rotvec()))
    if pe>.002 or re>np.deg2rad(2):raise ValueError('IK residual too large')
    return q


def opposing_contact(force_matrix,threshold=.05):
    forces=np.asarray(force_matrix).reshape(-1,3)
    if forces.shape!=(17,3):raise ValueError('Expected palm then sixteen hand-link contact filters')
    fingers=forces[1:].reshape(4,4,3).sum(axis=1)
    magnitude=np.linalg.norm(fingers,axis=1)
    cos=np.ones(3)
    for i in range(3):
        if magnitude[i]>threshold and magnitude[3]>threshold:
            cos[i]=np.dot(fingers[i],fingers[3])/(magnitude[i]*magnitude[3])
    return bool(np.any(cos<-.2)),int(np.count_nonzero(magnitude>threshold)),float(cos.min()),fingers


def accepted(heights,opposing,position_drift,lift=.04,hold_steps=5):
    return bool(len(heights)>=hold_steps and np.min(heights[-hold_steps:])>=lift
            and all(opposing[-hold_steps:]) and np.max(position_drift[-hold_steps:])<.035)


def plan_lift(kin,target,initial,bounds,base_height,lift,steps=20):
    """Solve from lifted pose backwards to avoid a mid-lift IK branch switch."""
    top=target.copy();top[2,3]+=lift
    q=solve_bounded(kin,top,initial,bounds,base_height)
    reverse=[q.copy()]
    for i in range(steps-1,-1,-1):
        pose_i=target.copy();pose_i[2,3]+=lift*i/steps
        next_q=solve_bounded(kin,pose_i,q,bounds,base_height)
        if np.max(np.abs(next_q-q))>.3:
            raise ValueError('Lift path changes IK branch or approaches singularity')
        reverse.append(next_q.copy());q=next_q
    return np.stack(reverse[::-1])


def fit_hand_to_cylinder(layout,seed,object_local,axis_local,radius,bounds,penetration=.01):
    """Fit thumb/index/middle pads inside opposing cylinder surfaces for preload.

    Targets are geometry proposals only; physical force and lift tests determine
    whether a proposed grasp is accepted. Ring finger retains its seed target.
    """
    from scipy.optimize import least_squares
    q=np.array(seed,dtype=float,copy=True)
    axis=np.asarray(axis_local,dtype=float);axis/=np.linalg.norm(axis)
    center=np.asarray(object_local,dtype=float)
    for finger,last in ((0,3),(1,7),(3,15)):
        patch=next(p for p in layout.patches if p.body==f'link_{last}'and 'aftc'in p.name)
        def point(hand):
            t=layout.fk(hand)[patch.body]
            return t[:3,:3]@patch.positions_body.mean(0)+t[:3,3]
        seed_tip=point(q);delta=seed_tip-center
        axial=axis*np.dot(delta,axis);radial=delta-axial
        if np.linalg.norm(radial)<1e-6:continue
        target=center+axial+radial/np.linalg.norm(radial)*(radius-penetration)
        sl=slice(finger*4,finger*4+4);previous=q[sl].copy()
        def residual(x):
            hand=q.copy();hand[sl]=x
            return np.r_[point(hand)-target,.0015*(x-previous)]
        result=least_squares(residual,np.clip(previous,bounds[sl,0]+1e-6,bounds[sl,1]-1e-6),bounds=(bounds[sl,0]+1e-7,bounds[sl,1]-1e-7),max_nfev=80)
        q[sl]=result.x
    return q
