"""Contact-position and pad-normal IK for a three-finger cylindrical pinch."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


def fit_oriented_pinch(layout,seed,center,axis,forward,radius,bounds,penetration=.010):
    center=np.asarray(center,dtype=float);axis=np.asarray(axis,dtype=float);axis/=np.linalg.norm(axis)
    forward=np.asarray(forward,dtype=float);forward-=axis*np.dot(forward,axis);forward/=np.linalg.norm(forward)
    side=np.cross(axis,forward);q=np.asarray(seed,dtype=float).copy()
    surface=json.loads((Path(__file__).resolve().parents[2]/'configs/xela-contact-surfaces.json').read_text())['patches']
    for finger,angle in ((3,180.),(0,15.),(1,-15.)):
        patch=next(p for p in layout.patches if p.body==f'link_{4*finger+3}' and 'aftc' in p.name)
        point_body=np.asarray(surface[patch.name]['surface_positions_body_m']).mean(0)
        normal_body=patch.rotations_body[:,:,2].mean(0);normal_body/=np.linalg.norm(normal_body)
        sl=slice(4*finger,4*finger+4);previous=q[sl].copy()
        theta=np.deg2rad(angle);direction=np.cos(theta)*forward+np.sin(theta)*side
        target=center+(radius-penetration)*direction
        def measure(x):
            hand=q.copy();hand[sl]=x;t=layout.fk(hand)[patch.body]
            return t[:3,:3]@point_body+t[:3,3],t[:3,:3]@normal_body
        def residual(x):
            point,normal=measure(x);delta=point-target
            height=max(0.,abs(np.dot(point-center,axis))-.04)
            return np.r_[np.dot(delta,forward),np.dot(delta,side),
                         .03*(normal+direction),height,.0005*(x-previous)]
        lower=bounds[sl,0]+1e-7;upper=bounds[sl,1]-1e-7
        best=None
        for initial in (previous,(lower+upper)/2):
            solution=least_squares(residual,np.clip(initial,lower,upper),bounds=(lower,upper),max_nfev=80)
            if best is None or solution.cost<best.cost:best=solution
        q[sl]=best.x
    return q


def fit_side_pinch(layout,rotation,center_world,radius,bounds,half_height=.05093):
    """Tilted side pinch, keeping proximal phalanges outside the can.

    Only known hand geometry and the tactile-localized cylinder are inputs.
    The final middle-joint preload supplies grip through the ordinary PD motors.
    """
    center=np.asarray(center_world,dtype=float)
    seed=np.array([0.,.2,.5,1.2]*3+[1.,.3,.8,.7]);q=seed.copy()
    surface=json.loads((Path(__file__).resolve().parents[2]/'configs/xela-contact-surfaces.json').read_text())['patches']
    def distance(points):
        delta=points-center
        v=np.stack([np.linalg.norm(delta[:,:2],axis=1)-radius,np.abs(delta[:,2])-half_height],axis=1)
        return np.linalg.norm(np.maximum(v,0),axis=1)+np.minimum(v.max(1),0)
    for finger,angle in ((3,180.),(0,20.),(1,-20.)):
        body=f'link_{4*finger+(3 if finger==3 else 2)}'
        patch=next(p for p in layout.patches if p.body==body and ('aftc' if finger==3 else '4x4') in p.name)
        theta=np.deg2rad(angle);direction=np.array([np.cos(theta),np.sin(theta),0.]);desired=-direction
        sl=slice(4*finger,4*finger+4)
        if finger==3:
            t=layout.fk(q)[patch.body]
            normals=patch.rotations_body[:,:,2]@t[:3,:3].T@rotation.T
            index=int(np.argmax(normals@desired))
            point_body=np.asarray(surface[patch.name]['surface_positions_body_m'])[index]
            normal_body=patch.rotations_body[index,:,2].copy()
        else:
            point_body=np.asarray(surface[patch.name]['surface_positions_body_m']).mean(0)
            normal_body=patch.rotations_body[:,:,2].mean(0)
        normal_body/=np.linalg.norm(normal_body);target=center+(radius-.008)*direction
        obstacles=[p for p in layout.patches if p.body in ([f'link_{4*finger+1}'] if finger<3 else ['link_14'])]
        def residual(x):
            hand=q.copy();hand[sl]=x;fk=layout.fk(hand);t=fk[patch.body]
            point=rotation@(t[:3,:3]@point_body+t[:3,3]);normal=rotation@t[:3,:3]@normal_body
            collision=[]
            for p in obstacles:
                t=fk[p.body]
                points=(np.asarray(surface[p.name]['surface_positions_body_m'])@t[:3,:3].T+t[:3,3])@rotation.T
                collision.extend(np.minimum(distance(points)-.0005,0))
            return np.r_[point[:2]-target[:2],.3*(point[2]-target[2]),.03*(normal-desired),
                         2*np.asarray(collision),.0003*(x-seed[sl])]
        low=bounds[sl,0]+1e-7;high=bounds[sl,1]-1e-7;best=None
        for initial in (seed[sl],(low+high)/2):
            solved=least_squares(residual,np.clip(initial,low,high),bounds=(low,high),max_nfev=120)
            if best is None or solved.cost<best.cost:best=solved
        q[sl]=best.x
    # Preload only the contact phalanges, not the proximal links that would
    # otherwise press the top of the object. Motor torque limits remain fixed.
    q[[2,6]]+=.35
    return np.clip(q,bounds[:,0],bounds[:,1])
