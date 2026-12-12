"""Predeclared reset banks and reproducible fixed goal panels."""
import numpy as np

CONDITIONS = {'D1': (298, False), 'D2': (600, False), 'D3': (298, True), 'D4': (600, True)}
ANGLES = np.arange(-175,181,5)
AXES = np.array([[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,1,1],[1,-2,3]],dtype=float)
AXES /= np.linalg.norm(AXES,axis=1,keepdims=True)


def sample_axes(rng,n):
    a = rng.normal(size=(n,3))
    return a/np.linalg.norm(a,axis=1,keepdims=True)


def scenario(panel, index, bank, repeats=None):
    base = {'dev': 43001, 'locked': 73001, 'geometry': 53001, 'audit': 63001, 'teacher': 83001, 'student-dev': 93001, 'student-test': 103001}[bank]
    if panel in CONDITIONS or panel == 'hold':
        ticks, project = CONDITIONS.get(panel,(60,False))
        repeats = repeats or 10
        degrees = np.repeat(ANGLES,repeats) if panel!='hold' else np.zeros(repeats)
        axis = np.tile([0.,1.,0.],(len(degrees),1))
        return base+index,ticks,project,axis,degrees,['world-y' if panel!='hold' else 'passive']*len(degrees)
    if panel == 'distill':
        rng = np.random.default_rng(base+index)
        n = repeats or 128
        world = n//2
        axis = sample_axes(rng,n)
        axis[:world] = [0.,1.,0.]
        degrees = rng.uniform(0,180,n)
        world_panels = np.array([-175,-150,-120,-90,-60,-30,0,15,30,60,90,120,150,175,180])
        degrees[:world] = rng.permutation(np.resize(world_panels,world))
        degrees[world:world+(n-world)//4] = 180
        return base+index,600,True,axis,degrees,['world-y-mix']*world+['arbitrary-mix']*(n-world)
    if panel.startswith('so3'):
        shard = index % 10
        ticks = 298 if index < 10 else 600
        rng = np.random.default_rng(base+1000+shard)
        quotas = (100,50,100) if panel=='so3' else (0,20,50)
        ordinary,half,haar = quotas
        magnitudes = np.concatenate((rng.uniform(0,180,ordinary),np.full(half,180.),
                                     np.zeros(haar)))
        q = rng.normal(size=(haar,4))
        q /= np.linalg.norm(q,axis=1,keepdims=True)
        if haar:
            magnitudes[-haar:] = np.degrees(2*np.arccos(np.abs(q[:,0])))
        axis = sample_axes(rng,sum(quotas))
        categories = np.repeat(('axis','random-180','haar'),quotas).tolist()
        if panel=='so3' and shard==0:
            axis = np.vstack((axis,np.repeat(AXES,10,axis=0)))
            magnitudes = np.concatenate((magnitudes,np.full(60,180.)))
            categories += np.repeat([f'axis-180-{i}' for i in range(6)],10).tolist()
        return base+1000+shard,ticks,False,axis,magnitudes,categories
    if panel=='audit':
        degrees = np.repeat([0,15,-30,60,-90,120,-150,180],repeats or 8)
        return base,298,False,np.tile([0.,1.,0.],(len(degrees),1)),degrees,['audit']*len(degrees)
    raise ValueError(f'Unknown panel {panel}')
