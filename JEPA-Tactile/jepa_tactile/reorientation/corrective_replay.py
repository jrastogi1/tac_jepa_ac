"""Prepare pose-supervised corrective actions without exposing poses to actors."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .progress import angular_error,relative_goal


def prepare_corrections(path,training_grasps,action_scale):
    path=Path(path)
    metadata=json.loads(path.with_name('results.json').read_text())
    assert metadata['split']=='train' and metadata['path_policy']=='student'
    with np.load(path) as source:
        data={key:source[key] for key in source.files}
    assert set(data['grasp_id']).issubset(training_grasps)
    assert data['after_quaternion'].shape[1]==1
    assert np.isfinite(data['prefix_observations']).all()
    assert np.isfinite(data['prefix_actions']).all()
    factor=metadata['action_scale']/action_scale
    requested=data['collection_goal_degrees']
    goals=np.stack([relative_goal(q[None],float(g))[0] for q,g in zip(data['initial_quaternion'],requested)])
    endpoint=data['after_quaternion'][:,0,:,-1]
    retained=data['retained'][:,0,:,-1]
    eligible=retained.any(1)
    if not eligible.any():
        raise ValueError('Corrective collection contains no retained candidate')
    cost=angular_error(endpoint,np.broadcast_to(goals[:,None],endpoint.shape))+180*(~retained)
    best=cost.argmin(1)
    target=data['actions'][np.arange(len(best)),best,0]
    np.testing.assert_array_equal(target,data['teacher_action'])
    assert retained[np.arange(len(best)),best][eligible].all()
    goal_index=np.array([{15.:0,-15.:1,30.:2,-30.:3}[float(g)] for g in requested],dtype=np.int64)
    prepared=dict(observations=data['prefix_observations'],previous=data['prefix_actions']*factor,
        length=data['length'],targets=np.repeat((target*factor)[:,None],4,axis=1),
        goal_index=goal_index,eligible=eligible)
    audit=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        prefixes=len(best),sampled_prefixes=int(eligible.sum()),excluded_from_imitation=int((~eligible).sum()),
        exclusion='No retained five-step candidate; raw negative states remain in source data',
        labels='Best retained candidate for the collection goal only',action_rescaling=factor,
        student_checkpoint_sha256=metadata['student_sha256'],
        privileged_values='Quaternion/retention used to prepare labels, never returned as actor inputs')
    return prepared,audit
