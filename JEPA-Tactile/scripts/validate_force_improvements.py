"""Recorded-state kinematics, residual initialization and grasp-state checks."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from jepa_tactile.learning.robot_prior import RobotPrior, matrix_quaternion, finger_contact
    from jepa_tactile.learning.world_model import WorldModel
    from jepa_tactile.learning.planning import TaskObjective
    from jepa_tactile.learning.search_prior import control_defaults
    from jepa_tactile.learning.replay import load_episode, split_name

    torch.set_num_threads(4)
    torch.manual_seed(1)
    cfg = json.loads((ROOT / 'configs/pipeline-smoke.json').read_text())
    cfg['model'].update(residual_dynamics=True, analytic_robot=True, finger_contact_heads=True)
    model = WorldModel(cfg['model']).eval()
    z = torch.nn.functional.layer_norm(torch.randn(2, 3, cfg['model']['latent_dim']), (cfg['model']['latent_dim'],))
    with torch.no_grad():
        assert torch.allclose(model.predict(z, torch.randn(2, 3, 22), torch.randn(2, 3, 22)), z, atol=1e-5)
    rotations = Rotation.random(100, random_state=0)
    quaternions = matrix_quaternion(torch.tensor(rotations.as_matrix())).numpy()
    expected = rotations.as_quat()[:, [3, 0, 1, 2]]
    assert np.allclose(abs((quaternions * expected).sum(-1)), 1.)
    episode = load_episode(ROOT / 'data/progress-v2/pick-061_foam_brick-0.npz')
    p = torch.tensor(episode['proprio'])
    from jepa_tactile.learning.representation import scale_proprio
    from jepa_tactile.learning.world_model import normalize_q
    model.cfg['detach_auxiliary_latents'] = True
    observed = p[:3][None].expand(2, -1, -1)
    test_bounds = torch.tensor(episode['bounds'])
    losses = model.losses(z, torch.zeros(2, 2, 22), normalize_q(observed[..., :22], test_bounds),
        scale_proprio(observed), torch.zeros(2, 3, 192), torch.zeros(2, 3),
        test_bounds, torch.zeros(2, 3, 4))
    residual_gradient = torch.autograd.grad(losses['observable'], model.residual.weight, allow_unused=True, retain_graph=True)[0]
    assert residual_gradient is None, 'Auxiliary heads still distort latent predictions'
    assert torch.autograd.grad(losses['teacher_forcing'] + losses['rollout'], model.residual.weight)[0].abs().sum() > 0
    robot = RobotPrior({})
    pose = robot.palm(p[:, :22])
    error = float((pose[:, :3, 3] - p[:, 44:47]).abs().max())
    assert error < 1e-5, error
    assert torch.allclose(abs((matrix_quaternion(pose[:, :3, :3]) * p[:, 47:51]).sum(-1)), torch.ones(len(p)), atol=1e-5)
    actions = torch.tensor(episode['actions'][:8])[None]
    bounds = torch.tensor(episode['bounds'])
    prefix = robot.future_prefix(p[:1], actions, bounds)
    state = p[:1].clone()
    for step in range(8):
        state = robot.project_state({'proprio': state}, state, actions[:, step], bounds)['proprio']
        assert torch.allclose(state[:, :54], prefix[:, step], atol=1e-5)
    history = torch.zeros(4, 10, 368, 3)
    for row, taxel in enumerate((0, 62, 140, 218)):
        history[row, -1, taxel, 2] = 1.
    assert torch.equal(finger_contact(history), torch.eye(4))
    objective = TaskObjective('grasp', {**cfg['objectives'], **control_defaults()}, p[0], torch.zeros(5))
    closed = p[0].clone()
    closed[[7, 8, 9, 11, 12, 13, 15, 16, 17]] = .7
    for _ in range(5):
        objective.observe(closed, True, torch.tensor([0., 1., 0., 0.]))
    assert objective.phase == 'enclose'
    objective = TaskObjective('grasp', {**cfg['objectives'], **control_defaults()}, p[0], torch.zeros(5))
    objective.goal = p[0, 44:47].clone() + p.new_tensor([.06, 0., 0.])
    objective.goal_quat = p[0, 47:51].clone()
    single = p.new_tensor([0., 1., 0., 0.])
    for _ in range(4):
        objective.observe(p[0], True, single)
    assert objective.phase == 'acquire', 'Incidental contact before reaching the grasp pose triggered closure'
    reached = p[0].clone()
    reached[44:47] = objective.goal
    objective.allow_contact = False
    for _ in range(4):
        objective.observe(reached, True, single)
    assert objective.phase == 'acquire', 'Intermediate approach contact triggered closure'
    objective.allow_contact = True
    for _ in range(3):
        objective.observe(reached, True, single)
    assert objective.phase == 'enclose' and torch.equal(objective.reference[44:47], objective.goal)
    for _ in range(3):
        objective.observe(closed, True, torch.tensor([1., 1., 0., 0.]))
    assert objective.phase == 'manipulate'
    for _ in range(3):
        objective.observe(closed, True, torch.tensor([0., 1., 0., 0.]))
    assert objective.phase == 'enclose'
    groups = {'train': set(), 'validation': set()}
    for directory in ('data/proposal-v1/replay', 'data/progress-v2'):
        for path in (ROOT / directory).glob('*.npz'):
            meta = load_episode(path)['metadata']
            group = meta.get('split_group', meta['episode_id'])
            groups[split_name(group)].add(group)
    assert not groups['train'] & groups['validation']
    report = dict(residual_identity=True, quaternion_agreement=True,
        recorded_fk_max_position_error_m=error, batched_servo_matches_stepwise=True,
        finger_contact_order=True, grasp_confirmation_and_loss_recovery=True,
        closure_requires_final_reach=True,
        auxiliary_gradient_separation=True,
        split_groups_disjoint=True)
    path = ROOT / 'runs/force-jepa-v2/implementation-checks.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
