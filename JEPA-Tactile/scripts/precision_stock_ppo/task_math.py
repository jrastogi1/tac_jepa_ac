"""Tensor operations shared by training, evaluation and the CPU audit."""
import math
import torch

CURRICULUM = ((0, .2, 3), (2500, math.radians(8), 10),
              (5000, math.radians(5), 15), (7500, math.radians(5), 30))


def curriculum_parameters(completed, schedule):
    """Resolve effective parameters independently of the previous schedule."""
    stage = max(i for i, row in enumerate(schedule) if completed >= row[0])
    _, tolerance, dwell = schedule[stage]
    return stage, tolerance, dwell


def multiply(a, b):
    w, xyz = a[..., :1], a[..., 1:]
    v, uvw = b[..., :1], b[..., 1:]
    return torch.cat((w*v-(xyz*uvw).sum(-1, keepdim=True),
                      w*uvw+v*xyz+torch.linalg.cross(xyz, uvw)), dim=-1)


def angle(a, b):
    relative = multiply(a, b * b.new_tensor([1, -1, -1, -1]))
    return 2 * torch.atan2(relative[..., 1:].norm(dim=-1), relative[..., 0].abs())


def relative_goal(current, axis, radians):
    half = radians[:, None] / 2
    offset = torch.cat((half.cos(), axis * half.sin()), 1)
    return torch.nn.functional.normalize(multiply(offset, current))


def goals(current, fixed, tolerance, stock):
    """Reject within each category to preserve the requested mixture."""
    device = current.device
    n = len(current)
    category = torch.bucketize(torch.rand(n, device=device), current.new_tensor([.5, .75, .9]))
    result = torch.empty_like(current)
    pending = torch.arange(n, device=device)
    for _ in range(16):
        if not len(pending):
            break
        c = category[pending]
        source = current[pending]
        # Gaussian normalization is Haar on SO(3) after identifying q and -q.
        haar = torch.nn.functional.normalize(torch.randn_like(source))
        axis = torch.nn.functional.normalize(torch.randn_like(source[:, 1:]))
        principal = torch.nn.functional.one_hot(torch.randint(3, (len(c),), device=device), 3)
        axis = torch.where((torch.rand(len(c), 1, device=device) < .25) & (c[:, None] == 2),
                           principal * torch.sign(axis[:, :1]), axis)
        u = torch.rand(len(c), device=device)
        large = torch.where(torch.rand_like(u) < 1/3, math.pi, math.radians(150+0.) + u*math.radians(30))
        low = torch.where(fixed[pending], 0., tolerance + math.radians(.5))
        small = low + u*(math.radians(20)-low)
        small = torch.where(fixed[pending] & (torch.rand_like(u) < .1), 0., small)
        candidate = relative_goal(source, axis, torch.where(c == 2, large, small))
        candidate = torch.where((c == 1)[:, None], haar, candidate)
        candidate = torch.where((c == 0)[:, None], stock(pending), candidate)
        accepted = fixed[pending] | (angle(candidate, source) > tolerance + math.radians(.5))
        result[pending[accepted]] = candidate[accepted]
        pending = pending[~accepted]
    # Guaranteed non-trivial fallback for the negligible exhausted-rejection case.
    if len(pending):
        source = current[pending]
        axis = torch.nn.functional.normalize(torch.randn_like(source[:, 1:]))
        result[pending] = relative_goal(source, axis, source.new_full((len(source),), math.pi))
        category[pending] = 2
    return result, category


def dwell_update(error, active, count, verified, tolerance, required):
    inside = active & (error <= tolerance)
    count = torch.where(inside, count + 1, 0)
    award = (count >= required) & ~verified
    return count, award


def reward_parts(error, distance, actions, angular_velocity, tolerance, award):
    gate = (1-error/math.radians(20)).clamp_min(0)
    return torch.stack((1/(error+.1), -10*distance, -.0002*actions.square().sum(-1),
                        (error <= tolerance).float(), -.05*gate*angular_velocity.square().sum(-1),
                        250*award.float()), dim=-1)
