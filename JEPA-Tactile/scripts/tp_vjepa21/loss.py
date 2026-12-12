"""V-JEPA 2.1 L1 masked and distance-weighted visible objectives."""
import torch

from .masking import FAMILIES, context_weights
from .model import GROUPS, gather


def summarize(errors, ids, valid):
    selected = torch.ones_like(ids, dtype=torch.bool) if valid is None else gather(valid, ids)
    by_modality = torch.stack((selected & (ids % GROUPS < 16), selected & (ids % GROUPS >= 16)))
    return torch.cat((
        (errors * selected[..., None]).sum(dim=(0, 1)) / selected.sum().clamp_min(1),
        (errors.mean(-1) * by_modality).sum(dim=(1, 2)) / by_modality.sum(dim=(1, 2)).clamp_min(1),
    ))


def objective(target, valid, outputs, masks, weight):
    metrics = {}
    losses = []
    for family, (_, masked_prediction, visible_prediction), (visible, hidden) in zip(FAMILIES, outputs, masks):
        masked_error = (masked_prediction.float() - gather(target, hidden)).abs().mean(-1)
        visible_error = (visible_prediction.float() - gather(target, visible)).abs().mean(-1)
        weighted_error = visible_error * context_weights(visible, hidden)[..., None]
        masked = summarize(masked_error, hidden, valid)
        context = summarize(visible_error, visible, valid)
        weighted = summarize(weighted_error, visible, valid)
        masked_mean, context_mean, weighted_mean = (row[:4].mean() for row in (masked, context, weighted))
        losses.append(masked_mean + weight * weighted_mean)
        metrics[f"{family}/masked"] = masked_mean.detach()
        metrics[f"{family}/context"] = context_mean.detach()
        metrics[f"{family}/context_weighted"] = weighted_mean.detach()
        for name, row in (("masked", masked), ("context", context), ("context_weighted", weighted)):
            for key, value in zip(("layer2", "layer4", "layer6", "layer8", "tactile", "proprio"), row):
                metrics[f"{family}/{name}/{key}"] = value.detach()
        metrics[f"{family}/mask_ratio"] = target.new_tensor(hidden.shape[1] / target.shape[1])
        metrics[f"{family}/tactile_mask_ratio"] = (hidden % GROUPS < 16).sum() / (target.shape[0] * target.shape[1] * .8)
        metrics[f"{family}/proprio_mask_ratio"] = (hidden % GROUPS >= 16).sum() / (target.shape[0] * target.shape[1] * .2)
    return torch.stack(losses).mean(), metrics
