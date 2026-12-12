"""Fixed development-bank diagnostics for representation diversity and alignment."""
import numpy as np
import torch

from .masking import FAMILIES, masks
from .model import GROUPS, gather


def spectrum(x):
    x = x.double().flatten(0, -2)
    x = x - x.mean(0)
    variance = x.square().mean(0)
    covariance = x.T @ x / max(1, len(x) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).flip(0).clamp_min(0)
    scaled = eigenvalues / eigenvalues.sum().clamp_min(1e-15)
    rank = (-(scaled * scaled.clamp_min(1e-30).log()).sum()).exp()
    return dict(effective_rank=rank.item(), per_dimension_variance=variance.tolist(),
                singular_values=(eigenvalues * max(1, len(x) - 1)).sqrt().tolist(),
                explained={str(i): scaled[:i].sum().item() for i in (1, 5, 10)},
                dimensions95=min(len(scaled), int((scaled.cumsum(0) < .95).sum()) + 1))


def masked_prediction(x, model, mask):
    target, _, outputs = model(x, mask)
    return target, outputs


@torch.no_grad()
def diagnostics(model, sensory, device, seed):
    x = torch.from_numpy(sensory).to(device)
    batch, steps, _ = x.shape
    fixed = masks(np.random.default_rng(seed), batch, steps, device)
    target, outputs = masked_prediction(x, model, fixed)
    full = model.online(x).float()
    target = target.float()
    rng = np.random.default_rng(seed + 1)
    temporal_order = np.concatenate([np.arange(t * 2, t * 2 + 2) for t in rng.permutation(steps // 2)])
    region = [i for i in range(GROUPS) if not (i < 4 or i == 16)]
    corruptions = dict(reversed_time=x.flip(1), shuffled_time=x[:, temporal_order],
                       shuffled_touch=torch.cat((x.roll(1, 0)[..., :576], x[..., 576:]), -1),
                       shuffled_proprio=torch.cat((x[..., :576], x.roll(1, 0)[..., 576:]), -1))
    results = {}
    for label, inputs in corruptions.items():
        _, corrupt = masked_prediction(inputs, model, fixed)
        results[label] = {name: (p.float() - gather(target, hidden)).abs().mean().item()
                          for name, (_, p, _), (_, hidden) in zip(FAMILIES, corrupt, fixed)}
    allids = torch.arange(steps // 2 * GROUPS, device=device).expand(batch, -1)
    for label, groups in (("tactile_only", list(range(16))), ("proprio_only", list(range(16, 20))),
                          ("index_finger_removed", region)):
        ids = allids[:, [i for i in range(allids.shape[1]) if i % GROUPS in groups]]
        results[label] = (model.online(x, ids=ids).float() - gather(full, ids)).abs().mean().item()
    spectra = {}
    for label, dense in (("online", full), ("ema", target)):
        dense = dense.reshape(batch, steps // 2, GROUPS, 4, -1).cpu()
        spectra[label] = {}
        for modality, tokens in (("tactile", dense[:, :, :16]), ("proprio", dense[:, :, 16:])):
            for scope, values in (("all", tokens), ("across_episodes", tokens.mean(1)),
                                  ("within_episode_time", tokens - tokens.mean(1, keepdim=True))):
                spectra[label][f"{modality}/{scope}"] = [spectrum(values[..., i, :]) for i in range(4)]
    for name, (features, prediction, visible_prediction), (visible, hidden) in zip(FAMILIES, outputs, fixed):
        actual = gather(target, hidden)
        p = prediction.float()
        same_modality_swap = torch.where(hidden % GROUPS < 16, (hidden % GROUPS + 4) % 16,
                                         16 + (hidden % GROUPS - 16 + 1) % 4)
        comparison = {"matched": actual,
                      "wrong_anatomy": gather(target, hidden // GROUPS * GROUPS + same_modality_swap),
                      "wrong_episode": gather(target.roll(1, 0), hidden)}
        temporal = hidden // GROUPS
        for distance in (1, 2, 4, 8):
            alternative = torch.where(temporal + distance < steps // 2, temporal + distance, temporal - distance)
            comparison[f"wrong_time_{distance * 2}_decisions"] = gather(target, alternative * GROUPS + hidden % GROUPS)
        results[name] = {key: (p - value).abs().mean().item() for key, value in comparison.items()}
        spectra[name] = {}
        for label, entries, ids in (("visible_encoder", features, visible), ("masked_predictor", p, hidden),
                                    ("visible_predictor", visible_prediction, visible)):
            for modality, select in (("tactile", ids % GROUPS < 16), ("proprio", ids % GROUPS >= 16)):
                spectra[name][f"{label}/{modality}"] = [spectrum(entries[select][:, i].float().cpu()) for i in range(4)]
    # Test-time masked prediction over temporal blocks, suffix and modalities.
    for label, selector in (("middle_temporal_span", (allids // GROUPS >= steps // 8) & (allids // GROUPS < 3 * steps // 8)),
                            ("temporal_suffix", allids // GROUPS >= steps // 4),
                            ("tactile_removed", allids % GROUPS < 16),
                            ("proprio_removed", allids % GROUPS >= 16)):
        hidden = allids[selector].reshape(batch, -1)
        visible = allids[~selector].reshape(batch, -1)
        _, out = masked_prediction(x, model, [(visible, hidden)])
        results[label] = (out[0][1].float() - gather(target, hidden)).abs().mean().item()
    return dict(comparisons=results, spectra=spectra)
