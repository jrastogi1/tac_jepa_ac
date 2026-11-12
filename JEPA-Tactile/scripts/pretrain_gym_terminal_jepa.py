"""Matched pose-free JEPA pilot with future-terminal targets and residual prediction.

Terminal targets repeat only the endpoint force frame to retain compatibility
with the existing 480-input encoder. They contain no observed past frames.
This is a hypothesis test, not evidence of physical control success.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.temporal import ActionTemporalPredictor, regularization, update_ema
from jepa_tactile.reorientation.persistence import history_shift_persistence


def target_view(x, mode):
    return x if mode == 'window' else x[:, -1:].expand_as(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--target', choices=['window', 'terminal'], required=True)
    p.add_argument('--residual', action='store_true')
    p.add_argument('--shuffle', action='store_true')
    p.add_argument('--updates', type=int, default=1500)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    started = time.monotonic()
    data_path = a.data
    index_path = a.index
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    collection=json.loads(data_path.with_name('report.json').read_text())
    assert collection['config']['physics_source'].startswith('Native TacSL Isaac Gym')
    audit = json.loads(index_path.with_name('audit.json').read_text())
    assert digest == audit['dataset_sha256']
    # Privileged labels and the test split are never loaded as model tensors.
    with np.load(data_path, allow_pickle=False) as f:
        data = {k:f[k] for k in ['observations','next_observations','actions','split','grasp_id','episode_id']}
    with np.load(index_path, allow_pickle=False) as f:
        rows = f['action_rows'].copy()
    train = np.flatnonzero(data['split']=='train')
    val = np.flatnonzero((data['split']=='validation') & (rows[:,4]>=0))
    assert not set(data['grasp_id'][train]) & set(data['grasp_id'][val])
    for selection in (train, val):
        valid_rows = rows[selection]
        keep = valid_rows>=0
        assert np.all(data['split'][valid_rows[keep]] == data['split'][selection[0]])
        assert np.all(np.where(keep, data['episode_id'][valid_rows.clip(0)], -1) ==
                      np.where(keep, data['episode_id'][selection,None], -1))
    lookup = np.full(len(rows), -1, dtype=np.int64)
    lookup[train] = np.arange(len(train))
    local = np.where(rows[train]>=0, lookup[rows[train].clip(0)], -1)
    assert ((rows[train]<0)|(local>=0)).all()
    model = OutcomeModel('jepa_terminal' if a.target=='terminal' else 'jepa_window').to(a.device)
    raw = torch.as_tensor(data['observations'][train], device=a.device)
    logged = torch.sign(raw)*torch.log1p(raw.abs())
    model.input_mean.copy_(logged.mean((0,1)))
    model.input_std.copy_(logged.std((0,1)).clamp_min(.1))
    x = model.preprocess(raw)
    y = model.preprocess(torch.as_tensor(data['next_observations'][train],device=a.device))
    acts = torch.as_tensor(data['actions'][train],device=a.device)
    local = torch.as_tensor(local,device=a.device)
    predictor = ActionTemporalPredictor().to(a.device)
    teacher = copy.deepcopy(model.encoder).eval().requires_grad_(False)
    params = list(model.encoder.parameters())+list(predictor.parameters())
    opt = torch.optim.AdamW(params,lr=3e-4)
    shuffle_rng = torch.Generator(device=a.device).manual_seed(20000+a.seed)
    vi = np.random.default_rng(40123).choice(val,min(2048,len(val)),replace=False)
    vx = model.preprocess(torch.as_tensor(data['observations'][vi],device=a.device))
    vrows = rows[vi]
    vseq = torch.as_tensor(data['actions'][vrows],device=a.device)
    vy = {k:model.preprocess(torch.as_tensor(data['next_observations'][vrows[:,k-1]],device=a.device)) for k in (1,3,5)}

    @torch.no_grad()
    def diagnostics():
        z = model.encoder(vx)
        persistent = teacher(target_view(vx,a.target))
        centered=z-z.mean(0)
        eig=torch.linalg.eigvalsh((centered.T@centered/(len(z)-1)).double()).clamp_min(0)
        probs=eig/eig.sum().clamp_min(1e-30)
        result = dict(effective_rank=float(torch.exp(-(probs*probs.clamp_min(1e-30).log()).sum())),
                      mean_std=float(z.std(0).mean()),horizons={})
        for k in (1,3,5):
            target=teacher(target_view(vy[k],a.target))
            correct=predictor(z,vseq[:,:k],k)
            shuffled=predictor(z,vseq.flip(0)[:,:k],k)
            if a.residual:
                correct=correct+persistent
                shuffled=shuffled+persistent
            shift=teacher(target_view(history_shift_persistence(vx,k),a.target))
            mse={name:float((value-target).square().mean()) for name,value in
                 [('correct',correct),('shuffled',shuffled),('persistence',persistent),('history_shift',shift)]}
            result['horizons'][str(k)] = dict(**mse,
                prediction_over_persistence=mse['correct']/max(mse['persistence'],1e-12),
                prediction_over_history_shift=mse['correct']/max(mse['history_shift'],1e-12),
                shuffled_over_correct=mse['shuffled']/max(mse['correct'],1e-12))
        return result

    history=[]
    for step in range(a.updates):
        ix=torch.as_tensor(rng.integers(len(train),size=a.batch),device=a.device)
        rr=local[ix]
        mask=torch.rand(x[ix].shape[:-1]+(1,),device=a.device)>.5
        z=model.encoder(x[ix]*mask)
        loss=regularization(z)
        with torch.no_grad():
            persistent=teacher(target_view(x[ix],a.target))
        for k in (1,3,5):
            valid=rr[:,k-1]>=0
            seq=acts[rr[valid,:k]]
            if a.shuffle:
                seq=seq[torch.randperm(len(seq),device=a.device,generator=shuffle_rng)]
            with torch.no_grad():
                target=teacher(target_view(y[rr[valid,k-1]],a.target))
            predicted=predictor(z[valid],seq,k)
            if a.residual:
                predicted=predicted+persistent[valid]
            loss=loss+F.mse_loss(predicted,target)/3
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        update_ema(teacher,model.encoder)
        if (step+1)%250==0 or step+1==a.updates:
            record=dict(updates=step+1,loss=float(loss.detach()),validation=diagnostics())
            history.append(record)
            print(json.dumps(record),flush=True)
    metrics=dict(kind=model.kind,seed=a.seed,training_transitions=len(train),updates=a.updates,
        backend='native-isaacgym',fresh_encoder_initialization=True,
        batch=a.batch,target=a.target,residual=a.residual,shuffled_pretraining_actions=a.shuffle,
        dataset_sha256=digest,temporal_index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        input_fields=['force history','executed candidate action prefix'],label_fields=[],
        split='validation; test unexamined',history=history,seconds=time.monotonic()-started)
    torch.save(dict(kind=model.kind,model=model.state_dict(),teacher=teacher.state_dict(),
        predictor=predictor.state_dict(),optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(),shuffle_rng=shuffle_rng.get_state(),metrics=metrics),a.output/'pretraining.pt')
    (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    main()
