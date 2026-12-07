"""Compute paired rollout summaries, exact intervals and failure diagnostics."""
import argparse
import collections
import fcntl
import json
from pathlib import Path

import numpy as np


def episode(trace,ticks):
    trace = trace[trace[:,6].astype(bool)]
    error = np.degrees(trace[:,0])
    velocity = trace[:,7:10]
    speed = np.linalg.norm(velocity,axis=-1)
    drop = trace[:,5].astype(bool)
    success = (error<=5)&~drop
    hits = np.flatnonzero(success)
    good = np.flatnonzero(success[2:]&success[1:-1]&success[:-2])+2
    changes = np.diff(np.r_[False,success,False].astype(int))
    runs = np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
    end = bool(len(trace)==ticks and success[-1])
    strict = bool(len(good))
    entry = int(hits[0]) if len(hits) else None
    times = list(np.flatnonzero(trace[:,4])+1)
    near = {str(t):dict(speed=float(speed[entry+round(t*30)]),error=float(error[entry+round(t*30)]))
            for t in (0,.1,.25,.5,1,2) if entry is not None and entry+round(t*30)<len(speed)}
    labels = []
    if not end:
        if drop.any():
            labels.append('drop-after-entry' if entry is not None else 'drop-before-entry')
        if entry is None:
            labels.append('acquisition-failure')
        else:
            if entry>=ticks-30: labels.append('late-acquisition')
            if max(runs,default=0)<30: labels.append('insufficient-dwell')
            if not success[-1]: labels.append('post-entry-loss')
        if 5<error[-1]<=10: labels.append('small-terminal-error')
        if not labels: labels.append('unknown')
    rescue = np.flatnonzero(trace[:,22]) if trace.shape[1]>22 else []
    recovered = bool(len(rescue) and np.any(good>rescue[0]))
    return dict(rescue_decisions=len(rescue),strict_reach_after_rescue=recovered,error_final=float(error[-1]),error_minimum=float(error.min()),strict=strict,terminal=end,
                first_tick=entry+1 if entry is not None else None,strict_tick=int(good[0])+1 if strict else None,
                longest_dwell=int(max(runs,default=0)),time_in_tolerance=float(success.sum()/ticks),
                omega_first=velocity[entry].tolist() if entry is not None else None,
                omega_deadline=velocity[-1].tolist() if len(trace)==ticks else None,
                max_displacement=float(trace[:,1].max()),drop=bool(drop.any()),
                drop_tick=int(np.flatnonzero(drop)[0])+1 if drop.any() else None,
                saturation=float(trace[:,2].mean()),tracking=float(trace[:,3].mean()),
                verified_goals=len(times),goal_ticks=[int(t) for t in times],
                goal_object_quaternions=[trace[t-1,13:17].tolist() for t in times],
                near_entry=near,failure_labels=labels,primary_failure=labels[0] if labels else None)


def intervals(k,n,m=72):
    from scipy.stats import beta
    return dict(two_sided_95=[float(beta.ppf(.025,k,n-k+1)) if k else 0.,
                             float(beta.ppf(.975,k+1,n-k)) if k<n else 1.],
                lower_95=float(beta.ppf(.05,k,n-k+1)) if k else 0.,
                simultaneous_lower_95=float(beta.ppf(.05/m,k,n-k+1)) if k else 0.)


def group(rows,m=72):
    n = len(rows)
    k = sum(x['terminal'] for x in rows)
    strict = sum(x['strict'] for x in rows)
    paired = sum(x['strict'] and x['terminal'] for x in rows)
    resets = len({x['reset_hash'] for x in rows})
    if resets==n:
        confidence = intervals(k,n,m)
    else:
        clusters = collections.defaultdict(list)
        for r in rows:
            clusters[r['reset_hash']].append(r['terminal'])
        totals = np.array([(sum(v),len(v)) for v in clusters.values()])
        rng = np.random.default_rng(2)
        sampled = []
        for _ in range(32):
            ids = rng.integers(len(totals),size=(512,len(totals)))
            counts = totals[ids].sum(axis=1)
            sampled.extend((counts[:,0]/counts[:,1]).tolist())
        confidence = dict(two_sided_95=np.quantile(sampled,[.025,.975]).tolist(),
                          lower_95=float(np.quantile(sampled,.05)),
                          simultaneous_lower_95=float(np.quantile(sampled,.05/m)),
                          interval_method='Reset-cluster bootstrap, 16,384 resamples')
    return dict(n=n,terminal=k,terminal_rate=k/n,strict=strict,strict_rate=strict/n,
                conditional_terminal=paired/strict if strict else None,independent_resets=resets,
                drops=sum(x['drop'] for x in rows),
                goals_per_episode=float(np.mean([x['verified_goals'] for x in rows])),
                drops_before_entry=sum(x['drop'] and x['first_tick'] is None for x in rows),
                drops_after_entry=sum(x['drop'] and x['first_tick'] is not None for x in rows),
                **confidence)


def action_audit(path, active):
    with np.load(path/'joints.npz') as file:
        raw,mean,std,clipped,command,applied,pos,vel,torque = file['joints'].transpose(2,0,1,3)
    with np.load(path/'initial.npz') as file:
        lo,hi,init = (file[k] for k in ('lo','hi','target'))
    delta = np.diff(command,axis=0,prepend=init[None])
    expected = lo + (hi-lo)*(clipped+1)/2
    np.testing.assert_allclose(command[active],expected[active],atol=3e-6)
    np.testing.assert_allclose(command[active],applied[active],atol=3e-6)
    def per_joint(x):
        return np.mean(x[active],axis=0).tolist()
    def penalty(x):
        return float(np.mean(-.0002*np.square(x[active]).sum(-1)))
    return dict(action_rms=float(np.sqrt(np.square(raw[active]).mean())),
                abs_over_1=per_joint(np.abs(raw)>1),abs_over_2=per_joint(np.abs(raw)>2),
                raw_mean=per_joint(mean), policy_std=per_joint(std),
                raw_penalty=penalty(raw),clipped_penalty=penalty(clipped),
                physical_command_penalty=penalty(command),physical_command_delta_penalty=penalty(delta),
                physical_limit_fraction=per_joint((command-lo<1e-5)|(hi-command<1e-5)),
                clipped_and_command_unchanged=per_joint((np.abs(raw)>1)&(np.abs(delta)<1e-5)),
                abs_tracking_error=per_joint(np.abs(command-pos)),abs_torque=per_joint(np.abs(torque)))


def generate(root):
    paths = sorted(p for p in root.glob('shard-*/complete.json') if p.parent.name[6:].isdigit())
    if not paths:
        raise ValueError(f'No completed shards at {root}')
    shards = [json.loads(p.read_text()) for p in paths]
    reference = shards[0]
    if len({(s['update'],s['panel'],s['bank'],s['geometry'],s['action']) for s in shards})!=1:
        raise ValueError('Panel contains incompatible shards')
    result = {k:reference[k] for k in ('update','panel','bank','geometry','action','clock','criterion','sequence')}
    result['stock_policy'] = reference.get('stock_policy',False)
    result['completed_shards'] = [s['shard'] for s in shards]
    result['artifact_paths'] = [str(p) for p in paths]
    result['simulation_gpu_hours'] = sum(s['elapsed_seconds'] for s in shards)/3600
    result['by_horizon'] = {}
    plot_data = {}
    for ticks in sorted({s['ticks'] for s in shards}):
        rows = [r for s in shards if s['ticks']==ticks for r in s['episodes']]
        out = group(rows)
        selected_shards = [s for s in shards if s['ticks']==ticks]
        for key in ('expert_queries','expert_interventions','safety_interventions','active_tactile_decisions'):
            if any(key in shard for shard in selected_shards):
                out[key] = sum(s.get(key,0) for s in selected_shards)
        rescued = [r for r in rows if r.get('rescue_decisions',0)]
        if rescued:
            out['rescued_episodes'] = len(rescued)
            out['rescued_then_strict_reached'] = sum(r['strict_reach_after_rescue'] for r in rescued)
        out['clock'] = next(s['clock'] for s in shards if s['ticks']==ticks)
        out['error_thresholds'] = {t:sum(not r['drop'] and r['error_final']<=t for r in rows)/len(rows)
                                  for t in (1,2,3,5,7.5,10,15,30,90)}
        out['failure_labels'] = collections.Counter(c for r in rows for c in r['failure_labels'])
        out['failure_primary'] = collections.Counter(r['primary_failure'] for r in rows if r['primary_failure'])
        out['categories'] = {c:group([r for r in rows if r['category']==c])
                             for c in sorted({r['category'] for r in rows})}
        out['sequence_completion'] = {k:sum(r['verified_goals']>=k for r in rows)/len(rows)
                                       for k in range(1,1+max(r['verified_goals'] for r in rows))}
        out['goals_per_minute'] = out['goals_per_episode']*1800/ticks
        out['time_per_verified_goal_seconds'] = (float(np.mean([d for r in rows
            for d in np.diff([0,*r['goal_ticks']])]))/30 if any(r['goal_ticks'] for r in rows) else None)
        for k in sorted({key for r in rows for key in r['near_entry']},key=float):
            out.setdefault('near_entry',{})[k] = {}
            for label,success in [('terminal_success',True),('terminal_failure',False)]:
                moment = [r['near_entry'][k] for r in rows if r['terminal']==success and k in r['near_entry']]
                if moment:
                    out['near_entry'][k][label] = dict(n=len(moment),mean_speed=float(np.mean([x['speed'] for x in moment])),
                                                       mean_error=float(np.mean([x['error'] for x in moment])))
        world = [r for r in rows if r['category'] in ('world-y','world-y-mix')]
        if world:
            out['by_angle'] = {a:group([r for r in world if r['requested_angle']==a])
                               for a in sorted({r['requested_angle'] for r in world})}
            out['worst_angles_ranked'] = sorted(out['by_angle'],key=lambda a:out['by_angle'][a]['terminal_rate'])
            out['all_observed_angles_at_95'] = len(out['by_angle'])==72 and all(r['terminal_rate']>=.95 for r in out['by_angle'].values())
            out['simultaneous_95_population'] = len(out['by_angle'])==72 and all(r['independent_resets']==r['n'] and r.get('simultaneous_lower_95',0)>=.95 for r in out['by_angle'].values())
        exact = [r for r in rows if abs(r['requested_angle'])==180]
        if exact:
            out['exact_180'] = group(exact)
        axis = [r for r in rows if r['category'] in ('axis','arbitrary-mix')]
        if axis:
            out['magnitude_bins'] = {f'{a}-{a+30}':group(sub) for a in range(0,180,30)
                if (sub:=[r for r in axis if a<=r['requested_angle']<a+30])}
        result['by_horizon'][ticks] = out
        plot_data[ticks] = rows
    if reference['asset']:
        result['asset'] = reference['asset']
    if reference['panel']=='audit' and (paths[0].parent/'joints.npz').exists():
        with np.load(paths[0].parent/'trajectory.npz') as t:
            result['action_audit'] = action_audit(paths[0].parent,t['trace'][:,:,6].astype(bool))
    pending = root/'summary.tmp'
    pending.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    pending.replace(root/'summary.json')
    plots(root,plot_data,result)


def plots(root,panels,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for ticks,rows in panels.items():
        out = report['by_horizon'][ticks]
        fig, axes = plt.subplots(2,3,figsize=(14,8),layout='constrained')
        fig.suptitle(f"{report['geometry']} · {report['panel']} · {ticks} ticks · {len(rows):,} trials")
        a,b,c,d,e,f = axes.flat
        if angle:=out.get('by_angle'):
            x = list(angle)
            rates = [angle[k]['terminal_rate'] for k in x]
            a.plot(x,rates,'.-',label='Terminal')
            if all('two_sided_95' in angle[k] for k in x):
                a.fill_between(x,*np.array([angle[k]['two_sided_95'] for k in x]).T,alpha=.22,label='95% exact CI')
            a.plot(x,[angle[k]['strict_rate'] for k in x],label='Strict reach')
            a.axhline(.95,color='grey',ls='--')
            a.set(xlabel='World-Y target (°)',ylabel='Success share',ylim=(0,1.02))
            a.legend(fontsize=8)
            b.plot(x,[angle[k]['drops']/angle[k]['n'] for k in x],label='Drop')
            b.plot(x,[angle[k]['conditional_terminal'] for k in x],label='Terminal given strict reach')
            b.set(xlabel='World-Y target (°)',ylabel='Share',ylim=(0,1.02))
            b.legend(fontsize=8)
        elif mag:=out.get('magnitude_bins'):
            a.bar(list(mag),[v['terminal_rate'] for v in mag.values()])
            a.set(xlabel='Relative magnitude (°)',ylabel='Terminal success',ylim=(0,1.02))
            j = [r for r in rows if r['category']=='axis']
            azimuth = np.degrees(np.arctan2([r['axis'][1] for r in j],[r['axis'][0] for r in j]))
            hist = [np.histogram2d(azimuth[mask],np.array([r['requested_angle'] for r in j])[mask],
                                   bins=(12,6),range=((-180,180),(0,180)))[0]
                    for mask in (np.ones(len(j),bool),np.array([r['terminal'] for r in j]))]
            heat = np.divide(hist[1],hist[0],out=np.full(hist[0].shape,np.nan),where=hist[0]>0)
            im = b.imshow(heat.T,extent=(-180,180,0,180),origin='lower',aspect='auto',vmin=0,vmax=1)
            b.set(xlabel='Axis azimuth (°)',ylabel='Magnitude (°)')
            fig.colorbar(im,ax=b,label='Terminal success')
        else:
            names = list(out['categories'])
            a.bar(names,[out['categories'][k]['terminal_rate'] for k in names])
            a.set(ylabel='Terminal success',ylim=(0,1.02))
        for ax,key,title in ((c,'error_final','Final error (°)'),(d,'error_minimum','Minimum error (°)'),
                             (e,'first_tick','Time to first entry (ticks)'),(f,'longest_dwell','Longest dwell (ticks)')):
            for selected,label in ((rows,'All'),([r for r in rows if not r['terminal']],'Terminal failures')):
                vals = sorted(r[key] for r in selected if r[key] is not None)
                if vals:
                    ax.step(vals,np.arange(1,len(vals)+1)/len(vals),label=label)
            ax.set(xlabel=title,ylabel='Cumulative share')
            if ax.lines: ax.legend(fontsize=8)
        for ax in axes.flat: ax.grid(alpha=.18)
        fig.savefig(root/f'curves-{ticks}.png',dpi=140)
        plt.close(fig)
    if audit:=report.get('action_audit'):
        fig,ax = plt.subplots(figsize=(9,4),layout='constrained')
        for key in ('abs_over_1','abs_over_2','physical_limit_fraction','clipped_and_command_unchanged'):
            ax.plot(range(16),audit[key],'.-',label=key.replace('_',' '))
        ax.set(xlabel='Actuated joint index',ylabel='Fraction of active decisions',ylim=(0,1.02))
        ax.legend()
        fig.savefig(root/'action-distribution.png',dpi=150)
        plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    r=p.parse_args().root
    with (r/'analysis.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        generate(r)
    root = next((p for p in (r,*r.parents) if p.name.startswith('precision-ppo-followup-')),None)
    if root:
        from registry import collect
        with (root/'registry.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            collect(root,False)
    tactile_root = next((p for p in (r,*r.parents) if p.name.startswith('tactile-precision-current-teacher-')),None)
    if tactile_root:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_precision_distillation'))
        from status import publish
        with (tactile_root/'progress.lock').open('w') as file:
            fcntl.flock(file,fcntl.LOCK_EX)
            publish(tactile_root)
