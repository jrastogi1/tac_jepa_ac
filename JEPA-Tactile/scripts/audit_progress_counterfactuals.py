"""Audit physical effect diversity, replay noise, temporal alignment and feature isolation."""
import argparse,json,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from jepa_tactile.reorientation.progress import angular_error,relative_goal
p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);a=p.parse_args();d=np.load(a.data/'counterfactuals.npz');meta=json.loads((a.data/'metadata.json').read_text());protocol=json.loads((progress_run(ROOT)/'protocol.json').read_text());assert set(d['grasp_id'])<=set(protocol['grasp_groups'][meta['split']]);assert d['actions'].shape==(meta['states'],16,5,4);assert not d['actions'][:,0].any();assert np.array_equal(d['actions'],np.repeat(d['actions'][:,:,:1],5,axis=2));assert meta['physical_steps_per_candidate']==5
if meta['split']!='train':assert not d['reference_used'].any()
snap=torch.load(a.data/'states.pt',map_location='cpu',weights_only=False)
for i,length in enumerate(d['length']):
 assert np.array_equal(d['prefix_observations'][i,length-1],snap['history'][i].numpy())
 assert not d['prefix_actions'][i,0].any()
 for t in range(1,length):assert np.array_equal(d['prefix_observations'][i,t,:-1],d['prefix_observations'][i,t-1,1:])
 assert np.array_equal(d['prefix_proprio'][i,length-1],np.r_[snap['joint_pos'][i].numpy(),snap['joint_vel'][i].numpy()])
for g,deg in enumerate(d['goal_degrees']):
 goal=relative_goal(d['initial_quaternion'],deg);before=angular_error(d['current_quaternion'],goal)
 calculated=before[:,None,None,None]-angular_error(d['after_quaternion'],goal[:,None,None,None])
 assert np.allclose(calculated,d['progress'][...,g],atol=.002)
mean=d['progress'].mean(1);change=d['angular_change'].mean(1);retained=d['retained'].all(1);std=d['progress'].std(1,ddof=1)if meta['repeats']>1 else np.zeros_like(mean);rows=[]
for h,k in enumerate(d['horizons']):
 values=mean[:,:,h];order=np.sort(values,axis=1);margin=order[:,-1]-np.median(values,axis=1);second=order[:,-1]-order[:,-2];noise=np.abs(d['progress'][:,0,:,h]-d['progress'][:,1,:,h])if meta['repeats']>1 else np.zeros_like(values);threshold=np.maximum(.25,np.quantile(noise,.9,axis=1)*2)
 effective=(change[:,:,h]>=1.)&retained[:,:,h]
 row=dict(horizon=int(k),angular_change_degrees=dict(mean=float(change[:,:,h].mean()),median=float(np.median(change[:,:,h])),p10=float(np.percentile(change[:,:,h],10)),p90=float(np.percentile(change[:,:,h],90))),best_minus_median_degrees=dict(mean=float(margin.mean()),median=float(np.median(margin))),best_minus_second_degrees=dict(mean=float(second.mean()),median=float(np.median(second))),meaningful_rotation_retained_fraction=float(effective.mean()),states_with_effective_action_fraction=float(effective.any(1).mean()),replay_absolute_progress_difference_degrees=dict(mean=float(noise.mean()),median=float(np.median(noise)),p90=float(np.percentile(noise,90)),p95=float(np.percentile(noise,95))),states_goal_pairs_with_best_median_above_noise=float((margin>threshold).mean()),clearly_separated_top_fraction=float((second>threshold).mean()),negative_progress_fraction=float((values<0).mean()),retention_fraction=float(retained[:,:,h].mean()))
 rows.append(row)
report=dict(dataset_sha256=hashlib.sha256((a.data/'counterfactuals.npz').read_bytes()).hexdigest(),split=meta['split'],states=meta['states'],independent_grasps=len(np.unique(d['grasp_id'])),rows=rows,checks=dict(grasp_isolation=True,temporal_history_alignment=True,action_duration_prefix=True,progress_sign=True,prebranch_input_matches_snapshot=True,training_only_reference_actions=True),interpretation='Candidate actions are meaningfully distinguishable at a horizon when best-minus-median margins exceed replay variation for a substantial fraction of state/goal pairs. Near-best actions often remain tied and must be masked from ranking supervision.',recommended_effect_gate=any(x['states_goal_pairs_with_best_median_above_noise']>.5 and x['states_with_effective_action_fraction']>.5 for x in rows))
(a.data/'audit.json').write_text(json.dumps(report,indent=2)+'\n');np.savez_compressed(a.data/'noise.npz',progress_std=std,ranking_tolerance=np.maximum(.25,2*np.quantile(np.abs(d['progress'][:,0]-d['progress'][:,1]),.9,axis=1))if meta['repeats']>1 else np.full((meta['states'],3,2),.25))
print(json.dumps(report,indent=2))
