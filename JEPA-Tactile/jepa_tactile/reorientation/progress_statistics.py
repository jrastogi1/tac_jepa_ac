"""Paired crossed uncertainty over training seeds and physical grasp clusters."""
import numpy as np

def mean_sd(values):return dict(mean=float(np.mean(values)),seed_sd=float(np.std(values,ddof=1)))

def crossed_difference(matrix,weights=None,draws=10000):
 x=np.asarray(matrix,float);w=np.ones_like(x)if weights is None else np.asarray(weights,float);rng=np.random.default_rng(9941);ss=rng.integers(len(x),size=(draws,len(x)));gg=rng.integers(x.shape[1],size=(draws,x.shape[1]));xx=x[ss[:,:,None],gg[:,None,:]];ww=w[ss[:,:,None],gg[:,None,:]];samples=((xx*ww).sum(2)/ww.sum(2)).mean(1)
 return dict(difference=float(((x*w).sum(1)/w.sum(1)).mean()),paired_95_interval=np.percentile(samples,[2.5,97.5]).tolist())

def paired_episodes(new_rows,old_rows):
 fields={'success_rate':'success','final_orientation_error_degrees':'final_error_degrees','drop_rate':'dropped','actual_goal_progress_degrees':'goal_progress_degrees'};out={};nr={r['seed']:r for r in new_rows};old={r['seed']:r for r in old_rows}
 for field,key in fields.items():
  matrix=[];weights=[]
  for seed in sorted(nr):
   n=nr[seed]['episodes'];o=old[seed]['episodes'];assert [(e['episode'],e['grasp_id'])for e in n]==[(e['episode'],e['grasp_id'])for e in o];g=np.array([e['grasp_id']for e in n]);delta=np.array([e[key]for e in n],float)-np.array([e[key]for e in o],float);ids=np.unique(g);matrix.append([delta[g==i].mean()for i in ids]);weights.append([(g==i).sum()for i in ids])
  out[field]=crossed_difference(matrix,weights)
 return out
