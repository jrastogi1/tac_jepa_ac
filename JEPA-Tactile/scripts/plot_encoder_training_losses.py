"""Plot recorded encoder pretraining objectives; no retraining or interpolation."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/encoder-loss-curves')
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/action-temporal-jepa-v1';OUT=ROOT/'docs/action-temporal-jepa-figures';OUT.mkdir(exist_ok=True)
kinds=['jepa','jepa_action_k1','jepa_action_multi','jepa_pretrain_shuffled','mae','ae']
names=['A: Existing JEPA','B: Action JEPA, k=1','C: Action JEPA, k=1,3,5','D: Shuffled pretraining actions','Masked autoencoder (MAE)','Autoencoder (AE)']
colors=['#777777','#3b82f6','#16a34a','#d97706','#dc2626','#9333ea'];histories={};records=[]
for kind in kinds:
 histories[kind]=[]
 for seed in [1,2,3]:
  if kind in ['jepa_action_k1','jepa_action_multi','jepa_pretrain_shuffled']:path=RUN/'pretraining'/f'seed-{seed}'/kind/'metrics.json'
  elif kind=='ae':path=ROOT/'runs/reorientation-v3/size-20000'/f'seed-{seed}'/kind/'metrics.json'
  else:path=RUN/'models'/f'seed-{seed}'/kind/'metrics.json'
  d=json.loads(path.read_text());h=[r for r in d['history']if r.get('stage','pretrain')=='pretrain'];assert h
  histories[kind].append(h)
  for r in h:
   records.append(dict(variant=kind,seed=seed,update=r['step'],metric='total_objective',value=r['loss'],source=str(path.relative_to(ROOT))))
   for k,v in r.get('horizon_mse',{}).items():records.append(dict(variant=kind,seed=seed,update=r['step'],metric=f'prediction_mse_k{k}',value=v,source=str(path.relative_to(ROOT))))
def band(ax,hs,field,color,label=None):
 points=sorted(set.intersection(*[set(r['step']for r in h if field(r)is not None)for h in hs]));values=np.array([[next(field(r)for r in h if r['step']==s)for s in points]for h in hs]);mean=values.mean(0);std=values.std(0,ddof=1)
 for v in values:ax.plot(points,v,color=color,alpha=.18,linewidth=.8)
 ax.plot(points,mean,color=color,label=label,linewidth=1.8);ax.fill_between(points,np.maximum(mean-std,1e-8),mean+std,color=color,alpha=.15)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True)
for ax,kind,name,color in zip(axes.flat,kinds,names,colors):
 band(ax,histories[kind],lambda r:r['loss'],color);ax.set_title(name);ax.set_yscale('log');ax.grid(alpha=.2);ax.set_xlim(0,1500);ax.set_xlabel('Pretraining update');ax.set_ylabel('Total training objective (log scale)')
fig.suptitle('Encoder training losses — mean ± SD over three seeds',fontsize=14)
fig.text(.5,.015,'Panels have independent loss scales. A/B use one prediction horizon; C/D sum three. AE/MAE reconstruct forces. Absolute losses are not directly comparable.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.045,1,.95))
for suffix in ['png','pdf']:fig.savefig(OUT/f'encoder-training-losses.{suffix}',dpi=200)
plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4),sharex=True)
for ax,kind,title in zip(axes,kinds[1:4],names[1:4]):
 for horizon,color in zip(['1','3','5'],['#3b82f6','#16a34a','#d97706']):
  if horizon not in histories[kind][0][0]['horizon_mse']:continue
  band(ax,histories[kind],lambda r:r.get('horizon_mse',{}).get(horizon),color,'k='+horizon)
 ax.set_title(title);ax.set_xlabel('Pretraining update');ax.set_ylabel('Training latent prediction MSE');ax.grid(alpha=.2);ax.legend();ax.set_xlim(0,1500)
fig.suptitle('Prediction terms only; mean ± SD over three seeds',fontsize=13);fig.tight_layout()
for suffix in ['png','pdf']:fig.savefig(OUT/f'encoder-horizon-losses.{suffix}',dpi=200)
plt.close(fig)
with (OUT/'encoder-training-losses.csv').open('w',newline='')as f:
 writer=csv.DictWriter(f,fieldnames=['variant','seed','update','metric','value','source']);writer.writeheader();writer.writerows(records)
(OUT/'encoder-training-losses-notes.json').write_text(json.dumps(dict(seeds=[1,2,3],source='Saved pretraining history entries only; dynamics losses excluded',logged_every_updates=100,smoothing=False,random_encoder='Frozen random encoder has no pretraining loss curve',baseline_prediction_terms='Original A did not log prediction MSE separately from regularization',cross_variant_warning='Different objectives and horizon sums; absolute losses are not directly comparable',records=len(records)),indent=2)+'\n')
print('Saved training objective plots, per-horizon plots, PDF exports and CSV source points.')
