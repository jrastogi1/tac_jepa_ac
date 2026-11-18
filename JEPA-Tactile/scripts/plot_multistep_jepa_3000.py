"""Plot matched three-seed multistep training and EMA/persistence diagnostics."""
import csv,json,os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/multistep-jepa-plots')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/action-temporal-jepa-3000-v1';OUT=ROOT/'docs/multistep-jepa-3000-figures';OUT.mkdir(parents=True,exist_ok=True)
variants={'sum-continued':('Original summed loss, continued','#d97706'),'mean-fresh':('Averaged loss, fresh','#2563eb')}
metrics={v:[json.loads((RUN/v/f'seed-{s}'/'metrics.json').read_text())for s in (1,2,3)]for v in variants}
for v,ms in metrics.items():
 for m in ms:
  assert m['updates']==3000
  if v=='sum-continued':assert m['replay_verified_exact']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})

def band(ax,variant,history,extract,label=None,color=None,style='-'):
 ms=metrics[variant];records=[{r['updates']:r for r in m[history]}for m in ms];steps=sorted(set.intersection(*(set(r)for r in records)))
 y=np.array([[extract(r[s])for s in steps]for r in records]);mean=y.mean(0);sd=y.std(0,ddof=1)
 label0,color0=variants[variant];color=color or color0
 for line in y:ax.plot(steps,line,color=color,alpha=.12,lw=.7)
 ax.plot(steps,mean,color=color,label=label or label0,lw=2,ls=style);ax.fill_between(steps,mean-sd,mean+sd,color=color,alpha=.12)
 ax.grid(alpha=.2);ax.set_xlabel('Completed pretraining updates');ax.axvline(1500,color='.45',ls=':',lw=1)

def save(fig,name,note):
 fig.suptitle('Multi-step JEPA: mean ± SD across three seeds',fontsize=17)
 fig.text(.5,.015,note,ha='center',fontsize=10)
 fig.tight_layout(rect=(0,.05,1,.94))
 for ext in ('png','pdf'):fig.savefig(OUT/f'{name}.{ext}',dpi=180)
 plt.close(fig)

fig,axes=plt.subplots(2,2,figsize=(13,9))
fields=[('Total training objective',lambda r:r['loss']),('Predictor MSE averaged over k=1,3,5',lambda r:sum(r['horizon_mse'].values())/3),('Variance regularizer (coefficient 1)',lambda r:r['variance_regularizer']),('Weighted covariance regularizer (coefficient 0.01)',lambda r:r['weighted_covariance_regularizer'])]
for ax,(title,fn)in zip(axes.flat,fields):
 for v in variants:band(ax,v,'history',fn)
 ax.set_title(title);ax.set_ylabel('Loss');ax.set_yscale('log')
axes[0,0].legend(fontsize=9)
save(fig,'training-losses','Only the prediction term is divided by 3. Total objectives have different weights. Dotted line: original checkpoint at 1,500 updates.')

fig,axes=plt.subplots(2,3,figsize=(16,9))
for col,k in enumerate((1,3,5)):
 for v in variants:
  band(axes[0,col],v,'validation_history',lambda r,k=k:r['horizons'][str(k)]['ema_target']['mean_variance'])
  band(axes[1,col],v,'validation_history',lambda r,k=k:r['horizons'][str(k)]['ema_target']['effective_rank'])
 axes[0,col].set_title(f'EMA future-target latent variance: k={k}');axes[0,col].set_ylabel('Mean variance across 32 dimensions')
 axes[1,col].set_title(f'EMA future-target effective rank: k={k}');axes[1,col].set_ylabel('exp(entropy of covariance eigenvalues)');axes[1,col].set_ylim(0,32)
axes[0,0].legend(fontsize=9)
save(fig,'ema-latent-diagnostics','Fixed held-out validation histories; unmasked EMA targets. Original 0–1,500 diagnostics reconstructed by exact checkpoint-verified replay.')

fig,axes=plt.subplots(1,3,figsize=(16,5))
for ax,k in zip(axes,(1,3,5)):
 for v in variants:band(ax,v,'validation_history',lambda r,k=k:r['horizons'][str(k)]['prediction_over_persistence'])
 ax.set_title(f'Prediction / persistence MSE: k={k}');ax.set_ylabel('MSE ratio (lower is better)');ax.set_yscale('log');ax.axhline(1,color='black',ls='--',lw=1)
axes[0].legend(fontsize=9)
save(fig,'prediction-persistence-ratios','Persistence = E_EMA(H_t); target = E_EMA(H_t+k). Ratio below 1 beats persistence. Fixed held-out validation examples.')

fig,axes=plt.subplots(2,3,figsize=(16,9))
for col,k in enumerate((1,3,5)):
 for v in variants:
  band(axes[0,col],v,'history',lambda r,k=k:r['horizon_mse'][str(k)])
  band(axes[1,col],v,'validation_history',lambda r,k=k:r['horizons'][str(k)]['prediction_mse'],label=variants[v][0]+' prediction')
  band(axes[1,col],v,'validation_history',lambda r,k=k:r['horizons'][str(k)]['persistence_mse'],label=variants[v][0]+' persistence',style='--')
 axes[0,col].set_title(f'Masked minibatch prediction MSE: k={k}');axes[0,col].set_ylabel('MSE');axes[0,col].set_yscale('log')
 axes[1,col].set_title(f'Held-out prediction and persistence MSE: k={k}');axes[1,col].set_ylabel('MSE');axes[1,col].set_yscale('log')
axes[0,0].legend(fontsize=8);axes[1,0].legend(fontsize=7)
save(fig,'horizon-prediction-losses','Top: training minibatches. Bottom: fixed unmasked held-out contexts. Latent units change as the EMA teacher learns.')

flat=[]
for variant,ms in metrics.items():
 for m in ms:
  for history in ('history','validation_history'):
   for r in m[history]:
    def flatten(value,prefix=''):
     result={}
     for key,item in value.items():
      name=f'{prefix}.{key}'if prefix else key
      if isinstance(item,dict):result.update(flatten(item,name))
      else:result[name]=item
     return result
    flat.append(dict(variant=variant,seed=m['seed'],series=history,**flatten(r)))
with (OUT/'training-and-diagnostics.csv').open('w')as f:
 writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys()for r in flat))));writer.writeheader();writer.writerows(flat)
summary={}
for v,ms in metrics.items():
 summary[v]={}
 for k in (1,3,5):
  final=[m['validation_history'][-1]['horizons'][str(k)]for m in ms]
  summary[v][str(k)]={field:{'mean':float(np.mean([r[field]for r in final])),'sd':float(np.std([r[field]for r in final],ddof=1))}for field in ('prediction_mse','persistence_mse','prediction_over_persistence')}
  summary[v][str(k)]['ema_target']={field:{'mean':float(np.mean([r['ema_target'][field]for r in final])),'sd':float(np.std([r['ema_target'][field]for r in final],ddof=1))}for field in ('mean_variance','effective_rank')}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
report=['# Multi-step JEPA: 3,000-update training','', 'Three matched seeds (1, 2, 3), original 20,000-transition training split, batch 256, AdamW 3e-4, unchanged encoder, masking, EMA and regularization. Only the fresh arm uses (L1+L3+L5)/3. The original arm keeps the summed prediction objective and continues the saved 1,500-update weights.','', 'The legacy checkpoints lacked optimizer/RNG state. Deterministic replay reconstructed these states and matched every saved model, predictor and teacher tensor exactly for all three seeds before continuation. Diagnostics for the first 1,500 updates are from that verified replay; original checkpoint files were preserved. New checkpoints include AdamW and RNG states.','', 'Held-out diagnostics use the same fixed 2,048 validation contexts for every seed and arm, with all three horizons available. Persistence uses the current EMA history embedding and future EMA target; the predictor receives the unmasked online context at validation. EMA variance is mean per-dimension sample variance; effective rank is the exponential entropy of normalized covariance eigenvalues. Training losses use masked minibatches and are logged separately from validation diagnostics.','', '| Arm | Horizon | Prediction / persistence MSE | EMA target variance | EMA effective rank |','|---|---:|---:|---:|---:|']
for v,label in variants.items():
 for k in (1,3,5):
  s=summary[v][str(k)];fmt=lambda x:f"{x['mean']:.3f} ± {x['sd']:.3f}"
  report.append(f"| {label[0]} | {k} | {fmt(s['prediction_over_persistence'])} | {fmt(s['ema_target']['mean_variance'])} | {fmt(s['ema_target']['effective_rank'])} |")
report+=['','Values are mean ± sample SD across training seeds. No physical control evaluation was run for these new checkpoints. Lower training loss alone does not establish better action selection or control.','', 'Plots: [training losses](multistep-jepa-3000-figures/training-losses.png), [EMA diagnostics](multistep-jepa-3000-figures/ema-latent-diagnostics.png), [persistence ratios](multistep-jepa-3000-figures/prediction-persistence-ratios.png), [per-horizon losses](multistep-jepa-3000-figures/horizon-prediction-losses.png). PDF exports and CSV source data are in the same directory.']
(ROOT/'docs/multistep-jepa-3000-results.md').write_text('\n'.join(report)+'\n')
print(json.dumps(summary,indent=2))
