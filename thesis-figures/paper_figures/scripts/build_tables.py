"""Build booktabs tables from the saved per-seed source data."""
from pathlib import Path
import json
import numpy as np,pandas as pd
P=Path(__file__).resolve().parents[1];R=Path('/cmlscratch/shane10j/WorldModels/JEPA-Tactile/runs/tactile-pusht');Z=R/'abrupt-int2k-adapt3k-student12k-2gpu-txyxFV'
df=pd.read_csv(P/'source_data/seed_results.csv');train=pd.read_csv(P/'source_data/training.csv')
methods=['BC','DAgger','Offline LeWAM','Prog. + Adapt.','Abrupt + Adapt.','Prog. − Adapt.','Abrupt − Adapt.']; codes={'BC':'D','DAgger':'B','Offline LeWAM':'E','Prog. + Adapt.':'F','Abrupt + Adapt.':'G','Prog. − Adapt.':'A','Abrupt − Adapt.':'C'}
def get(m,b,metric,mode=None):
 mode=mode or ('deterministic' if m in methods[:2] else 'best_of_k');t=df[(df.label==m)&(df.bank==b)&(df['mode']==mode)].sort_values('seed');assert t.seed.tolist()==[42,123,456];return t[metric].to_numpy(float)
def fmt(v,scale=1):return f'{np.mean(v)*scale:.1f} $\\pm$ {np.std(v,ddof=1)*scale:.1f}'
def latex(s):return s.replace('−','$-$').replace('_',r'\_')
def output(name,headers,rows,best=None):
 out=['\\begin{tabular}{'+'l'*2+'r'*(len(headers)-2)+'}','\\toprule',' & '.join(latex(h) for h in headers)+r' \\','\\midrule']
 for labels,values in rows:
  cells=[]
  for j,v in enumerate(values):
   value=fmt(v,100);cells.append('\\textbf{'+value+'}' if best is not None and np.isclose(np.mean(v),best[j]) else value)
  out.append(' & '.join([latex(labels[0]),latex(labels[1]),*cells])+r' \\')
 out+=['\\bottomrule','\\end{tabular}'];(P/'tables'/f'{name}.tex').write_text('\n'.join(out)+'\n')
cols=[('regular','official'),('regular','object'),('ood','official'),('ood','object')]
def standard(name,ms,cs):
 rows=[((m,'det.' if m in methods[:2] else 'best-of-K'),[get(m,b,k) for b,k in cs]) for m in ms];best=[max(np.mean(vals[j]) for _,vals in rows) for j in range(len(cs))];output(name,['Method','Inference']+[b+' '+k for b,k in cs],rows,best)
standard('main_results',methods,cols);standard('modality_adaptation',methods[3:],cols);standard('initially_unsolved',methods,[('regular','unsolved_official'),('regular','unsolved_object')])
rows=[((m,mode),[get(m,b,k,mode) for b,k in cols]) for m in methods[2:] for mode in ('direct','best_of_k','grad')];best=[max(np.mean(v[j]) for _,v in rows) for j in range(4)];output('inference_ablation',['Method','Inference','Reg. official','Reg. object','OOD official','OOD object'],rows,best)
# Hardware and timing scopes cannot be verified identical, so no latency cell is designated a comparable winner.
lines=['\\begin{tabular}{llrrr}','\\toprule','Method & Inference & Reg. ms/decision & OOD ms/decision & Reg. ms/action* '+r'\\','\\midrule'];lat=[]
for m in methods:
 for mode in (['deterministic'] if m in methods[:2] else ['direct','best_of_k','grad']):
  reg=get(m,'regular','inference_latency_ms',mode);ood=get(m,'ood','inference_latency_ms',mode);per=reg/(10 if mode=='deterministic' else 5)
  lines.append(f'{latex(m)} & {latex(mode)} & {fmt(reg)} & {fmt(ood)} & {fmt(per)} '+r'\\')
  for seed,a,b in zip([42,123,456],reg,ood):lat.append({'method':m,'mode':mode,'seed':seed,'regular_ms_decision':a,'ood_ms_decision':b,'regular_estimated_ms_action':a/(10 if mode=='deterministic' else 5)})
lines+=['\\bottomrule','\\end{tabular}'];(P/'tables/inference_latency.tex').write_text('\n'.join(lines)+'\n');pd.DataFrame(lat).to_csv(P/'source_data/inference_latency_per_action.csv',index=False)
# Exact recorded learner and expert action totals; BC DAgger has seed-varying valid label counts.
g=json.loads((Z/'results.json').read_text())['collection'];extra=[]
for z in g:extra.append({'method':'G','seed':z['seed'],'updates':17000,'interactions':z['interactions'],'expert_queries':z['queries'],'labeled_actions':z['expert_simulator_actions']})
alltrain=pd.concat([train,pd.DataFrame(extra)],ignore_index=True);alltrain.to_csv(P/'source_data/training_full.csv',index=False)
lines=['\\begin{tabular}{lrrrr}','\\toprule','Method & Updates & Learner actions & Expert queries & Expert action labels '+r'\\','\\midrule']
for m in methods:
 t=alltrain[alltrain.method==codes[m]].sort_values('seed'); assert t.seed.tolist()==[42,123,456]
 vals=[]
 for col in ('updates','interactions','expert_queries','labeled_actions'):
  x=t[col].to_numpy(float); vals.append(f'{x.mean():.0f}' if np.std(x,ddof=1)<1e-9 else f'{x.mean():.0f} $\\pm$ {x.std(ddof=1):.0f}')
 lines.append(latex(m)+' & '+' & '.join(vals)+r' \\')
lines+=['\\bottomrule','\\end{tabular}'];(P/'tables/training_budget.tex').write_text('\n'.join(lines)+'\n')
(P/'tables/README.md').write_text('Values are mean ± sample SD across seeds 42, 123 and 456 unless all seeds have the same count. Bold in success tables marks the numerically highest mean in a column, without significance claims. Latency columns are not bolded because hardware and timing scopes are not established as comparable. *Estimated ms/action divides decision time by the 5-action LeWAM or 10-action deterministic execution horizon; it excludes encoding and simulation overhead. Abrupt + Adapt. counts come from its collection records.\n')
print('Six paper tables regenerated from seed-level results.')
