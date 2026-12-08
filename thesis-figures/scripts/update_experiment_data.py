"""Combine the earlier thesis data document with later saved experiment statistics."""
from pathlib import Path
import csv,json
P=Path(__file__).resolve().parents[1]
R=P.parent/'WorldModels/JEPA-Tactile/runs/tactile-pusht'
old=(P.parent/'WorldModels/JEPA-Tactile/docs/pusht_thesis_experiment_data.md').read_text()
latest='''# Push-T thesis experiment data — updated results

This update incorporates the saved LeWAM DAgger 12k, 17k, 27k, and separate integration-initialized 15k runs, plus deterministic DAgger through 26k. The tables below are generated directly from experiment statistics and episode records. Percentages are official any-step success unless labeled otherwise. Each reported evaluation uses 100 episodes. N/A means the contact-initialized evaluation has not been run. The regular generated held-out bank and random OOD bank are distinct. These are single-seed experiments; repeated evaluations of the same held-out bank are not independent validation.

LeWAM DAgger student steps exclude 5,000 teacher-adaptation updates. Equal downstream update counts do not establish equal GPU-hours: architecture, online labeling, training examples, prior pretraining, and planning inference differ. The 15k integration-initialized run starts from a different checkpoint and is not a continuation of the 12k/17k/27k sequence. Contact initialization also changes pusher position and observation history; it is not a touch-only intervention. Visual teacher results use observations unavailable to blind policies.

## Latest checkpoint results

'''
rows=list(csv.DictReader((P/'data/presentation_data.csv').open()))
for fid,title in [(1,'BC and LeWAM on generated held-out bank'),(2,'DAgger policies and LeWAM on generated held-out bank'),(3,'Random OOD bank: all methods with recorded results'),(4,'DAgger checkpoint learning curves (held-out, not validation)'),(5,'Progressive versus abrupt masking'),(6,'OOD contact initialization')]:
 latest+=f'### {title}\n\n| Method / condition | Checkpoint / method | Official success | Episodes | Source under runs/tactile-pusht |\n|---|---|---:|---:|---|\n'
 for r in rows:
  if int(r['figure'])==fid:
   value = ("%.0f%%" % float(r['percent'])) if r['percent'] else "N/A"
   n = r['n'] or "N/A"
   latest+=f"| {r['series']} | {r['category']} | {value} | {n} | `{r['source']}` |\n"
 latest+='\n'
contact_file=P/'data/contact_ood_results.json'
if contact_file.exists():
 latest+='### New paired OOD contact evaluations\n\nEach row uses the same 100 OOD episodes and a seven-action contact approach. The confidence interval is a pointwise paired episode bootstrap, not uncertainty across training seeds.\n\n| Controller | Standard | Contact | Change (pp) | 95% paired CI (pp) |\n|---|---:|---:|---:|---:|\n'
 for label, v in json.loads(contact_file.read_text()).items():
  lo,hi=v['paired_bootstrap_95_pp']
  latest+=f"| {label} | {v['standard_percent']:.0f}% | {v['contact_percent']:.0f}% | {v['difference_pp']:+.0f} | [{lo:.0f}, {hi:.0f}] |\n"
 latest+='\nSource: `data/contact_ood_results.json`; episode outcomes and paths to original run files are included there.\n\n'
for sub in ['lewam-curriculum-dagger-12k','lewam-curriculum-dagger-integration2k-15k']:
 x=json.loads((R/sub/'statistics.json').read_text())
 latest+=f'### {sub}: full reported evaluation summary\n\n'
 for bank,methods in x['summaries'].items():
  latest+=f'**{bank} bank**\n\n| Policy | Official | Object only | Initially unsolved | Final block error | Contact fraction | No-contact episodes | Inference ms/query | n |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n'
  def fmt(v,mult=1): return 'NA' if v is None else f'{v*mult:.1f}'
  for name,a in methods.items(): latest+=f"| {name} | {fmt(a.get('success'),100)}% | {fmt(a.get('object_only_success'),100)}% | {fmt(a.get('initially_unsolved_success'),100)} | {fmt(a.get('final_block_position_error'))} | {fmt(a.get('contact_fraction'),100)}% | {fmt(a.get('no_contact'),100)}% | {fmt(a.get('inference_latency_ms'))} | {a.get('n','NA')} |\n"
  latest+='\n'
 latest+=f"Source: `{sub}/statistics.json`. Collection: {x['collection']['episodes']} learner episodes and {x['collection']['queries']} expert queries. See the saved report for paired bootstrap intervals and compute accounting.\n\n"
x=json.loads((R/'lewam-curriculum-dagger-27k/statistics.json').read_text())
latest+='### DAgger 17k and 27k: both evaluation banks\n\n| Bank | Inference | Student updates | Official | Object-only | Initially unsolved official | Final block error | n |\n|---|---|---:|---:|---:|---:|---:|---:|\n'
for bank,modes in x['banks'].items():
 for mode,checkpoints in modes.items():
  for step in ('17k','27k'):
   a=checkpoints[step]
   latest+=f"| {bank} | {mode} | {step} | {100*a['success']:.0f}% | {100*a['object_only_success']:.0f}% | {100*a['initially_unsolved_success']:.1f}% | {a['final_block_position_error']:.2f} | {a['n']} |\n"
latest+='\nSource: `lewam-curriculum-dagger-27k/statistics.json`. Paired 17k-to-27k intervals are in that file and the associated report.\n\n'
latest+='## Earlier consolidated results\n\nThe following earlier snapshot is retained for its additional experiments. Its historical provenance notes describe what was available when that snapshot was assembled; the updated tables above were checked against local saved artifacts.\n\n'
(P/'pusht_thesis_experiment_data.md').write_text(latest+old)
