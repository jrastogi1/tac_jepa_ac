"""Within-state physical ranking, action regret, transfer and relative-angle readouts."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from scipy.stats import spearmanr
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.progress_models import ProgressPredictor
from jepa_tactile.reorientation.progress import signed_rotation
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--phase',choices=['features','memory','smoke'],default='features');p.add_argument('--device',default='cuda');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text());rows=[];angle_rows=[];cache={};rawpred={}
paths=sorted((r/('smoke-models'if a.phase=='smoke'else'models')).rglob('model.pt'))
if a.phase=='features':paths=[p for p in paths if '--current--'in str(p)]
if a.phase=='memory':paths=[p for p in paths if '--current--'not in str(p)]
domains={'smoke':r/'smoke-data'}if a.phase=='smoke'else{d:r/'data'/d for d in ('validation','test','unseen-large','unseen-aspect')}
for path in paths:
 ck=torch.load(path,map_location=a.device,weights_only=False);m=ck['metrics'];kind=m['kind'];seed=m['seed'];form=m['form'];encoder,_=load(ROOT/m['encoder_source']['path'],a.device);encoder.requires_grad_(False);model=ProgressPredictor(ck['dim'],form,seed).to(a.device);model.load_state_dict(ck['model']);model.eval()
 for domain,folder in domains.items():
  if not folder.exists():continue
  d=dict(np.load(folder/'counterfactuals.npz'));noise=np.load(folder/'noise.npz')['ranking_tolerance'];key=(seed,kind,domain)
  if key not in cache:
   with torch.no_grad():
    shape=d['prefix_observations'].shape;features=encoder.encode(torch.as_tensor(d['prefix_observations'].reshape(-1,10,16,3),device=a.device)).reshape(shape[0],shape[1],-1)
    if kind=='action-only':features=torch.zeros_like(features)
    cache[key]=features
  features=cache[key];lengths=torch.as_tensor(d['length'],device=a.device);previous=torch.as_tensor(d['prefix_actions'],device=a.device);proprio=torch.as_tensor(d['prefix_proprio']if form=='proprio'else np.zeros_like(d['prefix_proprio']),device=a.device);actions=torch.as_tensor(d['actions'],device=a.device);target=d['progress'].mean(1);retained=d['retained'].all(1);S=len(lengths)
  with torch.no_grad():belief=model.belief(features,lengths,previous,proprio)
  relative=signed_rotation(d['initial_quaternion'],d['current_quaternion'])[:,1];estimate=np.c_[belief.cpu().numpy(),np.ones(S)]@ck['relative_angle_readout'];angle_rows.append(dict(seed=seed,kind=kind,form=form,objective=m['objective'],domain=domain,mean_absolute_error_degrees=float(np.abs(relative-estimate).mean()),per_state_error=np.abs(relative-estimate).tolist(),grasp_id=d['grasp_id'].tolist()))
  for hi,k in enumerate((1,3,5)):
   for gi,degrees in enumerate((15.,-15.)):
    goal=torch.zeros(S,3,device=a.device);goal[:,1]=degrees/15
    with torch.no_grad():prediction=model.from_belief(belief,actions,goal,torch.full((S,),hi,device=a.device)).cpu().numpy()
    rawpred[f'{domain}__{seed}__{kind}__{form}__{m["objective"]}__{k}__{gi}']=prediction
    for i in range(S):
     y=target[i,:,hi,gi];p=prediction[i];choice=int(p.argmax());best=float(y.max());tol=float(noise[i,hi,gi]);order=np.sort(y);clear=bool(order[-1]-order[-2]>tol);utility=y-45*(~retained[i,:,hi]);cor=float(spearmanr(p,y).statistic)if np.ptp(p)>1e-7 and np.ptp(y)>1e-7 else 0.
     rows.append(dict(seed=seed,kind=kind,form=form,objective=m['objective'],tactile_only=m['tactile_only'],domain=domain,state=i,grasp_id=int(d['grasp_id'][i]),horizon=k,goal_degrees=degrees,spearman=cor,regret_degrees=best-float(y[choice]),zero_regret_degrees=best-float(y[0]),random_regret_degrees=best-float(y.mean()),utility_regret_degrees=float(utility.max()-utility[choice]),selected_action=choice,selected_progress_degrees=float(y[choice]),selected_retained=bool(retained[i,choice,hi]),top_action_accuracy=float(choice==int(y.argmax()))if clear else None,clearly_separated=clear,noise_tolerant_top_accuracy=float(y[choice]>=best-tol),prediction_mae_degrees=float(np.abs(p-y).mean()),noise_tolerance_degrees=tol))
np.savez_compressed(a.output/'predictions.npz',**rawpred);(a.output/'results.json').write_text(json.dumps(dict(rows=rows,relative_angle_rows=angle_rows,phase=a.phase,baseline='Constant predictions select index zero; zero command is candidate zero. Random regret is exact expectation over the shared candidate set, not an independently sampled noisy action.'),indent=2,allow_nan=False)+'\n');print('COMPLETE',a.phase,'models',len(paths),'state/goal/horizon rows',len(rows),flush=True)
