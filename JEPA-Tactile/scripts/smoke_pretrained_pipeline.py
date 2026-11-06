"""Exercise the actual released encoder + official AC core on synthetic magnetic data."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--device',default='cpu');args=p.parse_args()
import torch
from jepa_tactile.learning.representation import Representation
from jepa_tactile.learning.world_model import WorldModel
torch.set_num_threads(4);torch.manual_seed(0)
cfg=json.loads((root/'configs/pipeline-proposal.json').read_text())
representation=Representation(cfg['model']).to(args.device).eval();model=WorldModel(cfg['model']).to(args.device).eval()
encoder=representation.tactile.encoder
x=encoder.xela_mean+.1*encoder.xela_std*torch.randn(2,10,368,3,device=args.device)
proprio=torch.zeros(2,69,device=args.device);proprio[:,47]=1.
with torch.no_grad():
    encoded=representation(x,proprio,'magnetic')
    z=encoded['z'][:,None];q=torch.zeros(2,1,22,device=args.device)
    predicted=model.predict(z,q,q)
    assert predicted.shape==(2,1,cfg['model']['latent_dim']) and torch.isfinite(predicted).all()
    assert not any(p.requires_grad for p in encoder.parameters())
    try:representation(torch.zeros_like(x),proprio,'force');raise AssertionError('Uncalibrated forces accepted')
    except RuntimeError as error:assert 'calibration' in str(error)
report={'status':'passed','device':args.device,'released_encoder_frozen':True,'upstream_predictor':type(model.predictor).__module__,
    'tactile_tokens':[2,368,192],'fused_state':list(encoded['z'].shape),'prediction':list(predicted.shape),
    'uncalibrated_force_input_rejected':True,'scope':'Synthetic magnetic-domain model plumbing, not sensor-transfer validation'}
(root/f'logs/pipeline-pretrained-{args.device.replace(":","-")}.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
