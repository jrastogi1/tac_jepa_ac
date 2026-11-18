"""Local tactile/proprioceptive fusion; frozen released Xela encoder is separate."""
import os
import hashlib
import sys
import torch
from torch import nn
from torch.nn import functional as F
from .upstream import ROOT
from jepa_tactile.adapter import MagneticCalibration


def scale_proprio(x):
    scale=torch.ones(69,device=x.device,dtype=x.dtype);scale[:22]=torch.pi;scale[22:44]=2.
    return x/scale


def unscale_proprio(x):
    scale=torch.ones(69,device=x.device,dtype=x.dtype);scale[:22]=torch.pi;scale[22:44]=2.
    return x*scale


class FrozenXela(nn.Module):
    """Tactile-JEPA release, NOT V-JEPA 2 code. Never silently reinterpret forces."""
    output_dim=192
    def __init__(self,calibration_path=None):
        super().__init__()
        os.environ.setdefault('XFORMERS_DISABLED','1')
        os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.cache/matplotlib'))
        sys.path.insert(0,str(ROOT/'external/tactile-jepa'))
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        path=ROOT/'checkpoints/tactile-jepa-xela/pretrain'
        sums={name.lstrip('*./'):digest for digest,name in
              (line.split(maxsplit=1)for line in (path.parent/'SHA256SUMS').read_text().splitlines())}
        for name in ('encoder.safetensors','training_config.yaml'):
            if hashlib.sha256((path/name).read_bytes()).hexdigest()!=sums['pretrain/'+name]:
                raise RuntimeError(f'Released Xela checksum mismatch: {name}')
        weights=load_file(str(path/'encoder.safetensors'))
        config=OmegaConf.to_container(OmegaConf.load(path/'training_config.yaml').algorithm.encoder,resolve=True)
        config['normalization']={'mean':weights['xela_mean'].tolist(),'std':weights['xela_std'].tolist()}
        self.encoder=instantiate(OmegaConf.create(config))
        self.encoder.load_state_dict(weights,strict=True);self.encoder.requires_grad_(False).eval()
        self.calibration=None
        if calibration_path:
            import numpy as np
            with np.load(calibration_path,allow_pickle=False) as data:
                self.calibration=MagneticCalibration(torch.tensor(data['matrix']),torch.tensor(data['bias']))

    def train(self,mode=True):
        super().train(False);return self

    def forward(self,history,domain='force'):
        if domain=='force':
            if self.calibration is None:
                raise RuntimeError('Measured force-to-magnetic calibration is unavailable. Use measured magnetic data or explicitly select force_native development mode.')
            history=self.calibration(history)
        elif domain!='magnetic':raise ValueError(f'Unknown tactile domain {domain}')
        with torch.no_grad():return self.encoder.forward_features(history)['x_norm_patchtokens']


class ForceNative(nn.Module):
    """NEW force-domain fallback: initialized from scratch, no pretrained weights."""
    output_dim=192
    def __init__(self,scale=2.):
        super().__init__();self.scale=scale
        self.network=nn.Sequential(nn.Linear(30,128),nn.GELU(),nn.Linear(128,self.output_dim),nn.LayerNorm(self.output_dim))
    def forward(self,history,domain='force'):
        if domain!='force':raise ValueError('force_native accepts simulated forces only')
        x=torch.sign(history)*torch.log1p(history.abs()/self.scale)
        return self.network(x.transpose(1,2).flatten(2))


class Representation(nn.Module):
    """368 taxel tokens + learned positions + a proprio token + pooled CLS state."""
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg['latent_dim']
        mode=cfg['encoder_mode']
        if mode=='pretrained_magnetic':self.tactile=FrozenXela(cfg.get('calibration_path'))
        elif mode=='force_native':self.tactile=ForceNative(cfg.get('force_scale',2.))
        elif mode=='force_jepa':
            from .force_jepa import FrozenForceJEPA
            self.tactile=FrozenForceJEPA(cfg['force_jepa_checkpoint'])
        else:raise ValueError(f'Unknown encoder mode {mode}')
        self.taxel_project=nn.Linear(self.tactile.output_dim,d)
        self.position=nn.Parameter(torch.randn(1,368,d)*.02)
        self.proprio=nn.Linear(69,d);self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
        layer=nn.TransformerEncoderLayer(d_model=d,nhead=cfg['fusion_heads'],dim_feedforward=4*d,
            batch_first=True,dropout=0.,norm_first=True,activation='gelu')
        self.fusion=nn.TransformerEncoder(layer,num_layers=cfg['fusion_depth'],enable_nested_tensor=False)
        self.norm=nn.LayerNorm(d)
        self.contrastive=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,d))

    def forward(self,history,proprio,domain='force',augment=False):
        if history.shape[1:]!=(10,368,3) or proprio.shape[1:]!=(69,):raise ValueError('Expected [B,10,368,3] and [B,69]')
        if not torch.isfinite(history).all() or not torch.isfinite(proprio).all():raise ValueError('Nonfinite actor observations')
        tactile=self.tactile(history,domain)
        tokens=self.taxel_project(tactile)
        p=scale_proprio(proprio)
        if augment:
            keep=(torch.rand(tokens.shape[:2]+(1,),device=tokens.device)>.1).to(tokens)
            tokens=tokens*keep+.01*torch.randn_like(tokens)
            p=p+.005*torch.randn_like(p)
            p=p*(torch.rand((len(p),1),device=p.device)>.2).to(p)
        tokens=tokens+self.position
        x=torch.cat([self.cls.expand(len(p),-1,-1),self.proprio(p)[:,None],tokens],dim=1)
        z=self.norm(self.fusion(x)[:,0])
        return {'z':z,'tactile_signature':tactile.mean(dim=1),'proprio':scale_proprio(proprio)}

    def info_nce(self,history,proprio,domain='force',temperature=.1):
        if len(history)<2:raise ValueError('InfoNCE needs at least two independent observations')
        a=self.forward(history,proprio,domain,augment=True)['z']
        b=self.forward(history,proprio,domain,augment=True)['z']
        a=F.normalize(self.contrastive(a),dim=-1);b=F.normalize(self.contrastive(b),dim=-1)
        logits=a@b.T/temperature;labels=torch.arange(len(a),device=a.device)
        return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))
