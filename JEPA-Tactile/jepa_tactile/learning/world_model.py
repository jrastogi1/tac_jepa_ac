"""Official AC transformer, with local observable heads and training orchestration."""
import torch
from torch import nn
from torch.nn import functional as F
from .upstream import ac_predictor
from .representation import unscale_proprio


def normalize_q(q,bounds):
    return (2*(q-bounds[...,0])/(bounds[...,1]-bounds[...,0])-1).clamp(-1,1)


class WorldModel(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg;d=cfg['latent_dim']
        # One fused state token per frame: no fictitious 2-D taxel image grid.
        self.predictor=ac_predictor(img_size=1,patch_size=1,tubelet_size=1,num_frames=cfg['context_frames'],
            embed_dim=d,predictor_embed_dim=cfg['predictor_dim'],depth=cfg['predictor_depth'],
            num_heads=cfg['predictor_heads'],action_embed_dim=22,use_extrinsics=False,
            use_rope=True,is_frame_causal=True)
        self.observables=nn.Sequential(nn.Linear(d,d),nn.GELU(),nn.Linear(d,69+192+1))
        if cfg.get('residual_dynamics',False):
            self.residual=nn.Linear(2*d,d)
            nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)
        if cfg.get('finger_contact_heads',False):self.finger_contacts=nn.Linear(d,4)
        if cfg.get('analytic_robot',False):
            from .robot_prior import RobotPrior
            self.robot=RobotPrior(cfg)

    def predict(self,z,actions,q):
        if z.ndim!=3 or actions.shape!=q.shape or actions.shape[:2]!=z.shape[:2] or actions.shape[-1]!=22:
            raise ValueError('Expected aligned latent [B,T,D], action/state [B,T,22]')
        if z.shape[1]>self.cfg['context_frames']:raise ValueError('Predictor context limit exceeded')
        prediction=self.predictor(z,actions,q)
        if self.cfg.get('residual_dynamics',False):prediction=z+self.residual(torch.cat([prediction,z],dim=-1))
        return F.layer_norm(prediction,(z.shape[-1],))

    def decode(self,z):
        x=self.observables(z)
        result={'proprio_scaled':x[...,:69],'proprio':unscale_proprio(x[...,:69]),
                'tactile_signature':x[...,69:261],'contact_logit':x[...,261]}
        if self.cfg.get('finger_contact_heads',False):result['finger_contact_logit']=self.finger_contacts(z)
        return result

    def rollout(self,z0,q0,actions,bounds,initial_proprio=None):
        """Predicted proprio conditions later steps; no future simulator states."""
        zs=z0[:,None];qs=q0[:,None];outputs=[];tokens=[]
        previous=initial_proprio if initial_proprio is not None else self.decode(z0)['proprio']
        if self.cfg.get('analytic_robot',False):
            previous=previous.clone();previous[...,:22]=bounds[...,0]+(q0+1)*.5*(bounds[...,1]-bounds[...,0])
            physical=self.robot.future_prefix(previous,actions,bounds)
        for i in range(actions.shape[1]):
            start=max(0,i+1-self.cfg['context_frames'])
            z=self.predict(zs[:,start:],actions[:,start:i+1],qs[:,start:])[:,-1]
            state=self.decode(z)
            if self.cfg.get('analytic_robot',False):
                from .representation import scale_proprio
                proprio=state['proprio'].clone();proprio[...,:54]=physical[:,i]
                state['proprio']=proprio;state['proprio_scaled']=scale_proprio(proprio)
            previous=state['proprio'];outputs.append(state);tokens.append(z)
            zs=torch.cat([zs,z[:,None]],dim=1)
            qs=torch.cat([qs,normalize_q(state['proprio'][...,:22],bounds)[:,None]],dim=1)
        return {'z':torch.stack(tokens,dim=1),**{k:torch.stack([o[k]for o in outputs],dim=1)for k in outputs[0]}}

    def losses(self,z,actions,q,proprio_scaled,signatures,contact,bounds,finger_contact=None):
        """Adapted from app/vjepa_droid/train.py forward_predictions/loss_fn.

        Teacher-forced and autoregressive L1 latent losses are the upstream
        objective. AR state feedback and observable losses are local additions.
        """
        targets=z[:,1:].detach()
        tf=self.predict(z[:,:-1].detach(),actions,q[:,:-1])
        ar=self.rollout(z[:,0].detach(),q[:,0],actions,bounds,unscale_proprio(proprio_scaled[:,0]))
        tf_loss=(tf-targets).abs().mean();ar_loss=(ar['z']-targets).abs().mean()
        decoded=self.decode(z.detach())
        direct=(decoded['proprio_scaled']-proprio_scaled).abs().mean()
        direct=direct+(decoded['tactile_signature']-signatures).abs().mean()
        direct=direct+F.binary_cross_entropy_with_logits(decoded['contact_logit'],contact)
        # Supervise observable predictions along imagined trajectories too.
        # Optional gradient separation: observable heads must fit the predicted
        # latent manifold instead of moving that manifold to ease classification.
        auxiliary=self.decode(ar['z'].detach()) if self.cfg.get('detach_auxiliary_latents',False)else ar
        aux=(auxiliary['proprio_scaled']-proprio_scaled[:,1:]).abs().mean()
        aux=aux+(auxiliary['tactile_signature']-signatures[:,1:]).abs().mean()
        aux=aux+F.binary_cross_entropy_with_logits(auxiliary['contact_logit'],contact[:,1:])
        if self.cfg.get('finger_contact_heads',False):
            if finger_contact is None:raise ValueError('Need actor-derived finger-contact targets')
            weight=z.new_tensor(self.cfg.get('finger_pos_weight',[1.]*4))
            direct=direct+F.binary_cross_entropy_with_logits(decoded['finger_contact_logit'],finger_contact,pos_weight=weight)
            aux=aux+F.binary_cross_entropy_with_logits(auxiliary['finger_contact_logit'],finger_contact[:,1:],pos_weight=weight)
        total=tf_loss+ar_loss+self.cfg.get('observable_loss_weight',1.)*(direct+aux)
        return {'loss':total,'teacher_forcing':tf_loss,'rollout':ar_loss,'observable':direct+aux}
