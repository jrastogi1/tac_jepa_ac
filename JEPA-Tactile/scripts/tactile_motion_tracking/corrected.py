"""Keep solver direction and negative-compression confidence separate."""
import torch


def summarize_signed(signed,normal,local,valid,epsilon=1e-6):
    """Return magnitude, centroid, presence, signed resultant and signed moment."""
    active=valid&(signed < -epsilon)
    magnitude=torch.where(active,-signed,0.)
    total=magnitude.sum(dim=-1)
    safe=torch.where(active[...,None],local,0.)
    center=(magnitude[...,None]*safe).sum(-2)/total.clamp_min(epsilon)[...,None]
    present=total>epsilon
    vector=torch.where(active[...,None],signed[...,None]*normal,0.)
    moment=torch.linalg.cross(safe,vector).sum(-2)
    return magnitude,center,present,vector.sum(-2),moment


def pack_measurement(p,n,signed,mask):
    return torch.cat((p,n,torch.where(mask,signed,0.)[...,None]),dim=-1)


class CentroidObservation:
    def __init__(self,env):
        from contacts import ExactContacts
        self.contacts=ExactContacts(env,palm=True)

    def sample(self,reset):
        _,normal,_,mask,frame=self.contacts.read(6)
        mask&=~reset[:,None,None]
        _,center,present,_,_=summarize_signed(frame['signed_weight'],normal,frame['local'],mask)
        return torch.cat((present[...,None].float(),center/.05),-1).flatten(1)
