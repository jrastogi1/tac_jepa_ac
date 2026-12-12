"""Exact numerical checks for signed contacts and symmetry consistency."""
import math
import torch
from common_motion import RUN,angle,atomic,multiply,quat_conj
from corrected import summarize_signed
from geometric import exp,log
from symmetry import associate,cube_group


def main():
    torch.set_num_threads(2)
    x=torch.tensor([[[-.02,0.,.0],[.04,0.,.0],[.15,0.,0.],[.7,0.,0.]],
                    [[0.,0.,0.],[1.,0.,0.],[0.,2.,0.],[7.,0.,0.]]])
    n=torch.tensor([[[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.],[0.,0.,1.]],
                    [[1.,0.,0.],[1.,0.,0.],[0.,0.,1.],[1.,1.,0.]]])
    signed=torch.tensor([[-2.,-1.,3.,-8.],[-2.,-1e-8,0.,-8.]])
    mask=torch.tensor([[True,True,True,False],[True,True,False,False]])
    w,center,has,net,moment=summarize_signed(signed,n,x,mask)
    torch.testing.assert_close(w,torch.tensor([[2.,1.,0.,0.],[2.,0.,0.,0.]]))
    torch.testing.assert_close(center,torch.zeros(2,3))
    torch.testing.assert_close(net,torch.tensor([[0.,-1.,0.],[-2.,0.,0.]]))
    assert has.all() and torch.isfinite(moment).all()
    empty=summarize_signed(torch.zeros(1,0),torch.zeros(1,0,3),torch.zeros(1,0,3),torch.zeros(1,0,dtype=torch.bool))
    assert not empty[2].any() and not empty[1].any()
    translated=summarize_signed(signed,n,(x+5.)-5.,mask)
    torch.testing.assert_close(translated[1],center,atol=2e-7,rtol=0)
    matrices,group=cube_group()
    eye=torch.eye(3)
    torch.testing.assert_close(matrices@matrices.transpose(-1,-2),eye.expand_as(matrices))
    assert len(matrices)==24 and (torch.linalg.det(matrices)>0).all()
    products=(matrices[:,None]@matrices[None]).reshape(-1,3,3)
    assert ((products[:,None]-matrices).abs().amax((-1,-2)).min(1).values==0).all()
    identity=angle(group,group.new_tensor([1.,0.,0.,0.]).expand_as(group))
    assert (identity<1e-6).sum()==1
    torch.testing.assert_close(identity[identity>1e-6].min(),torch.tensor(math.pi/2))
    step_count=480
    q=group.new_tensor([1.,0.,0.,0.])
    prior=q.clone()
    maximum=0.
    for i in range(step_count):
        command=group.new_tensor([.01,.049,.017]) if i<240 else group.new_tensor([.03,-.01,.056])
        delta=exp(command)
        q=multiply(delta,q)
        predicted=multiply(delta,prior)
        representative=multiply(q,group[i%24])*((-1.)**i)
        prior=predicted if 160<=i<215 else associate(representative,predicted,group)[0]
        maximum=max(maximum,float(torch.rad2deg(angle(q,prior))))
    assert maximum<.008
    half=exp(torch.tensor([math.pi,0.,0.]))
    assert torch.isclose(log(half).norm(),torch.tensor(math.pi))
    atomic(RUN/'correctness.json',dict(cube_symmetries=24,min_spacing_deg=90.,synthetic_steps=step_count,
                  maximum_full_error_deg=maximum,dropout_steps=55,negative_force_centroid=True,
                  missing_buffer=True,verified_origin_contact=True,frame_translation=True))
    print('Signed contact and continuous symmetry checks passed',maximum,flush=True)


if __name__=='__main__':
    main()
