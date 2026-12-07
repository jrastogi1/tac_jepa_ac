"""Masking, rotation, and replay contracts runnable without a GPU."""
import unittest

import torch
from scipy.spatial.transform import Rotation

from scripts.ap_teacher.runtime import PRIOR
from scripts.active_tactile_stage1.model import matrix, rotation
from scripts.reorientation_diagnostics.probe import columns
from scripts.progressive_masking_lewm.offline import DATA, read
from .data import AP, Lanes
from .model import Encoder, masks


class Protocol(unittest.TestCase):
    def test_mask_counts(self):
        for q in range(5):
            m=masks([2,3],[q,q],"cpu")
            self.assertTrue((m[...,::16,::16].sum((-1,-2))==16*q).all())
        for invalid in (-1,5,.25,1.,True):
            with self.assertRaises(ValueError):
                masks([2],[invalid],"cpu")
        lanes=Lanes()
        _,_,reset,levels=lanes.next()
        self.assertTrue(all(reset))
        self.assertTrue(all(isinstance(q,int) and 0<=q<=4 for _,q in levels))

    def test_blind_causal_history(self):
        stats=read(DATA/"stats.json")
        prior=torch.load(PRIOR,map_location="cpu",weights_only=True)["model"]
        enc=Encoder(stats,prior).eval()
        rgb=torch.randint(0,256,(1,4,2,128,128,3),dtype=torch.uint8)
        revised=torch.randint_like(rgb,0,256)
        touch=torch.randn(1,4,576)
        kin=torch.randn(1,4,48)
        blind=masks([0],[4],"cpu")
        clean=masks([0],[0],"cpu")
        with torch.no_grad():
            a,h=enc(rgb[:,:2],touch[:,:2],kin[:,:2],blind)
            target,_=enc(rgb,touch,kin,clean)
            b,_=enc(rgb[:,2:],touch[:,2:],kin[:,2:],blind,h)
            replaced,_=enc(revised,touch,kin,blind)
            clean_replaced,_=enc(revised,touch,kin,clean)
        torch.testing.assert_close(torch.cat((a,b),1),replaced,atol=2e-6,rtol=2e-6)
        self.assertFalse(torch.allclose(target,clean_replaced))

    def test_evaluator_keeps_ema_history_separate(self):
        import copy
        from scripts.active_tactile_stage1.model import mlp
        from .data import held_episode
        from .evaluate import encode

        stats=read(DATA/"stats.json")
        prior=torch.load(PRIOR,map_location="cpu",weights_only=True)["model"]
        model=Encoder(stats,prior).eval()
        predictor=mlp(128,256,256,128).eval()
        ema=copy.deepcopy(model)
        path=read(AP/"offline"/"0-00.json")["paths"][0]
        raw={k:v[:65] for k,v in held_episode(path).items()}
        changed=dict(raw,rgb=torch.randint_like(raw["rgb"],0,256))
        before=encode(model,raw,4,71,predictor,ema)
        after=encode(model,changed,4,71,predictor,ema)
        for key in ("context","predicted"):
            torch.testing.assert_close(before[key],after[key],atol=2e-6,rtol=2e-6)
        self.assertFalse(torch.allclose(before["ema"],after["ema"]))

    def test_rotation_contract(self):
        import numpy as np
        from scripts.active_tactile_stage1.data import load
        r=Rotation.from_euler("xyz",[[35,10,15],[0,180,0],[54,-36,21]],degrees=True)
        x=torch.from_numpy(r.as_matrix()).float()
        torch.testing.assert_close(rotation(torch.from_numpy(r.as_quat(scalar_first=True))),x)
        torch.testing.assert_close(matrix(columns(x)),x)
        rel=x@x[0].T
        delta=x[1:]@x[:-1].transpose(-1,-2)
        torch.testing.assert_close(delta@rel[:-1],rel[1:])
        self.assertFalse(torch.allclose(rel[:-1]@delta,rel[1:]))
        for cohort in range(4):
            meta=read(AP/"offline"/f"{cohort}-00.json")
            for path in meta["paths"]:
                d=load(path)
                w=rotation(torch.from_numpy(d["world"]))
                inc=rotation(torch.from_numpy(d["increment"]))
                torch.testing.assert_close(w@w[0].T,rotation(torch.from_numpy(d["accum"])),atol=2e-5,rtol=2e-5)
                torch.testing.assert_close(w[1:]@w[:-1].transpose(-1,-2),inc[1:],atol=2e-5,rtol=2e-5)
                np.testing.assert_array_equal(d["previous"][1:],d["action"][:-1])


if __name__=="__main__":
    torch.set_num_threads(2)
    unittest.main()
