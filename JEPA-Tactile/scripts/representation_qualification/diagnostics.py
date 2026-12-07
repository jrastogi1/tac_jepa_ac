"""Frozen-readout localization and privileged diagnostics."""
import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, matrix, rotation, symmetry
from .data import labels
from .evaluate import encode, errors, score
from .model import Heads, losses


def collect(model, selection, loader, level, predictor=None, ema=None):
    result=[]
    for i,(cohort,path,_) in enumerate(selection):
        raw=loader(path)
        z=encode(model,raw,level,79878+i,predictor,ema)
        truth=labels({k:v.cuda() for k,v in raw.items()})
        truth.update(accumulated=rotation(raw["accum"].cuda()),
                     initial_geometry=truth["geometry"][:1].expand_as(truth["geometry"]),
                     initial_position=truth["position"][:1].expand_as(truth["position"]))
        result.append((cohort,raw,{k:v.clone() for k,v in z.items()},truth))
    return result


def fit(train, fields, budgets=(200,),branch="context"):
    torch.manual_seed(23871)
    model=Heads(True,True).cuda()
    from scripts.active_tactile_stage1.model import mlp
    for name,size in (("accumulated",6),("initial_geometry",6),("initial_position",3)):
        model.heads[name]=mlp(128,128,size).cuda()
    for name in list(model.heads):
        if name not in fields:
            del model.heads[name]
    x=torch.cat([r[2][branch] for r in train])
    truth={k:torch.cat([r[3][k] for r in train]) for k in fields}
    opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
    rng=torch.Generator(device="cuda").manual_seed(23451)
    val=torch.ones(512,device="cuda",dtype=torch.bool)
    syms=symmetry().cuda()
    for step in range(1,max(budgets)+1):
        idx=torch.randint(len(x),(512,),device="cuda",generator=rng)
        prediction=model(x[idx])
        targets={k:v[idx] for k,v in truth.items()}
        aliases={"initial_geometry":"geometry","initial_position":"position","accumulated":"absolute"}
        opt.zero_grad(set_to_none=True)
        total=sum(losses({aliases.get(k,k):v},{aliases.get(k,k):targets[k]},val,STATS,syms)[aliases.get(k,k)]
                  for k,v in prediction.items())
        total.backward()
        opt.step()
        if step in budgets:
            yield step,model


STATS={}


def contact(raw):
    touch=(raw["f6"]!=0).any(-1)
    where=touch.nonzero().flatten()
    return int(where[0]) if len(where) else None


def episode_details(rows):
    from .evaluate import summary
    result=score(rows)
    horizons=[0,8,16,32,64,128,256,"final"]
    matched=[x for x in rows if len(x[1]["world"])>256]
    result["matched_through_256"]={str(t):{k:summary(torch.stack([
        row[2][k][-1 if t=="final" else t] for row in matched])) if matched else None
        for k in rows[0][2]} for t in horizons}
    result["contact_aligned"]={}
    if "R0" in rows[0][2]:
        result["failure_onset"]=[]
        for cohort,raw,e in rows:
            bad=(e["R0"]>100).nonzero().flatten()
            first=int(bad[0]) if len(bad) else None
            result["failure_onset"].append(dict(cohort=cohort,contact=contact(raw),first_over_100_deg=first,
                true_displacement_at_failure=float(e["true_displacement"][first]) if first is not None else None,
                predicted_step_at_failure=float(e["predicted_step"][first]) if first is not None else None,
                symmetry_switched_at_failure=bool(e["symmetry_switch"][first]) if first is not None else None))
    for delay in (-1,0,8,16,32,64):
        chosen=[(row[2],c+delay) for row in rows if (c:=contact(row[1])) is not None
                and 0<=c+delay<len(row[1]["world"])]
        result["contact_aligned"][str(delay)]={k:summary(torch.stack([v[k][t] for v,t in chosen]))
                                               if chosen else None for k in rows[0][2]}
    return result


@torch.no_grad()
def rotation_rows(head,test,direct=None):
    syms=symmetry().cuda()
    eye=torch.eye(3,device="cuda")
    rows=[]
    for c,raw,z,y in test:
        h=head(z["context"])
        absolute,geo,inc=[matrix(h[k]) for k in ("absolute","geometry","incremental")]
        palm=rotation(raw["palm_q"].cuda())
        geo=palm @ geo
        true=y["absolute"]
        accum=y["accumulated"]
        options=geo[:,None]@syms
        gauge=degrees(absolute[:,None]@syms,true[:,None]).argmin(1)
        aligned=options[torch.arange(len(geo),device=geo.device),degrees(options,true[:,None]).argmin(1)]
        fixed=options[:,degrees(options[0],true[0]).argmin()]
        causal=[options[0,0]]
        oracle_motion=[aligned[0]]
        integrated=[eye]
        for t in range(1,len(geo)):
            guess=inc[t]@causal[-1]
            causal.append(options[t,degrees(options[t],guess).argmin()])
            oracle_guess=y["incremental"][t]@oracle_motion[-1]
            oracle_motion.append(options[t,degrees(options[t],oracle_guess).argmin()])
            integrated.append(inc[t]@integrated[-1])
        r1=torch.stack(causal)
        oracle_track=torch.stack(oracle_motion)
        r0=absolute@absolute[0].T
        torch.testing.assert_close(r0[0],eye,atol=2e-6,rtol=2e-6)
        r0[0]=eye
        predicted_step=degrees(absolute[1:]@absolute[:-1].transpose(-1,-2),eye)
        true_step=degrees(y["incremental"],eye)
        e=dict(R0=degrees(r0,accum),R1=degrees(r1@r1[0].T,accum),
               R2=degrees(torch.stack(integrated),accum),identity=degrees(eye,accum),
               oracle_true_reset=degrees(absolute@true[0].T,accum),
               oracle_true_current=degrees(true@absolute[0].T,accum),
               oracle_fixed_geo_representative=degrees(fixed@fixed[0].T,accum),
               oracle_framewise_geo_alignment=degrees(aligned@aligned[0].T,accum),
               oracle_true_increment_tracking=degrees(oracle_track@oracle_track[0].T,accum),
               predicted_step=torch.cat((true_step[:1]*0,predicted_step)),true_step=true_step,
               incremental_error=degrees(inc,y["incremental"]),incremental_magnitude=degrees(inc,eye),
               symmetry_switch=torch.cat((true_step[:1]*0,(gauge[1:]!=gauge[:-1]).float())))
        e["artificial_jump"]=((e["predicted_step"]>45)&(true_step<5)).float()
        e["true_displacement"]=degrees(eye,accum)
        if direct is not None:
            p=matrix(direct(z["context"])["accumulated"])
            e["R3"]=degrees(p,accum)
        rows.append((c,raw,e))
    return rows


def retrospective(probe,test):
    syms=symmetry().cuda()
    rows=[]
    with torch.no_grad():
        for c,raw,z,y in test:
            out=probe(z["context"])
            e={}
            for prefix in ("","initial_"):
                x=out[prefix+"position"]
                x=x*x.new_tensor(STATS["position"]["std"])+x.new_tensor(STATS["position"]["mean"])
                e[prefix+"position"]=(x-y[prefix+"position"]).norm(dim=-1)*1000
                e[prefix+"geometry"]=degrees(matrix(out[prefix+"geometry"]),y[prefix+"geometry"],syms)
            rows.append((c,raw,e))
    return episode_details(rows)


def ablated(model,test,kind):
    out=[]
    for i,(c,raw,_,y) in enumerate(test):
        raw=dict(raw)
        if kind in ("removed","proprio_only"):
            raw["f6"]=torch.zeros_like(raw["f6"])
        elif kind=="shuffled":
            donor=test[(i+1)%len(test)][1]["f6"]
            raw["f6"]=donor[torch.arange(len(raw["f6"]))%len(donor)]
        if kind in ("no_previous","proprio_only"):
            raw["previous"]=torch.zeros_like(raw["previous"])
        features=encode(model,raw,4,79878+i)
        out.append((c,test[i][1],features,y))
    return out


@torch.no_grad()
def discrimination(test):
    result={}
    def normalized(a,b,scale):
        return ((a-b).abs()/scale).mean(-1)
    all_b=torch.cat([x[2]["ema"] for x in test])
    scale=all_b.std(0,unbiased=False).clamp_min(.05)
    for i,(_,_,z,y) in enumerate(test):
        a,b=z["predicted"],z["ema"]
        n=len(a)
        idx=torch.arange(n,device="cuda")
        predicted=normalized(a,b,scale)
        for lag in (1,8,16,32,64):
            if n>lag:
                pair=normalized(a[:-lag],b[lag:],scale)
                motion=degrees(y["absolute"][:-lag],y["absolute"][lag:])
                position=(y["position"][:-lag]-y["position"][lag:]).norm(dim=-1)*1000
                for k,x in ((f"lag_{lag}",pair),(f"lag_{lag}_matched",predicted[:-lag]),
                            (f"lag_{lag}_active",pair[motion>10]),
                            (f"lag_{lag}_active_matched",predicted[:-lag][motion>10]),
                            (f"lag_{lag}_similar",pair[(motion<3)&(position<5)]),(f"lag_{lag}_different",pair[(motion>25)|(position>15)]),
                            ("latent_pair",pair),("angular_pair",motion),("position_pair",position)):
                    result.setdefault(k,[]).append(x)
        donor=test[(i+1)%len(test)][2]["ema"]
        for k,x in (("matched",predicted),("within_episode",normalized(a,b[idx.roll(n//2)],scale)),
                    ("cross_episode",normalized(a,donor[idx%len(donor)],scale))):
            result.setdefault(k,[]).append(x)
    vals={k:torch.cat(v) for k,v in result.items()}
    metrics={k:{"n":len(x),"mean":float(x.mean()) if len(x) else None} for k,x in vals.items() if not k.endswith("_pair")}
    for k in ("angular","position"):
        pair=torch.stack((vals["latent_pair"],vals[k+"_pair"]))
        value=float(torch.corrcoef(pair)[0,1])
        metrics[f"correlation_{k}"]=value if np.isfinite(value) else None
    return metrics
