"""Generate and lock new noisy human-expert-route reenactments in Push-T."""

import argparse
import hashlib
import math
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import ks_2samp

from .env import TactilePushT, restore, sensing
from .expert_window import restore_window
from .followup import read
from .generalization_rollout import errors
from .source import save_json

FEATURES = ("block_position_error", "block_orientation_error", "pusher_block_distance",
            "pusher_angle_relative_to_block", "pusher_angle_relative_to_displacement", "pusher_goal_distance",
            "initial_contact", "object_unsolved", "goal_block_x", "goal_block_y", "goal_block_angle",
            "goal_pusher_x", "goal_pusher_y")
CIRCULAR = (3, 4, 10)
SEED_BASE = 174800000
PROPOSALS = 1600
OFFSET = 24


def features(row, touch):
    state, goal = (np.asarray(row[k]) for k in ("state", "goal_state"))
    e = errors(state, goal)
    relation = state[:2] - state[2:4]
    displacement = goal[2:4] - state[2:4]
    a = math.atan2(relation[1], relation[0])
    d = math.atan2(displacement[1], displacement[0])
    return np.array([e[1], e[2], np.linalg.norm(relation), (a-state[4]+np.pi)%(2*np.pi)-np.pi,
                     (a-d+np.pi)%(2*np.pi)-np.pi, e[0], touch, e[1] >= 20 or e[2] >= np.pi/9,
                     *goal[2:4], (goal[4]+np.pi)%(2*np.pi)-np.pi, *goal[:2]])


def reset(env, state, seed):
    # Preserve the same fixed visual target overlay as the source camera.
    env.reset(seed=seed)
    overlay = np.r_[env.variation_space["goal"]["position"].value,
                    env.variation_space["goal"]["angle"].value]
    env._set_state(np.asarray(state, dtype=np.float64))
    env.goal_pose = overlay
    env.ring.clear()


def reenact(env, state, actions, seed, capture=False):
    reset(env, state, seed)
    states, contacts, tactile, pixels = [], [], [], []
    for i in range(len(actions) + 1):
        state = env._get_obs()
        sample = env.ring.values.copy()
        states.append(state)
        contacts.append(bool(sample[:, 2].any()))
        if capture:
            tactile.append(sample)
            pixels.append(env.render())
        if i < len(actions):
            env.step(actions[i])
    return np.asarray(states), contacts, tactile, pixels


def distributions(reference, fresh, ood):
    result = {}
    for i, name in enumerate(FEATURES):
        entries = {}
        for label, data in (("original", reference), ("generated", fresh), ("random_ood", ood)):
            v = data[:, i]
            entries[label] = {"q10": float(np.quantile(v,.1)), "median": float(np.median(v)),
                              "q90": float(np.quantile(v,.9)), "mean": float(np.mean(v))}
        if i in CIRCULAR:
            for label, data in (("original", reference), ("generated", fresh), ("random_ood", ood)):
                entries[label]["circular_mean"] = float(np.angle(np.exp(1j*data[:,i]).mean()))
            entries["distance_vs_original"] = float(np.abs(np.exp(1j*fresh[:,i]).mean()-
                                                            np.exp(1j*reference[:,i]).mean()))
            entries["distance_metric"] = "first circular moment difference"
        else:
            entries["distance_vs_original"] = float(ks_2samp(reference[:,i], fresh[:,i]).statistic)
            entries["distance_metric"] = "empirical KS distance"
        result[name] = entries
    return result


def upstream_audit(paths, bank, commands):
    initial = np.asarray([r["state"] for r in bank], dtype=np.float32)
    goals = np.asarray([r["goal_state"] for r in bank], dtype=np.float32)
    starts = {r["state_hash"]: (r["step"], i) for i,r in enumerate(bank)}
    exact, rounded, windows, trajectory = {}, {}, {}, {}
    for path in paths:
        name = str(path)
        exact[name] = dict(initial=0, goal=0)
        rounded[name] = dict(initial=0, goal=0)
        windows[name] = 0
        trajectory[name] = 0
        exact_keys = [{x.tobytes() for x in values} for values in (initial, goals)]
        rounded_keys = [{x.tobytes() for x in np.round(values[:,:5],3)} for values in (initial, goals)]
        with h5py.File(path,"r") as src:
            offsets, lengths = src["ep_offset"][:], src["ep_len"][:]
            for first in range(0,len(src["state"]),65536):
                states = src["state"][first:first+65536].astype(np.float32)
                for i, state in enumerate(states):
                    key = state.tobytes()
                    rounded_key = np.round(state[:5],3).tobytes()
                    for j,label in enumerate(("initial","goal")):
                        exact[name][label] += key in exact_keys[j]
                        rounded[name][label] += rounded_key in rounded_keys[j]
                    if key in starts:
                        step, selected = starts[key]
                        index = first+i
                        ep = np.searchsorted(offsets,index,side="right")-1
                        if index+OFFSET < offsets[ep]+lengths[ep]:
                            own = commands[selected]
                            windows[name] += np.array_equal(src["action"][index:index+OFFSET],own[step:step+OFFSET])
                            archive_end = offsets[ep]+lengths[ep]-1
                            if len(own)==archive_end-offsets[ep]:
                                trajectory[name] += np.array_equal(src["action"][offsets[ep]:archive_end],own)
    assert not any(n for counts in (*exact.values(),*rounded.values()) for n in counts.values())
    return {"full_float32_state_matches":exact,"rounded_pose_matches":rounded,
            "exact_window_matches":windows,"exact_source_trajectory_matches":trajectory,
            "trajectory_identity_requires_identical_window_start_and_commands":True}


def build(root, out, archive, upstream):
    if (out/"bank-lock.json").exists():
        for name,expected in read(out/"bank-lock.json")["sha256"].items():
            assert digest(out/name)==expected
        return
    started = time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    original = read(root/"baseline-comparison/banks/final.json")
    ood = read(root/"truly-heldout-eval/bank.json")
    env = TactilePushT(reset_camera=False)
    candidates, reference, generated = [], [], []
    rng = np.random.default_rng(SEED_BASE)
    with h5py.File(archive,"r") as src:
        offsets,lengths=src["ep_offset"][:],src["ep_len"][:]
        for row in original:
            ep,step=row["episode"],row["step"]
            replay = root/"baseline-comparison/final-replay"/f"episode-{ep}.h5"
            if replay.exists():
                with h5py.File(replay,"r") as measured:
                    contact=measured["sensory/tactile"][step,:,2].any()
            else:
                begin=offsets[ep]
                _, contacts, _, _=reenact(env,src["state"][begin],src["action"][begin:begin+step],42)
                contact=contacts[-1]
            reference.append(features(row,contact))
        for n,ep in enumerate(rng.permutation(len(lengths))[:PROPOSALS]):
            seed=SEED_BASE+int(n)+1
            sampler=np.random.default_rng(seed)
            first,last=offsets[ep],offsets[ep]+lengths[ep]
            state=src["state"][first].astype(np.float64)
            # Sample local reset jitter within the observed archive reset support.
            state[:4]+=sampler.normal(0,2.0,4)
            state[4]=(state[4]+sampler.normal(0,.025))%(2*np.pi)
            template=src["action"][first:last-1]
            actions=(template+sampler.normal(0,.018,template.shape)).astype(np.float32)
            states,contact,_,_=reenact(env,state,actions,seed)
            step=int(sampler.integers(len(states)-OFFSET))
            a,b=states[step],states[step+OFFSET]
            if TactilePushT.eval_state(None,b,a)[0]:
                continue
            row={"state":a.tolist(),"goal_state":b.tolist()}
            candidates.append((int(ep),seed,state,actions,step,row))
            generated.append(features(row,contact[step]))
        reference=np.asarray(reference)
        generated=np.asarray(generated)
        diff=generated[None,:,:]-reference[:,None,:]
        diff[:,:,CIRCULAR]=(diff[:,:,CIRCULAR]+np.pi)%(2*np.pi)-np.pi
        scale=np.maximum(np.std(reference,axis=0),.2)
        scale[list(CIRCULAR)]=1.2
        weights=np.array([2,2,1,1,1,1,1,2,1,1,1,1,1])
        cost=np.sum((diff/scale)**2*weights,axis=-1)
        targets, selection=linear_sum_assignment(cost)
        assert np.array_equal(targets,np.arange(100))
    env.close()

    env=TactilePushT()
    chosen=[candidates[i] for i in selection]
    size=sum(len(item[3])+1 for item in chosen)
    bank, replay_results=[],[]
    temporary=out/"trajectories.h5.partial"
    with h5py.File(temporary,"w") as data:
        arrays={key:data.create_dataset(key,shape=shape,dtype=dtype,**options) for key,shape,dtype,options in (
            ("pixels",(size,224,224,3),"u1",{"chunks":(1,224,224,3),"compression":"lzf"}),
            ("action",(size,2),"f4",{}),("state",(size,7),"f8",{}),("proprio",(size,4),"f8",{}),
            ("tactile",(size,32,3),"f4",{}))}
        offset=0
        for episode,(template,seed,reset_state,actions,step,raw) in enumerate(chosen):
            states,contacts,tactile,pixels=reenact(env,reset_state,actions,seed,True)
            sl=slice(offset,offset+len(states))
            arrays["pixels"][sl]=np.asarray(pixels)
            arrays["action"][offset:offset+len(actions)]=actions
            arrays["state"][sl]=states
            arrays["proprio"][sl]=states[:,[0,1,5,6]]
            arrays["tactile"][sl]=tactile
            row={**raw,"episode":episode,"step":step,"initial_row":offset+step,"goal_row":offset+step+OFFSET,
                 "expert_window":{"seed":seed,"reset_state":reset_state.tolist(),"offset":offset,
                                  "length":len(states),"template_episode":template},
                 "initial_contact":contacts[step],"state_hash":np.asarray(raw["state"],dtype=np.float32).tobytes().hex()}
            row["state_hash"]=bytes.fromhex(row["state_hash"])
            restore_window(env,data,row)
            for action in actions[step:step+OFFSET]:
                _,_,success,_,_=env.step(action)
            e=errors(env._get_obs(),np.asarray(row["goal_state"]))
            assert success and max(e)<1e-8
            replay_results.append({"episode":episode,"official":bool(success),"goal_errors":e})
            bank.append(row)
            offset+=len(states)
        data["ep_offset"]=[r["expert_window"]["offset"] for r in bank]
        data["ep_len"]=[r["expert_window"]["length"] for r in bank]
    env.close()
    audit=upstream_audit(list(dict.fromkeys((archive,upstream))),bank,[item[3] for item in chosen])
    for row in bank:
        del row["state_hash"]
    temporary.replace(out/"trajectories.h5")
    save_json(out/"bank.json",bank)
    save_json(out/"bank-statistics.json",{"distributions":distributions(reference,generated[selection],
                       np.asarray([features(row,False) for row in ood])),"audit":audit,
                       "expert_replay":replay_results,"generator_candidates":len(candidates),
                       "generation_seconds":time.perf_counter()-started})
    save_json(out/"bank-lock.json",{"sha256":{name:digest(out/name) for name in
              ("bank.json","bank-statistics.json","trajectories.h5")},
              "seed_base":SEED_BASE,"offset":OFFSET,"selection":"joint model-free reference matching, one window per fresh trajectory",
              "generator":"new seeded noisy reenactments of archived expert routes, with locally jittered reset states",
              "provenance":"DINO-WM describes noisy replay of original human expert demonstrations. The available route templates are archived noisy reenactments.",
              "reference":"https://arxiv.org/html/2411.04983"})


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else _digest(file)


def _digest(file):
    h=hashlib.sha256()
    for block in iter(lambda:file.read(1<<20),b""):
        h.update(block)
    return h.hexdigest()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","out","archive","upstream"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.root,a.out,a.archive,a.upstream)
