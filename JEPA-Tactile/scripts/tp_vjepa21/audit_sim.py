"""Retrieve the actual articulation ordering and sensor geometry from stock Isaac Sim."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/tactile_gawm"))
from sim import Contact, atomic, launch, sim
from sensors import LINKS


def audit(args):
    env, _ = sim(2, 317602, True, 600)
    assert (env.cfg.sim.dt, env.cfg.decimation, env.max_episode_length) == (1 / 120, 4, 600)
    sensor = Contact(env, {"F6"}, corrected_centroid=True)
    palm_candidates = [i for i, name in enumerate(env.hand.body_names) if "palm" in name.lower()]
    palm = palm_candidates[0] if len(palm_candidates) == 1 else 0
    pos = env.hand.data.body_link_pos_w[:, palm] - env.scene.env_origins
    quat = env.hand.data.body_link_quat_w[:, palm]
    assert (pos - pos[:1]).abs().max() < 1e-5
    assert (quat - quat[:1]).abs().max() < 1e-5
    atomic(args.output, dict(joints=env.hand.joint_names, links=list(LINKS),
                            palm=env.hand.body_names[palm], palm_position=pos[0].tolist(),
                            palm_quaternion_wxyz=quat[0].tolist(),
                            f6_sites_link_m=sensor.site_layouts["F6"].tolist()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    launch(audit, parser.parse_args())
