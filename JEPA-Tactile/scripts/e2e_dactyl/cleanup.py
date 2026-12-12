"""Retire only the two completed frozen-control PPO checkpoint sets."""
import argparse
import os
from pathlib import Path
import re
import subprocess

import torch

from scripts.progressive_masking_lewm.offline import atomic,read,sha

SCRATCH=Path("/fs/nexus-scratch/shane10j")
OLD=SCRATCH/"full-vision-representation-control"
SOURCE=SCRATCH/"multimodal-representation-qualification"
PROTECTED=Path("runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt")
DIGEST="7c34e7085a774bff92328e8074d0672d5ff6d7ca7e207a83930cd4854f44aff9"
ARMS=("S0_PPO_SINGLE","J1_PPO_DDP2")


def main(out):
    torch.set_num_threads(2)
    assert sha(PROTECTED)==DIGEST
    pretrained={}
    for arm in ("S0","J1"):
        path=SOURCE/arm/"step-05000.pt"
        state=torch.load(path,map_location="cpu",weights_only=True)
        assert state["step"]==5000 and state["model"] and state["physical"]
        if arm=="J1":
            assert state["ema"] and state["predictor"]
        pretrained[str(path)]=sha(path)
    known={int(line.split()[-1]) for line in (OLD/"jobs.txt").read_text().splitlines()
           if line.split()[-1].isdigit()}
    queue=subprocess.check_output(["squeue","-u","shane10j","-h","-o","%A|%j|%Z"],text=True)
    for line in queue.splitlines():
        jid,name,workdir=line.split("|",2)
        assert int(jid.split("_")[0]) not in known and str(OLD) not in workdir and not name.startswith("fv-"),line
    selected=[]
    for arm in ARMS:
        root=OLD/arm/"checkpoints"
        assert root.resolve()==root and read(OLD/arm/"stage-160-trained.json")["update"]==160
        for p in sorted(root.iterdir()):
            assert p.resolve()==p and not p.is_symlink()
            stat=p.stat()
            assert p.is_file() and stat.st_nlink==1 and p.resolve()!=PROTECTED.resolve()
            if re.fullmatch(r"update-\d{4}\.pt",p.name):
                state=torch.load(p,weights_only=True,map_location="cpu")
                assert state["update"]==int(p.stem.split("-")[1]) and state["update"]<=160
                assert state["policy"] and state["optimizer"] and state["encoder_sha"]
            else:
                assert p.name in ("latest.txt","latest.pending"),p
            selected.append(dict(path=str(p),bytes=stat.st_size,allocated=stat.st_blocks*512,
                                 inode=stat.st_ino,sha256=sha(p)))
    before=os.statvfs(out)
    journal=dict(protected_checkpoint=str(PROTECTED.resolve()),protected_sha256=DIGEST,
                 independently_verified_encoders=pretrained,inventory=selected,deleted=[],
                 disk_available_before=before.f_bavail*before.f_frsize)
    atomic(out/"cleanup.json",journal)
    for row in selected:
        p=Path(row["path"])
        info=p.lstat()
        assert info.st_ino==row["inode"] and info.st_nlink==1 and not p.is_symlink()
        p.unlink()
        journal["deleted"].append(row["path"])
        atomic(out/"cleanup.json",journal)
    assert sha(PROTECTED)==DIGEST and all(sha(Path(p))==s for p,s in pretrained.items())
    after=os.statvfs(out)
    journal.update(recovered_allocated_bytes=sum(x["allocated"] for x in selected),
                   removed_logical_bytes=sum(x["bytes"] for x in selected),
                   disk_available_after=after.f_bavail*after.f_frsize,complete=True)
    atomic(out/"cleanup.json",journal)
    print(f"Deleted {len(selected)} files, removed {journal['removed_logical_bytes']} logical bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    main(p.parse_args().out)
