"""Byte-exact contiguous replay RGB store shared through the OS page cache."""
import argparse
from pathlib import Path
import time
import h5py
import numpy as np
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest


def build(replay, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest=replay/"validation.json"
    ids=read(manifest)["episodes"]["train"][:500]
    offsets={}
    cursor=0
    for ep in ids:
        with h5py.File(replay/f"episode-{ep}.h5") as f:
            pixels=f["sensory/pixels"]
            assert pixels.dtype==np.uint8 and pixels.shape[1:]==(224,224,3)
            offsets[str(ep)]=[cursor,cursor+len(pixels)]
            cursor+=len(pixels)
    started=time.perf_counter()
    temp=output/"frames.part.npy"
    frames=np.lib.format.open_memmap(temp,mode="w+",dtype=np.uint8,shape=(cursor,224,224,3))
    for ep in ids:
        first,last=offsets[str(ep)]
        with h5py.File(replay/f"episode-{ep}.h5") as f:
            pixels=f["sensory/pixels"]
            pixels.read_direct(frames,np.s_[:],np.s_[first:last])
            for i in (0,len(pixels)//2,len(pixels)-1):
                np.testing.assert_array_equal(frames[first+i],pixels[i])
    frames.flush()
    del frames
    temp.replace(output/"frames.npy")
    save_json(output/"manifest.json",{"offsets":offsets,"replay_sha256":digest(manifest),
              "frames":cursor,"bytes":cursor*224*224*3,"seconds":time.perf_counter()-started,
              "verification":"First, middle and final frame byte equality for every episode"})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("replay",type=Path)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    build(a.replay,a.output)
