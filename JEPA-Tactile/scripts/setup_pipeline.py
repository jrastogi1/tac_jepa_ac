"""Fetch/verify the official pinned source; optional local Python dependency setup."""
import argparse,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.learning.upstream import COMMIT,UPSTREAM,verify_upstream
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--install',action='store_true')
p.add_argument('--download-runtime-wheels',action='store_true')
args=p.parse_args()
if not UPSTREAM.exists():
    subprocess.run(['git','clone','https://github.com/facebookresearch/vjepa2.git',str(UPSTREAM)],check=True)
    subprocess.run(['git','-C',str(UPSTREAM),'checkout','--detach',COMMIT],check=True)
print('Verified official source:',verify_upstream())
if args.install:subprocess.run([sys.executable,'-m','pip','install','-r',str(root/'requirements-pipeline.txt')],check=True)
if args.download_runtime_wheels:
    subprocess.run([sys.executable,'-m','pip','download','--no-deps','--dest',str(root/'.cache/pipeline-wheels'),
        '-r',str(root/'requirements-pipeline-runtime.lock.txt')],check=True)
