"""Fetch/verify the official pinned source; optional local Python dependency setup."""
import argparse,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from jepa_tactile.learning.upstream import COMMIT,UPSTREAM,verify_upstream
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--install',action='store_true')
p.add_argument('--download-runtime-wheels',action='store_true')
p.add_argument('--isaacgym',type=Path,help='Path to the downloaded TacSL package isaacgym/python directory; install without changing shared pins')
args=p.parse_args()
# Fail before fetching or installing if profiles drift from Jai's root freeze.
subprocess.run([sys.executable,str(root/'scripts/jai_runtime.py'),'--link-sources'],check=True)
if (args.install or args.isaacgym or args.download_runtime_wheels) and sys.version_info[:2]!=(3,8):
    p.error('Jai runtime requires Python 3.8; use a new environment, not the legacy Python 3.11 environment')
if not UPSTREAM.exists():
    subprocess.run(['git','clone','https://github.com/facebookresearch/vjepa2.git',str(UPSTREAM)],check=True)
    subprocess.run(['git','-C',str(UPSTREAM),'checkout','--detach',COMMIT],check=True)
print('Verified official source:',verify_upstream())
if args.install:
    subprocess.run([sys.executable,'-m','pip','install','-r',str(root/'requirements-jai.txt')],check=True)
if args.isaacgym:
    source=args.isaacgym.resolve()
    if not (source/'isaacgym/_bindings/linux-x86_64/gym_38.so').is_file():
        p.error('--isaacgym must point to the TacSL package isaacgym/python directory with gym_38.so')
    subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','-e',str(source)],check=True)
if args.download_runtime_wheels:
    subprocess.run([sys.executable,'-m','pip','download','--no-deps','--dest',str(root/'.cache/pipeline-wheels'),
        '-r',str(root/'requirements-pipeline-runtime.lock.txt')],check=True)
