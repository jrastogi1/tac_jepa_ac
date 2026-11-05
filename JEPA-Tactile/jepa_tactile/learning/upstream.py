"""Direct imports from the unmodified, commit-pinned official V-JEPA 2 tree."""
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
UPSTREAM=ROOT/'external/vjepa2'
COMMIT='204698b45b3712590f06245fbfba32d3be539812'


def verify_upstream():
    if not (UPSTREAM/'.git').exists():
        raise RuntimeError('Run scripts/setup_pipeline.py to fetch the pinned official V-JEPA 2 code')
    # The simulator container intentionally has no git executable. Read its
    # standard metadata and verify source bytes rather than requiring git there.
    gitdir=UPSTREAM/'.git'
    if gitdir.is_file():gitdir=(UPSTREAM/gitdir.read_text().strip().split(': ',1)[1]).resolve()
    revision=(gitdir/'HEAD').read_text().strip()
    if revision.startswith('ref: '):
        ref=revision[5:];path=gitdir/ref
        if path.exists():revision=path.read_text().strip()
        else:
            refs={line.split()[1]:line.split()[0]for line in (gitdir/'packed-refs').read_text().splitlines()
                  if line and not line.startswith(('#','^'))}
            revision=refs[ref]
    if revision!=COMMIT:raise RuntimeError(f'Expected official V-JEPA 2 commit {COMMIT}, found {revision}')
    manifest=ROOT/'configs/pipeline-provenance.json'
    if manifest.exists():
        for name,expected in json.loads(manifest.read_text())['upstream_sha256'].items():
            if hashlib.sha256((UPSTREAM/name).read_bytes()).hexdigest()!=expected:
                raise RuntimeError(f'Official source modified: {name}')
    return revision


def activate():
    verify_upstream()
    if str(UPSTREAM) not in sys.path:sys.path.insert(0,str(UPSTREAM))
    loaded=sys.modules.get('src')
    paths=list(getattr(loaded,'__path__',[]))if loaded is not None else[]
    if loaded is not None and paths!=[str(UPSTREAM/'src')]:
        raise RuntimeError('Another package named src conflicts with the official V-JEPA 2 imports')


def ac_predictor(**kwargs):
    activate()
    from src.models.ac_predictor import vit_ac_predictor
    return vit_ac_predictor(**kwargs)


def cosine_schedule(*args,**kwargs):
    activate()
    from src.utils.schedulers import WarmupCosineSchedule
    return WarmupCosineSchedule(*args,**kwargs)
