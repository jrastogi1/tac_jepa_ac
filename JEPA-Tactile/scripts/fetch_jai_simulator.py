"""Download and extract the checksum-pinned ManiFeel Isaac Gym TacSL build."""
import hashlib
import json
from pathlib import Path
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT.parent
spec = json.loads((ROOT / 'configs/dependencies.json').read_text())['target_runtime']['tacsl_archive']
archive = DESTINATION / 'IsaacGym_Preview_TacSL_Package.tar.gz'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


if not archive.exists():
    partial = archive.with_suffix('.gz.partial')
    with urllib.request.urlopen(spec['url'], timeout=120) as source, partial.open('wb') as target:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            target.write(block)
    if digest(partial) != spec['sha256']:
        raise RuntimeError('TacSL download checksum mismatch: ' + str(partial))
    partial.replace(archive)
if digest(archive) != spec['sha256']:
    raise RuntimeError('Existing TacSL archive checksum mismatch: ' + str(archive))

package = DESTINATION / 'IsaacGym_Preview_TacSL_Package'
if package.exists():
    print('Verified archive; existing package preserved:', package)
else:
    # Python 3.8 lacks tarfile's newer data filter. Validate containment for all
    # files and link targets; this archive legitimately contains local .so links.
    base = DESTINATION.resolve()
    with tarfile.open(archive) as source:
        for member in source.getmembers():
            target = (base / member.name).resolve()
            if base not in target.parents or member.name.split('/')[0] != package.name:
                raise RuntimeError('Unsafe archive path: ' + member.name)
            if member.ischr() or member.isblk() or member.isfifo():
                raise RuntimeError('Unexpected special file: ' + member.name)
            if member.issym() or member.islnk():
                link = ((target.parent if member.issym() else base) / member.linkname).resolve()
                if base not in link.parents:
                    raise RuntimeError('Unsafe archive link: ' + member.name)
        source.extractall(str(base))
    print('Extracted verified TacSL package:', package)
