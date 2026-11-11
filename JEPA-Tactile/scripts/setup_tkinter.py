"""Build missing Python 3.8 Tk support inside .venv-jai, without changing Python.

Jai's task registry imports tkinter even for headless Xela tasks. Some cluster
Python builds omit its native extension. Build it from matching CPython source.
"""
import hashlib
import importlib
import json
import os
import atexit
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
VERSION = '8.6.12'


def main():
    if sys.version_info[:2] != (3, 8) or sys.prefix == sys.base_prefix:
        raise RuntimeError('Run using .venv-jai/bin/python (Python 3.8), not system Python')
    try:
        importlib.import_module('_tkinter')
        print('Python Tk support is already installed')
        return
    except ModuleNotFoundError:
        pass
    cache = ROOT / '.cache/tk-build'
    cache.mkdir(parents=True, exist_ok=True)
    build = Path(tempfile.mkdtemp(prefix='jepa-tk-build.', dir='/tmp'))
    atexit.register(shutil.rmtree, build, ignore_errors=True)
    prefix = Path(sys.prefix) / '.tk-runtime'
    pyversion = '.'.join(str(x) for x in sys.version_info[:3])
    sources = {
        'tcl': ('https://codeload.github.com/tcltk/tcl/tar.gz/refs/tags/core-8-6-12', 'tcl-core-8-6-12'),
        'tk': ('https://codeload.github.com/tcltk/tk/tar.gz/refs/tags/core-8-6-12', 'tk-core-8-6-12'),
        'cpython': ('https://www.python.org/ftp/python/{0}/Python-{0}.tgz'.format(pyversion), 'Python-' + pyversion),
    }
    digests = {}
    for name, (url, directory) in sources.items():
        archive = cache / (name + '.tar.gz')
        if not archive.exists():
            partial = archive.with_suffix('.partial')
            with urllib.request.urlopen(url, timeout=120) as source, partial.open('wb') as target:
                for block in iter(lambda: source.read(1024 * 1024), b''):
                    target.write(block)
            partial.replace(archive)
        digests[name] = hashlib.sha256(archive.read_bytes()).hexdigest()
        if not (build / directory).exists():
            with tarfile.open(archive) as source:
                members = source.getmembers()
                if name == 'cpython':
                    needed = ('Modules/_tkinter.c', 'Modules/tkappinit.c', 'Modules/tkinter.h', 'Modules/clinic/_tkinter.c.h')
                    members = [m for m in members if any(m.name.endswith('/' + path) for path in needed)]
                for member in members:
                    target = (build / member.name).resolve()
                    if build.resolve() not in target.parents or member.issym() or member.islnk():
                        raise RuntimeError('Unexpected archive path/link: ' + member.name)
                source.extractall(str(build), members=members)
    env = dict(os.environ)
    env['PKG_CONFIG_PATH'] = str(prefix / 'lib/pkgconfig')
    jobs = os.environ.get('MAX_JOBS', '2')
    for name in ('tcl', 'tk'):
        directory = build / sources[name][1] / 'unix'
        command = ['./configure', '--prefix=' + str(prefix), '--enable-shared']
        if name == 'tcl':
            command += ['--enable-threads']
        else:
            command += ['--with-tcl=' + str(prefix / 'lib'), '--disable-xft']
        subprocess.run(command, cwd=directory, env=env, check=True)
        subprocess.run(['make', '-j' + jobs], cwd=directory, env=env, check=True)
        subprocess.run(['make', 'install-binaries', 'install-libraries', 'install-headers'], cwd=directory, env=env, check=True)
    output = Path(sysconfig.get_path('platlib')) / ('_tkinter' + sysconfig.get_config_var('EXT_SUFFIX'))
    modules = build / sources['cpython'][1] / 'Modules'
    command = shlex.split(sysconfig.get_config_var('CC'))
    temporary = output.with_suffix(output.suffix + '.partial')
    command += ['-shared', '-fPIC', '-O2', '-DWITH_APPINIT=1',
                '-I' + sysconfig.get_path('include'), '-I' + str(prefix / 'include'),
                str(modules / '_tkinter.c'), str(modules / 'tkappinit.c'),
                '-L' + str(prefix / 'lib'), '-Wl,-rpath,' + str(prefix / 'lib'),
                '-ltk8.6', '-ltcl8.6', '-o', str(temporary)]
    subprocess.run(command, check=True)
    temporary.replace(output)
    importlib.invalidate_caches()
    tk = importlib.import_module('_tkinter')
    report = dict(python=pyversion, tcl=tk.TCL_VERSION, tk=tk.TK_VERSION,
                  source_release=VERSION, source_sha256=digests,
                  extension=str(output), prefix=str(prefix))
    (ROOT / 'logs').mkdir(exist_ok=True)
    (ROOT / 'logs/jai-tkinter-build.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
