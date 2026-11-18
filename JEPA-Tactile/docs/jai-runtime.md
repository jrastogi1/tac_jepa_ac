# Jai runtime alignment

The repository root `requirements.txt` is the authority for shared package
versions. JEPA no longer independently selects newer torch, NumPy, Gymnasium,
Lightning, timm, Hugging Face Hub, or simulator runtime dependencies.

The target is Python 3.8, torch 2.4.1, torchvision 0.19.1, NumPy 1.23.3,
SciPy 1.10.1, gym 0.23.1, Gymnasium 0.29.1, and warp-lang 0.10.1.
The simulator is Jai's Isaac Gym 1.0rc4 TacSL build. Isaac Sim and Isaac Lab
are different APIs and are not substitutes for that build.

## Install the Python dependencies

Initialize the pinned submodules from the repository root:

```bash
git submodule update --init
```

Then start in `JEPA-Tactile`, inside the full checkout of `tac_jepa_ac`:

```bash
python3.8 -m venv .venv-jai
.venv-jai/bin/python -m pip install pip==25.0.1 wheel==0.45.1
.venv-jai/bin/python -m pip install -r requirements-jai.txt
.venv-jai/bin/python scripts/fetch_jai_simulator.py
.venv-jai/bin/python scripts/setup_pipeline.py --isaacgym ../IsaacGym_Preview_TacSL_Package/isaacgym/python
.venv-jai/bin/python -m pip install --no-deps --no-build-isolation -e ../manifeel-isaacgymenvs -e ../manifeel -e ../diffusion_policy
.venv-jai/bin/python -m pip check
.venv-jai/bin/python scripts/jai_runtime.py --check-env --check-sources
```

Jai's task registry also imports `tkinter` for unrelated tasks during headless
Xela startup. If this Python build omits `_tkinter`, add the genuine extension
without changing Python or any frozen package version:

```bash
.venv-jai/bin/python scripts/setup_tkinter.py
bash scripts/jai_python.sh -c 'from tkinter import W; print(W)'
```

The helper builds Tcl/Tk 8.6.12 and the extension from the matching CPython
release into `.venv-jai/.tk-runtime`, records source hashes, and uses local
temporary storage for compilation. It requires a C compiler and X11 development
headers. These are interpreter/system capabilities absent from the pip freeze.
Installed files stay in `.venv-jai`.

Do not install into the existing Python 3.11 `.venv` or the Isaac Sim container.
The new environment is separate. All former `requirements-encoder*`,
`requirements-pipeline*`, and `requirements-sim-runtime*` filenames are aliases
of `requirements-jai.txt`; the `.lock.txt` aliases no longer represent separate
environment freezes.

Run CPU scripts with `bash scripts/jai_python.sh scripts/SCRIPT.py`. On an
allocated GPU, run `bash scripts/sim_python.sh scripts/smoke_jai_simulator.py`.
The native launcher stages the checksum-verified TacSL package on node-local
storage to avoid Carb plugin-discovery crashes on NFS, adds Python 3.8's
shared-library directory and the environment's Ninja executable to `PATH`, and
excludes inherited Python/user site paths that could inject the old runtime.
`sim_python.sh` and `render_python.sh` both use this
same runtime. They no longer launch Isaac Sim containers. Unported Isaac Lab
scripts remain incompatible; this launcher does not emulate Isaac Lab APIs.

`constraints-jai.txt` contains the exact PyPI pins from the root freeze,
including transitive dependencies. The root file also contains ROS packages
and editable paths belonging to Jai's machine. Those are deliberately not
passed to pip as portable requirements. This profile installs the dependencies
used by JEPA; it does not recreate Jai's ROS installation.

Three JEPA dependencies absent from the root freeze are explicitly pinned:
`usd-core==24.11`, `h5py==3.11.0`, and `imageio-ffmpeg==0.5.1`. These provide
offline asset inspection, data IO, and video encoding under Python 3.8. They
do not override any version in Jai's file.

After an intentional update to the root freeze, regenerate and check:

```bash
python3.8 scripts/jai_runtime.py --write
python3.8 scripts/jai_runtime.py
```

`--check-env` checks the installed versions and Python interpreter. Without it,
the command checks the requirement files only. Neither mode claims that a
simulator or task has run successfully.

## Simulator migration remains incomplete

The merged source still contains Isaac Lab environments for grasp, door, valve,
and fixed-wrist reorientation, and scripts that start `isaacsim.SimulationApp`.
Installing the older package versions cannot make those APIs run in Isaac Gym.
The native physics backend, asset loading, contact filtering, per-taxel TacSL
queries, and startup/shutdown must be ported and tested together.

The private `manifeel`, `manifeel-isaacgymenvs`, and `tactile` submodules must be
available, along with the actual `IsaacGym_Preview_TacSL_Package`. Stock Isaac
Gym does not establish TacSL compatibility. ManiFeel's installation instructions
identify the custom binary package:
https://github.com/purdue-mars/manifeel#1-installation

The root freeze pins `manifeel-isaacgymenvs` to
`c2c34de5e21e83e169dc5bcf0cdb6390d0b1bce5`. The merge branch's gitlink now
matches that revision rather than `75b3a4275f5a620d8f91d0e8304bb8242ac83ef9`.
The Xela encoder now imports Jai's `tactile` fork at the existing submodule pin
`7879f994245d092360fbf1ec770f2562ec12eab1`, including its Python 3.8 annotation
fixes. Its hardware URDF and Xacro match the recorded SHA-256 values. The
released checkpoint, normalization, and strict state-dict loading are retained.

Run Jai's task scripts through the explicit project registration wrapper:

```bash
# On an allocated GPU, from JEPA-Tactile:
bash scripts/sim_python.sh scripts/run_jai_task.py \
  ../manifeel-isaacgymenvs/smoke_test_xela.py --num_envs 2 --steps 120
```

The pinned robot URDF has negative inertia eigenvalues in `index_link_2`,
`index_link_3`, and the corresponding middle/ring finger links. PhysX rejects
those tensors even though the original smoke test returns success. The project
task subclass enables Gym's supported `override_inertia` option specifically
when loading `kuka_allegro_xela.urdf`. Gym computes the robot's inertias from
collision geometry and the specified body masses. This is a geometry-based
physics assumption, and changes the prior inertia model. The source checkout,
URDF bytes, other assets, and package versions remain intact. The wrapper is
required for the corrected task registration; running the dependency's script
directly uses its original loading behavior.

`configs/dependencies.json` retains the old simulator provenance in
`legacy_isaaclab_runtime`. Historical experiment reports remain historical;
CPU learning checks cannot certify new simulator behavior or task success.

## Verification on this machine

The package/source audit and `pip check` pass. Twelve CPU checks cover geometry,
encoder loading, replay/training/MPC, recurrent BC, PPO, temporal learning,
checkpoint resume, and causality. The recreated native runtime completed 240
GPU physics steps with real collision, nonzero custom pairwise contacts, and
Gym/PyTorch GPU tensor interoperability on an RTX 3070. See
[`jai-runtime-validation.json`](jai-runtime-validation.json) for exact versions,
source pins, test scope, and the status of Jai's native Xela task test.

A native fixed-wrist reorientation adapter now supports frozen PPO+JEPA
evaluation. Its held-out success was 5/132 (3.8%); matched validation was
13/128 (10.2%), versus the recorded Isaac Lab 92/128 (71.9%). See
[the evaluation report](ppo-jepa-isaacgym-evaluation.md) for protocol, checks,
and asset-port limitations. The broader Isaac Lab training, grasp, door, valve,
and rendering pipelines remain unported.

The complete seed-1 PPO+JEPA lineage now has native data-generation, encoder
pretraining, imitation warm-start and anchored-PPO launchers. See
[complete native reproduction](gym-equivalent-reproduction.md) for the recipe,
corrected hand collision settings, verified grasp gate and scheduled stages.
Scheduled stages do not establish completed training or recovered success.
