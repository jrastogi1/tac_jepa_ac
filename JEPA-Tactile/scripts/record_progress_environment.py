"""Record the actual container/GPU runtime without starting a new simulator scene."""
import sys,json,platform,socket
from importlib.metadata import version
from pathlib import Path
import numpy,scipy,torch
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run;torch.set_num_threads(2)
report=dict(timestamp_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,torch=torch.__version__,numpy=numpy.__version__,scipy=scipy.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),host=socket.gethostname(),platform=platform.platform(),threads=torch.get_num_threads(),tf32_matmul=torch.backends.cuda.matmul.allow_tf32,cudnn_deterministic=torch.backends.cudnn.deterministic,simulator='Isaac Gym TacSL',isaacgym_version=version('isaacgym'),requirements_source='../requirements.txt',native_simulator_test='logs/jai-simulator-smoke.json',environment=json.loads((ROOT/'configs/reorientation-v1.json').read_text()))
(progress_run(ROOT)/'environment.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
