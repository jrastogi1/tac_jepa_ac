"""Pinned source checkpoints and shared Allegro runtime for the motion study."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/tactile_tracking_followup'))
from shared import FrozenTeacher, O2, PRIOR, TEACHER, angle, atomic, launch, multiply, physical_action, quat_conj, relative_goal, sim

RUN=Path('runs/tactile-motion-tracking-and-control')
SOURCE=Path('runs/tactile-tracking-followup')
R87=SOURCE/'relative-encoding/quat/step-000191.pt'
STUDENTS={s:SOURCE/'continuous'/f'student-{s}'/'iter-00382.pt' for s in ('F0','F1','F6')}
