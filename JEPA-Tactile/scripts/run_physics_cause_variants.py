"""Run isolated, frozen mass-model and adjacent-collision alternatives."""
import subprocess
import sys
from pathlib import Path
project=Path(__file__).resolve().parents[1]
root=project/'runs/physics-cause-audit-v1'
for name,options in [('mechanics-baseline',[]),
                     ('resolved-mass',['--asset','assets/generated/physics-cause-audit/resolved-mass/allegro.urdf']),
                     ('body-frame-inertia',['--asset','assets/generated/physics-cause-audit/body-frame-inertia/allegro.urdf']),
                     ('exclude-adjacent',['--exclude-adjacent'])]:
    subprocess.run([sys.executable,str(project/'scripts/audit_reorientation_physics.py'),
        '--backend','gym','--project',str(project),'--audit-root',str(root),
        '--output',str(root/name),'--modes','properties','policies',*options],cwd=project,check=True)
