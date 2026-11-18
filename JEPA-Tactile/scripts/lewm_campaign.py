"""Run a predeclared sequence on one native Gym GPU allocation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['pilot','teachers','students','benchmark','hindsight'])
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--world', type=Path, required=True)
    a = p.parse_args()
    def run(mode, output, *args):
        subprocess.run([sys.executable,'-u','scripts/run_lewm_reorientation.py',mode,
                        '--out',str(a.run/output),*map(str,args)],check=True)
    if a.phase=='hindsight':
        name = 'pose-hindsight'
        run('teacher',name,'--variant','pose','--hindsight-replay',a.run/'replay','--iterations',500)
        def best_validation(policy):
            with (a.run/policy/'evaluations.jsonl').open() as f:
                rows = [row for row in map(json.loads,f) if row['split']=='validation']
            return max((r['macro_success'],-r['error']) for r in rows)
        scores = {v:best_validation(v) for v in ['pose','pose-joints',name]}
        advance = scores[name]>max(scores['pose'],scores['pose-joints'])
        (a.run/'hindsight-decision.json').write_text(json.dumps(dict(
            validation_scores=scores,distill=advance,criterion='exceed both original teachers on macro success, then mean angular error'),indent=2))
        if advance:
            run('student',name+'-dagger','--method','dagger','--teacher',a.run/name/'best.pt',
                '--world',a.world,'--iterations',250)
            run('eval-student',name+'-dagger-heldout','--student',a.run/(name+'-dagger')/'best.pt',
                '--world',a.world,'--split','test')
        run('eval-teacher',name+'-heldout','--teacher',a.run/name/'best.pt','--split','test')
        return
    if a.phase=='teachers':
        subprocess.run([sys.executable,'scripts/audit_lewm_rotation_coverage.py',str(a.run/'replay')],check=True)
    for variant in ('pose','pose-joints'):
        teacher = a.run/variant/'best.pt'
        if a.phase in ('pilot','teachers'):
            run('teacher',variant,'--variant',variant,'--iterations',8 if a.phase=='pilot' else 500)
        if a.phase in ('pilot','students'):
            for method in ('bc','dagger'):
                run('student',variant+'-'+method,'--method',method,'--teacher',teacher,
                    '--world',a.world,'--iterations',8 if a.phase=='pilot' else 250)
    if a.phase=='pilot':
        for mode in ('zero','cem'):
            run(mode, mode,'--world',a.world)
    if a.phase=='benchmark':
        for split in ('validation','test'):
            for mode in ('zero','cem'):
                run(mode,mode+'-'+split,'--world',a.world,'--split',split)
        for variant in ('pose','pose-joints'):
            run('eval-teacher',variant+'-test','--teacher',a.run/variant/'best.pt','--split','test')
            for method in ('bc','dagger'):
                name = variant+'-'+method
                run('eval-student',name+'-test','--student',a.run/name/'best.pt','--world',a.world,'--split','test')

        subprocess.run([sys.executable,'scripts/report_lewm_campaign.py',str(a.run)],check=True)


if __name__=='__main__':
    main()
