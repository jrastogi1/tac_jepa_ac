"""Size a full production allocation from measured throughput and submit the benchmark."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess


def main(args):
    data = json.loads((args.throughput/'complete.json').read_text())
    rows = [json.loads(r) for r in (args.throughput/'training.jsonl').read_text().splitlines()]
    assert rows[-1]['updates'] == data['completed'] and data['decisions'] == data['completed']*131072
    validations = [Path('runs')/d/'complete.json' for d in
                   ('precision-stock-physical-smoke','precision-stock-smoke-v3','precision-stock-resume-smoke-v3')]
    assert all(p.is_file() for p in validations) and (Path('runs/precision-stock-eval-smoke-v3/evaluation.json')).is_file()
    assert any(json.loads(p.read_text()).get('task_unit_tests_passed') for p in validations[1:])
    config = json.loads((args.throughput/'manifest.json').read_text())
    assert config['environments']==8192 and config['production_updates']==20000
    assert config['curriculum'][-1][0]==7500 and config['seed']==2501
    seconds = statistics.mean(r['update_seconds'] for r in rows[2:])
    hours = math.ceil(seconds*20000*1.25/3600+.25)
    if hours > 72:
        raise ValueError('Measured runtime exceeds the default QoS wall limit; resume with verified segments')
    root = args.root
    output = root/'segment-20000'
    root.mkdir(parents=True,exist_ok=False)
    command = ['sbatch','--parsable',f'--time={hours}:00:00','scripts/precision_stock_ppo/train.sbatch',
               '--watch',str(output),'--output',str(output),'--end-update','20000','--num-envs','8192','--seed','2501']
    for name in ('env.yaml','ppo.yaml'):
        shutil.copyfile(args.throughput/name, root/name)
    manifest = dict(configuration=config,throughput_source=str(args.throughput),update_seconds=seconds,decisions_per_second=131072/seconds,
                    pure_training_hours=seconds*20000/3600,wall_hours=hours,
                    peak_smoke_gpu_bytes=data['peak_gpu_bytes'],command=shlex.join(command),jobs={})

    def submit(name, cmd):
        manifest['jobs'][name] = subprocess.check_output(cmd,text=True).strip().split(';')[0]
        (root/'submission.json').write_text(json.dumps(manifest,indent=2)+'\n')
        print(name,manifest['jobs'][name],flush=True)
        return manifest['jobs'][name]

    (root/'submission.json').write_text(json.dumps(manifest,indent=2)+'\n')
    training = submit('training',command)
    checkpoint = output/'checkpoints/update-20000.pt'
    for name, protocol, ticks, criterion, repeats in (
        ('native','native',300,'stock',16),('fixed','fixed',298,'stock',16),
        ('dense','dense',298,'stock',16),('dense-20s','dense',600,'stock',16),
        ('dense-project','dense',298,'project',16),('dense-project-20s','dense',600,'project',16),
        ('so3','so3',298,'stock',64),('so3-20s','so3',600,'stock',64)):
        submit(name,['sbatch','--parsable','--time=00:40:00','--kill-on-invalid-dep=yes',f'--dependency=afterok:{training}',
                     'scripts/precision_stock_ppo/evaluate.sbatch','--plot-root',str(root),
                     '--checkpoint',str(checkpoint),'--protocol',protocol,'--max-ticks',str(ticks),
                     '--drop-criterion',criterion,'--repeats',str(repeats),
                     '--seed','2502' if protocol in ('native','fixed') else '3502','--output',str(root/f'eval-{name}-20000')])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs')/f'precision-stock-production-{datetime.now():%Y%m%d-%H%M%S}')
    p.add_argument('--throughput',type=Path,default=Path('runs/precision-stock-throughput-v2'))
    main(p.parse_args())
