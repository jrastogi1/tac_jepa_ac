"""Write and optionally submit a bounded, dependency-ordered BC/DAgger workflow."""
import argparse,json,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',required=True)
    p.add_argument('--config',type=Path,default=ROOT/'configs/full-demonstrations-mounted-pilot.json')
    p.add_argument('--submit',action='store_true')
    a=p.parse_args()
    if not a.name.replace('-','').replace('_','').isalnum():p.error('Use a simple experiment name')
    directory=ROOT/'runs'/a.name/'workflow';directory.mkdir(parents=True,exist_ok=False)
    data=Path('data')/a.name;run=Path('runs')/a.name
    stages=[];train=[];validation=[];dagger=[];evaluation=[]
    def command(args):return shlex.join([str(x) for x in args])
    def collect(out,attempts,target,seed,split='train',policy=None,beta=1.):
        args=['bash','scripts/sim_python.sh','scripts/collect_full_demonstrations.py',
              '--output',out,'--attempts',attempts,'--target',target,'--steps',900,
              '--max-recoveries',3,'--seed',seed,'--split',split,'--config',a.config]
        if policy:args+=['--policy',policy,'--beta',beta]
        return command(args)
    def stage(name,body,dependencies=(),gpu=True,hours=3):
        script=directory/(name+'.sbatch')
        lines=['#!/usr/bin/env bash',f'#SBATCH --job-name=fbc-{name}',
               '#SBATCH --partition=tron','#SBATCH --account=nexus','#SBATCH --qos=default',
               '#SBATCH --cpus-per-task=4','#SBATCH --mem=24G',f'#SBATCH --time={hours:02d}:00:00',
               f'#SBATCH --output=logs/{a.name}-{name}-%j.log']
        if gpu:lines.append('#SBATCH --gres=gpu:1')
        lines+=['set -euo pipefail',f'cd {shlex.quote(str(ROOT))}',body]
        script.write_text('\n'.join(lines)+'\n')
        stages.append(dict(name=name,path=str(script),dependencies=list(dependencies),gpu=gpu,hours=hours))
        return name
    # Four independent teacher workers target 40 training trajectories; two
    # independent validation workers target ten more, with disjoint seeds.
    for i in range(4):
        out=data/f'train-{i}';train.append(out)
        stage(f'train-data-{i}',collect(out,15,10,42000+100*i))
    for i in range(2):
        out=data/f'validation-{i}';validation.append(out)
        stage(f'validation-data-{i}',collect(out,8,5,52000+100*i,split='validation'))
    sources=train+validation
    data_dependencies=[s['name'] for s in stages]
    train_command=lambda output,paths,initial=None:command([
        '.venv-jai/bin/python','scripts/train_recurrent_bc.py','--data',*paths,'--output',output,
        '--epochs',300,'--updates',32,*(['--init-checkpoint',initial] if initial else [])])
    gate=command(['.venv-jai/bin/python','scripts/audit_full_demonstrations.py','--data',*sources,
                  '--min-train',20,'--min-validation',4,'--output',run/'dataset-audit.json'])
    stage('bc',gate+'\n'+train_command(run/'bc',sources),data_dependencies,gpu=False,hours=1)
    previous='bc';checkpoint=run/'bc/bc.pt'
    for round_index in range(3):
        label='bc' if round_index==0 else f'dagger-{round_index}'
        # Identical held-out seeds across model versions, never used by training.
        for i in range(2):
            out=data/f'eval-{label}-{i}';evaluation.append(out)
            stage(f'eval-{label}-{i}',collect(out,3,3,62000+100*i,'test',checkpoint,0.),[previous])
        if round_index==2:break
        new_round=round_index+1;beta=.9 if new_round==1 else .7;workers=[]
        for i in range(2):
            primary=data/f'dagger-{new_round}-{i}'/'primary';retry=data/f'dagger-{new_round}-{i}'/'retry'
            dagger.extend([primary,retry])
            body=collect(primary,7,5,72000+1000*new_round+100*i,policy=checkpoint,beta=beta)
            # If mixed rollouts do not produce corrections that lead to success,
            # retry with more teacher execution; retain both sets for auditing.
            check=command(['.venv-jai/bin/python','-c',
                'import json,sys;sys.exit(0 if json.load(open(sys.argv[1]))["accepted"]<2 else 1)',primary/'results.json'])
            body+='\nif '+check+'; then\n  '+collect(retry,7,5,82000+1000*new_round+100*i,policy=checkpoint,beta=.95)+'\nfi'
            workers.append(stage(f'dagger-data-{new_round}-{i}',body,[previous]))
        previous=f'dagger-{new_round}';output=run/previous
        gate=command(['.venv-jai/bin/python','scripts/audit_full_demonstrations.py','--data',*dagger[-4:],
                      '--min-train',1,'--min-validation',0,'--output',run/f'{previous}-corrections-audit.json'])
        # Audit is outside the training output directory, which the trainer
        # deliberately creates exclusively to prevent accidental overwrites.
        stage(previous,gate+'\n'+train_command(output,sources+dagger,checkpoint),workers,gpu=False,hours=1)
        checkpoint=output/'bc.pt'
    final_dependencies=[s['name'] for s in stages if s['name'].startswith('eval-')]
    stage('report',command(['.venv-jai/bin/python','scripts/summarize_full_bc_workflow.py','--experiment',run,
                            '--data',data]),final_dependencies,gpu=False,hours=1)
    plan=dict(experiment=a.name,config=str(a.config),target_training_episodes=40,target_validation_episodes=10,
              max_simultaneous_collection_workers=6,stages=stages)
    (directory/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    if not a.submit:
        print(json.dumps(dict(plan=str(directory/'plan.json'),submitted=False)));return
    job_ids={}
    for s in stages:
        args=['sbatch','--parsable']
        if s['dependencies']:args+=['--dependency=afterok:'+':'.join(job_ids[x] for x in s['dependencies'])]
        args.append(s['path'])
        job_ids[s['name']]=subprocess.check_output(args,text=True,cwd=ROOT).strip().split(';')[0]
        (directory/'jobs.json').write_text(json.dumps(job_ids,indent=2)+'\n')
    print(json.dumps(dict(plan=str(directory/'plan.json'),jobs=job_ids),indent=2))


if __name__=='__main__':main()
