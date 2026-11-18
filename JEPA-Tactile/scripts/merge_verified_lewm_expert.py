"""Append published shards from independent collectors to one verified manifest."""
import argparse
import json
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('workers',nargs='+',type=Path)
    args = p.parse_args()
    path = args.root/'manifest.json'
    manifest = json.loads(path.read_text())
    source_names = [str(worker) for worker in args.workers]
    assert len(set(source_names))==len(source_names) and all(
        not worker.is_absolute() and '..' not in worker.parts and worker.parts for worker in args.workers)
    if 'parallel_workers' in manifest:
        assert manifest['parallel_workers']==source_names
    else:
        manifest['parallel_workers'] = source_names
        manifest['initial_totals'] = {k:manifest[k] for k in (
            'accepted','attempted','replayed','branch_successes','angle_counts')}
    base = manifest['initial_totals']
    known = {entry['path'] for entry in manifest['entries']}
    while not manifest['complete']:
        workers = []
        for worker in args.workers:
            source = args.root/worker/'manifest.json'
            if not source.exists():
                continue
            shard = json.loads(source.read_text())
            for key in ('bank_sha256','actions','hold','decisions','angle_edges_deg'):
                assert shard[key]==manifest[key]
            assert shard['accepted']==sum(e['episodes'] for e in shard['entries'])
            workers.append(shard)
            for entry in shard['entries']:
                name = str(worker/entry['path'])
                if name not in known:
                    assert entry['verified'] and (args.root/name).is_file()
                    manifest['entries'].append(dict(entry,path=name))
                    known.add(name)
        for key in ('accepted','attempted','replayed','branch_successes'):
            manifest[key] = base[key]+sum(w[key] for w in workers)
        manifest['angle_counts'] = [base['angle_counts'][i]+sum(w['angle_counts'][i] for w in workers)
                                    for i in range(len(base['angle_counts']))]
        assert manifest['accepted']==sum(e['episodes'] for e in manifest['entries'])
        assert manifest['accepted']<=manifest['target']
        workers_done = len(workers)==len(source_names) and all(w['complete'] for w in workers)
        if workers_done:
            assert manifest['accepted']==manifest['target']
        manifest['complete'] = workers_done
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest,indent=2)+'\n')
        temporary.replace(path)
        print(json.dumps({k:manifest[k] for k in ('accepted','target','angle_counts','complete')}),flush=True)
        if not workers_done:
            time.sleep(30.)


if __name__=='__main__':
    main()
