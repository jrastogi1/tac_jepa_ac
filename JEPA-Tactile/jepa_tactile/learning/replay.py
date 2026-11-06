"""NEW causal episode format, replay and episode-level held-out split."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

FIELDS={'history','proprio','actions','contact','terminated','truncated','bounds','metadata'}


def validate_episode(e):
    if set(e)!=FIELDS:raise ValueError(f'Episode fields differ: {set(e)^FIELDS}')
    n=len(e['actions'])
    shapes={'history':(n+1,10,368,3),'proprio':(n+1,69),'actions':(n,22),
        'contact':(n+1,),'terminated':(n,),'truncated':(n,),'bounds':(22,2)}
    for key,shape in shapes.items():
        if e[key].shape!=shape or not np.isfinite(e[key]).all():raise ValueError(f'Invalid episode {key}: expected {shape}')
    if n<1 or (np.abs(e['actions'])>1.00001).any():raise ValueError('Invalid normalized actions')
    if (e['bounds'][:,1]<=e['bounds'][:,0]).any():raise ValueError('Invalid joint bounds')
    if ((e['terminated']|e['truncated'])[:-1]).any():raise ValueError('Episode crosses a terminal/reset boundary')
    meta=e['metadata']
    if meta['schema']!='tactile-episode-v1' or meta['domain']not in ('force','magnetic'):
        raise ValueError('Unsupported schema/domain')
    if meta['action_mode']!='position' or meta['control_hz']!=10:raise ValueError('Pipeline requires 10 Hz absolute joint-position actions')
    if ((e['contact']<0)|(e['contact']>1)).any():raise ValueError('Contact labels must lie in [0,1]')
    return e


def save_episode(path,e):
    validate_episode(e);path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    arrays={**e,'metadata':np.array(json.dumps(e['metadata']))}
    np.savez_compressed(path,**arrays)


def load_episode(path):
    with np.load(path,allow_pickle=False) as data:
        e={k:data[k].copy()for k in data.files}
    e['metadata']=json.loads(str(e['metadata']))
    e['terminated']=e['terminated'].astype(bool);e['truncated']=e['truncated'].astype(bool)
    return validate_episode(e)


def split_name(episode_id,validation_fraction=.2):
    value=int(hashlib.sha256(episode_id.encode()).hexdigest()[:8],16)/2**32
    return 'validation' if value<validation_fraction else 'train'


class Replay:
    def __init__(self,max_episodes=100,seed=0):
        self.episodes=[];self.max_episodes=max_episodes;self.rng=np.random.default_rng(seed)
    def add(self,e):
        validate_episode(e)
        self.episodes=[old for old in self.episodes if old['metadata']['episode_id']!=e['metadata']['episode_id']]
        self.episodes.append(e)
        self.episodes=self.episodes[-self.max_episodes:]
    def load(self,directory,split='train'):
        paths=sorted(Path(directory).glob('*.npz'))
        # Randomize deterministically before FIFO capping, so alphabetical task
        # names cannot cause a large offline replay to retain only one task.
        for i in self.rng.permutation(len(paths)):
            path=paths[int(i)]
            e=load_episode(path)
            if split=='all' or split_name(e['metadata'].get('split_group',e['metadata']['episode_id']))==split:self.add(e)
        if not self.episodes:raise ValueError(f'No {split} episodes in {directory}')
        return self
    def sample(self,batch_size,horizon,device='cpu'):
        eligible=[e for e in self.episodes if len(e['actions'])>=horizon]
        if not eligible:raise ValueError(f'No episodes with {horizon} consecutive transitions')
        domains={e['metadata']['domain']for e in eligible}
        if len(domains)!=1:raise ValueError('Do not mix force and magnetic domains in a replay batch')
        rows=[]
        for _ in range(batch_size):
            e=eligible[int(self.rng.integers(len(eligible)))];i=int(self.rng.integers(len(e['actions'])-horizon+1))
            rows.append({k:e[k][i:i+horizon+(k!='actions')]for k in ('history','proprio','contact','actions')}
                           |{'bounds':e['bounds']})
        batch={k:torch.as_tensor(np.stack([r[k]for r in rows]),device=device,dtype=torch.float32)for k in rows[0]}
        batch['domain']=next(iter(domains));return batch
    def contrastive(self,batch_size,device='cpu'):
        groups={}
        for i,e in enumerate(self.episodes):
            group=e['metadata'].get('split_group',e['metadata']['episode_id'])
            groups.setdefault(group,[]).append(i)
        if len(groups)<batch_size:
            raise ValueError('Contrastive negatives require at least batch_size independent episodes; collect more or lower batch_size')
        selected=[int(self.rng.choice(groups[key]))for key in self.rng.choice(list(groups),batch_size,replace=False)]
        histories=[];proprio=[];domains=set()
        for i in selected:
            e=self.episodes[int(i)];j=int(self.rng.integers(len(e['proprio'])))
            histories.append(e['history'][j]);proprio.append(e['proprio'][j]);domains.add(e['metadata']['domain'])
        if len(domains)!=1:raise ValueError('Mixed contrastive domains')
        return (torch.as_tensor(np.stack(histories),device=device),torch.as_tensor(np.stack(proprio),device=device),domains.pop())


def actor_packet(obs):
    allowed={'proprioception','tactile_force','tactile_history','history_ready','task'}
    if set(obs)!=allowed or not obs['history_ready'][0]:raise ValueError('Expected a ready Xela actor observation without privileged fields')
    return {'history':np.asarray(obs['tactile_history'],dtype=np.float32).copy(),
        'proprio':np.asarray(obs['proprioception'],dtype=np.float32).copy(),
        'contact':float(np.linalg.norm(obs['tactile_force'],axis=-1).max()>.01)}


def make_episode(packets,actions,terminated,truncated,bounds,metadata):
    return validate_episode({k:np.asarray([p[k]for p in packets],dtype=np.float32)for k in ('history','proprio','contact')}
        |{'actions':np.asarray(actions,dtype=np.float32),'terminated':np.asarray(terminated,dtype=bool),
          'truncated':np.asarray(truncated,dtype=bool),'bounds':np.asarray(bounds,dtype=np.float32),'metadata':metadata})
