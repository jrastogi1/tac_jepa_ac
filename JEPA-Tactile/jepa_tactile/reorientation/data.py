"""One authoritative frozen-model training-data footprint for all calibrations."""
import numpy as np
def training_indices(data,metrics):
 indices=np.flatnonzero(data['split']=='train');budget=metrics['training_transitions']
 if budget<len(indices):
  if 'training_episode_ids' not in metrics:raise ValueError('Small-budget calibration requires whole-episode metadata')
  indices=indices[np.isin(data['episode_id'][indices],metrics['training_episode_ids'])]
 if len(indices)!=budget:raise ValueError('Calibration data exceed or miss the model training budget')
 return indices
