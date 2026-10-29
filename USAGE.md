### Installation
- Clone and recurse submodules
- Follow https://github.com/purdue-mars/manifeel README.md instructions but don't re-clone the submodules
    - Make sure to download/set up IsaacGym_Preview_TacSL_Package with python3.8, and make the submodules pip editable

### To Run: 
- https://github.com/purdue-mars/manifeel/tree/master 
- Data: https://huggingface.co/datasets/purdue-mars/manifeel/tree/main/data (unzip and place in data/)


- `export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json`
- `export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`

- `python train.py   --config-name=train_diffusion_workspace.yaml   task=vistac_wrist   exp_name=vistac   dataset_path=data/usb_quan_Aug05   isaacgym_cfg_name=isaacgym_config_usb.yaml   task.env_runner=null   training.seed=10   training.num_epochs=1000   training.resume=false   training.gradient_accumulate_every=8   training.use_ema=true   training.freeze_encoder=false training.val_every=1 training.sample_every=5   task.dataset.max_train_episodes=50   dataloader.batch_size=1   val_dataloader.batch_size=1   dataloader.num_workers=0   val_dataloader.num_workers=0   n_obs_steps=1   dataset_obs_steps=1   policy.n_obs_steps=1   policy.obs_encoder.crop_shape=[256,256]   policy.obs_encoder.random_crop=false   policy.obs_encoder.share_rgb_model=true   hydra.run.dir=data/outputs/vistac/seed_10   logging.project=dp_usb_vistac logging.resume=false`

- `python manifeel/eval.py --checkpoint /home/jrastogi/Documents/cs_projects/manifeel/manifeel/data/outputs/vistac/seed_10/checkpoints/latest_epoch11.ckpt -o /home/jrastogi/Documents/cs_projects/manifeel/manifeel/data/outputs/vistac/seed_10/eval_output -n train_diffusion_workspace.yaml` 
    - Sample videos in -o directory


- In-hand re-orientation (existing env) with Allegro hand: 
    - `export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && export PYTHONPATH=/home/jrastogi/Documents/cs_projects/manifeel/IsaacGym_Preview_TacSL_Package/isaacgym/python:$PYTHONPATH && /home/jrastogi/Documents/cs_projects/manifeel/env/bin/python /home/jrastogi/Documents/cs_projects/manifeel/manifeel-isaacgymenvs/isaacgymenvs/train.py task=AllegroKukaXela train=AllegroKukaXelaPPO headless=True num_envs=2048 seed=42`