# Vision and vision-plus-tactile LeWM reorientation

The two runs use Jai's native TacSL Isaac Gym environment, the same reset grasps, the same camera replay and the same arbitrary-orientation goal set. Each controller receives two synchronized 32×32 RGB views and a separate two-view RGB image of the target orientation. The fused controller also receives 16 three-axis contact-force vectors at each decision. The goal image shows the target cuboid at the initial workspace position. The simulated cuboid has six differently colored faces to make its full orientation visually identifiable. RGB is rendered headlessly from the cuboid and oriented bounds of the Allegro collision meshes.

Both LeWM variants learn the next latent embedding from three RGB or RGB-plus-tactile observations and their executed actions. The training objective combines next-embedding MSE and SIGReg. The policy uses the shared visual encoder for the goal image, along with the latest observation embedding and LeWM's forecast from preceding observations and commands. The policy receives previous commands and time remaining. Simulator pose is used to render RGB and to calculate the reward, critic features, demonstration search scores and evaluation metrics.

Both policies use a 120-tick horizon with 24 decisions and hold each action for five control ticks. A command combines four finger synergies and 16 independent joint residuals. The training curriculum starts with signed Y-axis targets, then expands to arbitrary-axis rotations over 0°–180°. This range contains the shortest axis-angle representation of every 3D orientation. Each unseen test grasp receives 68 target orientations, including the original Y-axis goals, principal and oblique rotations, Haar-uniform draws and near-identity rotations. Success requires ending within 5° of the requested orientation with no displacement of 10 cm or more at any control tick.

The shared replay combines exploratory actions and goal-directed simulator search. The search labels useful retained steps and full successful paths for imitation. Both jobs use 16,000 world-model updates, 2,000 behavior-cloning updates, and 900 iterations of PPO in 64 environments. PPO retains the imitation anchor and the LeWM objective. The best checkpoint is selected on validation grasps and evaluated once on the held-out set. Goal coverage and model performance on this finite simulation benchmark are empirical.

| Stage | Slurm job | Output in `runs/lewm-vision-v1/` |
| --- | --- | --- |
| Shared collection | 8465212 | `replay/` |
| Vision only | 8465236 | `vision/` |
| Vision plus tactile | 8465231 | `vision-tactile/` |

The full training jobs each request one GPU and depend on shared collection and their respective smoke test. World-model validation is saved in `world.jsonl`. Policy results are saved in `evaluation.jsonl` and as per-episode `heldout.npz`.
