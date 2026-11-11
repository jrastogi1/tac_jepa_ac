"""Register Jai's pinned Xela task with a targeted native asset-loading fix.

Six finger links in the shipped URDF have negative inertia eigenvalues. PhysX
rejects those tensors. Its supported override_inertia option computes tensors
from collision geometry using the specified masses. Source assets stay intact.
"""
from pathlib import Path


class _AssetLoader:
    def __init__(self, gym):
        self.gym = gym
        self.overrides = 0

    def __getattr__(self, name):
        return getattr(self.gym, name)

    def load_asset(self, sim, root, filename, options):
        if Path(filename).name == 'kuka_allegro_xela.urdf':
            options.override_inertia = True
            self.overrides += 1
        return self.gym.load_asset(sim, root, filename, options)


def register_xela_task():
    # The caller must import isaacgym before importing the task registry/torch.
    import isaacgymenvs.tasks as registry
    from isaacgymenvs.tasks.allegro_kuka.allegro_kuka_xela import AllegroKukaXela

    class JaiXelaTask(AllegroKukaXela):
        def _create_envs(self, *args, **kwargs):
            original = self.gym
            loader = _AssetLoader(original)
            self.gym = loader
            try:
                result = super()._create_envs(*args, **kwargs)
            finally:
                self.gym = original
            if loader.overrides != 1:
                raise RuntimeError('Expected one pinned Xela robot asset; inertia override was not applied')
            self.jai_asset_inertia_mode = 'collision geometry, original body masses'
            return result

    registry.isaacgym_task_map['AllegroKukaXela'] = JaiXelaTask
    return JaiXelaTask
