"""TacSL with explicit Xela taxel poses instead of a generated GelSight grid."""
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from isaaclab.utils import configclass
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensorCfg
from isaaclab_contrib.sensors.tacsl_sensor.visuotactile_sensor import VisuoTactileSensor
from isaaclab.utils.math import quat_apply


class XelaTacSLSensor(VisuoTactileSensor):
    def _generate_tactile_points(self, num_divs, margin, visualize):
        xyz = np.asarray(self.cfg.taxel_positions_body)
        rotations = np.asarray(self.cfg.taxel_rotations_body)
        if xyz.shape != (num_divs[0]*num_divs[1],3) or rotations.shape != (len(xyz),3,3):
            raise ValueError("Xela taxel pose/count mismatch")
        xyzw = Rotation.from_matrix(rotations).as_quat()
        self._tactile_pos_local = torch.as_tensor(xyz, dtype=torch.float32, device=self._device)
        self._tactile_quat_local = torch.as_tensor(xyzw[:,[3,0,1,2]], dtype=torch.float32, device=self._device)
        self.num_tactile_points = len(xyz)
        offsets=np.asarray(self.cfg.contact_surface_offsets_m or [0.]*len(xyz))
        if offsets.shape!=(len(xyz),) or np.any(offsets<0) or np.any(offsets>.005):
            raise ValueError('Invalid contact-surface projection')
        self._surface_offset_taxel=torch.zeros(len(xyz),3,device=self._device)
        self._surface_offset_taxel[:,2]=torch.as_tensor(offsets,dtype=torch.float32,device=self._device)
        self._query_pos_local=self._tactile_pos_local+torch.as_tensor(rotations[:,:,2]*offsets[:,None],
            dtype=torch.float32,device=self._device)

    @property
    def contact_points_pos_w(self):
        return self._data.tactile_points_pos_w+quat_apply(self._data.tactile_points_quat_w,
            self._surface_offset_taxel[None].expand_as(self._data.tactile_points_pos_w))

    def _transform_points_to_contact_object_local(self,world_points,contact_object_pos_w,contact_object_quat_w):
        return super()._transform_points_to_contact_object_local(self.contact_points_pos_w,
            contact_object_pos_w,contact_object_quat_w)

    def _get_tactile_points_velocities(self,linear,angular,quat):
        points=quat_apply(quat[:,None,:].expand(-1,self.num_tactile_points,-1),
                          self._query_pos_local[None].expand(len(quat),-1,-1))
        return linear[:,None,:]+torch.cross(angular[:,None,:].expand_as(points),points,dim=-1)


@configclass
class XelaTacSLCfg(VisuoTactileSensorCfg):
    class_type: type = XelaTacSLSensor
    taxel_positions_body: list = []
    taxel_rotations_body: list = []
    contact_surface_offsets_m: list = []
