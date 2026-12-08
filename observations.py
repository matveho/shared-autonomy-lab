"""Encode hole-relative pose, motion and contact for the deployed wall policy."""

# observation = {timestamp, step_index, ee_*, joint_*, peg_*, hole_*, contact_*}

import numpy as np
from scipy.spatial.transform import Rotation



# expose observation fields as a dictionary
def flat_state(observation):
    return observation.to_flat_dict() if hasattr(observation, "to_flat_dict") else observation


# convert a wxyz quaternion to a rotation matrix
def rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


# measure peg alignment depth and contact force
def task_metrics(observation):
    o = flat_state(observation)
    hole, peg = rotation(o["hole_quat"]), rotation(o["peg_quat"])
    local = np.asarray(o["peg_to_hole_local"])
    return dict(
        lateral_error_m=float(np.linalg.norm(local[:2])),
        offset_x_m=float(local[0]),
        offset_y_m=float(local[1]),
        insertion_depth_m=float(local[2]),
        tilt_error_rad=float(np.arccos(np.clip(-peg[:, 2] @ hole[:, 2], -1.0, 1.0))),
        force_n=float(o["total_contact_force_n"]),
    )


# encode pose motion and contact in the hole frame
def encode_state(observation):
    o = flat_state(observation)
    hole, peg = rotation(o["hole_quat"]), rotation(o["peg_quat"])
    return np.concatenate([
        o["peg_to_hole_local"], (hole.T @ peg)[:, 2],
        hole.T @ o["ee_vel_linear"], hole.T @ o["ee_vel_angular"],
        [o["in_contact"], o["peg_hole_contact"], o["total_contact_force_n"]],
    ]).astype(np.float32)
