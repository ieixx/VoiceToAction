"""Mobile base + Franka assembly for Phase 2.

This module builds a simplified mobile manipulator:
- a box chassis (dynamic body)
- a Franka Panda arm loaded from pybullet_data
- a fixed constraint welding the arm base onto chassis
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


def _pybullet():
    import pybullet as p

    return p


def _pybullet_data():
    import pybullet_data

    return pybullet_data


@dataclass(frozen=True)
class MobileFranka:
    chassis_id: int
    arm_id: int
    weld_constraint_id: int
    arm_joint_indices: tuple[int, ...]
    finger_joint_indices: tuple[int, int]


def spawn_mobile_franka(
    pb_client_id: int,
    base_xy: tuple[float, float],
    base_yaw_rad: float = 0.0,
    chassis_size: tuple[float, float, float] = (0.55, 0.45, 0.42),
) -> MobileFranka:
    p = _pybullet()
    pybullet_data = _pybullet_data()

    p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=pb_client_id)

    chassis_id = _spawn_chassis(pb_client_id, base_xy, base_yaw_rad, chassis_size)
    arm_id = _spawn_franka(pb_client_id, base_xy, base_yaw_rad, chassis_size[2])

    # Weld Panda base to chassis center top.
    weld_constraint_id = p.createConstraint(
        parentBodyUniqueId=chassis_id,
        parentLinkIndex=-1,
        childBodyUniqueId=arm_id,
        childLinkIndex=-1,
        jointType=p.JOINT_FIXED,
        jointAxis=(0.0, 0.0, 0.0),
        parentFramePosition=(0.0, 0.0, chassis_size[2] * 0.5),
        childFramePosition=(0.0, 0.0, 0.0),
        physicsClientId=pb_client_id,
    )

    arm_joint_indices, finger_joint_indices = _discover_franka_joints(pb_client_id, arm_id)
    return MobileFranka(
        chassis_id=chassis_id,
        arm_id=arm_id,
        weld_constraint_id=weld_constraint_id,
        arm_joint_indices=arm_joint_indices,
        finger_joint_indices=finger_joint_indices,
    )


def _spawn_chassis(
    pb_client_id: int,
    base_xy: tuple[float, float],
    base_yaw_rad: float,
    chassis_size: tuple[float, float, float],
) -> int:
    p = _pybullet()
    sx, sy, sz = chassis_size
    half = (sx * 0.5, sy * 0.5, sz * 0.5)
    collision = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=half,
        physicsClientId=pb_client_id,
    )
    visual = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=half,
        rgbaColor=(0.15, 0.35, 0.85, 1.0),
        physicsClientId=pb_client_id,
    )
    quat = p.getQuaternionFromEuler((0.0, 0.0, base_yaw_rad))
    return p.createMultiBody(
        baseMass=45.0,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=(base_xy[0], base_xy[1], sz * 0.5),
        baseOrientation=quat,
        physicsClientId=pb_client_id,
    )


def _spawn_franka(
    pb_client_id: int,
    base_xy: tuple[float, float],
    base_yaw_rad: float,
    chassis_height: float,
) -> int:
    p = _pybullet()
    quat = p.getQuaternionFromEuler((0.0, 0.0, base_yaw_rad))
    # Panda base is put at chassis top center then welded.
    return p.loadURDF(
        "franka_panda/panda.urdf",
        basePosition=(base_xy[0], base_xy[1], chassis_height * 0.5),
        baseOrientation=quat,
        useFixedBase=False,
        flags=p.URDF_USE_SELF_COLLISION,
        physicsClientId=pb_client_id,
    )


def _discover_franka_joints(pb_client_id: int, arm_id: int) -> tuple[tuple[int, ...], tuple[int, int]]:
    p = _pybullet()
    arm_joint_indices: list[int] = []
    finger_joint_indices: list[int] = []
    joint_count = p.getNumJoints(arm_id, physicsClientId=pb_client_id)
    for joint_index in range(joint_count):
        info = p.getJointInfo(arm_id, joint_index, physicsClientId=pb_client_id)
        name = info[1].decode("utf-8")
        joint_type = info[2]
        if name.startswith("panda_joint") and joint_type == p.JOINT_REVOLUTE:
            arm_joint_indices.append(joint_index)
        if name in {"panda_finger_joint1", "panda_finger_joint2"}:
            finger_joint_indices.append(joint_index)

    if len(finger_joint_indices) != 2:
        raise RuntimeError("unexpected franka finger joints layout")
    return tuple(sorted(arm_joint_indices)), (finger_joint_indices[0], finger_joint_indices[1])


def base_pose_from_record(position: Sequence[float], yaw_rad: float = 0.0) -> tuple[tuple[float, float], float]:
    if len(position) < 2:
        raise ValueError("position must include at least x,y")
    return (float(position[0]), float(position[1])), float(yaw_rad)


def yaw_to_face(src_xy: tuple[float, float], dst_xy: tuple[float, float]) -> float:
    return math.atan2(dst_xy[1] - src_xy[1], dst_xy[0] - src_xy[0])
