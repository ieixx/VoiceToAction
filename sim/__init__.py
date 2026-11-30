"""PyBullet 仿真层。

Phase 2 引入。包含:
- world_loader:从 demo_web/world_config.json 生成 PyBullet 场景
- mobile_franka:移动底盘 + Franka 机械臂(createConstraint 焊接)
- simulator:PyBullet 进程级单例 + 全局锁
- success_check:基于 contact/AABB/速度的成功判定
- manipulation_poses:每个 landmark 的操作摄像头位姿(对齐 OpenVLA 训练分布)
"""

from sim.default_sizes import (
    DEFAULT_LANDMARK_SIZE,
    DEFAULT_OBJECT_SIZE,
    LANDMARK_ASSET_SIZES,
    OBJECT_ASSET_SIZES,
    BoxSize,
    get_landmark_size,
    get_object_size,
)
from sim.manipulation_poses import LandmarkPose, build_landmark_poses, get_landmark_pose
from sim.mobile_franka import MobileFranka, base_pose_from_record, spawn_mobile_franka, yaw_to_face
from sim.robot_controller import RobotController


def load_world_config(*args, **kwargs):
    from sim.world_loader import load_world_config as _load_world_config

    return _load_world_config(*args, **kwargs)


def load_world(*args, **kwargs):
    from sim.world_loader import load_world as _load_world

    return _load_world(*args, **kwargs)


def get_simulator(*args, **kwargs):
    from sim.simulator import get_simulator as _get_simulator

    return _get_simulator(*args, **kwargs)

__all__ = [
    "BoxSize",
    "LANDMARK_ASSET_SIZES",
    "OBJECT_ASSET_SIZES",
    "DEFAULT_LANDMARK_SIZE",
    "DEFAULT_OBJECT_SIZE",
    "get_landmark_size",
    "get_object_size",
    "LandmarkPose",
    "build_landmark_poses",
    "get_landmark_pose",
    "MobileFranka",
    "spawn_mobile_franka",
    "base_pose_from_record",
    "yaw_to_face",
    "RobotController",
    "load_world_config",
    "load_world",
    "get_simulator",
]
