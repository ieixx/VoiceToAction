"""Manipulation anchor and camera pose helpers.

Phase 2 keeps this lightweight: each landmark has a deterministic
approach pose and an observation camera pose in world coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class LandmarkPose:
    landmark: str
    room: str
    anchor_xyz: tuple[float, float, float]
    yaw_rad: float
    camera_xyz: tuple[float, float, float]
    camera_target_xyz: tuple[float, float, float]


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _landmark_center(landmark_item: dict[str, Any]) -> tuple[float, float, float]:
    pos = landmark_item.get("position3d", {})
    x = _safe_float(pos.get("x"))
    y = _safe_float(pos.get("y"))
    z = _safe_float(pos.get("z"))
    return (x, y, z)


def build_landmark_poses(world_config: dict[str, Any]) -> dict[str, LandmarkPose]:
    poses: dict[str, LandmarkPose] = {}
    for landmark in world_config.get("landmarks", []):
        name = landmark.get("name")
        room = landmark.get("room")
        if not name or not room:
            continue

        cx, cy, cz = _landmark_center(landmark)
        # Robot manipulation anchor slightly offset from furniture front.
        anchor = (cx, cy - 0.65, 0.0)
        yaw = math.pi / 2.0

        # A mild top-down camera similar to "操作摄像头" requirement.
        cam = (cx, cy - 0.55, cz + 0.65)
        target = (cx, cy, cz + 0.08)

        poses[name] = LandmarkPose(
            landmark=name,
            room=room,
            anchor_xyz=anchor,
            yaw_rad=yaw,
            camera_xyz=cam,
            camera_target_xyz=target,
        )
    return poses


def get_landmark_pose(world_config: dict[str, Any], landmark_name: str) -> LandmarkPose | None:
    return build_landmark_poses(world_config).get(landmark_name)
