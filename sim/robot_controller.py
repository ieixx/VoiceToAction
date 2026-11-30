"""Robot control helpers for Phase 2 physics executor integration."""

from __future__ import annotations

from dataclasses import dataclass
import math

from sim.mobile_franka import MobileFranka


def _pybullet():
    import pybullet as p

    return p


@dataclass
class RobotController:
    pb_client_id: int
    robot: MobileFranka

    def set_base_pose(self, x: float, y: float, yaw_rad: float) -> None:
        p = _pybullet()
        _, _, half_h = self._chassis_half_size()
        quat = p.getQuaternionFromEuler((0.0, 0.0, yaw_rad))
        p.resetBasePositionAndOrientation(
            self.robot.chassis_id,
            (x, y, half_h),
            quat,
            physicsClientId=self.pb_client_id,
        )

    def move_base_linear(self, target_xy: tuple[float, float], yaw_rad: float | None = None) -> None:
        p = _pybullet()
        pos, orn = p.getBasePositionAndOrientation(self.robot.chassis_id, physicsClientId=self.pb_client_id)
        current_yaw = p.getEulerFromQuaternion(orn)[2]
        next_yaw = current_yaw if yaw_rad is None else yaw_rad
        self.set_base_pose(float(target_xy[0]), float(target_xy[1]), float(next_yaw))

    def point_base_to(self, target_xy: tuple[float, float]) -> float:
        p = _pybullet()
        pos, _ = p.getBasePositionAndOrientation(self.robot.chassis_id, physicsClientId=self.pb_client_id)
        yaw = math.atan2(target_xy[1] - pos[1], target_xy[0] - pos[0])
        self.move_base_linear((pos[0], pos[1]), yaw_rad=yaw)
        return yaw

    def set_arm_joint_positions(self, joint_positions: tuple[float, ...], max_force: float = 120.0) -> None:
        p = _pybullet()
        if len(joint_positions) != len(self.robot.arm_joint_indices):
            raise ValueError("joint_positions length mismatch")
        for joint_index, target in zip(self.robot.arm_joint_indices, joint_positions, strict=True):
            p.setJointMotorControl2(
                bodyUniqueId=self.robot.arm_id,
                jointIndex=joint_index,
                controlMode=p.POSITION_CONTROL,
                targetPosition=float(target),
                force=max_force,
                physicsClientId=self.pb_client_id,
            )

    def open_gripper(self, width: float = 0.08, max_force: float = 40.0) -> None:
        self._set_gripper(width, max_force=max_force)

    def close_gripper(self, width: float = 0.0, max_force: float = 80.0) -> None:
        self._set_gripper(width, max_force=max_force)

    def _set_gripper(self, width: float, max_force: float) -> None:
        p = _pybullet()
        per_finger = max(float(width) * 0.5, 0.0)
        for joint_index in self.robot.finger_joint_indices:
            p.setJointMotorControl2(
                bodyUniqueId=self.robot.arm_id,
                jointIndex=joint_index,
                controlMode=p.POSITION_CONTROL,
                targetPosition=per_finger,
                force=max_force,
                physicsClientId=self.pb_client_id,
            )

    def _chassis_half_size(self) -> tuple[float, float, float]:
        p = _pybullet()
        aabb_min, aabb_max = p.getAABB(self.robot.chassis_id, -1, physicsClientId=self.pb_client_id)
        return (
            (aabb_max[0] - aabb_min[0]) * 0.5,
            (aabb_max[1] - aabb_min[1]) * 0.5,
            (aabb_max[2] - aabb_min[2]) * 0.5,
        )
