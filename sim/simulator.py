"""PyBullet simulator singleton for Phase 2.

Design goals:
- process-level singleton
- global lock for thread-safe lifecycle
- optional GUI via SIM_GUI env
- world reset/load delegated to sim.world_loader
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import threading
from typing import Any

from sim.mobile_franka import MobileFranka, base_pose_from_record, spawn_mobile_franka
from sim.robot_controller import RobotController
from sim.world_loader import WorldLoadResult, load_world, load_world_config


def _pybullet():
    try:
        import pybullet as p
    except Exception as exc:
        raise RuntimeError(
            "pybullet import failed. "
            "Likely NumPy/PyBullet ABI mismatch; try `numpy<2` in this env."
        ) from exc

    return p


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class SimulatorStatus:
    started: bool
    mode: str
    client_id: int | None
    body_count: int


class PyBulletSimulator:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client_id: int | None = None
        self._mode: str = "disconnected"
        self._world: WorldLoadResult | None = None
        self._world_config: dict[str, Any] | None = None
        self._mobile_franka: MobileFranka | None = None
        self._controller: RobotController | None = None

    def ensure_started(self, force_reload: bool = False) -> SimulatorStatus:
        with self._lock:
            if self._client_id is None:
                self._connect_locked()
                self._reset_world_locked()
            elif force_reload:
                self._reset_world_locked()
            return self.status()

    def status(self) -> SimulatorStatus:
        with self._lock:
            return SimulatorStatus(
                started=self._client_id is not None,
                mode=self._mode,
                client_id=self._client_id,
                body_count=len(self._world.body_ids) if self._world else 0,
            )

    def world(self) -> WorldLoadResult | None:
        with self._lock:
            return self._world

    def world_config(self) -> dict[str, Any] | None:
        with self._lock:
            if self._world_config is None:
                self._world_config = load_world_config()
            return self._world_config

    def robot(self) -> MobileFranka | None:
        with self._lock:
            return self._mobile_franka

    def controller(self) -> RobotController | None:
        with self._lock:
            return self._controller

    def reset_world(self) -> SimulatorStatus:
        with self._lock:
            if self._client_id is None:
                self._connect_locked()
            self._reset_world_locked()
            return self.status()

    def step(self, steps: int = 1) -> None:
        with self._lock:
            if self._client_id is None:
                raise RuntimeError("simulator is not started")
            p = _pybullet()
            step_count = max(int(steps), 1)
            for _ in range(step_count):
                p.stepSimulation(physicsClientId=self._client_id)

    def shutdown(self) -> None:
        with self._lock:
            if self._client_id is None:
                return
            p = _pybullet()
            p.disconnect(physicsClientId=self._client_id)
            self._client_id = None
            self._world = None
            self._mobile_franka = None
            self._controller = None
            self._mode = "disconnected"

    def _connect_locked(self) -> None:
        if self._client_id is not None:
            return
        p = _pybullet()
        use_gui = _env_flag("SIM_GUI", default=False)
        mode = p.GUI if use_gui else p.DIRECT
        self._client_id = p.connect(mode)
        self._mode = "gui" if use_gui else "direct"
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self._client_id)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self._client_id)
        p.setRealTimeSimulation(0, physicsClientId=self._client_id)

    def _reset_world_locked(self) -> None:
        if self._client_id is None:
            raise RuntimeError("simulator is not connected")
        p = _pybullet()
        p.resetSimulation(physicsClientId=self._client_id)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self._client_id)
        p.setTimeStep(1.0 / 240.0, physicsClientId=self._client_id)
        config = self._world_config or load_world_config()
        self._world_config = config
        self._world = load_world(self._client_id, config)
        self._mobile_franka = self._spawn_robot_locked(config)
        self._controller = (
            RobotController(pb_client_id=self._client_id, robot=self._mobile_franka)
            if self._mobile_franka is not None
            else None
        )
        for _ in range(24):
            p.stepSimulation(physicsClientId=self._client_id)

    def _spawn_robot_locked(self, config: dict[str, Any]) -> MobileFranka | None:
        if self._client_id is None:
            return None
        robot_item = config.get("robot")
        if not isinstance(robot_item, dict):
            return None
        pos3d = robot_item.get("position3d", {})
        base_xy, base_yaw = base_pose_from_record(
            (
                float(pos3d.get("x", 0.0)),
                float(pos3d.get("y", 0.0)),
                float(pos3d.get("z", 0.0)),
            ),
            yaw_rad=0.0,
        )
        return spawn_mobile_franka(self._client_id, base_xy=base_xy, base_yaw_rad=base_yaw)


_SIMULATOR: PyBulletSimulator | None = None
_SIMULATOR_LOCK = threading.Lock()


def get_simulator() -> PyBulletSimulator:
    global _SIMULATOR
    with _SIMULATOR_LOCK:
        if _SIMULATOR is None:
            _SIMULATOR = PyBulletSimulator()
        return _SIMULATOR
