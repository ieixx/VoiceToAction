"""Phase 1 占位 PhysicsExecutor。

此版本不接 PyBullet/真实 OpenVLA,只做两件事:
1. 产出 vla_step/sim_started/sim_ready 事件,打通前后端可视化链路
2. 回退到现有 mock 执行结果,保证主流程稳定
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np

from mock_executor import execute_mock_step
from plan_schema import ActionStep
from state_runtime import ExecutionState
from executors.base import EmitFn, ExecutionResult
from sim.simulator import get_simulator
from vla.fake_runner import FakeVLARunner

try:
    from PIL import Image
except Exception:  # pragma: no cover - PIL 不可用时退化为无图事件
    Image = None


@dataclass
class PhysicsExecutor:
    """占位 physics 执行器:先发假 VLA 事件,再执行现有 mock。"""

    vla_runner: FakeVLARunner = FakeVLARunner()
    _started: bool = False

    def execute_step(
        self,
        step: ActionStep,
        state: ExecutionState,
        emit: EmitFn | None = None,
    ) -> ExecutionResult:
        if not self._started:
            try:
                sim = get_simulator()
                status = sim.ensure_started()
                self._started = True
                if emit:
                    emit("sim_started", {"backend": "pybullet", "mode": status.mode})
                    emit(
                        "sim_ready",
                        {
                            "backend": "pybullet",
                            "mode": status.mode,
                            "body_count": status.body_count,
                        },
                    )
            except Exception as exc:
                # Phase 2 early integration: simulator 启动失败时不打断主流程。
                # 仍回退到 fake backend，保证 replan loop 可继续验证。
                self._started = True
                if emit:
                    emit("sim_started", {"backend": "fake", "error": str(exc)})
                    emit("sim_ready", {"backend": "fake", "error": str(exc)})

        if emit:
            action = self.vla_runner.predict_action(
                image=None,
                instruction=f"{step.action.value}:{step.params.target_name or step.params.object_name or ''}",
            )
            payload = {
                "t": 0,
                "action": action.tolist(),
                "instruction": step.action.value,
            }
            jpg = _tiny_jpeg_base64()
            if jpg is not None:
                payload["rgb_jpg_b64"] = jpg
            emit("vla_step", payload)

        return execute_mock_step(step, state)


def _tiny_jpeg_base64() -> str | None:
    """生成一张 224x224 深色占位图,编码为 base64 jpeg。"""
    if Image is None:
        return None
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    arr[:, :, 0] = 22
    arr[:, :, 1] = 30
    arr[:, :, 2] = 44
    # 中间画一个简单亮条,让用户明显看到画面在变化
    arr[106:118, 40:184, :] = np.array([100, 180, 255], dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=70)
    return base64.b64encode(buf.getvalue()).decode("ascii")
