"""Executor 工厂:按字符串返回单例。

并发控制:
- 业务层锁(快速失败)在 demo_web/server.py 的 start_session 里
- 技术层锁(防意外并发)在这里:physics/hybrid 单例的 execute_step
  外面套一层 threading.Lock,即使业务层漏检测也不会让 PyBullet/OpenVLA
  被两个线程同时进入

mock 模式不加锁,保持现在的多用户并发能力。
"""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Literal

from plan_schema import ActionStep
from state_runtime import ExecutionState

from executors.base import EmitFn, ExecutionResult, Executor
from executors.mock_adapter import MockExecutor


ExecutorBackend = Literal["mock", "physics", "hybrid"]


# physics/hybrid 共享同一把锁(因为它们共享同一个 PyBullet client + VLA 单例)
_PHYSICS_LOCK = threading.Lock()


class _LockedExecutor:
    """给 physics/hybrid 包一层锁,串行化 execute_step。"""

    def __init__(self, inner: Executor) -> None:
        self._inner = inner

    def execute_step(
        self,
        step: ActionStep,
        state: ExecutionState,
        emit: EmitFn | None = None,
    ) -> ExecutionResult:
        with _PHYSICS_LOCK:
            return self._inner.execute_step(step, state, emit=emit)


@lru_cache(maxsize=8)
def get_executor(backend: ExecutorBackend = "mock") -> Executor:
    if backend == "mock":
        return MockExecutor()
    if backend == "physics":
        from executors.physics_executor import PhysicsExecutor
        return _LockedExecutor(PhysicsExecutor())
    if backend == "hybrid":
        from executors.hybrid_executor import HybridExecutor
        return _LockedExecutor(HybridExecutor())
    raise ValueError(f"unknown executor backend: {backend!r}")
