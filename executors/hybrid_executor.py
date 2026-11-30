"""Phase 1 占位 HybridExecutor。

策略:
- 默认:走 mock
- 若 action 属于操作类(抓/放/递/检测):走 PhysicsExecutor 占位实现(会产出 vla_step)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from plan_schema import ActionName, ActionStep
from state_runtime import ExecutionState

from executors.base import EmitFn, ExecutionResult
from executors.mock_adapter import MockExecutor
from executors.physics_executor import PhysicsExecutor


_MANIPULATION_ACTIONS = {
    ActionName.detect_object,
    ActionName.pick_object,
    ActionName.place_object,
    ActionName.handover_object,
}


@dataclass
class HybridExecutor:
    mock: MockExecutor = field(default_factory=MockExecutor)
    physics: PhysicsExecutor = field(default_factory=PhysicsExecutor)

    def execute_step(
        self,
        step: ActionStep,
        state: ExecutionState,
        emit: EmitFn | None = None,
    ) -> ExecutionResult:
        if step.action in _MANIPULATION_ACTIONS:
            return self.physics.execute_step(step, state, emit=emit)
        return self.mock.execute_step(step, state, emit=emit)
