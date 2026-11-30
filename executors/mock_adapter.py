"""把现有顶层 mock_executor.execute_mock_step 包装成 Executor 协议。

文件命名为 mock_adapter.py 而非 mock_executor.py,避免与项目根的
mock_executor.py 同名混淆(import 顺序问题)。
"""

from mock_executor import execute_mock_step
from plan_schema import ActionStep
from state_runtime import ExecutionState

from executors.base import EmitFn, ExecutionResult


class MockExecutor:
    """直接转发到现有规则引擎,行为完全等价于改造前的 replan_loop。"""

    def execute_step(
        self,
        step: ActionStep,
        state: ExecutionState,
        emit: EmitFn | None = None,  # 兼容 Executor 协议,mock 不产生 vla_step
    ) -> ExecutionResult:
        return execute_mock_step(step, state)
