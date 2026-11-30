"""Executor 抽象 + ExecutionResult 类型别名。

核心思想:
- 现有 mock_executor.MockExecutionResult 已经是干净 dataclass,直接复用,
  不再定义新的 ExecutionResult dataclass(避免 schema 漂移)
- Executor 用 Protocol(轻量,无强制继承),实现方只要有 execute_step
  方法签名匹配就算实现了接口
"""

from typing import Callable, Optional, Protocol

from mock_executor import MockExecutionResult
from plan_schema import ActionStep
from state_runtime import ExecutionState


# 对外统一名字,实际就是 MockExecutionResult。replan_loop / executors 子模块
# 都从这里 import,方便未来若需要替换底层 dataclass 时只改一个地方。
ExecutionResult = MockExecutionResult

# emit 回调签名:emit(event_type, payload) -> None
EmitFn = Callable[[str, Optional[dict]], None]


class Executor(Protocol):
    """执行单个 ActionStep,返回 ExecutionResult。

    实现方式:mock(直接调用现有 mock_executor)、physics(PyBullet+VLA)、
    hybrid(导航走 mock,臂动作走 physics)。

    emit 参数:执行过程中推送细粒度事件(如 vla_step、sim_started)。
    None 表示不需要事件流(单元测试场景)。MockExecutor 忽略 emit。
    """

    def execute_step(
        self,
        step: ActionStep,
        state: ExecutionState,
        emit: EmitFn | None = None,
    ) -> ExecutionResult:
        ...
