"""Executor 抽象层。

外部用法:
    from executors import get_executor, ExecutionResult
    executor = get_executor("mock"|"physics"|"hybrid")
    result: ExecutionResult = executor.execute_step(step, state)
"""

from executors.base import Executor, ExecutionResult
from executors.factory import get_executor

__all__ = ["Executor", "ExecutionResult", "get_executor"]
