"""Phase 1/2 用的假 VLA 运行器。

目标:
- 提供与真实 VLARunner 相同的 `predict_action(image, instruction)` 接口
- 不依赖 GPU/transformers,便于本地快速演示与 CI
- 输出稳定可视化:同一 instruction 会得到确定性的 7D 向量
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass
class FakeVLARunner:
    """脚本化 7D action 生成器。"""

    seed: int = 7

    def predict_action(self, image, instruction: str) -> np.ndarray:
        # 基于 instruction 做稳定哈希,让同一句指令输出可复现。
        key = f"{self.seed}:{instruction}".encode("utf-8")
        digest = hashlib.sha256(key).digest()
        vals = np.frombuffer(digest[:7], dtype=np.uint8).astype(np.float32)
        # 前 6 维映射到[-0.01, 0.01],第 7 维映射到[0,1] 表示夹爪开合。
        action = np.zeros(7, dtype=np.float32)
        action[:6] = (vals[:6] / 255.0 - 0.5) * 0.02
        action[6] = vals[6] / 255.0
        return action
