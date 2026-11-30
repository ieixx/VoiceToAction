"""OpenVLA 接入层。

Phase 1 占位 + Phase 3 真接入。包含:
- fake_runner:脚本化 7D 向量,用于阶段 1-2 + CI(无 GPU 也能跑)
- runtime:真实 OpenVLA-LIBERO-10 单例 + 懒加载(Phase 3 引入)
- episode_runner:闭环执行 manipulation episode(Phase 3 引入)
- skill_translator:中文 step.action -> 英文 VLA prompt(Phase 3 引入)
"""
