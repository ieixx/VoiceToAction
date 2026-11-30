# VoiceToAction

把自然语言（语音指令）转换为机器人可执行的动作计划，并在 PyBullet 仿真中执行验证的系统。

## 项目简介

系统以 LLM（阿里云 DashScope / Qwen 系列）为核心解析引擎：

1. **指令解析**：将用户的自然语言命令（如"去厨房拿水杯给我"）转换为严格校验的 **v3 ActionPlan JSON**（步骤化、含安全检查与确认标记）
2. **计划校验**：基于 Pydantic Schema + 契约校验，确保每个步骤的动作、执行器、前置条件合法
3. **执行与重规划**：`replan_loop` 驱动 步骤执行 → 状态检查 → 失败重规划 的闭环
4. **仿真执行**：PyBullet 移动 Franka 机械臂仿真环境（`sim/`），支持多种执行器后端（mock / physics / hybrid）
5. **Web 演示**：FastAPI + Three.js 的 3D 可视化演示界面（`demo_web/`）

## 目录结构

```
VoiceToAction/
├── voice_to_action.py      # 入口：自然语言 → v3 ActionPlan 解析
├── replan_loop.py          # 执行-重规划闭环（含流式输出与问答路由）
├── plan_schema.py          # ActionPlan v3 Pydantic Schema
├── plan_validation.py      # 计划契约校验
├── state_runtime.py        # 运行时状态管理
├── stream_utils.py         # OpenAI 兼容流式协议工具
├── llm_http.py             # DashScope HTTP 调用（带重试）
├── executors/              # 执行器后端：mock / physics / hybrid
├── sim/                    # PyBullet 仿真：移动 Franka、世界加载
├── vla/                    # VLA Runner 接口（含无 GPU 的 FakeVLARunner）
└── demo_web/               # FastAPI + Three.js Web 演示
```

## 环境要求

- Python 3.10+
- 无 GPU 也可运行（使用 mock 执行器 + Fake VLA；真实 OpenVLA 推理需要 GPU）

## 安装

```bash
git clone https://github.com/<your-username>/VoiceToAction.git
cd VoiceToAction

# 建议使用虚拟环境
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## 配置

复制环境变量模板并填入你的 DashScope API Key：

```bash
cp .env.example .env
# 编辑 .env，填入 DASHSCOPE_API_KEY
```

## 使用

### Web 演示

```bash
uvicorn demo_web.server:app --reload
# 浏览器打开 http://127.0.0.1:8000
```

### 命令行

```bash
# 解析自然语言为 ActionPlan JSON
python voice_to_action.py "去厨房拿水杯给我"

# 运行执行-重规划闭环演示
python demo_replan_loop.py
```

## 安全说明

- `.env` 已被 `.gitignore` 排除，API Key 不会被提交到仓库
- 环境变量模板见 [.env.example](.env.example)

## License

暂未指定（私有项目）
