from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import sys

BASE_DIR = Path(__file__).resolve().parent
VOICE_TO_ACTION_DIR = BASE_DIR.parent
if str(VOICE_TO_ACTION_DIR) not in sys.path:
    sys.path.insert(0, str(VOICE_TO_ACTION_DIR))

from replan_loop import (
    UNSUPPORTED_GOAL_MESSAGE,
    answer_question_with_llm,
    route_user_goal,
    run_mock_replan_loop,
    run_streaming_replan_loop,
)
from state_runtime import ExecutionState
from stream_utils import format_stream_event


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
SESSION_EVENT_BUFFER_LIMIT = 2000
EXAMPLE_COMMANDS = [
    "去卧室的床头柜上把我手机拿过来",
    "去客厅的桌子上给我拿苹果",
    "苹果和手机互换位置",
    "去卧室床头柜把药盒拿给我",
    "去客厅茶几找遥控器",
    "把书桌上的眼镜拿给我",
    "去客厅书架找书",
]


class CreateSessionRequest(BaseModel):
    goal: str = Field(min_length=1)
    mode: Literal["mock_only", "llm_mock"] = "mock_only"
    max_iterations: int = Field(default=10, ge=1, le=50)
    client_id: str = Field(min_length=1)
    # mock = 现有规则引擎(默认,完全向后兼容)
    # physics = PyBullet + OpenVLA 全程(单 session 限制)
    # hybrid = 导航 mock + 臂动作 PyBullet+VLA(简历推荐)
    executor_backend: Literal["mock", "physics", "hybrid"] = "mock"


@dataclass
class DemoSession:
    session_id: str
    goal: str
    mode: Literal["mock_only", "llm_mock"]
    max_iterations: int
    client_id: str
    executor_backend: Literal["mock", "physics", "hybrid"] = "mock"
    status: Literal["created", "streaming", "running", "completed", "failed", "cancelled"] = "created"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_requested: bool = False
    events: list[dict[str, Any]] = field(default_factory=list)
    worker: threading.Thread | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    def append_event(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append(event)
            if len(self.events) > SESSION_EVENT_BUFFER_LIMIT:
                del self.events[: len(self.events) - SESSION_EVENT_BUFFER_LIMIT]

    def mark_streaming(self) -> None:
        with self.lock:
            if self.status == "created":
                self.status = "streaming"

    def mark_cancel_requested(self) -> None:
        with self.lock:
            self.cancel_requested = True

    def should_cancel(self) -> bool:
        with self.lock:
            return self.cancel_requested

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "session_id": self.session_id,
                "goal": self.goal,
                "mode": self.mode,
                "max_iterations": self.max_iterations,
                "client_id": self.client_id,
                "executor_backend": self.executor_backend,
                "status": self.status,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "cancel_requested": self.cancel_requested,
                "event_count": len(self.events),
            }


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, DemoSession] = {}
        self._lock = threading.RLock()

    def create(
        self,
        goal: str,
        mode: Literal["mock_only", "llm_mock"],
        max_iterations: int,
        client_id: str,
        executor_backend: Literal["mock", "physics", "hybrid"] = "mock",
    ) -> DemoSession:
        with self._lock:
            session_id = str(uuid.uuid4())
            session = DemoSession(
                session_id=session_id,
                goal=goal,
                mode=mode,
                max_iterations=max_iterations,
                client_id=client_id,
                executor_backend=executor_backend,
            )
            self._sessions[session_id] = session
            return session

    def get(self, session_id: str) -> DemoSession:
        with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            raise KeyError(session_id)
        return session

    def has_running_session_for(self, client_id: str) -> bool:
        now = time.time()
        with self._lock:
            for session in self._sessions.values():
                if session.client_id != client_id:
                    continue
                if session.status == "running":
                    return True
                if session.worker is not None and session.worker.is_alive():
                    return True
                # 处理“刚启动就结束”的竞态：短时间内仍拒绝 reset，避免误清理。
                if session.started_at is not None and (now - session.started_at) < 1.0:
                    if session.status not in {"cancelled"}:
                        return True
            return False

    def is_running(self, session_id: str) -> bool:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            if session.status == "running":
                return True
            if session.worker is not None and session.worker.is_alive():
                return True
            return False


class WorldMemory:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._object_locations: dict[str, dict[str, Any]] = {}
        self._object_holders: dict[str, str] = {}
        self._speaker_id: str | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "object_locations": {key: dict(value) for key, value in self._object_locations.items()},
                "object_holders": dict(self._object_holders),
                "speaker_id": self._speaker_id,
            }

    def merge_persistent(self, state: ExecutionState) -> None:
        with self._lock:
            self._object_locations = {key: dict(value) for key, value in state.object_locations.items()}
            self._object_holders = dict(state.object_holders)
            self._speaker_id = state.speaker_id

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self._object_locations = {}
            self._object_holders = {}
            self._speaker_id = None
            return self.snapshot()


class WorldMemoryStore:
    """按 client_id 维护一份独立的 WorldMemory，保证多浏览器/多用户互不污染。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._memories: dict[str, WorldMemory] = {}

    def get(self, client_id: str) -> WorldMemory:
        with self._lock:
            memory = self._memories.get(client_id)
            if memory is None:
                memory = WorldMemory()
                self._memories[client_id] = memory
            return memory


store = SessionStore()
world_memories = WorldMemoryStore()

# physics/hybrid 模式的业务层锁:同时只允许 1 个 session 占用 PyBullet+OpenVLA。
# 配合 executors/factory.py 里的技术层 threading.Lock 形成双层防御。
_physics_session_lock = threading.Lock()
_physics_running_session_id: str | None = None
app = FastAPI(title="VoiceToAction Demo Web")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


def _serialize_event(session: DemoSession, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    normalized_payload = payload if isinstance(payload, dict) else {}
    packet = {
        "seq": len(session.events) + 1,
        "session_id": session.session_id,
        "type": event_type,
        "payload": normalized_payload,
        "message": format_stream_event(event_type, normalized_payload),
        "ts": time.time(),
        "iteration": normalized_payload.get("iteration"),
    }
    return packet


def _update_session_status(session: DemoSession, event_type: str, payload: dict[str, Any]) -> None:
    if event_type != "task_finished":
        return
    terminated_reason = payload.get("terminated_reason")
    success = bool(payload.get("success"))
    with session.lock:
        session.finished_at = time.time()
        if terminated_reason == "cancelled":
            session.status = "cancelled"
        elif success:
            session.status = "completed"
        else:
            session.status = "failed"


def _emit_to_session(session: DemoSession, event_type: str, payload: dict[str, Any] | None = None) -> None:
    packet = _serialize_event(session, event_type, payload)
    session.append_event(packet)
    _update_session_status(session, event_type, packet["payload"])


def _run_session_worker(session_id: str) -> None:
    try:
        session = store.get(session_id)
    except KeyError:
        return

    def emit(event_type: str, payload: dict[str, Any] | None = None) -> None:
        _emit_to_session(session, event_type, payload)

    def should_cancel() -> bool:
        return session.should_cancel()

    world_memory = world_memories.get(session.client_id)
    memory_snapshot = world_memory.snapshot()
    initial_state = ExecutionState(
        object_locations={key: dict(value) for key, value in memory_snapshot["object_locations"].items()},
        object_holders=dict(memory_snapshot["object_holders"]),
        speaker_id=memory_snapshot["speaker_id"],
    )
    for object_name, holder in initial_state.object_holders.items():
        if holder == "robot":
            initial_state.grasped_objects.add(object_name)

    try:
        route = route_user_goal(session.goal, initial_state)
        if route.intent == "qa":
            emit("planner_started", {"goal": session.goal, "mode": "qa_answer", "completed_steps": 0})
            answer = answer_question_with_llm(
                session.goal,
                initial_state=initial_state,
                world_config=json.loads((BASE_DIR / "world_config.json").read_text(encoding="utf-8")),
            )
            emit("task_finished", {"terminated_reason": "qa_answer", "success": True, "message": answer})
            return
        if route.intent == "unsupported":
            emit(
                "task_finished",
                {
                    "terminated_reason": "unsupported_goal",
                    "success": False,
                    "message": route.reason or UNSUPPORTED_GOAL_MESSAGE,
                },
            )
            return

        result = None
        if session.mode == "mock_only":
            result = run_mock_replan_loop(
                session.goal,
                max_iterations=session.max_iterations,
                emit=emit,
                should_cancel=should_cancel,
                initial_state=initial_state,
                executor_backend=session.executor_backend,
            )
        else:
            result = run_streaming_replan_loop(
                session.goal,
                max_iterations=session.max_iterations,
                emit=emit,
                should_cancel=should_cancel,
                initial_state=initial_state,
                executor_backend=session.executor_backend,
            )
        if result is not None and result.terminated_reason in {"goal_satisfied", "fallback_stop"}:
            world_memory.merge_persistent(result.final_state)
    except Exception as exc:
        emit("stream_error", {"error_type": "demo_server_error", "message": str(exc)})
        emit(
            "task_finished",
            {
                "terminated_reason": "demo_server_error",
                "success": False,
            },
        )
    finally:
        # physics/hybrid 占用结束,释放业务层锁让下一个 session 可启动
        global _physics_running_session_id
        with _physics_session_lock:
            if _physics_running_session_id == session.session_id:
                _physics_running_session_id = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/demo/examples")
def examples() -> dict[str, Any]:
    return {"examples": EXAMPLE_COMMANDS}


@app.get("/api/demo/world")
def world() -> JSONResponse:
    world_json = json.loads((BASE_DIR / "world_config.json").read_text(encoding="utf-8"))
    return JSONResponse(world_json)


@app.get("/api/demo/world_memory")
def get_world_memory(client_id: str) -> JSONResponse:
    return JSONResponse(world_memories.get(client_id).snapshot())


@app.post("/api/demo/world_memory/reset")
def reset_world_memory(client_id: str) -> JSONResponse:
    if store.has_running_session_for(client_id):
        raise HTTPException(status_code=409, detail="session_running, reset refused")
    return JSONResponse(world_memories.get(client_id).reset())


@app.post("/api/demo/session")
def create_session(body: CreateSessionRequest) -> dict[str, Any]:
    session = store.create(
        body.goal, body.mode, body.max_iterations, body.client_id, body.executor_backend
    )
    return session.snapshot()


@app.get("/api/demo/session/{session_id}")
def get_session(session_id: str) -> dict[str, Any]:
    try:
        session = store.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc
    return session.snapshot()


@app.post("/api/demo/session/{session_id}/start")
def start_session(session_id: str) -> dict[str, Any]:
    try:
        session = store.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc

    # physics/hybrid 模式:抢占业务层全局锁,有人正占用就 409 物理仿真忙
    if session.executor_backend in ("physics", "hybrid"):
        global _physics_running_session_id
        with _physics_session_lock:
            running_id = _physics_running_session_id
            if running_id and running_id != session.session_id:
                if store.is_running(running_id):
                    raise HTTPException(status_code=409, detail="physics_busy")
                # 残留 id(worker 异常未清理),清空后继续
                _physics_running_session_id = None
            _physics_running_session_id = session.session_id

    with session.lock:
        if session.status in TERMINAL_STATUSES:
            raise HTTPException(status_code=409, detail=f"session already {session.status}")
        if session.worker is not None and session.worker.is_alive():
            return session.snapshot()
        session.started_at = time.time()
        session.status = "running"
        worker = threading.Thread(target=_run_session_worker, args=(session.session_id,), daemon=True)
        session.worker = worker
        worker.start()

    return session.snapshot()


@app.post("/api/demo/session/{session_id}/cancel")
def cancel_session(session_id: str) -> dict[str, Any]:
    try:
        session = store.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc
    session.mark_cancel_requested()
    return session.snapshot()


@app.get("/api/demo/stream")
async def stream_session(request: Request, session_id: str) -> StreamingResponse:
    try:
        session = store.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="session not found") from exc

    session.mark_streaming()

    async def event_generator():
        cursor = 0
        heartbeat_deadline = time.monotonic() + 15.0
        while True:
            if await request.is_disconnected():
                break

            batch: list[dict[str, Any]] = []
            terminal = False
            with session.lock:
                if cursor < len(session.events):
                    batch = list(session.events[cursor:])
                    cursor = len(session.events)
                terminal = session.status in TERMINAL_STATUSES

            if batch:
                for event in batch:
                    yield f"event: {event['type']}\n"
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                heartbeat_deadline = time.monotonic() + 15.0
            elif terminal:
                break
            else:
                if time.monotonic() >= heartbeat_deadline:
                    yield ": ping\n\n"
                    heartbeat_deadline = time.monotonic() + 15.0
                await asyncio.sleep(0.2)

    return StreamingResponse(event_generator(), media_type="text/event-stream")

