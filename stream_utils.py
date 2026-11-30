import json
import time
from typing import Any, Callable, Iterable, Iterator

import requests


class StreamProtocolError(RuntimeError):
    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type = error_type


_STREAM_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_STREAM_SESSION = requests.Session()


ACTION_LABELS = {
    "move_to_room": "前往",
    "search_landmark": "查找",
    "approach_landmark": "靠近",
    "lock_speaker": "锁定",
    "approach_person": "靠近",
    "detect_object": "识别",
    "pick_object": "抓取",
    "receive_object": "接回",
    "place_object": "放置",
    "handover_object": "交付",
    "move_relative": "移动",
    "rotate_in_place": "转向",
    "follow_target": "跟随",
    "stop_action": "停止",
}

EXECUTOR_LABELS = {
    "navigation": "导航",
    "vision": "视觉",
    "arm": "机械臂",
    "chassis": "底盘",
}


def _to_jsonable(payload: Any) -> Any:
    if hasattr(payload, "model_dump"):
        return payload.model_dump(mode="json")
    if isinstance(payload, dict):
        return {key: _to_jsonable(value) for key, value in payload.items()}
    if isinstance(payload, list):
        return [_to_jsonable(item) for item in payload]
    return payload


def _action_label(action: str | None) -> str:
    if not action:
        return "执行"
    return ACTION_LABELS.get(action, action)


def _executor_label(executor: str | None) -> str:
    if not executor:
        return "执行"
    return EXECUTOR_LABELS.get(executor, executor)


def _target_from_location(location: dict | None) -> str | None:
    if not location:
        return None
    if location.get("target_name"):
        return location["target_name"]
    if location.get("landmark") and location.get("room"):
        return f"{location['room']}的{location['landmark']}"
    if location.get("landmark"):
        return location["landmark"]
    if location.get("room"):
        return location["room"]
    return None


def _target_summary(payload: dict | None) -> str | None:
    if not payload:
        return None
    if payload.get("object_name"):
        return payload["object_name"]
    perception_target = payload.get("perception_target")
    if isinstance(perception_target, dict) and perception_target.get("name"):
        return perception_target["name"]
    if payload.get("target_name"):
        return payload["target_name"]
    target = _target_from_location(payload.get("location"))
    if target:
        return target
    outputs = payload.get("produced_outputs", {})
    for key in ("current_room", "detected_landmark", "detected_object", "grasped_object"):
        if outputs.get(key):
            return outputs[key]
    return None


def _execution_summary(payload: dict | None) -> str:
    if not payload:
        return "已完成"

    message = payload.get("message")
    if isinstance(message, str) and message:
        return message

    if not payload.get("success", False):
        if payload.get("fallback_triggered"):
            fallback_action = payload.get("fallback_action") or "unknown"
            return f"执行失败，已触发 {fallback_action}"
        return "执行失败"

    outputs = payload.get("produced_outputs", {})
    if outputs.get("grasped_object"):
        return f"已抓取{outputs['grasped_object']}"
    if outputs.get("detected_object"):
        if outputs.get("target_pose"):
            return f"已识别到{outputs['detected_object']}，得到抓取位姿"
        return f"已识别到{outputs['detected_object']}"
    if outputs.get("detected_landmark"):
        return f"已识别到{outputs['detected_landmark']}"
    if outputs.get("current_room"):
        return f"已进入{outputs['current_room']}"
    if outputs.get("target_pose"):
        return "已到达目标位置"
    return "已完成"


def _state_delta_summary(payload: dict | None) -> str | None:
    if not payload:
        return None

    delta = payload.get("state_delta", payload)
    if not isinstance(delta, dict):
        return None

    parts: list[str] = []
    if delta.get("speaker_locked") is not None:
        parts.append(f"speaker_locked={str(delta['speaker_locked']).lower()}")
    if delta.get("speaker_id"):
        parts.append(f"speaker_id={delta['speaker_id']}")
    if delta.get("current_room"):
        parts.append(f"current_room={delta['current_room']}")
    for key in ("detected_landmarks", "near_landmarks", "detected_objects", "grasped_objects", "near_persons", "delivered_objects"):
        values = delta.get(key)
        if values:
            parts.append(f"{key}+={','.join(values)}")
    target_poses = delta.get("target_poses")
    if target_poses:
        pose_parts = [f"{key}:{value}" for key, value in target_poses.items()]
        parts.append(f"target_poses={','.join(pose_parts)}")
    if not parts:
        return None
    return ", ".join(parts)


def _format_seconds(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return None


def format_stream_event(event_type: str, payload: dict | None = None) -> str | None:
    payload = payload or {}

    if event_type == "chunk_received":
        return None

    if event_type == "planner_started":
        goal = payload.get("goal", "")
        if payload.get("mode") == "full_plan":
            return f"[planner] 开始解析任务：{goal}"
        if payload.get("iteration") is not None:
            return f"[planner] 第 {payload['iteration']} 轮规划开始：{goal}"
        return f"[planner] 开始规划：{goal}"

    if event_type in {"step_parsed", "step_planned"}:
        action = _action_label(payload.get("action"))
        target = _target_summary(payload)
        step_id = payload.get("step_id")
        executor = payload.get("executor")
        prefix = "[planner]" if event_type == "step_planned" else "[step]"
        if step_id and executor:
            executor_name = _executor_label(executor)
            if target:
                return f"{prefix} {step_id} | {executor_name} | {action} | {target}"
            return f"{prefix} {step_id} | {executor_name} | {action}"
        return f"{prefix} 已解析：{action}{' ' + target if target else ''}"

    if event_type == "step_validated":
        step_id = payload.get("step_id", "unknown")
        return f"[validate] {step_id} | 校验通过"

    if event_type == "step_execution_started":
        step_id = payload.get("step_id", "unknown")
        executor_name = _executor_label(payload.get("executor"))
        action = _action_label(payload.get("action"))
        target = _target_summary(payload)
        if target:
            return f"[execute] {step_id} | 开始执行 | {executor_name} -> {action} {target}"
        return f"[execute] {step_id} | 开始执行 | {executor_name} -> {action}"

    if event_type == "step_execution_finished":
        step_id = payload.get("step_id", "unknown")
        status = "成功" if payload.get("success", False) else "失败"
        return f"[execute] {step_id} | {status} | {_execution_summary(payload)}"

    if event_type == "state_updated":
        summary = _state_delta_summary(payload)
        if summary is None:
            return None
        return f"[state] {summary}"

    if event_type == "plan_parsed":
        steps = payload.get("steps", 0)
        return f"[planner] 已解析完整计划，共 {steps} 步"

    if event_type in {"loop_finished", "task_finished"}:
        if payload.get("success"):
            message = payload.get("message") or "已成功达到目标"
            return f"[done] 任务完成：{message}"
        reason = payload.get("terminated_reason", "unknown")
        return f"[done] 任务结束：{reason}"

    if event_type == "stream_error":
        error_type = payload.get("error_type", "unknown")
        message = payload.get("message", "")
        return f"[error] 流式解析失败：{error_type}，原因：{message}"

    if event_type == "stream_metrics":
        first_chunk = _format_seconds(payload.get("first_chunk_s"))
        first_step = _format_seconds(payload.get("first_step_s"))
        total = _format_seconds(payload.get("total_s"))
        parts = []
        if first_chunk is not None:
            parts.append(f"首 chunk: {first_chunk}")
        if first_step is not None:
            parts.append(f"首 step: {first_step}")
        if total is not None:
            parts.append(f"总计: {total}")
        if payload.get("failure_type"):
            parts.append(f"失败: {payload['failure_type']}")
        if not parts:
            return None
        return "[metrics] " + " | ".join(parts)

    if event_type == "vla_step":
        t = payload.get("t", 0)
        action = payload.get("action") or []
        if len(action) >= 7:
            xyz = " ".join(f"{v:+.3f}" for v in action[0:3])
            rpy = " ".join(f"{v:+.3f}" for v in action[3:6])
            grip = "open" if action[6] > 0.5 else "close"
            return f"[vla] t={t} Δxyz=[{xyz}] Δrpy=[{rpy}] grip={grip}"
        return f"[vla] t={t}"

    if event_type == "sim_started":
        warmup = " | VLA 预热中" if payload.get("vla_warmup") else ""
        return f"[sim] PyBullet 启动{warmup}"

    if event_type == "sim_ready":
        return "[sim] 场景就绪"

    if event_type == "physics_busy":
        return "[busy] 物理仿真已被其他 session 占用"

    return None


def print_stream_event(event_type: str, payload: dict | None = None) -> None:
    message = format_stream_event(event_type, payload)
    if message is not None:
        print(message, flush=True)


def print_final_json(label: str, payload: Any) -> None:
    print(f"[json] 完整 {label}：", flush=True)
    print(json.dumps(_to_jsonable(payload), ensure_ascii=False, indent=2), flush=True)


def iter_sse_data(
    url: str,
    headers: dict,
    payload: dict,
    timeout: int = 180,
    max_retries: int = 2,
    backoff: float = 0.5,
) -> Iterator[str]:
    """流式 SSE 拉取。

    建链阶段（拿到 response 之前）对 429/5xx/Timeout/ConnectionError 做最多 max_retries
    次指数退避重试；第一字节开始读取后不再重试，避免重复消费 token。
    """

    stream_payload = dict(payload)
    stream_payload["stream"] = True

    response: requests.Response | None = None
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            response = _STREAM_SESSION.post(
                url,
                headers=headers,
                json=stream_payload,
                timeout=timeout,
                stream=True,
            )
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            raise StreamProtocolError("stream_request_error", f"流式请求失败: {exc}") from exc

        if response.status_code in _STREAM_RETRYABLE_STATUS and attempt < max_retries:
            response.close()
            time.sleep(backoff * (2 ** attempt))
            continue

        try:
            response.raise_for_status()
        except requests.RequestException as exc:
            raise StreamProtocolError("stream_request_error", f"流式请求失败: {exc}") from exc
        break

    if response is None:
        raise StreamProtocolError(
            "stream_request_error",
            f"流式请求失败: {last_exc}" if last_exc is not None else "流式请求失败: unknown",
        )

    try:
        with response:
            for line in response.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue

                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    return
                yield data
    except requests.Timeout as exc:
        raise StreamProtocolError("stream_timeout", "流式读取超时") from exc
    except requests.RequestException as exc:
        raise StreamProtocolError("stream_request_error", f"流式请求失败: {exc}") from exc


def iter_openai_delta_content(
    url: str,
    headers: dict,
    payload: dict,
    timeout: int = 180,
) -> Iterator[str]:
    for data in iter_sse_data(url, headers, payload, timeout=timeout):
        try:
            event = json.loads(data)
        except json.JSONDecodeError as exc:
            raise StreamProtocolError("stream_invalid_json", f"SSE 事件 JSON 解析失败: {exc}") from exc

        choices = event.get("choices", [])
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        content = delta.get("content")
        if content:
            yield content


def _strip_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = cleaned.replace("```json", "")
    cleaned = cleaned.replace("```JSON", "")
    cleaned = cleaned.replace("```", "")
    return cleaned.strip()


def _extract_complete_json_object(text: str) -> str | None:
    in_string = False
    escape = False
    depth = 0
    start = -1

    for idx, char in enumerate(text):
        if escape:
            escape = False
            continue

        if char == "\\" and in_string:
            escape = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "{":
            if depth == 0:
                start = idx
            depth += 1
        elif char == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    return text[start : idx + 1]

    return None


def _extract_complete_step_json_objects(text: str) -> list[str]:
    steps_key_index = text.find('"steps"')
    if steps_key_index == -1:
        return []

    colon_index = text.find(":", steps_key_index)
    if colon_index == -1:
        return []

    array_start = text.find("[", colon_index)
    if array_start == -1:
        return []

    objects: list[str] = []
    in_string = False
    escape = False
    brace_depth = 0
    bracket_depth = 0
    object_start: int | None = None

    for idx in range(array_start, len(text)):
        char = text[idx]

        if escape:
            escape = False
            continue

        if char == "\\" and in_string:
            escape = True
            continue

        if char == '"':
            in_string = not in_string
            continue

        if in_string:
            continue

        if char == "[":
            bracket_depth += 1
            continue

        if char == "]":
            if bracket_depth > 0:
                bracket_depth -= 1
            continue

        if char == "{":
            if bracket_depth == 1 and brace_depth == 0:
                object_start = idx
            brace_depth += 1
            continue

        if char == "}":
            if brace_depth > 0:
                brace_depth -= 1
                if bracket_depth == 1 and brace_depth == 0 and object_start is not None:
                    objects.append(text[object_start : idx + 1])
                    object_start = None

    return objects


def collect_stream_with_step_callbacks(
    chunks: Iterable[str],
    on_step_json: Callable[[str], None] | None = None,
    emit: Callable[[str, dict | None], None] | None = None,
) -> str:
    buffer = ""
    emitted_step_count = 0

    for chunk in chunks:
        buffer += chunk
        if emit is not None:
            emit("chunk_received", {"chunk": chunk})

        # No JSON object can newly close without a right brace.
        if "}" not in chunk:
            continue

        candidate = _strip_markdown_fences(buffer)
        step_json_objects = _extract_complete_step_json_objects(candidate)

        if on_step_json is not None and emitted_step_count < len(step_json_objects):
            for step_json in step_json_objects[emitted_step_count:]:
                on_step_json(step_json)
            emitted_step_count = len(step_json_objects)

        json_text = _extract_complete_json_object(candidate)
        if json_text is not None:
            return json_text

    raise StreamProtocolError("stream_incomplete", "流结束时未收齐完整 JSON")


def collect_streamed_json(
    chunks: Iterable[str],
    emit: Callable[[str, dict | None], None] | None = None,
) -> str:
    return collect_stream_with_step_callbacks(chunks, on_step_json=None, emit=emit)
