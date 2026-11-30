import os
import json
from pathlib import Path
from time import monotonic

from pydantic import ValidationError

from llm_http import post_with_retry

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

# 与 replan_loop.py 保持一致：从项目内的 .env 读取凭证，shell 已 export 的变量优先。
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

from plan_schema import ActionCommand, ActionPlan, ActionStep, MainActionPlan, MainActionStep
from plan_validation import validate_plan_contract
from stream_utils import (
    StreamProtocolError,
    collect_stream_with_step_callbacks,
    iter_openai_delta_content,
    print_final_json,
    print_stream_event,
)


DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
DEFAULT_MODEL = os.getenv("VOICE_TO_ACTION_MODEL", "qwen-max")
MAIN_STREAM_MODEL = os.getenv("VOICE_TO_ACTION_MAIN_MODEL", DEFAULT_MODEL)


SYSTEM_PROMPT = """
你是机器人动作解析引擎。
你的任务是把用户自然语言命令转换成严格的 v3 ActionPlan JSON。
你只能输出 JSON，不能输出解释、Markdown、代码块。

输出必须符合以下规则：
1. 顶层对象必须是 v3 ActionPlan，字段必须完整：
   schema_version, raw_text, normalized_text, goal, assumptions, steps,
   confidence, requires_confirmation, safety_check
2. schema_version 固定输出 "v3"
3. 只允许 intent:
   stop, navigate, search, inspect, approach, grasp, place, follow, turn, move
4. 只允许 executor:
   navigation, vision, arm, chassis
5. action 只能从以下受控集合中选择：
   stop_action, move_to_room, move_relative, rotate_in_place, follow_target,
   search_landmark, approach_landmark, lock_speaker, approach_person,
   detect_object, pick_object, place_object, handover_object
6. 简单命令可输出 1 个 step；复合命令必须拆成多个 steps，并按执行顺序排列
7. 如果用户命令涉及“去某房间某地标拿某物”，不能直接从房间跳到抓取，必须显式包含：
   到房间 -> 找地标 -> 靠近地标 -> 确认物体 -> 抓取物体
8. 如果用户目标包含“拿过来 / 给我 / 交给我 / 递给我 / 送到我这”，必须额外包含：
   lock_speaker -> ...取物链路... -> approach_person -> handover_object
9. 抓取前必须有 inspect/detect_object 步骤确认物体存在
10. approach_landmark 必须依赖已识别地标，grasp 必须依赖已识别物体，
    approach_person 必须依赖 speaker_locked，handover_object 必须依赖 object_grasped 和 robot_near_person
11. 每个 step 字段必须完整：
    step_id, intent, executor, action, params, preconditions,
    success_criteria, outputs, constraints, requires_confirmation,
    safety_check, fallback
12. params.location 可使用：
    room, zone, landmark, surface, relation, waypoint_id, target_name
13. search/inspect 必须填写 params.perception_target；lock_speaker 的 perception_target.target_type 必须为 person
14. grasp/handover_object 必须填写 params.object_name
15. 只有 params 内部字段允许为 null；constraints、safety_check、fallback 必须始终是 JSON 对象，绝不能为 null
16. 对含 grasp/place 的任务，顶层 requires_confirmation 必须为 true
17. 默认失败策略：
    - search_landmark 失败 -> fallback.on_fail = "ask_user"
    - detect_object 失败 -> fallback.on_fail = "ask_user"
    - approach_landmark 失败 -> fallback.on_fail = "ask_user"
    - lock_speaker 失败 -> fallback.on_fail = "ask_user"
    - approach_person 失败 -> fallback.on_fail = "ask_user"
    - pick_object 失败 -> fallback.on_fail = "stop"
    - handover_object 失败 -> fallback.on_fail = "stop"
18. 只返回合法 JSON 对象

简单示例：
{
  "schema_version": "v3",
  "raw_text": "往前走两米",
  "normalized_text": "向前移动2米",
  "goal": "向前移动2米",
  "assumptions": [],
  "steps": [
    {
      "step_id": "step_1",
      "intent": "move",
      "executor": "chassis",
      "action": "move_relative",
      "params": {
        "direction": "forward",
        "distance_m": 2.0,
        "speed_mps": 0.4,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": null,
        "perception_target": null,
        "target_name": null,
        "target_type": null,
        "follow_distance_m": null,
        "object_name": null,
        "object_category": null,
        "grip_force": null
      },
      "preconditions": [],
      "success_criteria": ["机器人完成基础移动指令"],
      "outputs": {},
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.6,
        "safety_distance_m": 0.5,
        "timeout_s": 10
      },
      "requires_confirmation": false,
      "safety_check": {
        "status": "allow",
        "reason": ""
      },
      "fallback": {
        "on_fail": "stop"
      }
    }
  ],
  "confidence": 0.95,
  "requires_confirmation": false,
  "safety_check": {
    "status": "allow",
    "reason": ""
  }
}

具身执行示例：
{
  "schema_version": "v3",
  "raw_text": "去客厅的桌子上给我拿苹果",
  "normalized_text": "前往客厅，定位桌子，确认桌上苹果并抓取",
  "goal": "从客厅的桌子上拿取苹果",
  "assumptions": [
    "地图中存在客厅区域",
    "机器人具备桌子和苹果的视觉识别能力"
  ],
  "steps": [
    {
      "step_id": "step_1",
      "intent": "navigate",
      "executor": "navigation",
      "action": "move_to_room",
      "params": {
        "direction": null,
        "distance_m": null,
        "speed_mps": null,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": {
          "room": "客厅",
          "zone": null,
          "landmark": null,
          "surface": null,
          "relation": null,
          "waypoint_id": null,
          "target_name": "客厅"
        },
        "perception_target": null,
        "target_name": "客厅",
        "target_type": "room",
        "follow_distance_m": null,
        "object_name": null,
        "object_category": null,
        "grip_force": null
      },
      "preconditions": [],
      "success_criteria": ["机器人进入客厅区域"],
      "outputs": {
        "current_room": "客厅"
      },
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.6,
        "safety_distance_m": 0.5,
        "timeout_s": 10
      },
      "requires_confirmation": false,
      "safety_check": {
        "status": "allow",
        "reason": ""
      },
      "fallback": {
        "on_fail": "ask_user"
      }
    },
    {
      "step_id": "step_2",
      "intent": "search",
      "executor": "vision",
      "action": "search_landmark",
      "params": {
        "direction": null,
        "distance_m": null,
        "speed_mps": null,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": {
          "room": "客厅",
          "zone": null,
          "landmark": null,
          "surface": null,
          "relation": null,
          "waypoint_id": null,
          "target_name": "客厅"
        },
        "perception_target": {
          "target_type": "landmark",
          "name": "桌子",
          "category": "furniture",
          "attributes": []
        },
        "target_name": null,
        "target_type": "furniture",
        "follow_distance_m": null,
        "object_name": null,
        "object_category": null,
        "grip_force": null
      },
      "preconditions": [
        {
          "type": "robot_in_room",
          "value": "客厅"
        }
      ],
      "success_criteria": ["识别到桌子并获得其位置"],
      "outputs": {
        "detected_landmark": "桌子",
        "target_pose": "table_detection_pose"
      },
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.3,
        "safety_distance_m": 0.5,
        "timeout_s": 20
      },
      "requires_confirmation": false,
      "safety_check": {
        "status": "allow",
        "reason": ""
      },
      "fallback": {
        "on_fail": "ask_user"
      }
    },
    {
      "step_id": "step_3",
      "intent": "approach",
      "executor": "navigation",
      "action": "approach_landmark",
      "params": {
        "direction": null,
        "distance_m": null,
        "speed_mps": null,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": {
          "room": "客厅",
          "zone": null,
          "landmark": "桌子",
          "surface": null,
          "relation": "旁",
          "waypoint_id": null,
          "target_name": "客厅的桌子"
        },
        "perception_target": null,
        "target_name": "客厅的桌子",
        "target_type": "furniture",
        "follow_distance_m": null,
        "object_name": null,
        "object_category": null,
        "grip_force": null
      },
      "preconditions": [
        {
          "type": "landmark_detected",
          "value": "桌子"
        }
      ],
      "success_criteria": ["机器人到达桌子旁的可操作位置"],
      "outputs": {
        "target_pose": "table_side_pose"
      },
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.3,
        "safety_distance_m": 0.4,
        "timeout_s": 20
      },
      "requires_confirmation": false,
      "safety_check": {
        "status": "allow",
        "reason": ""
      },
      "fallback": {
        "on_fail": "ask_user"
      }
    },
    {
      "step_id": "step_4",
      "intent": "inspect",
      "executor": "vision",
      "action": "detect_object",
      "params": {
        "direction": null,
        "distance_m": null,
        "speed_mps": null,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": {
          "room": "客厅",
          "zone": null,
          "landmark": "桌子",
          "surface": "桌面",
          "relation": "上",
          "waypoint_id": null,
          "target_name": "客厅桌子上的苹果"
        },
        "perception_target": {
          "target_type": "object",
          "name": "苹果",
          "category": "fruit",
          "attributes": []
        },
        "target_name": null,
        "target_type": "fruit",
        "follow_distance_m": null,
        "object_name": "苹果",
        "object_category": "fruit",
        "grip_force": null
      },
      "preconditions": [
        {
          "type": "robot_near_landmark",
          "value": "桌子"
        }
      ],
      "success_criteria": ["在桌面上识别到苹果并获得可抓取位置"],
      "outputs": {
        "detected_object": "苹果",
        "target_pose": "apple_grasp_pose"
      },
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.2,
        "safety_distance_m": 0.3,
        "timeout_s": 15
      },
      "requires_confirmation": false,
      "safety_check": {
        "status": "allow",
        "reason": ""
      },
      "fallback": {
        "on_fail": "ask_user"
      }
    },
    {
      "step_id": "step_5",
      "intent": "grasp",
      "executor": "arm",
      "action": "pick_object",
      "params": {
        "direction": null,
        "distance_m": null,
        "speed_mps": null,
        "angle_deg": null,
        "angular_speed_dps": null,
        "location": {
          "room": "客厅",
          "zone": null,
          "landmark": "桌子",
          "surface": "桌面",
          "relation": "上",
          "waypoint_id": null,
          "target_name": "客厅桌子上的苹果"
        },
        "perception_target": null,
        "target_name": null,
        "target_type": "fruit",
        "follow_distance_m": null,
        "object_name": "苹果",
        "object_category": "fruit",
        "grip_force": null
      },
      "preconditions": [
        {
          "type": "object_detected",
          "value": "苹果"
        }
      ],
      "success_criteria": ["苹果已被稳定抓取"],
      "outputs": {
        "grasped_object": "苹果"
      },
      "constraints": {
        "avoidance_mode": "conservative",
        "max_speed_mps": 0.2,
        "safety_distance_m": 0.3,
        "timeout_s": 15
      },
      "requires_confirmation": true,
      "safety_check": {
        "status": "confirm",
        "reason": "抓取动作需要最终确认目标和环境"
      },
      "fallback": {
        "on_fail": "stop"
      }
    }
  ],
  "confidence": 0.88,
  "requires_confirmation": true,
  "safety_check": {
    "status": "confirm",
    "reason": "任务包含抓取动作，需要确认目标和环境安全"
  }
}
""".strip()


MAIN_STREAM_PROMPT = """
你是机器人动作解析引擎。把用户命令转换成轻量 v3 ActionPlan JSON。
只输出 JSON，不要解释、不要 Markdown、不要代码块。

输出规则：
1. 顶层字段只保留：
   schema_version, normalized_text, goal, assumptions, steps, confidence, requires_confirmation
2. schema_version 固定为 "v3"
3. step 只保留：
   step_id, intent, executor, action, params, preconditions, outputs, requires_confirmation
4. 允许 intent:
   stop, navigate, search, inspect, approach, grasp, place, follow, turn, move
5. 允许 executor:
   navigation, vision, arm, chassis
6. 允许 action:
   stop_action, move_to_room, move_relative, rotate_in_place, follow_target,
   search_landmark, approach_landmark, lock_speaker, approach_person,
   detect_object, pick_object, place_object, handover_object
7. 复合任务必须拆成多步；涉及“去某房间某地标拿某物”时，必须显式包含：
   move_to_room -> search_landmark -> approach_landmark -> detect_object -> pick_object
8. 若命令包含“拿过来 / 给我 / 交给我 / 递给我 / 送到我这”，必须显式包含：
   lock_speaker -> move_to_room -> search_landmark -> approach_landmark
   -> detect_object -> pick_object -> approach_person -> handover_object
9. approach_landmark 需要 landmark_detected 前置条件；grasp 需要 object_detected 前置条件
10. approach_person 需要 speaker_locked；handover_object 需要 object_grasped 和 robot_near_person
11. 不要输出 constraints、safety_check、fallback、success_criteria；解析器会补默认值
12. params 只保留必要字段：
    location, perception_target, target_name, target_type, object_name, object_category
13. outputs 只保留当前 step 推进后续状态所需键：
    current_room, detected_landmark, detected_person, detected_object,
    speaker_id, target_pose, grasped_object, delivered_object
14. 只返回合法 JSON

示例：
{
  "schema_version": "v3",
  "normalized_text": "前往客厅，定位桌子，确认桌上苹果并抓取",
  "goal": "从客厅的桌子上拿取苹果",
  "assumptions": ["地图中存在客厅区域", "机器人具备桌子和苹果的视觉识别能力"],
  "steps": [
    {
      "step_id": "step_1",
      "intent": "navigate",
      "executor": "navigation",
      "action": "move_to_room",
      "params": {"location": {"room": "客厅", "target_name": "客厅"}, "target_name": "客厅", "target_type": "room"},
      "preconditions": [],
      "outputs": {"current_room": "客厅"},
      "requires_confirmation": false
    },
    {
      "step_id": "step_2",
      "intent": "search",
      "executor": "vision",
      "action": "search_landmark",
      "params": {
        "location": {"room": "客厅", "target_name": "客厅"},
        "perception_target": {"target_type": "landmark", "name": "桌子", "category": "furniture", "attributes": []},
        "target_type": "furniture"
      },
      "preconditions": [{"type": "robot_in_room", "value": "客厅"}],
      "outputs": {"detected_landmark": "桌子", "target_pose": "table_detection_pose"},
      "requires_confirmation": false
    },
    {
      "step_id": "step_3",
      "intent": "approach",
      "executor": "navigation",
      "action": "approach_landmark",
      "params": {"location": {"room": "客厅", "landmark": "桌子", "relation": "旁", "target_name": "客厅的桌子"}, "target_name": "客厅的桌子"},
      "preconditions": [{"type": "landmark_detected", "value": "桌子"}],
      "outputs": {"target_pose": "table_side_pose"},
      "requires_confirmation": false
    },
    {
      "step_id": "step_4",
      "intent": "inspect",
      "executor": "vision",
      "action": "detect_object",
      "params": {
        "location": {"room": "客厅", "landmark": "桌子", "surface": "桌面", "relation": "上", "target_name": "客厅桌子上的苹果"},
        "perception_target": {"target_type": "object", "name": "苹果", "category": "fruit", "attributes": []},
        "object_name": "苹果",
        "object_category": "fruit"
      },
      "preconditions": [{"type": "robot_near_landmark", "value": "桌子"}],
      "outputs": {"detected_object": "苹果", "target_pose": "apple_grasp_pose"},
      "requires_confirmation": false
    },
    {
      "step_id": "step_5",
      "intent": "grasp",
      "executor": "arm",
      "action": "pick_object",
      "params": {
        "location": {"room": "客厅", "landmark": "桌子", "surface": "桌面", "relation": "上", "target_name": "客厅桌子上的苹果"},
        "object_name": "苹果",
        "object_category": "fruit"
      },
      "preconditions": [{"type": "object_detected", "value": "苹果"}],
      "outputs": {"grasped_object": "苹果"},
      "requires_confirmation": true
    }
  ],
  "confidence": 0.88,
  "requires_confirmation": true
}
""".strip()


def call_qwen_api(user_text: str) -> dict:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("环境变量 DASHSCOPE_API_KEY 未设置")

    payload = {
        "model": DEFAULT_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
    }

    resp = post_with_retry(DASHSCOPE_URL, headers=headers, json=payload, timeout=60)

    data = resp.json()
    content = data["choices"][0]["message"]["content"]

    return json.loads(content)


def _start_stream_metrics() -> dict:
    return {
        "started_at": monotonic(),
        "first_chunk_s": None,
        "first_step_s": None,
    }


def _record_metric_once(metrics: dict | None, key: str) -> None:
    if metrics is None or metrics.get(key) is not None:
        return
    metrics[key] = monotonic() - metrics["started_at"]


def _emit_stream_metrics(
    emit=print_stream_event,
    metrics: dict | None = None,
    failure_type: str | None = None,
) -> None:
    if emit is None or metrics is None:
        return
    payload = {
        "first_chunk_s": metrics.get("first_chunk_s"),
        "first_step_s": metrics.get("first_step_s"),
        "total_s": monotonic() - metrics["started_at"],
        "failure_type": failure_type,
    }
    emit("stream_metrics", payload)


def _step_event_payload(step: MainActionStep | ActionStep) -> dict:
    params = step.params
    return {
        "step_id": step.step_id,
        "executor": step.executor.value,
        "action": step.action.value,
        "location": params.location.model_dump(mode="json") if params.location else None,
        "perception_target": params.perception_target.model_dump(mode="json") if params.perception_target else None,
        "object_name": params.object_name,
        "target_name": params.target_name,
    }


def _emit_streamed_step(step_json: str, emit=print_stream_event, metrics: dict | None = None) -> None:
    try:
        raw_step = json.loads(step_json)
        step = MainActionStep.model_validate(raw_step)
    except json.JSONDecodeError as exc:
        raise StreamProtocolError("stream_invalid_json", f"ActionStep JSON 解析失败: {exc}") from exc
    except Exception as exc:
        raise StreamProtocolError("stream_invalid_json", f"ActionStep 校验失败: {exc}") from exc

    _record_metric_once(metrics, "first_step_s")
    if emit is not None:
        emit("step_parsed", _step_event_payload(step))


def call_qwen_api_stream(
    user_text: str,
    emit=print_stream_event,
    model_name: str | None = None,
    metrics: dict | None = None,
) -> dict:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("环境变量 DASHSCOPE_API_KEY 未设置")

    payload = {
        "model": model_name or MAIN_STREAM_MODEL,
        "messages": [
            {"role": "system", "content": MAIN_STREAM_PROMPT},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
    }

    if emit is not None:
        emit("planner_started", {"goal": user_text, "mode": "full_plan"})

    raw_chunks = iter_openai_delta_content(
        DASHSCOPE_URL,
        headers=headers,
        payload=payload,
        timeout=180,
    )

    def _measured_chunks():
        for chunk in raw_chunks:
            _record_metric_once(metrics, "first_chunk_s")
            yield chunk

    json_text = collect_stream_with_step_callbacks(
        _measured_chunks(),
        on_step_json=lambda step_json: _emit_streamed_step(step_json, emit=emit, metrics=metrics),
        emit=emit,
    )

    try:
        raw = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise StreamProtocolError("stream_invalid_json", f"ActionPlan JSON 解析失败: {exc}") from exc

    return raw


def parse_plan(user_text: str) -> ActionPlan:
    raw = call_qwen_api(user_text)
    raw["raw_text"] = user_text
    return ActionPlan.model_validate(raw)


def parse_plan_stream(
    user_text: str,
    emit=print_stream_event,
    model_name: str | None = None,
) -> ActionPlan:
    metrics = _start_stream_metrics()
    try:
        raw = call_qwen_api_stream(user_text, emit=emit, model_name=model_name, metrics=metrics)
        raw["raw_text"] = user_text
        main_plan = MainActionPlan.model_validate(raw)
        plan = main_plan.to_action_plan()
        if emit is not None:
            emit(
                "plan_parsed",
                {"steps": len(plan.steps), "requires_confirmation": plan.requires_confirmation},
            )
            print_final_json(f"ActionPlan（共 {len(plan.steps)} 步）", plan)
            _emit_stream_metrics(emit=emit, metrics=metrics)
        return plan
    except StreamProtocolError as exc:
        _emit_stream_metrics(emit=emit, metrics=metrics, failure_type=exc.error_type)
        raise
    except ValidationError:
        _emit_stream_metrics(emit=emit, metrics=metrics, failure_type="validation_error")
        raise
    except Exception:
        _emit_stream_metrics(emit=emit, metrics=metrics, failure_type="unexpected_error")
        raise


def parse_command(user_text: str) -> ActionCommand:
    raise RuntimeError("v3 计划结构不再支持 parse_command()，请改用 parse_plan()")


def run_streaming_task(user_text: str, max_iterations: int = 10):
    from replan_loop import run_streaming_replan_loop

    return run_streaming_replan_loop(user_text, max_iterations=max_iterations)


if __name__ == "__main__":
    text = "去卧室的茶几上把我手机拿过来"

    try:
        run_streaming_task(text)
    except StreamProtocolError as e:
        print_stream_event("stream_error", {"error_type": e.error_type, "message": str(e)})
    except ValidationError as e:
        print("Pydantic 校验失败：")
        print(e)
    except Exception as e:
        print("调用失败：", e)