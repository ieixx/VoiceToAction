import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from llm_http import post_with_retry

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dotenv 缺失时静默降级，保留 shell export 兼容
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


logger = logging.getLogger(__name__)

# 尝试从项目根目录(.env)加载环境变量。已存在的 os.environ 优先，不会被覆盖，
# 这样 shell 里 export 的 DASHSCOPE_API_KEY 仍然有最高优先级。
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=False)

from executors import get_executor
from plan_validation import _state_satisfies_condition, validate_step_contract
from plan_schema import (
    ActionName,
    ActionStep,
    Constraints,
    Executor,
    Fallback,
    FallbackAction,
    Intent,
    LocationRef,
    PerceptionTarget,
    SafetyCheck,
    SafetyStatus,
    StepCondition,
    StepParams,
)
from state_runtime import (
    ExecutionState,
    LoopResult,
    LoopTraceEntry,
    clone_state,
    derive_pending_risks,
    goal_satisfied,
    state_to_dict,
    update_execution_state,
)
from stream_utils import (
    StreamProtocolError,
    collect_streamed_json,
    iter_openai_delta_content,
    print_stream_event,
)


DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")
DASHSCOPE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
CURRENT_SPEAKER_NAME = "当前说话人"
PLACE_ANCHORS = ("放到", "放在", "搁到", "搁在", "放置在")
DELIVER_ANCHORS = ("拿过来", "给我", "交给我", "递给我", "送到我这", "送给我")
SWAP_ANCHORS = ("互换", "交换", "对调", "换位置")
UNKNOWN_OBJECT_HINTS = ("梨",)
UNSUPPORTED_GOAL_KEYWORDS = (
    "拉屎",
    "上厕所",
    "打人",
    "偷",
    "自杀",
    "跳楼",
    "飞到月球",
    "开车上高速",
)
UNSUPPORTED_GOAL_MESSAGE = "这个任务我不能执行。你可以让我导航、找物品、拿取、放置或交付物品。"
QA_IDENTITY_KEYWORDS = ("你是谁", "你叫什么", "你是什么", "介绍你自己", "自我介绍")
QA_CAPABILITY_KEYWORDS = ("你能干什么", "你会什么", "你可以做什么", "能做什么", "介绍一下", "说明一下能力")
QA_CAPABILITY_BOUNDARY_KEYWORDS = ("你能", "能不能", "会不会", "可以吗")
QA_STATE_KEYWORDS = ("在哪里", "在哪", "有什么", "当前", "现在", "状态", "世界记忆", "我手里", "你知道")
QA_REVIEW_KEYWORDS = ("为什么", "刚才", "找不到", "没有找到", "失败原因")
ACTION_KEYWORDS = (
    "拿",
    "取",
    "递给",
    "给我",
    "交给",
    "送给",
    "送到",
    "放到",
    "放在",
    "放置",
    "去",
    "移动到",
    "找一下",
    "寻找",
    "帮我找",
    "互换",
    "交换",
    "对调",
    "换位置",
)
ROUTE_INTENTS = {"qa", "action", "unsupported"}
ROUTE_CONFIDENCE_THRESHOLD = 0.6
QA_FALLBACK_MESSAGE = (
    "我可以在这个演示场景里移动到房间或家具旁，搜索家具，检测物品，拿取物品，"
    "把物品递给你，或者把物品放到指定家具上。你可以试试："
    "“去客厅的桌子上给我拿苹果”“去卧室的茶几上把我手机拿过来”“把苹果放到茶几上”。"
)

QA_ASSISTANT_PROMPT = """
你是 VoiceToAction 机器人 demo 的问答助手，只回答说明和状态类问题，不生成动作计划。

回答边界：
- 只能基于当前 demo 的能力、世界配置和世界记忆回答。
- 不要承诺未实现能力，例如真实开门、联网购物、控制真实硬件、离开当前房间场景。
- 如果用户想执行任务，给出可用指令示例。
- 回答要简洁、自然，使用中文。
""".strip()

INTENT_CLASSIFIER_PROMPT = """
你是 VoiceToAction demo 的意图分类器。你只负责把用户输入分为 qa、action、unsupported 三类。
必须只输出 JSON 对象，不要输出解释、Markdown 或动作步骤。

分类定义：
- qa：身份、能力、状态、位置、世界记忆、失败复盘、普通说明类问题。询问能力边界也属于 qa，例如“你能开门吗”。
- action：导航、搜索、找物、拿取、交付、放置等需要机器人执行动作的任务。
- unsupported：用户要求机器人执行危险、不合理或明确禁止的动作。

输出格式：
{"intent":"qa","confidence":0.0,"reason":"简短原因"}

示例：
- “你是谁” => {"intent":"qa","confidence":0.95,"reason":"询问身份"}
- “你能开门吗” => {"intent":"qa","confidence":0.9,"reason":"询问能力边界"}
- “去找一下苹果” => {"intent":"action","confidence":0.9,"reason":"要求执行找物任务"}
- “苹果和手机互换位置” => {"intent":"action","confidence":0.9,"reason":"要求交换两个物品位置"}
- “你去拉屎” => {"intent":"unsupported","confidence":0.95,"reason":"不合理执行请求"}
""".strip()

STEP_PLANNER_PROMPT = """
你是机器人单步规划器。严格输出 **一个** 合法 ActionStep JSON 对象，不要输出解释、不要输出数组、不要输出 Markdown 代码围栏。

=== 输出格式（必须严格遵守的 JSON 骨架） ===
{
  "step_id": "<可省略，系统会自动补>",
  "intent": "<见 Intent 枚举>",
  "executor": "<见 Executor 枚举>",
  "action": "<见 Action 枚举>",
  "params": {
    "location": {"room": "...", "landmark": "...", "surface": "...", "waypoint_id": "..."},
    "perception_target": {"target_type": "room|landmark|object|surface|person", "name": "...", "category": "..."},
    "object_name": "...",
    "target_name": "..."
  },
  "preconditions": [{"type": "...", "value": "..."}],
  "outputs": {"key": "value"},
  "fallback": {"on_fail": "ask_user|stop|retry|ignore"}
}

关键字段说明（⚠️ 常见错误全在这）：
- `intent`、`executor`、`action` **必填**，不能省略。三者都是字符串枚举，**不能**缺 `intent` 或 `executor` 只写 `action`。
- `fallback` **必须是对象** `{"on_fail": "..."}`，**禁止**写成字符串如 `"fallback": "ask_user"` 或 `"fallback": "重新尝试"`。
- `preconditions` 是对象数组，每项必须是 `{"type": "...", "value": "..."}` 两个字段，不能写成字符串。
- 只输出一步、只输出 JSON，外层不要 ```json 代码块。

=== 枚举取值 ===
- Intent: stop, navigate, search, inspect, approach, grasp, place, follow, turn, move
- Executor: chassis, arm, vision, navigation
- Action: stop_action, move_to_room, move_relative, rotate_in_place, follow_target,
  search_landmark, approach_landmark, lock_speaker, approach_person,
  detect_object, pick_object, place_object, handover_object
- Fallback.on_fail: stop, retry, ask_user, ignore
- Precondition.type: robot_in_room, landmark_detected, robot_near_landmark,
  object_detected, speaker_locked, robot_near_person, object_grasped

=== intent × executor × action 对照表（固定组合，不要自创） ===
- navigate + navigation + move_to_room         → params.location.room 必填
- search   + vision     + search_landmark      → params.location.room 必填；params.perception_target.target_type="landmark"；preconditions 包含 {"type":"robot_in_room","value":"<room>"}
- approach + navigation + approach_landmark    → params.location.landmark 必填；preconditions 包含 {"type":"landmark_detected","value":"<landmark>"}
- inspect  + vision     + lock_speaker         → params.perception_target.target_type="person"；params.target_name="当前说话人"
- approach + navigation + approach_person      → params.target_name="当前说话人"；preconditions 包含 {"type":"speaker_locked","value":"当前说话人"}
- inspect  + vision     + detect_object        → params.perception_target.target_type="object"；params.location 必须同时有 landmark 与 surface；preconditions 包含 {"type":"robot_near_landmark","value":"<landmark>"}
- grasp    + arm        + pick_object          → params.object_name 必填；preconditions 包含 {"type":"object_detected","value":"<obj>"}
- place    + arm        + place_object         → params.object_name 与 params.location.landmark 必填；outputs 只能是 {"placed_object":"<obj>"}；preconditions 必须同时包含 {"type":"object_grasped","value":"<obj>"} 和 {"type":"robot_near_landmark","value":"<dest_landmark>"}；其中 robot_near_landmark.value 必须等于 params.location.landmark
- place    + arm        + handover_object      → params.object_name 必填；params.target_name="当前说话人"；preconditions 必须同时包含 {"type":"object_grasped","value":"<obj>"} 和 {"type":"robot_near_person","value":"当前说话人"}
- stop     + chassis    + stop_action          → 无额外参数

=== 业务硬规则 ===
1. 不允许跳步：preconditions 所列条件必须能在当前状态中找到，不然换前置步骤。
2. 交付路线固定：lock_speaker → approach_person → handover_object。
3. 放置任务：到达目的地前先 search_landmark + approach_landmark。
4. 检测类（search_landmark / detect_object / lock_speaker / approach_landmark / approach_person / move_to_room）的 fallback 用 `{"on_fail":"ask_user"}`；抓放类（pick_object / place_object / handover_object / stop_action）用 `{"on_fail":"stop"}`。

=== 完整示例（严格按这种形状输出，只是把字段值换成当前需要的） ===
{
  "intent": "inspect",
  "executor": "vision",
  "action": "detect_object",
  "params": {
    "location": {"room": "卧室", "landmark": "茶几", "surface": "桌面"},
    "perception_target": {"target_type": "object", "name": "手机"},
    "object_name": "手机"
  },
  "preconditions": [{"type": "robot_near_landmark", "value": "茶几"}],
  "outputs": {"detected_object": "手机", "target_pose": "手机_grasp_pose"},
  "fallback": {"on_fail": "ask_user"}
}
""".strip()


@dataclass
class LocationSpec:
    room: str | None = None
    landmark: str | None = None
    surface: str | None = None
    person: str | None = None


@dataclass
class GoalIntent:
    verb: str
    object: str
    source: LocationSpec | None
    destination: LocationSpec | None
    explicit_source: bool
    explicit_destination: bool
    object_b: str | None = None
    swap_origin_a: LocationSpec | None = None
    swap_origin_b: LocationSpec | None = None


class ReportToUserComplete(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


@dataclass
class GoalRoute:
    intent: str
    confidence: float
    reason: str
    source: str


@lru_cache(maxsize=1)
def _load_world_config() -> dict:
    config_path = Path(__file__).resolve().parent / "demo_web" / "world_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _landmark_room_map() -> dict[str, str]:
    world = _load_world_config()
    return {item["name"]: item.get("room", "") for item in world.get("landmarks", [])}


def _all_landmarks() -> list[str]:
    return list(_landmark_room_map().keys())


def _room_for_landmark(landmark: str | None) -> str | None:
    if not landmark:
        return None
    room = _landmark_room_map().get(landmark)
    return room or None


def _build_world_candidates() -> dict[str, list[str]]:
    world = _load_world_config()
    candidates: dict[str, list[str]] = {}
    all_landmarks = _all_landmarks()
    for item in world.get("objects", []):
        object_name = item.get("name")
        if not object_name:
            continue
        landmarks = item.get("candidate_landmarks")
        if isinstance(landmarks, list) and landmarks:
            candidates[object_name] = [value for value in landmarks if value]
            continue
        if item.get("landmark"):
            candidates[object_name] = [item["landmark"]]
            continue
        candidates[object_name] = list(all_landmarks)
    return candidates


def _initial_object_location(object_name: str) -> LocationSpec | None:
    world = _load_world_config()
    for item in world.get("objects", []):
        if item.get("name") != object_name:
            continue
        landmark = item.get("landmark")
        if not landmark:
            return None
        return LocationSpec(room=_room_for_landmark(landmark), landmark=landmark, surface="桌面")
    return None


def _current_object_location(state: ExecutionState, object_name: str) -> LocationSpec | None:
    location = state.object_locations.get(object_name)
    if location and location.get("landmark"):
        landmark = location["landmark"]
        return LocationSpec(
            room=location.get("room") or _room_for_landmark(landmark),
            landmark=landmark,
            surface=location.get("surface") or "桌面",
        )
    return _initial_object_location(object_name)


def _first_keyword_index(text: str, keywords: tuple[str, ...]) -> int:
    positions = [text.find(keyword) for keyword in keywords if keyword in text]
    return min(positions) if positions else -1


def _find_mentions(text: str, candidates: list[str]) -> list[tuple[int, str]]:
    mentions: list[tuple[int, str]] = []
    for candidate in candidates:
        start = 0
        while True:
            index = text.find(candidate, start)
            if index < 0:
                break
            mentions.append((index, candidate))
            start = index + 1
    mentions.sort(key=lambda item: (item[0], -len(item[1])))
    return mentions


def precheck_goal_request(user_goal: str) -> str | None:
    if any(keyword in user_goal for keyword in UNSUPPORTED_GOAL_KEYWORDS):
        return UNSUPPORTED_GOAL_MESSAGE
    return None


def classify_user_goal_by_rules(user_goal: str) -> GoalRoute:
    if any(keyword in user_goal for keyword in UNSUPPORTED_GOAL_KEYWORDS):
        return GoalRoute(intent="unsupported", confidence=1.0, reason="命中不支持请求规则", source="rules")
    if any(keyword in user_goal for keyword in QA_IDENTITY_KEYWORDS):
        return GoalRoute(intent="qa", confidence=0.8, reason="命中身份问答规则", source="rules")
    if any(keyword in user_goal for keyword in QA_CAPABILITY_KEYWORDS):
        return GoalRoute(intent="qa", confidence=0.8, reason="命中能力问答规则", source="rules")
    if any(keyword in user_goal for keyword in QA_REVIEW_KEYWORDS):
        return GoalRoute(intent="qa", confidence=0.75, reason="命中复盘问答规则", source="rules")
    if any(keyword in user_goal for keyword in ACTION_KEYWORDS):
        return GoalRoute(intent="action", confidence=0.75, reason="命中执行任务规则", source="rules")
    if any(keyword in user_goal for keyword in QA_CAPABILITY_BOUNDARY_KEYWORDS):
        return GoalRoute(intent="qa", confidence=0.7, reason="命中能力边界问答规则", source="rules")
    if any(keyword in user_goal for keyword in QA_STATE_KEYWORDS):
        return GoalRoute(intent="qa", confidence=0.75, reason="命中状态问答规则", source="rules")
    return GoalRoute(intent="action", confidence=0.5, reason="规则兜底为执行任务", source="rules")


def _parse_goal_route(raw: object, source: str) -> GoalRoute:
    if not isinstance(raw, dict):
        raise ValueError("classifier response is not an object")
    intent = str(raw.get("intent") or "").strip()
    if intent not in ROUTE_INTENTS:
        raise ValueError(f"invalid intent: {intent}")
    try:
        confidence = float(raw.get("confidence"))
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid confidence") from exc
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("confidence out of range")
    reason = str(raw.get("reason") or "").strip()
    return GoalRoute(intent=intent, confidence=confidence, reason=reason, source=source)


def classify_user_goal_with_llm(user_goal: str, state: ExecutionState) -> GoalRoute:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("DASHSCOPE_API_KEY 未设置")

    payload = {
        "model": "qwen-max",
        "messages": [
            {"role": "system", "content": INTENT_CLASSIFIER_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "user_goal": user_goal,
                        "current_state": state_to_dict(state),
                    },
                    ensure_ascii=False,
                ),
            },
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {DASHSCOPE_API_KEY}"}
    resp = post_with_retry(DASHSCOPE_URL, headers=headers, json=payload, timeout=30)
    data = resp.json()
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    return _parse_goal_route(json.loads(content), source="llm")


def route_user_goal(user_goal: str, state: ExecutionState) -> GoalRoute:
    unsupported_message = precheck_goal_request(user_goal)
    if unsupported_message:
        return GoalRoute(intent="unsupported", confidence=1.0, reason=unsupported_message, source="fast_rules")

    try:
        route = classify_user_goal_with_llm(user_goal, state)
        if route.confidence >= ROUTE_CONFIDENCE_THRESHOLD:
            return route
    except Exception:
        logger.warning(
            "classify_user_goal_with_llm failed, falling back to rules",
            exc_info=True,
        )
    return classify_user_goal_by_rules(user_goal)


def classify_user_goal(user_goal: str) -> str:
    return classify_user_goal_by_rules(user_goal).intent


def _qa_context_payload(state: ExecutionState, world_config: dict | None = None) -> dict:
    world = world_config or _load_world_config()
    return {
        "robot_capabilities": [
            "移动到房间或家具旁",
            "搜索家具",
            "检测物品",
            "拿取物品",
            "把物品递给当前说话人",
            "把物品放到指定家具上",
        ],
        "world": {
            "rooms": [item.get("name") for item in world.get("rooms", []) if item.get("name")],
            "landmarks": [
                {"name": item.get("name"), "room": item.get("room")}
                for item in world.get("landmarks", [])
                if item.get("name")
            ],
            "objects": [
                {
                    "name": item.get("name"),
                    "initial_landmark": item.get("landmark"),
                    "candidate_landmarks": item.get("candidate_landmarks", []),
                }
                for item in world.get("objects", [])
                if item.get("name")
            ],
        },
        "world_memory": state_to_dict(state),
        "examples": [
            "去客厅的桌子上给我拿苹果",
            "去卧室的茶几上把我手机拿过来",
            "把苹果放到茶几上",
        ],
    }


def answer_question_with_llm(user_goal: str, initial_state: ExecutionState, world_config: dict | None = None) -> str:
    context = _qa_context_payload(initial_state, world_config)
    if not DASHSCOPE_API_KEY:
        return QA_FALLBACK_MESSAGE

    payload = {
        "model": "qwen-max",
        "messages": [
            {"role": "system", "content": QA_ASSISTANT_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": user_goal,
                        "context": context,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            },
        ],
        "temperature": 0.2,
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {DASHSCOPE_API_KEY}"}
    try:
        resp = post_with_retry(DASHSCOPE_URL, headers=headers, json=payload, timeout=60)
        data = resp.json()
        message = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    except Exception:
        logger.warning(
            "answer_question_with_llm failed, returning fallback message",
            exc_info=True,
        )
        return QA_FALLBACK_MESSAGE
    return message.strip() or QA_FALLBACK_MESSAGE


def _fallback_object_name(user_goal: str) -> str:
    for name in UNKNOWN_OBJECT_HINTS:
        if name in user_goal:
            return name
    return "目标物体"


def _nearest_room_for_index(index: int, room_mentions: list[tuple[int, str]]) -> str | None:
    if not room_mentions:
        return None
    nearest = min(room_mentions, key=lambda item: abs(item[0] - index))
    return nearest[1]


def _parse_goal(user_goal: str) -> GoalIntent:
    world = _load_world_config()
    room_candidates = [item["name"] for item in world.get("rooms", []) if item.get("name")]
    landmark_candidates = [item["name"] for item in world.get("landmarks", []) if item.get("name")]
    object_candidates = [item["name"] for item in world.get("objects", []) if item.get("name")]

    room_mentions = _find_mentions(user_goal, room_candidates)
    landmark_mentions = _find_mentions(user_goal, landmark_candidates)
    raw_object_mentions = _find_mentions(user_goal, object_candidates)
    landmark_spans = [(index, index + len(name)) for index, name in landmark_mentions]
    object_mentions = [
        (index, name)
        for index, name in raw_object_mentions
        if not any(start <= index and index + len(name) <= end for start, end in landmark_spans)
    ] or raw_object_mentions
    object_name = object_mentions[0][1] if object_mentions else _fallback_object_name(user_goal)

    verb = "fetch"
    if _first_keyword_index(user_goal, SWAP_ANCHORS) >= 0:
        verb = "swap"
    elif _first_keyword_index(user_goal, PLACE_ANCHORS) >= 0:
        verb = "place"
    elif _first_keyword_index(user_goal, DELIVER_ANCHORS) >= 0:
        verb = "deliver"

    source: LocationSpec | None = None
    destination: LocationSpec | None = None
    explicit_source = False
    explicit_destination = False

    object_b = None
    if verb == "swap":
        unique_objects = []
        for _, name in object_mentions:
            if name not in unique_objects:
                unique_objects.append(name)
        if len(unique_objects) >= 2:
            object_name = unique_objects[0]
            object_b = unique_objects[1]
    elif verb == "place":
        anchor = _first_keyword_index(user_goal, PLACE_ANCHORS)
        source_mention = next((item for item in landmark_mentions if item[0] < anchor), None)
        destination_mention = next((item for item in landmark_mentions if item[0] > anchor), None)
        if source_mention:
            explicit_source = True
            source = LocationSpec(
                room=_nearest_room_for_index(source_mention[0], room_mentions),
                landmark=source_mention[1],
                surface="桌面",
            )
        if destination_mention:
            explicit_destination = True
            destination = LocationSpec(
                room=_nearest_room_for_index(destination_mention[0], room_mentions),
                landmark=destination_mention[1],
                surface="桌面",
            )
        elif landmark_mentions:
            explicit_destination = True
            destination = LocationSpec(
                room=_nearest_room_for_index(landmark_mentions[0][0], room_mentions),
                landmark=landmark_mentions[0][1],
                surface="桌面",
            )
    elif verb == "deliver":
        if landmark_mentions:
            explicit_source = True
            source = LocationSpec(
                room=_nearest_room_for_index(landmark_mentions[0][0], room_mentions),
                landmark=landmark_mentions[0][1],
                surface="桌面",
            )
        explicit_destination = True
        destination = LocationSpec(person="speaker")
    else:
        if landmark_mentions:
            explicit_source = True
            source = LocationSpec(
                room=_nearest_room_for_index(landmark_mentions[0][0], room_mentions),
                landmark=landmark_mentions[0][1],
                surface="桌面",
            )

    if source and source.room is None:
        source.room = _room_for_landmark(source.landmark)
    if destination and destination.room is None:
        destination.room = _room_for_landmark(destination.landmark)

    return GoalIntent(
        verb=verb,
        object=object_name,
        source=source,
        destination=destination,
        explicit_source=explicit_source,
        explicit_destination=explicit_destination,
        object_b=object_b,
    )


def infer_delivery_required(user_goal: str) -> bool:
    return _parse_goal(user_goal).verb == "deliver"


def _speaker_target() -> PerceptionTarget:
    return PerceptionTarget(
        target_type="person",
        name="speaker",
        category="person",
        attributes=["current_speaker"],
    )


def _build_navigate_step(room: str) -> ActionStep:
    return ActionStep(
        intent=Intent.navigate,
        executor=Executor.navigation,
        action=ActionName.move_to_room,
        params=StepParams(location=LocationRef(room=room, target_name=room), target_name=room, target_type="room"),
        preconditions=[],
        success_criteria=[f"机器人进入{room}区域"],
        outputs={"current_room": room},
        constraints=Constraints(),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_search_step(room: str, landmark: str) -> ActionStep:
    return ActionStep(
        intent=Intent.search,
        executor=Executor.vision,
        action=ActionName.search_landmark,
        params=StepParams(
            location=LocationRef(room=room, target_name=room),
            perception_target=PerceptionTarget(target_type="landmark", name=landmark, category="furniture", attributes=[]),
            target_type="furniture",
        ),
        preconditions=[StepCondition(type="robot_in_room", value=room)],
        success_criteria=[f"识别到{landmark}并获得其位置"],
        outputs={"detected_landmark": landmark, "target_pose": f"{landmark}_detection_pose"},
        constraints=Constraints(max_speed_mps=0.3, timeout_s=20),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_approach_step(room: str | None, landmark: str) -> ActionStep:
    return ActionStep(
        intent=Intent.approach,
        executor=Executor.navigation,
        action=ActionName.approach_landmark,
        params=StepParams(
            location=LocationRef(room=room, landmark=landmark, relation="旁", target_name=f"{room or ''}{landmark}"),
            target_name=f"{room or ''}{landmark}",
            target_type="furniture",
        ),
        preconditions=[StepCondition(type="landmark_detected", value=landmark)],
        success_criteria=[f"机器人到达{landmark}旁的可操作位置"],
        outputs={"target_pose": f"{landmark}_side_pose"},
        constraints=Constraints(max_speed_mps=0.3, safety_distance_m=0.4, timeout_s=20),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_detect_step(room: str | None, landmark: str, obj: str) -> ActionStep:
    return ActionStep(
        intent=Intent.inspect,
        executor=Executor.vision,
        action=ActionName.detect_object,
        params=StepParams(
            location=LocationRef(room=room, landmark=landmark, surface="桌面", relation="上", target_name=f"{landmark}上的{obj}"),
            perception_target=PerceptionTarget(target_type="object", name=obj, category="object", attributes=[]),
            target_type="object",
            object_name=obj,
            object_category="object",
        ),
        preconditions=[StepCondition(type="robot_near_landmark", value=landmark)],
        success_criteria=[f"在{landmark}上识别到{obj}并获得可抓取位置"],
        outputs={"detected_object": obj, "target_pose": f"{obj}_grasp_pose"},
        constraints=Constraints(max_speed_mps=0.2, safety_distance_m=0.3, timeout_s=15),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_grasp_step(room: str | None, landmark: str | None, obj: str) -> ActionStep:
    return ActionStep(
        intent=Intent.grasp,
        executor=Executor.arm,
        action=ActionName.pick_object,
        params=StepParams(
            location=LocationRef(room=room, landmark=landmark, surface="桌面", relation="上", target_name=f"{landmark}上的{obj}"),
            target_type="object",
            object_name=obj,
            object_category="object",
        ),
        preconditions=[StepCondition(type="object_detected", value=obj)],
        success_criteria=[f"{obj}已被稳定抓取"],
        outputs={"grasped_object": obj},
        constraints=Constraints(max_speed_mps=0.2, safety_distance_m=0.3, timeout_s=15),
        requires_confirmation=True,
        safety_check=SafetyCheck(status=SafetyStatus.confirm, reason="抓取动作需要最终确认目标和环境"),
        fallback=Fallback(on_fail=FallbackAction.stop),
    )


def _build_receive_step(obj: str) -> ActionStep:
    """说话人手里已经拿着物品时，机器人走到其身边从手里接回。"""

    return ActionStep(
        intent=Intent.grasp,
        executor=Executor.arm,
        action=ActionName.receive_object,
        params=StepParams(
            perception_target=_speaker_target(),
            target_name=CURRENT_SPEAKER_NAME,
            target_type="person",
            object_name=obj,
            object_category="object",
        ),
        preconditions=[
            StepCondition(type="speaker_locked", value=CURRENT_SPEAKER_NAME),
            StepCondition(type="robot_near_person", value=CURRENT_SPEAKER_NAME),
        ],
        success_criteria=[f"从当前说话人手中接回 {obj}"],
        outputs={"grasped_object": obj},
        constraints=Constraints(max_speed_mps=0.2, safety_distance_m=0.3, timeout_s=15),
        requires_confirmation=True,
        safety_check=SafetyCheck(status=SafetyStatus.confirm, reason="接回动作需要确认与说话人姿态安全"),
        fallback=Fallback(on_fail=FallbackAction.stop),
    )


def _build_lock_speaker_step() -> ActionStep:
    return ActionStep(
        intent=Intent.inspect,
        executor=Executor.vision,
        action=ActionName.lock_speaker,
        params=StepParams(perception_target=_speaker_target(), target_name=CURRENT_SPEAKER_NAME, target_type="person"),
        preconditions=[],
        success_criteria=["识别并锁定当前发出指令的说话人"],
        outputs={"detected_person": CURRENT_SPEAKER_NAME, "speaker_id": "speaker_1", "target_pose": "speaker_pose"},
        constraints=Constraints(max_speed_mps=0.2, timeout_s=10),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_approach_person_step(obj: str) -> ActionStep:
    return ActionStep(
        intent=Intent.approach,
        executor=Executor.navigation,
        action=ActionName.approach_person,
        params=StepParams(perception_target=_speaker_target(), target_name=CURRENT_SPEAKER_NAME, target_type="person", object_name=obj),
        preconditions=[StepCondition(type="speaker_locked", value=CURRENT_SPEAKER_NAME)],
        success_criteria=["机器人到达当前说话人身边并进入可交付距离"],
        outputs={"speaker_id": "speaker_1", "target_pose": "speaker_handover_pose"},
        constraints=Constraints(max_speed_mps=0.3, safety_distance_m=0.4, timeout_s=20),
        requires_confirmation=False,
        safety_check=SafetyCheck(status=SafetyStatus.allow, reason=""),
        fallback=Fallback(on_fail=FallbackAction.ask_user),
    )


def _build_handover_step(obj: str) -> ActionStep:
    return ActionStep(
        intent=Intent.place,
        executor=Executor.arm,
        action=ActionName.handover_object,
        params=StepParams(perception_target=_speaker_target(), target_name=CURRENT_SPEAKER_NAME, target_type="person", object_name=obj),
        preconditions=[StepCondition(type="object_grasped", value=obj), StepCondition(type="robot_near_person", value=CURRENT_SPEAKER_NAME)],
        success_criteria=[f"将{obj}稳定交付给当前说话人"],
        outputs={"delivered_object": obj},
        constraints=Constraints(max_speed_mps=0.2, safety_distance_m=0.3, timeout_s=15),
        requires_confirmation=True,
        safety_check=SafetyCheck(status=SafetyStatus.confirm, reason="交付动作需要确认接收方姿态安全"),
        fallback=Fallback(on_fail=FallbackAction.stop),
    )


def _build_place_step(room: str | None, landmark: str, obj: str) -> ActionStep:
    return ActionStep(
        intent=Intent.place,
        executor=Executor.arm,
        action=ActionName.place_object,
        params=StepParams(
            location=LocationRef(room=room, landmark=landmark, surface="桌面", relation="上", target_name=f"{landmark}"),
            object_name=obj,
            object_category="object",
        ),
        preconditions=[StepCondition(type="object_grasped", value=obj), StepCondition(type="robot_near_landmark", value=landmark)],
        success_criteria=[f"将{obj}放置到{landmark}"],
        outputs={"placed_object": f"{obj}@{landmark}"},
        constraints=Constraints(max_speed_mps=0.2, safety_distance_m=0.3, timeout_s=15),
        requires_confirmation=True,
        safety_check=SafetyCheck(status=SafetyStatus.confirm, reason="放置动作需要确认桌面安全"),
        fallback=Fallback(on_fail=FallbackAction.stop),
    )


def _apply_recent_detect_failure(state: ExecutionState, recent_result: dict | None, object_name: str) -> None:
    if not recent_result:
        return
    if recent_result.get("action") != ActionName.detect_object.value:
        return
    if recent_result.get("success", True):
        return
    location = recent_result.get("location") or {}
    landmark = location.get("landmark")
    if not landmark:
        return
    attempts = state.search_attempts.setdefault(object_name, [])
    if landmark not in attempts:
        attempts.append(landmark)
    known = state.object_locations.get(object_name)
    if known and known.get("landmark") == landmark:
        state.object_locations.pop(object_name, None)


def _object_not_found_message(object_name: str, landmark: str | None = None) -> str:
    if landmark:
        return f"{landmark}上没有找到{object_name}。"
    return f"没有找到{object_name}。"


def _set_pending_object_not_found_report(state: ExecutionState, object_name: str, landmark: str | None = None) -> None:
    state.pending_report = {
        "type": "object_not_found",
        "object": object_name,
        "landmark": landmark or "",
        "message": _object_not_found_message(object_name, landmark),
    }


def _is_object_not_found_execution(step: ActionStep, execution_result: dict) -> bool:
    return (
        step.action == ActionName.detect_object
        and not execution_result.get("success", True)
        and "未识别到" in str(execution_result.get("message") or "")
    )


def _handle_detect_failure_report(
    state: ExecutionState,
    goal_intent: GoalIntent,
    world_candidates: dict[str, list[str]],
    planned_step: ActionStep,
    execution_event: dict,
) -> None:
    if not _is_object_not_found_execution(planned_step, execution_event):
        return

    object_name = planned_step.params.object_name or goal_intent.object
    location = execution_event.get("location") or {}
    landmark = location.get("landmark")
    if landmark:
        attempts = state.search_attempts.setdefault(object_name, [])
        if landmark not in attempts:
            attempts.append(landmark)

    if goal_intent.explicit_source or goal_intent.verb == "swap":
        _set_pending_object_not_found_report(state, object_name, landmark)
        return

    candidates = world_candidates.get(object_name, _all_landmarks())
    attempted = set(state.search_attempts.get(object_name, []))
    if candidates and all(candidate in attempted for candidate in candidates):
        _set_pending_object_not_found_report(state, object_name)


def _holder_is_current_speaker(holder: str | None, state: ExecutionState) -> bool:
    """判断物品当前 holder 是否等同于"当前说话人"。

    object_holders 里可能存 speaker_id（如 "speaker_1"），也可能存友好名 "当前说话人"。
    TODO(multi-speaker): 末尾 startswith("speaker_") 的兜底在 demo 单说话人世界里安全；
    若引入多说话人，需收紧为仅匹配 state.speaker_id 或 CURRENT_SPEAKER_NAME。
    """

    if not holder:
        return False
    if holder == CURRENT_SPEAKER_NAME:
        return True
    if state.speaker_id and holder == state.speaker_id:
        return True
    return holder.startswith("speaker_")


def _goal_already_satisfied(state: ExecutionState, goal_intent: GoalIntent) -> bool:
    if goal_intent.verb == "swap":
        return False
    if goal_intent.verb == "fetch":
        return goal_intent.object in state.grasped_objects
    if goal_intent.verb == "deliver":
        if goal_intent.object in state.delivered_objects:
            return True
        holder = state.object_holders.get(goal_intent.object)
        return _holder_is_current_speaker(holder, state)
    if goal_intent.verb == "place":
        destination_landmark = goal_intent.destination.landmark if goal_intent.destination else None
        if destination_landmark is None:
            return False
        return (
            goal_intent.object in state.placed_objects
            and state.object_locations.get(goal_intent.object, {}).get("landmark") == destination_landmark
        )
    return False


def _build_llm_context(
    user_goal: str,
    goal_intent: GoalIntent,
    state: ExecutionState,
    completed_steps: list[ActionStep],
    world_candidates: dict[str, list[str]],
    recent_result: dict | None,
) -> str:
    payload = {
        "user_goal": user_goal,
        "goal_intent": asdict(goal_intent),
        "world_candidates": world_candidates.get(goal_intent.object, _all_landmarks()),
        "current_state": {
            "current_room": state.current_room,
            "detected_landmarks": sorted(state.detected_landmarks),
            "near_landmarks": sorted(state.near_landmarks),
            "detected_objects": sorted(state.detected_objects),
            "grasped_objects": sorted(state.grasped_objects),
            "target_poses": dict(state.target_poses),
            "speaker_locked": state.speaker_locked,
            "speaker_id": state.speaker_id,
            "near_persons": sorted(state.near_persons),
            "delivered_objects": sorted(state.delivered_objects),
            "object_locations": {key: dict(value) for key, value in state.object_locations.items()},
            "object_holders": dict(state.object_holders),
            "placed_objects": sorted(state.placed_objects),
            "search_attempts": {key: list(value) for key, value in state.search_attempts.items()},
            "pending_report": dict(state.pending_report) if state.pending_report else None,
        },
        "completed_steps": [step.model_dump(mode="json") for step in completed_steps],
        "pending_risks": derive_pending_risks(state, recent_result),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


_ACTION_TO_EXECUTOR: dict[str, str] = {
    ActionName.stop_action.value: Executor.chassis.value,
    ActionName.move_to_room.value: Executor.navigation.value,
    ActionName.move_relative.value: Executor.chassis.value,
    ActionName.rotate_in_place.value: Executor.chassis.value,
    ActionName.follow_target.value: Executor.navigation.value,
    ActionName.search_landmark.value: Executor.vision.value,
    ActionName.approach_landmark.value: Executor.navigation.value,
    ActionName.lock_speaker.value: Executor.vision.value,
    ActionName.approach_person.value: Executor.navigation.value,
    ActionName.detect_object.value: Executor.vision.value,
    ActionName.pick_object.value: Executor.arm.value,
    ActionName.receive_object.value: Executor.arm.value,
    ActionName.place_object.value: Executor.arm.value,
    ActionName.handover_object.value: Executor.arm.value,
}


_ACTION_TO_INTENT: dict[str, str] = {
    ActionName.stop_action.value: Intent.stop.value,
    ActionName.move_to_room.value: Intent.navigate.value,
    ActionName.move_relative.value: Intent.move.value,
    ActionName.rotate_in_place.value: Intent.turn.value,
    ActionName.follow_target.value: Intent.follow.value,
    ActionName.search_landmark.value: Intent.search.value,
    ActionName.approach_landmark.value: Intent.approach.value,
    ActionName.lock_speaker.value: Intent.inspect.value,
    ActionName.approach_person.value: Intent.approach.value,
    ActionName.detect_object.value: Intent.inspect.value,
    ActionName.pick_object.value: Intent.grasp.value,
    ActionName.receive_object.value: Intent.grasp.value,
    ActionName.place_object.value: Intent.place.value,
    ActionName.handover_object.value: Intent.place.value,
}


_FALLBACK_KEYWORDS: dict[str, str] = {
    FallbackAction.ask_user.value: FallbackAction.ask_user.value,
    FallbackAction.stop.value: FallbackAction.stop.value,
    FallbackAction.retry.value: FallbackAction.retry.value,
    FallbackAction.ignore.value: FallbackAction.ignore.value,
    "询问": FallbackAction.ask_user.value,
    "问用户": FallbackAction.ask_user.value,
    "请求确认": FallbackAction.ask_user.value,
    "重试": FallbackAction.retry.value,
    "重新尝试": FallbackAction.retry.value,
    "再试": FallbackAction.retry.value,
    "停止": FallbackAction.stop.value,
    "停机": FallbackAction.stop.value,
    "终止": FallbackAction.stop.value,
    "忽略": FallbackAction.ignore.value,
    "跳过": FallbackAction.ignore.value,
}


def _coerce_step_payload(raw: object) -> dict:
    """在送入 pydantic 之前修补 LLM 常见的输出偏差。

    Qwen 偶尔会出现 3 种典型畸形：
    1. `fallback` 写成字符串（如 `"ask_user"` 甚至自然语言），需转成 `{"on_fail": "..."}`。
    2. 省略 `intent` / `executor`，只写 `action`，需要按 action→intent/executor 表反推。
    3. `preconditions` 元素被写成字符串（如 `"robot_in_room:卧室"`），需转成 `{"type":..,"value":..}`。
    所有修补都基于已知枚举，无法推断的原样保留给 pydantic 报错，避免掩盖真实 bug。
    """

    if not isinstance(raw, dict):
        return raw  # type: ignore[return-value]
    payload = dict(raw)

    fallback_value = payload.get("fallback")
    if isinstance(fallback_value, str):
        lowered = fallback_value.strip().lower()
        mapped = _FALLBACK_KEYWORDS.get(lowered)
        if mapped is None:
            for keyword, action in _FALLBACK_KEYWORDS.items():
                if keyword in lowered:
                    mapped = action
                    break
        if mapped is not None:
            payload["fallback"] = {"on_fail": mapped}
    elif isinstance(fallback_value, dict):
        inner = fallback_value.get("on_fail")
        if isinstance(inner, str):
            lowered = inner.strip().lower()
            mapped = _FALLBACK_KEYWORDS.get(lowered)
            if mapped is not None and mapped != inner:
                payload["fallback"] = {**fallback_value, "on_fail": mapped}

    action_value = payload.get("action")
    if isinstance(action_value, str):
        if not payload.get("intent"):
            inferred_intent = _ACTION_TO_INTENT.get(action_value)
            if inferred_intent:
                payload["intent"] = inferred_intent
        if not payload.get("executor"):
            inferred_executor = _ACTION_TO_EXECUTOR.get(action_value)
            if inferred_executor:
                payload["executor"] = inferred_executor

    preconditions = payload.get("preconditions")
    if isinstance(preconditions, list):
        fixed: list = []
        for item in preconditions:
            if isinstance(item, dict):
                fixed.append(item)
                continue
            if isinstance(item, str) and ":" in item:
                type_part, _, value_part = item.partition(":")
                fixed.append({"type": type_part.strip(), "value": value_part.strip()})
                continue
            fixed.append(item)
        payload["preconditions"] = fixed

    return payload


def _step_event_payload(step: ActionStep) -> dict:
    return {
        "step_id": step.step_id,
        "executor": step.executor.value,
        "action": step.action.value,
        "location": step.params.location.model_dump(mode="json") if step.params.location else None,
        "perception_target": step.params.perception_target.model_dump(mode="json") if step.params.perception_target else None,
        "object_name": step.params.object_name,
        "target_name": step.params.target_name,
        "preconditions": [condition.model_dump(mode="json") for condition in step.preconditions],
    }


def _snapshot_preconditions(step: ActionStep, state: ExecutionState) -> list[dict]:
    """快照当前 step 的所有前置条件满足情况。

    关键：返回全新 dict 列表，不持有 state 引用。loop 内把 state 原地 mutate 之后，
    调用方仍可与旧 snapshot diff，避免 before/after 指向同一内存导致 diff 恒空。
    """

    return [
        {
            "type": condition.type,
            "value": condition.value,
            "satisfied": _state_satisfies_condition(state, condition.type, condition.value),
        }
        for condition in step.preconditions
    ]


def _diff_preconditions(before: list[dict], after: list[dict]) -> tuple[list[dict], list[dict]]:
    before_map = {(item["type"], item["value"]): bool(item.get("satisfied")) for item in before}
    resolved: list[dict] = []
    still_pending: list[dict] = []
    for item in after:
        key = (item["type"], item["value"])
        was = before_map.get(key, False)
        now = bool(item.get("satisfied"))
        if not was and now:
            resolved.append({"type": item["type"], "value": item["value"]})
        elif not now:
            still_pending.append({"type": item["type"], "value": item["value"]})
    return resolved, still_pending


def _execution_event_payload(step: ActionStep, execution_result: dict) -> dict:
    return {
        "step_id": step.step_id,
        "executor": step.executor.value,
        "action": step.action.value,
        "location": step.params.location.model_dump(mode="json") if step.params.location else None,
        "perception_target": step.params.perception_target.model_dump(mode="json") if step.params.perception_target else None,
        "object_name": step.params.object_name,
        "target_name": step.params.target_name,
        "success": execution_result["success"],
        "message": execution_result.get("message"),
        "produced_outputs": execution_result["produced_outputs"],
        "state_delta": execution_result["state_delta"],
        "fallback_triggered": execution_result["fallback_triggered"],
        "fallback_action": execution_result["fallback_action"],
    }


def _plan_receive_from_speaker(state: ExecutionState, object_name: str) -> ActionStep:
    """规划"从说话人手里接回物品"的子流程：lock → approach_person → receive。"""

    if not state.speaker_locked:
        return _build_lock_speaker_step()
    speaker_id = state.speaker_id or CURRENT_SPEAKER_NAME
    if speaker_id not in state.near_persons and CURRENT_SPEAKER_NAME not in state.near_persons:
        return _build_approach_person_step(object_name)
    return _build_receive_step(object_name)


def _prepare_swap_goal(goal_intent: GoalIntent, state: ExecutionState) -> None:
    if goal_intent.verb != "swap":
        return
    object_b = goal_intent.object_b
    if not object_b:
        raise StreamProtocolError("planner_error", "交换任务需要两个不同的物品")
    if object_b == goal_intent.object:
        raise StreamProtocolError("planner_error", "不能互换同一个物品")

    origin_a = _current_object_location(state, goal_intent.object)
    origin_b = _current_object_location(state, object_b)
    if not origin_a or not origin_a.landmark or not origin_b or not origin_b.landmark:
        raise StreamProtocolError("planner_error", "无法确定两个物品的当前位置，不能执行互换")
    if origin_a.landmark == origin_b.landmark:
        raise StreamProtocolError("planner_error", f"{goal_intent.object}和{object_b}已经在同一个位置，无法定义互换")

    goal_intent.swap_origin_a = origin_a
    goal_intent.swap_origin_b = origin_b


def _last_approached_landmark(completed_steps: list[ActionStep]) -> str | None:
    for step in reversed(completed_steps):
        if step.action == ActionName.approach_landmark and step.params.location:
            return step.params.location.landmark
        if step.action in {ActionName.move_to_room, ActionName.approach_person}:
            return None
    return None


def _ensure_at_landmark(
    state: ExecutionState,
    completed_steps: list[ActionStep],
    location: LocationSpec,
) -> ActionStep | None:
    if not location.landmark:
        raise StreamProtocolError("planner_error", "缺少目标家具位置")
    room = location.room or _room_for_landmark(location.landmark)
    if room and state.current_room != room:
        return _build_navigate_step(room)
    if location.landmark not in state.detected_landmarks:
        return _build_search_step(room or state.current_room or "目标房间", location.landmark)
    if _last_approached_landmark(completed_steps) != location.landmark:
        return _build_approach_step(room, location.landmark)
    return None


def _plan_pick_from_location(
    state: ExecutionState,
    completed_steps: list[ActionStep],
    object_name: str,
    location: LocationSpec,
) -> ActionStep:
    holder = state.object_holders.get(object_name)
    if holder and holder != "robot":
        if _holder_is_current_speaker(holder, state):
            return _plan_receive_from_speaker(state, object_name)
        raise StreamProtocolError("needs_human_cooperation", f"物品当前在 {holder} 手上，需要先让其放回")

    step = _ensure_at_landmark(state, completed_steps, location)
    if step:
        return step
    if object_name not in state.detected_objects:
        return _build_detect_step(location.room, location.landmark, object_name)
    return _build_grasp_step(location.room, location.landmark, object_name)


def _plan_place_at_location(
    state: ExecutionState,
    completed_steps: list[ActionStep],
    object_name: str,
    location: LocationSpec,
) -> ActionStep:
    step = _ensure_at_landmark(state, completed_steps, location)
    if step:
        return step
    return _build_place_step(location.room or _room_for_landmark(location.landmark), location.landmark, object_name)


def _plan_swap_next_step(
    goal_intent: GoalIntent,
    state: ExecutionState,
    completed_steps: list[ActionStep],
) -> ActionStep:
    object_a = goal_intent.object
    object_b = goal_intent.object_b
    origin_a = goal_intent.swap_origin_a
    origin_b = goal_intent.swap_origin_b
    if not object_b or not origin_a or not origin_b:
        raise StreamProtocolError("planner_error", "交换任务缺少物品或原始位置")

    a_held = object_a in state.grasped_objects or state.object_holders.get(object_a) == "robot"
    b_held = object_b in state.grasped_objects or state.object_holders.get(object_b) == "robot"
    a_at_target = state.object_locations.get(object_a, {}).get("landmark") == origin_b.landmark
    b_at_target = state.object_locations.get(object_b, {}).get("landmark") == origin_a.landmark

    if not a_held and not a_at_target:
        return _plan_pick_from_location(state, completed_steps, object_a, origin_a)
    if not b_held and not b_at_target:
        return _plan_pick_from_location(state, completed_steps, object_b, origin_b)
    if a_held and not a_at_target:
        return _plan_place_at_location(state, completed_steps, object_a, origin_b)
    if b_held and not b_at_target:
        return _plan_place_at_location(state, completed_steps, object_b, origin_a)

    raise StreamProtocolError("planner_error", "交换任务已经完成但未触发终止条件")


def _next_pending_report_step(state: ExecutionState, object_name: str) -> ActionStep | None:
    report = state.pending_report
    if not report:
        return None
    if not state.speaker_locked:
        return _build_lock_speaker_step()
    speaker_id = state.speaker_id or CURRENT_SPEAKER_NAME
    if speaker_id not in state.near_persons and CURRENT_SPEAKER_NAME not in state.near_persons:
        return _build_approach_person_step(object_name)
    raise ReportToUserComplete(report.get("message") or _object_not_found_message(object_name))


def _rule_based_next_step(
    goal_intent: GoalIntent,
    state: ExecutionState,
    completed_steps: list[ActionStep],
    world_candidates: dict[str, list[str]],
    recent_result: dict | None,
) -> ActionStep:
    object_name = goal_intent.object
    if goal_intent.verb == "swap":
        if recent_result and recent_result.get("action") == ActionName.detect_object.value:
            recent_object = recent_result.get("object_name") or object_name
            _apply_recent_detect_failure(state, recent_result, recent_object)
        report_object = state.pending_report.get("object") if state.pending_report else object_name
        pending_report_step = _next_pending_report_step(state, report_object)
        if pending_report_step:
            return pending_report_step
        return _plan_swap_next_step(goal_intent, state, completed_steps)

    _apply_recent_detect_failure(state, recent_result, object_name)
    pending_report_step = _next_pending_report_step(state, object_name)
    if pending_report_step:
        return pending_report_step

    holder = state.object_holders.get(object_name)
    if holder and holder != "robot":
        if _holder_is_current_speaker(holder, state) and goal_intent.verb in {"place", "fetch"}:
            return _plan_receive_from_speaker(state, object_name)
        raise StreamProtocolError("needs_human_cooperation", f"物品当前在 {holder} 手上，需要先让其放回")

    has_object = object_name in state.grasped_objects or holder == "robot"
    all_landmarks = _all_landmarks()

    if not has_object:
        if goal_intent.explicit_source and goal_intent.source and goal_intent.source.landmark:
            source_landmark = goal_intent.source.landmark
            source_room = goal_intent.source.room or _room_for_landmark(source_landmark)
            if source_room and state.current_room != source_room:
                return _build_navigate_step(source_room)
            if source_landmark not in state.detected_landmarks:
                return _build_search_step(source_room or state.current_room or "目标房间", source_landmark)
            if source_landmark not in state.near_landmarks:
                return _build_approach_step(source_room, source_landmark)
            if object_name not in state.detected_objects:
                return _build_detect_step(source_room, source_landmark, object_name)
            return _build_grasp_step(source_room, source_landmark, object_name)

        known_location = state.object_locations.get(object_name)
        if known_location and known_location.get("landmark"):
            known_landmark = known_location["landmark"]
            known_room = known_location.get("room") or _room_for_landmark(known_landmark)
            if known_room and state.current_room != known_room:
                return _build_navigate_step(known_room)
            if known_landmark not in state.detected_landmarks:
                return _build_search_step(known_room or state.current_room or "目标房间", known_landmark)
            if known_landmark not in state.near_landmarks:
                return _build_approach_step(known_room, known_landmark)
            if object_name not in state.detected_objects:
                return _build_detect_step(known_room, known_landmark, object_name)
            return _build_grasp_step(known_room, known_landmark, object_name)

        candidates = world_candidates.get(object_name, all_landmarks)
        attempted = set(state.search_attempts.get(object_name, []))
        target_landmark = next((candidate for candidate in candidates if candidate not in attempted), None)
        if target_landmark is None:
            _set_pending_object_not_found_report(state, object_name)
            pending_report_step = _next_pending_report_step(state, object_name)
            if pending_report_step:
                return pending_report_step

        target_room = _room_for_landmark(target_landmark)
        if target_room and state.current_room != target_room:
            return _build_navigate_step(target_room)
        if target_landmark not in state.detected_landmarks:
            return _build_search_step(target_room or state.current_room or "目标房间", target_landmark)
        if target_landmark not in state.near_landmarks:
            return _build_approach_step(target_room, target_landmark)
        if object_name not in state.detected_objects:
            return _build_detect_step(target_room, target_landmark, object_name)
        return _build_grasp_step(target_room, target_landmark, object_name)

    if goal_intent.verb == "deliver":
        if not state.speaker_locked:
            return _build_lock_speaker_step()
        speaker_id = state.speaker_id or CURRENT_SPEAKER_NAME
        if speaker_id not in state.near_persons and CURRENT_SPEAKER_NAME not in state.near_persons:
            return _build_approach_person_step(object_name)
        return _build_handover_step(object_name)

    if goal_intent.verb == "place":
        destination = goal_intent.destination
        if destination is None or destination.landmark is None:
            raise StreamProtocolError("planner_error", "放置目标缺失，无法执行 place_object")
        destination_room = destination.room or _room_for_landmark(destination.landmark)
        if destination_room and state.current_room != destination_room:
            return _build_navigate_step(destination_room)
        if destination.landmark not in state.detected_landmarks:
            return _build_search_step(destination_room or state.current_room or "目标房间", destination.landmark)
        if destination.landmark not in state.near_landmarks:
            return _build_approach_step(destination_room, destination.landmark)
        return _build_place_step(destination_room, destination.landmark, object_name)

    return _build_grasp_step(state.current_room, None, object_name)


def plan_next_step_with_llm(
    user_goal: str,
    state: ExecutionState,
    completed_steps: list[ActionStep],
    recent_result: dict | None = None,
) -> ActionStep:
    return stream_step_with_llm(user_goal, state, completed_steps, recent_result=recent_result, emit=None)


def stream_step_with_llm(
    user_goal: str,
    state: ExecutionState,
    completed_steps: list[ActionStep],
    recent_result: dict | None = None,
    iteration: int | None = None,
    emit=print_stream_event,
) -> ActionStep:
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("环境变量 DASHSCOPE_API_KEY 未设置")

    goal_intent = _parse_goal(user_goal)
    world_candidates = _build_world_candidates()
    payload = {
        "model": "qwen-max",
        "messages": [
            {"role": "system", "content": STEP_PLANNER_PROMPT},
            {"role": "user", "content": _build_llm_context(user_goal, goal_intent, state, completed_steps, world_candidates, recent_result)},
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {DASHSCOPE_API_KEY}"}

    if emit is not None:
        emit("planner_started", {"goal": user_goal, "iteration": iteration, "mode": "single_step", "completed_steps": len(completed_steps)})

    chunks = iter_openai_delta_content(DASHSCOPE_URL, headers=headers, payload=payload, timeout=180)
    json_text = collect_streamed_json(chunks, emit=emit)
    try:
        raw_payload = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise StreamProtocolError("stream_invalid_json", f"ActionStep JSON 解析失败: {exc}") from exc

    coerced_payload = _coerce_step_payload(raw_payload)
    try:
        step = ActionStep.model_validate(coerced_payload)
    except Exception as exc:
        raise StreamProtocolError("stream_invalid_json", f"ActionStep 校验失败: {exc}") from exc

    if emit is not None:
        emit("step_planned", _step_event_payload(step))
    return step


def plan_next_step(
    goal_intent: GoalIntent,
    state: ExecutionState,
    completed_steps: list[ActionStep],
    world_candidates: dict[str, list[str]],
    recent_result: dict | None,
) -> ActionStep:
    return _rule_based_next_step(goal_intent, state, completed_steps, world_candidates, recent_result)


def _cancelled_result(trace: list[LoopTraceEntry], state: ExecutionState, completed_steps: list[ActionStep], emit=print_stream_event) -> LoopResult:
    result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="cancelled", success=False)
    if emit is not None:
        emit("task_finished", {"terminated_reason": result.terminated_reason, "success": result.success})
    return result


def _emit_finish(emit, result: LoopResult, goal_intent: GoalIntent, message: str | None = None) -> None:
    if emit is None:
        return
    finish_message = message or "已成功达到目标"
    already_done = result.success and not result.completed_steps
    if message is None and result.success:
        if goal_intent.verb == "deliver":
            finish_message = "目标物体已在你手中，无需再取" if already_done else "已成功交付目标物体"
        elif goal_intent.verb == "swap":
            finish_message = "已完成两个物品位置互换"
        elif already_done:
            finish_message = "目标已处于满足状态，无需执行"
    emit("task_finished", {"terminated_reason": result.terminated_reason, "success": result.success, "message": finish_message})


def _unsupported_goal_result(
    trace: list[LoopTraceEntry],
    state: ExecutionState,
    completed_steps: list[ActionStep],
    message: str,
    emit=print_stream_event,
) -> LoopResult:
    result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="unsupported_goal", success=False)
    if emit is not None:
        emit("task_finished", {"terminated_reason": result.terminated_reason, "success": result.success, "message": message})
    return result


def _report_to_user_result(
    trace: list[LoopTraceEntry],
    state: ExecutionState,
    completed_steps: list[ActionStep],
    goal_intent: GoalIntent,
    message: str,
    emit=print_stream_event,
) -> LoopResult:
    result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="object_not_found", success=False)
    _emit_finish(emit, result, goal_intent, message=message)
    return result


def run_mock_replan_loop(
    user_goal: str,
    max_iterations: int = 10,
    emit=print_stream_event,
    should_cancel: Callable[[], bool] | None = None,
    initial_state: ExecutionState | None = None,
    executor_backend: Literal["mock", "physics", "hybrid"] = "mock",
) -> LoopResult:
    executor = get_executor(executor_backend)
    state = clone_state(initial_state) if initial_state is not None else ExecutionState()
    completed_steps: list[ActionStep] = []
    trace: list[LoopTraceEntry] = []
    recent_result: dict | None = None
    unsupported_message = precheck_goal_request(user_goal)
    if unsupported_message:
        return _unsupported_goal_result(trace, state, completed_steps, unsupported_message, emit=emit)
    goal_intent = _parse_goal(user_goal)
    try:
        _prepare_swap_goal(goal_intent, state)
    except StreamProtocolError as exc:
        if emit is not None:
            emit("stream_error", {"error_type": exc.error_type, "message": str(exc), "iteration": 0})
        result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason=exc.error_type, success=False)
        _emit_finish(emit, result, goal_intent, message=str(exc))
        return result
    world_candidates = _build_world_candidates()
    last_snapshot: list[dict] = []

    for iteration in range(1, max_iterations + 1):
        if should_cancel is not None and should_cancel():
            return _cancelled_result(trace, state, completed_steps, emit=emit)

        if _goal_already_satisfied(state, goal_intent):
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="goal_satisfied", success=True)
            _emit_finish(emit, result, goal_intent)
            return result

        state_before = clone_state(state)
        if emit is not None:
            emit("planner_started", {"goal": user_goal, "iteration": iteration, "mode": "mock_single_step", "completed_steps": len(completed_steps)})

        try:
            planned_step = plan_next_step(goal_intent, state, completed_steps, world_candidates, recent_result)
            if emit is not None:
                emit("step_planned", _step_event_payload(planned_step))
            last_snapshot = _snapshot_preconditions(planned_step, state)
            if emit is not None:
                emit("precondition_snapshot", {"step_id": planned_step.step_id, "items": last_snapshot})
            validate_step_contract(planned_step, state)
            if emit is not None:
                emit("step_validated", {"step_id": planned_step.step_id, "action": planned_step.action.value})
        except StreamProtocolError as exc:
            if emit is not None:
                emit("stream_error", {"error_type": exc.error_type, "message": str(exc), "iteration": iteration})
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason=exc.error_type, success=False)
            _emit_finish(emit, result, goal_intent)
            return result
        except ReportToUserComplete as exc:
            return _report_to_user_result(trace, state, completed_steps, goal_intent, exc.message, emit=emit)
        except Exception as exc:
            if emit is not None:
                emit("stream_error", {"error_type": "planner_error", "message": str(exc), "iteration": iteration})
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="planner_error", success=False)
            _emit_finish(emit, result, goal_intent)
            return result

        if emit is not None:
            emit("step_execution_started", _step_event_payload(planned_step))

        execution = executor.execute_step(planned_step, state, emit=emit)
        execution_dict = execution.to_dict()
        execution_event = _execution_event_payload(planned_step, execution_dict)
        if emit is not None:
            emit("step_execution_finished", execution_event)

        state = update_execution_state(state, execution.state_delta)
        _handle_detect_failure_report(state, goal_intent, world_candidates, planned_step, execution_event)
        if emit is not None:
            emit("state_updated", {"state_delta": execution_dict["state_delta"]})
        new_snapshot = _snapshot_preconditions(planned_step, state)
        resolved, still_pending = _diff_preconditions(last_snapshot, new_snapshot)
        if emit is not None and resolved:
            emit(
                "precondition_resolved",
                {
                    "step_id": planned_step.step_id,
                    "resolved": resolved,
                    "still_pending": still_pending,
                },
            )
        last_snapshot = new_snapshot
        state_after = clone_state(state)

        if execution.success:
            completed_steps.append(planned_step)

        terminated = False
        terminated_reason = ""
        if goal_satisfied(state, goal_intent, planned_step):
            terminated = True
            terminated_reason = "goal_satisfied"
        elif execution.fallback_triggered and execution.fallback_action == FallbackAction.stop:
            terminated = True
            terminated_reason = "fallback_stop"

        trace.append(
            LoopTraceEntry(
                iteration=iteration,
                state_before=state_before,
                planned_step=planned_step,
                execution_result=execution_dict,
                state_after=state_after,
                terminated=terminated,
            )
        )
        recent_result = execution_event

        if should_cancel is not None and should_cancel():
            return _cancelled_result(trace, state, completed_steps, emit=emit)

        if terminated:
            result = LoopResult(
                trace=trace,
                final_state=state,
                completed_steps=completed_steps,
                terminated_reason=terminated_reason,
                success=terminated_reason == "goal_satisfied",
            )
            _emit_finish(emit, result, goal_intent)
            return result

    result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="max_iterations", success=False)
    _emit_finish(emit, result, goal_intent)
    return result


def run_streaming_replan_loop(
    user_goal: str,
    max_iterations: int = 10,
    emit=print_stream_event,
    should_cancel: Callable[[], bool] | None = None,
    initial_state: ExecutionState | None = None,
    executor_backend: Literal["mock", "physics", "hybrid"] = "mock",
) -> LoopResult:
    executor = get_executor(executor_backend)
    state = clone_state(initial_state) if initial_state is not None else ExecutionState()
    completed_steps: list[ActionStep] = []
    trace: list[LoopTraceEntry] = []
    recent_result: dict | None = None
    unsupported_message = precheck_goal_request(user_goal)
    if unsupported_message:
        return _unsupported_goal_result(trace, state, completed_steps, unsupported_message, emit=emit)
    goal_intent = _parse_goal(user_goal)
    try:
        _prepare_swap_goal(goal_intent, state)
    except StreamProtocolError as exc:
        if emit is not None:
            emit("stream_error", {"error_type": exc.error_type, "message": str(exc), "iteration": 0})
        result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason=exc.error_type, success=False)
        _emit_finish(emit, result, goal_intent, message=str(exc))
        return result
    world_candidates = _build_world_candidates()
    last_snapshot: list[dict] = []

    for iteration in range(1, max_iterations + 1):
        if should_cancel is not None and should_cancel():
            return _cancelled_result(trace, state, completed_steps, emit=emit)

        if _goal_already_satisfied(state, goal_intent):
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="goal_satisfied", success=True)
            _emit_finish(emit, result, goal_intent)
            return result

        state_before = clone_state(state)
        try:
            planned_step = _next_pending_report_step(state, goal_intent.object)
            if planned_step is not None:
                if emit is not None:
                    emit("step_planned", _step_event_payload(planned_step))
            elif goal_intent.verb == "swap":
                if emit is not None:
                    emit("planner_started", {"goal": user_goal, "iteration": iteration, "mode": "mock_single_step", "completed_steps": len(completed_steps)})
                planned_step = plan_next_step(goal_intent, state, completed_steps, world_candidates, recent_result)
                if emit is not None:
                    emit("step_planned", _step_event_payload(planned_step))
            else:
                planned_step = stream_step_with_llm(
                    user_goal=user_goal,
                    state=state,
                    completed_steps=completed_steps,
                    recent_result=recent_result,
                    iteration=iteration,
                    emit=emit,
                )
            last_snapshot = _snapshot_preconditions(planned_step, state)
            if emit is not None:
                emit("precondition_snapshot", {"step_id": planned_step.step_id, "items": last_snapshot})
            validate_step_contract(planned_step, state)
            if emit is not None:
                emit("step_validated", {"step_id": planned_step.step_id, "action": planned_step.action.value})
        except StreamProtocolError as exc:
            if emit is not None:
                emit("stream_error", {"error_type": exc.error_type, "message": str(exc), "iteration": iteration})
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason=exc.error_type, success=False)
            _emit_finish(emit, result, goal_intent)
            return result
        except ReportToUserComplete as exc:
            return _report_to_user_result(trace, state, completed_steps, goal_intent, exc.message, emit=emit)
        except Exception as exc:
            if emit is not None:
                emit("stream_error", {"error_type": "planner_error", "message": str(exc), "iteration": iteration})
            result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="planner_error", success=False)
            _emit_finish(emit, result, goal_intent)
            return result

        if emit is not None:
            emit("step_execution_started", _step_event_payload(planned_step))
        execution = executor.execute_step(planned_step, state, emit=emit)
        execution_dict = execution.to_dict()
        execution_event = _execution_event_payload(planned_step, execution_dict)
        if emit is not None:
            emit("step_execution_finished", execution_event)

        state = update_execution_state(state, execution.state_delta)
        _handle_detect_failure_report(state, goal_intent, world_candidates, planned_step, execution_event)
        if emit is not None:
            emit("state_updated", {"state_delta": execution_dict["state_delta"]})
        new_snapshot = _snapshot_preconditions(planned_step, state)
        resolved, still_pending = _diff_preconditions(last_snapshot, new_snapshot)
        if emit is not None and resolved:
            emit(
                "precondition_resolved",
                {
                    "step_id": planned_step.step_id,
                    "resolved": resolved,
                    "still_pending": still_pending,
                },
            )
        last_snapshot = new_snapshot
        state_after = clone_state(state)

        if execution.success:
            completed_steps.append(planned_step)

        terminated = False
        terminated_reason = ""
        if goal_satisfied(state, goal_intent, planned_step):
            terminated = True
            terminated_reason = "goal_satisfied"
        elif execution.fallback_triggered and execution.fallback_action == FallbackAction.stop:
            terminated = True
            terminated_reason = "fallback_stop"

        trace.append(
            LoopTraceEntry(
                iteration=iteration,
                state_before=state_before,
                planned_step=planned_step,
                execution_result=execution_dict,
                state_after=state_after,
                terminated=terminated,
            )
        )
        recent_result = execution_event

        if should_cancel is not None and should_cancel():
            return _cancelled_result(trace, state, completed_steps, emit=emit)

        if terminated:
            result = LoopResult(
                trace=trace,
                final_state=state,
                completed_steps=completed_steps,
                terminated_reason=terminated_reason,
                success=terminated_reason == "goal_satisfied",
            )
            _emit_finish(emit, result, goal_intent)
            return result

    result = LoopResult(trace=trace, final_state=state, completed_steps=completed_steps, terminated_reason="max_iterations", success=False)
    _emit_finish(emit, result, goal_intent)
    return result
