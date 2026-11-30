import uuid
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class Intent(str, Enum):
    stop = "stop"
    navigate = "navigate"
    search = "search"
    inspect = "inspect"
    approach = "approach"
    grasp = "grasp"
    place = "place"
    follow = "follow"
    turn = "turn"
    move = "move"


class Executor(str, Enum):
    chassis = "chassis"
    arm = "arm"
    vision = "vision"
    navigation = "navigation"


class Direction(str, Enum):
    forward = "forward"
    backward = "backward"
    left = "left"
    right = "right"


class SafetyStatus(str, Enum):
    allow = "allow"
    rewrite = "rewrite"
    reject = "reject"
    confirm = "confirm"


class FallbackAction(str, Enum):
    stop = "stop"
    retry = "retry"
    ask_user = "ask_user"
    ignore = "ignore"


class Params(BaseModel):
    direction: Optional[Direction] = None
    distance_m: Optional[float] = None
    speed_mps: Optional[float] = None
    angle_deg: Optional[float] = None
    angular_speed_dps: Optional[float] = None
    target_name: Optional[str] = None
    target_type: Optional[str] = None
    follow_distance_m: Optional[float] = None
    object_name: Optional[str] = None
    grip_force: Optional[float] = None


class Constraints(BaseModel):
    avoidance_mode: Literal["off", "normal", "conservative"] = "conservative"
    max_speed_mps: float = 0.6
    safety_distance_m: float = 0.5
    timeout_s: int = 10


class SafetyCheck(BaseModel):
    status: SafetyStatus = SafetyStatus.allow
    reason: str = ""


class Fallback(BaseModel):
    on_fail: FallbackAction = FallbackAction.stop


class ActionCommand(BaseModel):
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_text: str
    normalized_text: str
    intent: Intent
    executor: Executor
    action: str
    params: Params
    constraints: Constraints = Field(default_factory=Constraints)
    confidence: float
    requires_confirmation: bool = False
    safety_check: SafetyCheck = Field(default_factory=SafetyCheck)
    fallback: Fallback = Field(default_factory=Fallback)


class ActionName(str, Enum):
    stop_action = "stop_action"
    move_to_room = "move_to_room"
    move_relative = "move_relative"
    rotate_in_place = "rotate_in_place"
    follow_target = "follow_target"
    search_landmark = "search_landmark"
    approach_landmark = "approach_landmark"
    lock_speaker = "lock_speaker"
    approach_person = "approach_person"
    detect_object = "detect_object"
    pick_object = "pick_object"
    receive_object = "receive_object"
    place_object = "place_object"
    handover_object = "handover_object"


class LocationRef(BaseModel):
    room: Optional[str] = None
    zone: Optional[str] = None
    landmark: Optional[str] = None
    surface: Optional[str] = None
    relation: Optional[str] = None
    waypoint_id: Optional[str] = None
    target_name: Optional[str] = None


class PerceptionTarget(BaseModel):
    target_type: Literal["room", "landmark", "object", "surface", "person"]
    name: Optional[str] = None
    category: Optional[str] = None
    attributes: list[str] = Field(default_factory=list)


class StepCondition(BaseModel):
    type: Literal[
        "robot_in_room",
        "landmark_detected",
        "robot_near_landmark",
        "object_detected",
        "speaker_locked",
        "robot_near_person",
        "object_grasped",
    ]
    value: str


class StepParams(BaseModel):
    direction: Optional[Direction] = None
    distance_m: Optional[float] = None
    speed_mps: Optional[float] = None
    angle_deg: Optional[float] = None
    angular_speed_dps: Optional[float] = None
    location: Optional[LocationRef] = None
    perception_target: Optional[PerceptionTarget] = None
    target_name: Optional[str] = None
    target_type: Optional[str] = None
    follow_distance_m: Optional[float] = None
    object_name: Optional[str] = None
    object_category: Optional[str] = None
    grip_force: Optional[float] = None


class ActionStep(BaseModel):
    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    intent: Intent
    executor: Executor
    action: ActionName
    params: StepParams = Field(default_factory=StepParams)
    preconditions: list[StepCondition] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    outputs: dict[str, str] = Field(default_factory=dict)
    constraints: Constraints = Field(default_factory=Constraints)
    requires_confirmation: bool = False
    safety_check: SafetyCheck = Field(default_factory=SafetyCheck)
    fallback: Fallback = Field(default_factory=Fallback)


INTENT_ACTION_MAP: dict[Intent, set[ActionName]] = {
    Intent.stop: {ActionName.stop_action},
    Intent.navigate: {
        ActionName.move_to_room,
        ActionName.follow_target,
    },
    Intent.search: {ActionName.search_landmark},
    Intent.inspect: {
        ActionName.detect_object,
        ActionName.lock_speaker,
    },
    Intent.approach: {
        ActionName.approach_landmark,
        ActionName.approach_person,
    },
    Intent.grasp: {ActionName.pick_object, ActionName.receive_object},
    Intent.place: {
        ActionName.place_object,
        ActionName.handover_object,
    },
    Intent.follow: {ActionName.follow_target},
    Intent.turn: {ActionName.rotate_in_place},
    Intent.move: {ActionName.move_relative},
}


class ActionPlan(BaseModel):
    schema_version: Literal["v3"] = "v3"
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_text: str
    normalized_text: str
    goal: str
    assumptions: list[str] = Field(default_factory=list)
    steps: list[ActionStep]
    confidence: float
    requires_confirmation: bool = False
    safety_check: SafetyCheck = Field(default_factory=SafetyCheck)

    @model_validator(mode="after")
    def validate_structure(self) -> "ActionPlan":
        if not self.steps:
            raise ValueError("steps 不能为空")

        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step_id 必须唯一")

        for step in self.steps:
            allowed_actions = INTENT_ACTION_MAP.get(step.intent, set())
            if step.action not in allowed_actions:
                allowed = ", ".join(sorted(action.value for action in allowed_actions))
                raise ValueError(
                    f"{step.step_id} 的 intent/action 不匹配: "
                    f"{step.intent.value} -> {step.action.value}，允许值: {allowed}"
                )

        return self


class MainStepParams(BaseModel):
    location: Optional[LocationRef] = None
    perception_target: Optional[PerceptionTarget] = None
    target_name: Optional[str] = None
    target_type: Optional[str] = None
    object_name: Optional[str] = None
    object_category: Optional[str] = None

    def to_step_params(self) -> StepParams:
        return StepParams(
            location=self.location,
            perception_target=self.perception_target,
            target_name=self.target_name,
            target_type=self.target_type,
            object_name=self.object_name,
            object_category=self.object_category,
        )


class MainActionStep(BaseModel):
    step_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    intent: Intent
    executor: Executor
    action: ActionName
    params: MainStepParams = Field(default_factory=MainStepParams)
    preconditions: list[StepCondition] = Field(default_factory=list)
    outputs: dict[str, str] = Field(default_factory=dict)
    requires_confirmation: bool = False

    def _default_fallback(self) -> Fallback:
        on_fail = FallbackAction.stop
        if self.action in {
            ActionName.move_to_room,
            ActionName.search_landmark,
            ActionName.approach_landmark,
            ActionName.lock_speaker,
            ActionName.approach_person,
            ActionName.detect_object,
        }:
            on_fail = FallbackAction.ask_user
        return Fallback(on_fail=on_fail)

    def to_action_step(self) -> ActionStep:
        return ActionStep(
            step_id=self.step_id,
            intent=self.intent,
            executor=self.executor,
            action=self.action,
            params=self.params.to_step_params(),
            preconditions=list(self.preconditions),
            outputs=dict(self.outputs),
            requires_confirmation=self.requires_confirmation,
            fallback=self._default_fallback(),
        )


class MainActionPlan(BaseModel):
    schema_version: Literal["v3"] = "v3"
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    raw_text: str
    normalized_text: str
    goal: str
    assumptions: list[str] = Field(default_factory=list)
    steps: list[MainActionStep]
    confidence: float
    requires_confirmation: bool = False
    safety_check: SafetyCheck = Field(default_factory=SafetyCheck)

    @model_validator(mode="after")
    def validate_structure(self) -> "MainActionPlan":
        if not self.steps:
            raise ValueError("steps 不能为空")

        step_ids = [step.step_id for step in self.steps]
        if len(step_ids) != len(set(step_ids)):
            raise ValueError("step_id 必须唯一")

        for step in self.steps:
            allowed_actions = INTENT_ACTION_MAP.get(step.intent, set())
            if step.action not in allowed_actions:
                allowed = ", ".join(sorted(action.value for action in allowed_actions))
                raise ValueError(
                    f"{step.step_id} 的 intent/action 不匹配: "
                    f"{step.intent.value} -> {step.action.value}，允许值: {allowed}"
                )

        return self

    def to_action_plan(self) -> ActionPlan:
        return ActionPlan(
            schema_version=self.schema_version,
            request_id=self.request_id,
            raw_text=self.raw_text,
            normalized_text=self.normalized_text,
            goal=self.goal,
            assumptions=list(self.assumptions),
            steps=[step.to_action_step() for step in self.steps],
            confidence=self.confidence,
            requires_confirmation=self.requires_confirmation,
            safety_check=self.safety_check,
        )
