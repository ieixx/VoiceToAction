from dataclasses import dataclass, field
from typing import Any

from plan_schema import ActionName, ActionStep


@dataclass
class ExecutionState:
    current_room: str | None = None
    detected_landmarks: set[str] = field(default_factory=set)
    near_landmarks: set[str] = field(default_factory=set)
    detected_objects: set[str] = field(default_factory=set)
    grasped_objects: set[str] = field(default_factory=set)
    target_poses: dict[str, str] = field(default_factory=dict)
    speaker_locked: bool = False
    speaker_id: str | None = None
    near_persons: set[str] = field(default_factory=set)
    delivered_objects: set[str] = field(default_factory=set)
    object_locations: dict[str, dict[str, str | None]] = field(default_factory=dict)
    object_holders: dict[str, str] = field(default_factory=dict)
    placed_objects: set[str] = field(default_factory=set)
    search_attempts: dict[str, list[str]] = field(default_factory=dict)
    pending_report: dict[str, str] | None = None


@dataclass
class StateDelta:
    current_room: str | None = None
    detected_landmarks: set[str] = field(default_factory=set)
    near_landmarks: set[str] = field(default_factory=set)
    detected_objects: set[str] = field(default_factory=set)
    grasped_objects: set[str] = field(default_factory=set)
    grasped_objects_removed: set[str] = field(default_factory=set)
    target_poses: dict[str, str] = field(default_factory=dict)
    speaker_locked: bool | None = None
    speaker_id: str | None = None
    near_persons: set[str] = field(default_factory=set)
    delivered_objects: set[str] = field(default_factory=set)
    object_locations: dict[str, dict[str, str | None]] = field(default_factory=dict)
    object_locations_removed: set[str] = field(default_factory=set)
    object_holders: dict[str, str] = field(default_factory=dict)
    object_holders_removed: set[str] = field(default_factory=set)
    placed_objects: set[str] = field(default_factory=set)
    search_attempts: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class LoopTraceEntry:
    iteration: int
    state_before: ExecutionState
    planned_step: ActionStep
    execution_result: dict
    state_after: ExecutionState
    terminated: bool = False


@dataclass
class LoopResult:
    trace: list[LoopTraceEntry]
    final_state: ExecutionState
    completed_steps: list[ActionStep]
    terminated_reason: str
    success: bool


def clone_state(state: ExecutionState) -> ExecutionState:
    return ExecutionState(
        current_room=state.current_room,
        detected_landmarks=set(state.detected_landmarks),
        near_landmarks=set(state.near_landmarks),
        detected_objects=set(state.detected_objects),
        grasped_objects=set(state.grasped_objects),
        target_poses=dict(state.target_poses),
        speaker_locked=state.speaker_locked,
        speaker_id=state.speaker_id,
        near_persons=set(state.near_persons),
        delivered_objects=set(state.delivered_objects),
        object_locations={key: dict(value) for key, value in state.object_locations.items()},
        object_holders=dict(state.object_holders),
        placed_objects=set(state.placed_objects),
        search_attempts={key: list(value) for key, value in state.search_attempts.items()},
        pending_report=dict(state.pending_report) if state.pending_report else None,
    )


def merge_state_delta(state: ExecutionState, delta: StateDelta) -> ExecutionState:
    merged = clone_state(state)

    if delta.current_room is not None:
        merged.current_room = delta.current_room

    merged.detected_landmarks |= delta.detected_landmarks
    merged.near_landmarks |= delta.near_landmarks
    merged.detected_objects |= delta.detected_objects
    merged.grasped_objects |= delta.grasped_objects
    merged.grasped_objects -= delta.grasped_objects_removed
    merged.target_poses.update(delta.target_poses)
    if delta.speaker_locked is not None:
        merged.speaker_locked = delta.speaker_locked
    if delta.speaker_id is not None:
        merged.speaker_id = delta.speaker_id
    merged.near_persons |= delta.near_persons
    merged.delivered_objects |= delta.delivered_objects
    for object_name in delta.object_locations_removed:
        merged.object_locations.pop(object_name, None)
    for object_name, location in delta.object_locations.items():
        merged.object_locations[object_name] = dict(location)
    for object_name in delta.object_holders_removed:
        merged.object_holders.pop(object_name, None)
    merged.object_holders.update(delta.object_holders)
    merged.placed_objects |= delta.placed_objects
    for object_name, attempts in delta.search_attempts.items():
        existing = merged.search_attempts.setdefault(object_name, [])
        for landmark in attempts:
            if landmark not in existing:
                existing.append(landmark)
    return merged


def outputs_to_state_delta(step: ActionStep, outputs: dict[str, str], state: ExecutionState) -> StateDelta:
    delta = StateDelta()

    if step.action == ActionName.move_to_room:
        delta.current_room = outputs.get("current_room")

    elif step.action == ActionName.search_landmark:
        detected_landmark = outputs.get("detected_landmark")
        if detected_landmark:
            delta.detected_landmarks.add(detected_landmark)

        target_pose = outputs.get("target_pose")
        if target_pose:
            landmark_name = detected_landmark
            if landmark_name is None and step.params.perception_target is not None:
                landmark_name = step.params.perception_target.name
            if landmark_name:
                delta.target_poses[landmark_name] = target_pose

    elif step.action == ActionName.approach_landmark:
        landmark_name = step.params.location.landmark if step.params.location else None
        target_pose = outputs.get("target_pose")
        if landmark_name:
            delta.near_landmarks.add(landmark_name)
            if target_pose:
                delta.target_poses[landmark_name] = target_pose

    elif step.action == ActionName.detect_object:
        detected_object = outputs.get("detected_object")
        if detected_object:
            delta.detected_objects.add(detected_object)
            landmark = step.params.location.landmark if step.params.location else None
            if landmark:
                room = step.params.location.room if step.params.location else None
                if room is None:
                    room = state.current_room
                surface = step.params.location.surface if step.params.location else None
                delta.object_locations[detected_object] = {
                    "room": room,
                    "landmark": landmark,
                    "surface": surface,
                }

        target_pose = outputs.get("target_pose")
        if target_pose:
            object_name = detected_object or step.params.object_name
            if object_name:
                delta.target_poses[object_name] = target_pose

    elif step.action == ActionName.pick_object:
        grasped_object = outputs.get("grasped_object")
        if grasped_object:
            delta.grasped_objects.add(grasped_object)
            delta.object_holders[grasped_object] = "robot"

    elif step.action == ActionName.receive_object:
        grasped_object = outputs.get("grasped_object") or step.params.object_name
        if grasped_object:
            delta.grasped_objects.add(grasped_object)
            # 先清掉来源 holder（通常是说话人），再把 holder 设为 robot；merge 顺序 remove 先于 update
            delta.object_holders_removed.add(grasped_object)
            delta.object_holders[grasped_object] = "robot"

    elif step.action == ActionName.lock_speaker:
        speaker_id = outputs.get("speaker_id")
        detected_person = outputs.get("detected_person")
        target_pose = outputs.get("target_pose")
        if speaker_id or detected_person:
            delta.speaker_locked = True
            delta.speaker_id = speaker_id or detected_person
        if target_pose:
            pose_key = speaker_id or detected_person or "当前说话人"
            delta.target_poses[pose_key] = target_pose

    elif step.action == ActionName.approach_person:
        speaker_id = outputs.get("speaker_id") or step.params.target_name
        target_pose = outputs.get("target_pose")
        if speaker_id:
            delta.near_persons.add(speaker_id)
            if outputs.get("speaker_id"):
                delta.speaker_id = outputs["speaker_id"]
        if target_pose:
            pose_key = outputs.get("speaker_id") or speaker_id or "当前说话人"
            delta.target_poses[pose_key] = target_pose

    elif step.action == ActionName.handover_object:
        delivered_object = outputs.get("delivered_object")
        if delivered_object:
            delta.delivered_objects.add(delivered_object)
            delta.grasped_objects_removed.add(delivered_object)
            holder = state.speaker_id or outputs.get("speaker_id")
            if holder:
                delta.object_holders[delivered_object] = holder

    elif step.action == ActionName.place_object:
        placed_object = step.params.object_name or outputs.get("placed_object")
        if placed_object:
            delta.placed_objects.add(placed_object)
            delta.grasped_objects_removed.add(placed_object)
            delta.object_holders_removed.add(placed_object)
            landmark = step.params.location.landmark if step.params.location else None
            if landmark:
                room = step.params.location.room if step.params.location else None
                if room is None:
                    room = state.current_room
                surface = step.params.location.surface if step.params.location else None
                delta.object_locations[placed_object] = {
                    "room": room,
                    "landmark": landmark,
                    "surface": surface,
                }

    return delta


def update_execution_state(state: ExecutionState, state_delta: StateDelta) -> ExecutionState:
    return merge_state_delta(state, state_delta)


def derive_pending_risks(state: ExecutionState, recent_result: dict | None) -> list[str]:
    risks: list[str] = []

    if recent_result is not None and not recent_result.get("success", False):
        message = recent_result.get("message")
        if message:
            risks.append(message)

    if state.current_room is None:
        risks.append("尚未进入目标房间")

    return risks


def goal_satisfied(state: ExecutionState, goal_intent: Any, last_step: ActionStep | None) -> bool:
    if goal_intent is None or last_step is None:
        return False
    target_object = getattr(goal_intent, "object", None)
    if not target_object:
        return False
    verb = getattr(goal_intent, "verb", "unknown")
    if verb == "fetch":
        return last_step.action == ActionName.pick_object and target_object in state.grasped_objects
    if verb == "deliver":
        return last_step.action == ActionName.handover_object and target_object in state.delivered_objects
    if verb == "place":
        destination = getattr(goal_intent, "destination", None)
        target_landmark = getattr(destination, "landmark", None) if destination else None
        object_location = state.object_locations.get(target_object, {})
        return (
            last_step.action == ActionName.place_object
            and target_object in state.placed_objects
            and target_landmark is not None
            and object_location.get("landmark") == target_landmark
        )
    if verb == "swap":
        object_b = getattr(goal_intent, "object_b", None)
        origin_a = getattr(goal_intent, "swap_origin_a", None)
        origin_b = getattr(goal_intent, "swap_origin_b", None)
        origin_a_landmark = getattr(origin_a, "landmark", None) if origin_a else None
        origin_b_landmark = getattr(origin_b, "landmark", None) if origin_b else None
        if not object_b or not origin_a_landmark or not origin_b_landmark:
            return False
        return (
            last_step.action == ActionName.place_object
            and state.object_locations.get(target_object, {}).get("landmark") == origin_b_landmark
            and state.object_locations.get(object_b, {}).get("landmark") == origin_a_landmark
            and target_object not in state.grasped_objects
            and object_b not in state.grasped_objects
            and target_object not in state.object_holders
            and object_b not in state.object_holders
        )
    return False


def state_to_dict(state: ExecutionState) -> dict:
    return {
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
    }


def state_delta_to_dict(state_delta: StateDelta) -> dict:
    return {
        "current_room": state_delta.current_room,
        "detected_landmarks": sorted(state_delta.detected_landmarks),
        "near_landmarks": sorted(state_delta.near_landmarks),
        "detected_objects": sorted(state_delta.detected_objects),
        "grasped_objects": sorted(state_delta.grasped_objects),
        "grasped_objects_removed": sorted(state_delta.grasped_objects_removed),
        "target_poses": dict(state_delta.target_poses),
        "speaker_locked": state_delta.speaker_locked,
        "speaker_id": state_delta.speaker_id,
        "near_persons": sorted(state_delta.near_persons),
        "delivered_objects": sorted(state_delta.delivered_objects),
        "object_locations": {key: dict(value) for key, value in state_delta.object_locations.items()},
        "object_locations_removed": sorted(state_delta.object_locations_removed),
        "object_holders": dict(state_delta.object_holders),
        "object_holders_removed": sorted(state_delta.object_holders_removed),
        "placed_objects": sorted(state_delta.placed_objects),
        "search_attempts": {key: list(value) for key, value in state_delta.search_attempts.items()},
    }
