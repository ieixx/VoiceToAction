from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

from plan_schema import ActionName, ActionStep, FallbackAction
from state_runtime import ExecutionState, StateDelta, outputs_to_state_delta, state_delta_to_dict


@dataclass
class MockExecutionResult:
    success: bool
    produced_outputs: dict[str, str]
    state_delta: StateDelta
    message: str
    fallback_triggered: bool
    fallback_action: FallbackAction | None = None

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "produced_outputs": dict(self.produced_outputs),
            "state_delta": state_delta_to_dict(self.state_delta),
            "message": self.message,
            "fallback_triggered": self.fallback_triggered,
            "fallback_action": self.fallback_action.value if self.fallback_action else None,
        }


def _failure_result(step: ActionStep, message: str) -> MockExecutionResult:
    return MockExecutionResult(
        success=False,
        produced_outputs={},
        state_delta=StateDelta(),
        message=message,
        fallback_triggered=True,
        fallback_action=step.fallback.on_fail,
    )


@lru_cache(maxsize=1)
def _load_world_config() -> dict:
    config_path = Path(__file__).resolve().parent / "demo_web" / "world_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


def _object_exists_at(object_name: str, landmark: str, state: ExecutionState) -> bool:
    if object_name in state.object_holders:
        return False
    known_location = state.object_locations.get(object_name)
    if known_location and known_location.get("landmark"):
        return known_location.get("landmark") == landmark

    world = _load_world_config()
    for item in world.get("objects", []):
        if item.get("name") != object_name:
            continue
        # candidate_landmarks 用于“搜索顺序”而非“真实存在位置”。
        # detect_object 是否成功只看 world_config 的当前真实 landmark。
        if item.get("landmark") == landmark:
            return True
    return False


def execute_mock_step(step: ActionStep, state: ExecutionState) -> MockExecutionResult:
    if step.action == ActionName.lock_speaker:
        speaker_id = state.speaker_id or "speaker_1"
        outputs = {
            "detected_person": "当前说话人",
            "speaker_id": speaker_id,
            "target_pose": "speaker_pose",
        }
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message="已锁定当前说话人",
            fallback_triggered=False,
        )

    if step.action == ActionName.move_to_room:
        room = step.params.location.room if step.params.location else None
        if room is None:
            return _failure_result(step, "缺少房间目标，无法导航")
        outputs = {"current_room": room}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟导航到 {room}",
            fallback_triggered=False,
        )

    if step.action == ActionName.search_landmark:
        landmark = step.params.perception_target.name if step.params.perception_target else None
        if landmark is None:
            return _failure_result(step, "缺少地标名称，无法搜索")
        outputs = {
            "detected_landmark": landmark,
            "target_pose": f"{landmark}_detection_pose",
        }
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟识别地标 {landmark}",
            fallback_triggered=False,
        )

    if step.action == ActionName.approach_landmark:
        landmark = step.params.location.landmark if step.params.location else None
        if landmark is None:
            return _failure_result(step, "缺少地标目标，无法靠近")
        outputs = {"target_pose": f"{landmark}_side_pose"}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟靠近 {landmark}",
            fallback_triggered=False,
        )

    if step.action == ActionName.approach_person:
        speaker_id = state.speaker_id or "speaker_1"
        outputs = {
            "speaker_id": speaker_id,
            "target_pose": "speaker_handover_pose",
        }
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message="已模拟靠近当前说话人",
            fallback_triggered=False,
        )

    if step.action == ActionName.detect_object:
        object_name = step.params.object_name or (
            step.params.perception_target.name if step.params.perception_target else None
        )
        if object_name is None:
            return _failure_result(step, "缺少物体目标，无法检测")
        landmark = step.params.location.landmark if step.params.location else None
        if landmark is None:
            return _failure_result(step, "缺少地标位置，无法检测物体")
        if not _object_exists_at(object_name, landmark, state):
            return _failure_result(step, f"{landmark} 上未识别到 {object_name}")
        outputs = {
            "detected_object": object_name,
            "target_pose": f"{object_name}_grasp_pose",
        }
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟识别物体 {object_name}",
            fallback_triggered=False,
        )

    if step.action == ActionName.pick_object:
        object_name = step.params.object_name
        if object_name is None:
            return _failure_result(step, "缺少抓取目标，无法执行抓取")
        if object_name not in state.detected_objects:
            return _failure_result(step, f"目标 {object_name} 尚未被检测到")
        outputs = {"grasped_object": object_name}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟抓取 {object_name}",
            fallback_triggered=False,
        )

    if step.action == ActionName.receive_object:
        object_name = step.params.object_name
        if object_name is None:
            return _failure_result(step, "缺少接回目标，无法执行接回")
        if not state.speaker_locked:
            return _failure_result(step, "当前说话人尚未锁定，无法接回物品")
        if state.speaker_id is not None and state.speaker_id not in state.near_persons:
            return _failure_result(step, "机器人尚未靠近当前说话人，无法接回物品")
        outputs = {"grasped_object": object_name}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟从当前说话人手中接回 {object_name}",
            fallback_triggered=False,
        )

    if step.action == ActionName.handover_object:
        object_name = step.params.object_name
        if object_name is None:
            return _failure_result(step, "缺少交付目标，无法执行交付")
        if object_name not in state.grasped_objects:
            return _failure_result(step, f"目标 {object_name} 尚未被抓取，无法交付")
        if not state.speaker_locked:
            return _failure_result(step, "当前说话人尚未锁定，无法交付")
        if state.speaker_id is not None and state.speaker_id not in state.near_persons:
            return _failure_result(step, "机器人尚未靠近当前说话人，无法交付")
        outputs = {"delivered_object": object_name}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟将{object_name}交给当前说话人",
            fallback_triggered=False,
        )

    if step.action == ActionName.place_object:
        object_name = step.params.object_name
        if object_name is None:
            return _failure_result(step, "缺少放置目标，无法执行放置")
        landmark = step.params.location.landmark if step.params.location else None
        if landmark is None:
            return _failure_result(step, "缺少放置地标，无法执行放置")
        if object_name not in state.grasped_objects:
            return _failure_result(step, f"目标 {object_name} 尚未被抓取，无法放置")
        if landmark not in state.near_landmarks:
            return _failure_result(step, f"机器人尚未靠近 {landmark}，无法放置")
        outputs = {"placed_object": f"{object_name}@{landmark}"}
        return MockExecutionResult(
            success=True,
            produced_outputs=outputs,
            state_delta=outputs_to_state_delta(step, outputs, state),
            message=f"已模拟将{object_name}放置在{landmark}",
            fallback_triggered=False,
        )

    return _failure_result(step, f"mock 执行器暂不支持动作 {step.action.value}")
