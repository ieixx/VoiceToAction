from executor_contracts import ACTION_CONTRACTS
from plan_schema import ActionPlan, ActionStep
from state_runtime import ExecutionState, outputs_to_state_delta, update_execution_state


def _get_attr_path(obj: object, path: str):
    current = obj
    for part in path.split("."):
        if current is None:
            return None
        current = getattr(current, part, None)
    return current


def _required_param_satisfied(step: ActionStep, requirement: str) -> bool:
    if "=" in requirement:
        path, expected = requirement.split("=", 1)
        return _get_attr_path(step.params, path) == expected

    if "|" in requirement:
        return any(_required_param_satisfied(step, part) for part in requirement.split("|"))

    value = _get_attr_path(step.params, requirement)
    return value is not None


def _validate_required_params(step: ActionStep) -> None:
    contract = ACTION_CONTRACTS.get(step.action)
    if contract is None:
        return

    for requirement in contract.required_params:
        if not _required_param_satisfied(step, requirement):
            raise ValueError(
                f"{step.step_id}({step.action.value}) 缺少必需参数: {requirement}"
            )


def _validate_preconditions_declared(step: ActionStep) -> None:
    contract = ACTION_CONTRACTS.get(step.action)
    if contract is None:
        return

    declared = {condition.type for condition in step.preconditions}
    missing = [req for req in contract.required_preconditions if req not in declared]
    if missing:
        raise ValueError(
            f"{step.step_id}({step.action.value}) 缺少前置条件声明: {', '.join(missing)}"
        )


def _validate_outputs(step: ActionStep) -> None:
    contract = ACTION_CONTRACTS.get(step.action)
    if contract is None:
        return

    allowed = set(contract.allowed_outputs)
    invalid = [key for key in step.outputs if key not in allowed]
    if invalid:
        raise ValueError(
            f"{step.step_id}({step.action.value}) 包含非法 outputs 键: {', '.join(invalid)}"
        )

    if "target_pose" in step.outputs and not step.outputs["target_pose"]:
        raise ValueError(f"{step.step_id}({step.action.value}) 的 target_pose 不能为空")


def _validate_fallback(step: ActionStep) -> None:
    contract = ACTION_CONTRACTS.get(step.action)
    if contract is None:
        return

    if step.fallback.on_fail not in contract.allowed_fallbacks:
        allowed = ", ".join(fallback.value for fallback in contract.allowed_fallbacks)
        raise ValueError(
            f"{step.step_id}({step.action.value}) 的 fallback={step.fallback.on_fail.value} 不合法，允许值: {allowed}"
        )


def _state_satisfies_condition(state: ExecutionState, cond_type: str, value: str) -> bool:
    person_value = state.speaker_id if value == "当前说话人" else value

    if cond_type == "robot_in_room":
        return state.current_room == value
    if cond_type == "landmark_detected":
        return value in state.detected_landmarks
    if cond_type == "robot_near_landmark":
        return value in state.near_landmarks
    if cond_type == "object_detected":
        return value in state.detected_objects
    if cond_type == "speaker_locked":
        if value == "当前说话人":
            return state.speaker_locked and state.speaker_id is not None
        return state.speaker_locked and state.speaker_id == value
    if cond_type == "robot_near_person":
        if person_value is not None and person_value in state.near_persons:
            return True
        return value == "当前说话人" and "当前说话人" in state.near_persons
    if cond_type == "object_grasped":
        return value in state.grasped_objects
    return False


def _validate_runtime_preconditions(state: ExecutionState, step: ActionStep) -> None:
    for condition in step.preconditions:
        if not _state_satisfies_condition(state, condition.type, condition.value):
            raise ValueError(
                f"{step.step_id}({step.action.value}) 的前置条件未被前序步骤满足: "
                f"{condition.type}={condition.value}"
            )


def validate_step_contract(step: ActionStep, state: ExecutionState) -> None:
    if step.action not in ACTION_CONTRACTS:
        return

    _validate_required_params(step)
    _validate_preconditions_declared(step)
    _validate_outputs(step)
    _validate_fallback(step)
    _validate_runtime_preconditions(state, step)


def validate_plan_contract(plan: ActionPlan) -> None:
    state = ExecutionState()

    for step in plan.steps:
        validate_step_contract(step, state)
        state = update_execution_state(state, outputs_to_state_delta(step, step.outputs, state))
