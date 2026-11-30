from dataclasses import dataclass

from plan_schema import ActionName, FallbackAction


@dataclass(frozen=True)
class ActionContract:
    required_params: tuple[str, ...]
    required_preconditions: tuple[str, ...]
    allowed_outputs: tuple[str, ...]
    default_fallback: FallbackAction
    allowed_fallbacks: tuple[FallbackAction, ...]


ACTION_CONTRACTS: dict[ActionName, ActionContract] = {
    ActionName.move_to_room: ActionContract(
        required_params=("location.room|location.waypoint_id",),
        required_preconditions=(),
        allowed_outputs=("current_room",),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.search_landmark: ActionContract(
        required_params=("location.room", "perception_target", "perception_target.target_type=landmark"),
        required_preconditions=("robot_in_room",),
        allowed_outputs=("detected_landmark", "target_pose"),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.lock_speaker: ActionContract(
        required_params=("perception_target", "perception_target.target_type=person"),
        required_preconditions=(),
        allowed_outputs=("detected_person", "speaker_id", "target_pose"),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.approach_landmark: ActionContract(
        required_params=("location.landmark",),
        required_preconditions=("landmark_detected",),
        allowed_outputs=("target_pose",),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.approach_person: ActionContract(
        required_params=("target_name|perception_target",),
        required_preconditions=("speaker_locked",),
        allowed_outputs=("target_pose", "speaker_id"),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.detect_object: ActionContract(
        required_params=(
            "perception_target",
            "perception_target.target_type=object",
            "location.landmark|location.surface",
        ),
        required_preconditions=("robot_near_landmark",),
        allowed_outputs=("detected_object", "target_pose"),
        default_fallback=FallbackAction.ask_user,
        allowed_fallbacks=(FallbackAction.ask_user,),
    ),
    ActionName.pick_object: ActionContract(
        required_params=("object_name",),
        required_preconditions=("object_detected",),
        allowed_outputs=("grasped_object",),
        default_fallback=FallbackAction.stop,
        allowed_fallbacks=(FallbackAction.stop,),
    ),
    ActionName.receive_object: ActionContract(
        required_params=("object_name",),
        required_preconditions=("speaker_locked", "robot_near_person"),
        allowed_outputs=("grasped_object",),
        default_fallback=FallbackAction.stop,
        allowed_fallbacks=(FallbackAction.stop,),
    ),
    ActionName.handover_object: ActionContract(
        required_params=("object_name",),
        required_preconditions=("object_grasped", "robot_near_person"),
        allowed_outputs=("delivered_object",),
        default_fallback=FallbackAction.stop,
        allowed_fallbacks=(FallbackAction.stop,),
    ),
    ActionName.place_object: ActionContract(
        required_params=("object_name", "location.landmark"),
        required_preconditions=("object_grasped", "robot_near_landmark"),
        allowed_outputs=("placed_object",),
        default_fallback=FallbackAction.stop,
        allowed_fallbacks=(FallbackAction.stop,),
    ),
}


SUPPORTED_CONTRACT_ACTIONS = tuple(ACTION_CONTRACTS.keys())
