import json

from plan_schema import ActionPlan
from plan_validation import validate_plan_contract


SAMPLE_PLAN = {
    "schema_version": "v3",
    "raw_text": "去客厅的桌子上拿苹果",
    "normalized_text": "前往客厅，定位桌子，确认桌上苹果并抓取",
    "goal": "从客厅的桌子上拿取苹果",
    "assumptions": [
        "地图中存在客厅区域",
        "机器人具备桌子和苹果的视觉识别能力",
    ],
    "steps": [
        {
            "step_id": "step_1",
            "intent": "navigate",
            "executor": "navigation",
            "action": "move_to_room",
            "params": {
                "location": {
                    "room": "客厅",
                    "target_name": "客厅",
                },
                "target_name": "客厅",
                "target_type": "room",
            },
            "preconditions": [],
            "success_criteria": ["机器人进入客厅区域"],
            "outputs": {"current_room": "客厅"},
            "constraints": {
                "avoidance_mode": "conservative",
                "max_speed_mps": 0.6,
                "safety_distance_m": 0.5,
                "timeout_s": 10,
            },
            "requires_confirmation": False,
            "safety_check": {"status": "allow", "reason": ""},
            "fallback": {"on_fail": "ask_user"},
        },
        {
            "step_id": "step_2",
            "intent": "search",
            "executor": "vision",
            "action": "search_landmark",
            "params": {
                "location": {"room": "客厅", "target_name": "客厅"},
                "perception_target": {
                    "target_type": "landmark",
                    "name": "桌子",
                    "category": "furniture",
                    "attributes": [],
                },
                "target_type": "furniture",
            },
            "preconditions": [{"type": "robot_in_room", "value": "客厅"}],
            "success_criteria": ["识别到桌子并获得其位置"],
            "outputs": {
                "detected_landmark": "桌子",
                "target_pose": "table_detection_pose",
            },
            "constraints": {
                "avoidance_mode": "conservative",
                "max_speed_mps": 0.3,
                "safety_distance_m": 0.5,
                "timeout_s": 20,
            },
            "requires_confirmation": False,
            "safety_check": {"status": "allow", "reason": ""},
            "fallback": {"on_fail": "ask_user"},
        },
        {
            "step_id": "step_3",
            "intent": "approach",
            "executor": "navigation",
            "action": "approach_landmark",
            "params": {
                "location": {
                    "room": "客厅",
                    "landmark": "桌子",
                    "relation": "旁",
                    "target_name": "客厅的桌子",
                },
                "target_name": "客厅的桌子",
                "target_type": "furniture",
            },
            "preconditions": [{"type": "landmark_detected", "value": "桌子"}],
            "success_criteria": ["机器人到达桌子旁的可操作位置"],
            "outputs": {"target_pose": "table_side_pose"},
            "constraints": {
                "avoidance_mode": "conservative",
                "max_speed_mps": 0.3,
                "safety_distance_m": 0.4,
                "timeout_s": 20,
            },
            "requires_confirmation": False,
            "safety_check": {"status": "allow", "reason": ""},
            "fallback": {"on_fail": "ask_user"},
        },
        {
            "step_id": "step_4",
            "intent": "inspect",
            "executor": "vision",
            "action": "detect_object",
            "params": {
                "location": {
                    "room": "客厅",
                    "landmark": "桌子",
                    "surface": "桌面",
                    "relation": "上",
                    "target_name": "客厅桌子上的苹果",
                },
                "perception_target": {
                    "target_type": "object",
                    "name": "苹果",
                    "category": "fruit",
                    "attributes": [],
                },
                "target_type": "fruit",
                "object_name": "苹果",
                "object_category": "fruit",
            },
            "preconditions": [{"type": "robot_near_landmark", "value": "桌子"}],
            "success_criteria": ["在桌面上识别到苹果并获得可抓取位置"],
            "outputs": {
                "detected_object": "苹果",
                "target_pose": "apple_grasp_pose",
            },
            "constraints": {
                "avoidance_mode": "conservative",
                "max_speed_mps": 0.2,
                "safety_distance_m": 0.3,
                "timeout_s": 15,
            },
            "requires_confirmation": False,
            "safety_check": {"status": "allow", "reason": ""},
            "fallback": {"on_fail": "ask_user"},
        },
        {
            "step_id": "step_5",
            "intent": "grasp",
            "executor": "arm",
            "action": "pick_object",
            "params": {
                "location": {
                    "room": "客厅",
                    "landmark": "桌子",
                    "surface": "桌面",
                    "relation": "上",
                    "target_name": "客厅桌子上的苹果",
                },
                "target_type": "fruit",
                "object_name": "苹果",
                "object_category": "fruit",
            },
            "preconditions": [{"type": "object_detected", "value": "苹果"}],
            "success_criteria": ["苹果已被稳定抓取"],
            "outputs": {"grasped_object": "苹果"},
            "constraints": {
                "avoidance_mode": "conservative",
                "max_speed_mps": 0.2,
                "safety_distance_m": 0.3,
                "timeout_s": 15,
            },
            "requires_confirmation": True,
            "safety_check": {"status": "confirm", "reason": "抓取动作需要最终确认目标和环境"},
            "fallback": {"on_fail": "stop"},
        },
    ],
    "confidence": 0.88,
    "requires_confirmation": True,
    "safety_check": {"status": "confirm", "reason": "任务包含抓取动作，需要确认目标和环境安全"},
}


if __name__ == "__main__":
    plan = ActionPlan.model_validate(SAMPLE_PLAN)
    validate_plan_contract(plan)
    print("计划结构与执行器契约校验通过：")
    print(json.dumps(plan.model_dump(), ensure_ascii=False, indent=2))
