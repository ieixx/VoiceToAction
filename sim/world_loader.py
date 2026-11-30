"""Load demo_web world_config.json into a simple PyBullet scene.

Phase 2 target:
- deterministic room shell (floor + walls)
- furniture and objects as simple box collision bodies
- entity indexes for later simulator / success checks
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

from sim.default_sizes import (
    PERSON_SIZE,
    ROBOT_BASE_SIZE,
    ROOM_FLOOR_THICKNESS,
    ROOM_WALL_HEIGHT,
    ROOM_WALL_THICKNESS,
    BoxSize,
    get_landmark_size,
    get_object_size,
)
from sim.manipulation_poses import LandmarkPose, build_landmark_poses


_WORLD_CONFIG_PATH = Path(__file__).resolve().parent.parent / "demo_web" / "world_config.json"
_ROOM_2D_SCALE = 0.01


def _pybullet():
    import pybullet as p

    return p


@dataclass(frozen=True)
class EntityRecord:
    name: str
    kind: str
    body_id: int
    asset_id: str | None
    size: BoxSize
    room: str | None
    position: tuple[float, float, float]


@dataclass
class WorldLoadResult:
    body_ids: list[int] = field(default_factory=list)
    rooms: dict[str, list[int]] = field(default_factory=dict)
    landmarks: dict[str, EntityRecord] = field(default_factory=dict)
    objects: dict[str, EntityRecord] = field(default_factory=dict)
    persons: dict[str, EntityRecord] = field(default_factory=dict)
    robot: EntityRecord | None = None
    manipulation_poses: dict[str, LandmarkPose] = field(default_factory=dict)


def load_world_config(path: Path | None = None) -> dict[str, Any]:
    config_path = path or _WORLD_CONFIG_PATH
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_world(pb_client_id: int, world_config: dict[str, Any] | None = None) -> WorldLoadResult:
    config = world_config or load_world_config()
    result = WorldLoadResult()

    room_bounds = _compute_room_bounds(config)
    for room_name, bounds in room_bounds.items():
        result.rooms[room_name] = _spawn_room_shell(pb_client_id, room_name, bounds, result.body_ids)

    for item in config.get("landmarks", []):
        entity = _spawn_landmark(pb_client_id, item, result.body_ids)
        if entity is not None:
            result.landmarks[entity.name] = entity

    for item in config.get("objects", []):
        entity = _spawn_object(pb_client_id, item, result.landmarks, result.body_ids)
        if entity is not None:
            result.objects[entity.name] = entity

    for item in config.get("persons", []):
        entity = _spawn_person(pb_client_id, item, result.body_ids)
        if entity is not None:
            result.persons[entity.name] = entity

    robot_entity = _spawn_robot(pb_client_id, config.get("robot"), result.body_ids)
    result.robot = robot_entity
    result.manipulation_poses = build_landmark_poses(config)
    return result


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _compute_room_bounds(world_config: dict[str, Any]) -> dict[str, tuple[float, float, float, float]]:
    bounds: dict[str, tuple[float, float, float, float]] = {}
    for room in world_config.get("rooms", []):
        room_name = room.get("name")
        pos2d = room.get("position2d", {})
        if not room_name:
            continue
        x = _safe_float(pos2d.get("x")) * _ROOM_2D_SCALE
        y = _safe_float(pos2d.get("y")) * _ROOM_2D_SCALE
        w = max(_safe_float(pos2d.get("w")) * _ROOM_2D_SCALE, 1.0)
        h = max(_safe_float(pos2d.get("h")) * _ROOM_2D_SCALE, 1.0)
        bounds[room_name] = (x, y, w, h)
    return bounds


def _spawn_room_shell(
    pb_client_id: int,
    room_name: str,
    bounds: tuple[float, float, float, float],
    sink: list[int],
) -> list[int]:
    x, y, w, h = bounds
    cx = x + w * 0.5
    cy = y + h * 0.5
    floor_size = BoxSize(w, h, ROOM_FLOOR_THICKNESS)
    floor_id = _create_box_body(
        pb_client_id,
        floor_size,
        position=(cx, cy, -ROOM_FLOOR_THICKNESS * 0.5),
        rgba=(0.84, 0.84, 0.86, 1.0),
        mass=0.0,
    )
    sink.append(floor_id)

    wall_rgba = (0.72, 0.74, 0.78, 1.0)
    wall_size_x = BoxSize(ROOM_WALL_THICKNESS, h, ROOM_WALL_HEIGHT)
    wall_size_y = BoxSize(w, ROOM_WALL_THICKNESS, ROOM_WALL_HEIGHT)

    left_wall = _create_box_body(
        pb_client_id,
        wall_size_x,
        position=(x - ROOM_WALL_THICKNESS * 0.5, cy, ROOM_WALL_HEIGHT * 0.5),
        rgba=wall_rgba,
        mass=0.0,
    )
    right_wall = _create_box_body(
        pb_client_id,
        wall_size_x,
        position=(x + w + ROOM_WALL_THICKNESS * 0.5, cy, ROOM_WALL_HEIGHT * 0.5),
        rgba=wall_rgba,
        mass=0.0,
    )
    back_wall = _create_box_body(
        pb_client_id,
        wall_size_y,
        position=(cx, y - ROOM_WALL_THICKNESS * 0.5, ROOM_WALL_HEIGHT * 0.5),
        rgba=wall_rgba,
        mass=0.0,
    )
    front_wall = _create_box_body(
        pb_client_id,
        wall_size_y,
        position=(cx, y + h + ROOM_WALL_THICKNESS * 0.5, ROOM_WALL_HEIGHT * 0.5),
        rgba=wall_rgba,
        mass=0.0,
    )
    walls = [left_wall, right_wall, back_wall, front_wall]
    sink.extend(walls)
    return [floor_id, *walls]


def _spawn_landmark(pb_client_id: int, item: dict[str, Any], sink: list[int]) -> EntityRecord | None:
    name = item.get("name")
    room = item.get("room")
    if not name:
        return None
    pos3d = item.get("position3d", {})
    x = _safe_float(pos3d.get("x"))
    y = _safe_float(pos3d.get("y"))
    asset_id = item.get("assetId")
    size = get_landmark_size(asset_id)
    z = size.z * 0.5

    body_id = _create_box_body(
        pb_client_id,
        size,
        position=(x, y, z),
        rgba=(0.58, 0.49, 0.4, 1.0),
        mass=0.0,
    )
    sink.append(body_id)
    return EntityRecord(
        name=name,
        kind="landmark",
        body_id=body_id,
        asset_id=asset_id,
        size=size,
        room=room,
        position=(x, y, z),
    )


def _spawn_object(
    pb_client_id: int,
    item: dict[str, Any],
    landmarks: dict[str, EntityRecord],
    sink: list[int],
) -> EntityRecord | None:
    name = item.get("name")
    if not name:
        return None
    asset_id = item.get("assetId")
    landmark_name = item.get("landmark")
    size = get_object_size(asset_id)

    pos3d = item.get("position3d", {})
    x = _safe_float(pos3d.get("x"))
    y = _safe_float(pos3d.get("y"))
    z = _safe_float(pos3d.get("z"))
    room = None
    if landmark_name and landmark_name in landmarks:
        host = landmarks[landmark_name]
        room = host.room
        z = host.size.z + size.z * 0.5 + 0.01

    body_id = _create_box_body(
        pb_client_id,
        size,
        position=(x, y, z),
        rgba=(0.85, 0.2, 0.2, 1.0),
        mass=0.15,
    )
    sink.append(body_id)
    return EntityRecord(
        name=name,
        kind="object",
        body_id=body_id,
        asset_id=asset_id,
        size=size,
        room=room,
        position=(x, y, z),
    )


def _spawn_person(pb_client_id: int, item: dict[str, Any], sink: list[int]) -> EntityRecord | None:
    name = item.get("name")
    if not name:
        return None
    pos3d = item.get("position3d", {})
    x = _safe_float(pos3d.get("x"))
    y = _safe_float(pos3d.get("y"))
    z = PERSON_SIZE.z * 0.5
    body_id = _create_box_body(
        pb_client_id,
        PERSON_SIZE,
        position=(x, y, z),
        rgba=(0.2, 0.75, 0.3, 1.0),
        mass=0.0,
    )
    sink.append(body_id)
    return EntityRecord(
        name=name,
        kind="person",
        body_id=body_id,
        asset_id=item.get("assetId"),
        size=PERSON_SIZE,
        room=None,
        position=(x, y, z),
    )


def _spawn_robot(pb_client_id: int, robot_item: dict[str, Any] | None, sink: list[int]) -> EntityRecord | None:
    if not isinstance(robot_item, dict):
        return None
    name = robot_item.get("name")
    if not name:
        return None
    pos3d = robot_item.get("position3d", {})
    x = _safe_float(pos3d.get("x"))
    y = _safe_float(pos3d.get("y"))
    z = ROBOT_BASE_SIZE.z * 0.5
    body_id = _create_box_body(
        pb_client_id,
        ROBOT_BASE_SIZE,
        position=(x, y, z),
        rgba=(0.2, 0.45, 0.9, 1.0),
        mass=30.0,
    )
    sink.append(body_id)
    return EntityRecord(
        name=name,
        kind="robot",
        body_id=body_id,
        asset_id=robot_item.get("assetId"),
        size=ROBOT_BASE_SIZE,
        room=None,
        position=(x, y, z),
    )


def _create_box_body(
    pb_client_id: int,
    size: BoxSize,
    position: tuple[float, float, float],
    rgba: tuple[float, float, float, float],
    mass: float,
) -> int:
    p = _pybullet()
    collision = p.createCollisionShape(
        shapeType=p.GEOM_BOX,
        halfExtents=size.half_extents,
        physicsClientId=pb_client_id,
    )
    visual = p.createVisualShape(
        shapeType=p.GEOM_BOX,
        halfExtents=size.half_extents,
        rgbaColor=rgba,
        physicsClientId=pb_client_id,
    )
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=position,
        physicsClientId=pb_client_id,
    )
