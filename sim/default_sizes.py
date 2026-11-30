"""Default geometry presets for Phase 2 world loading.

These values are simple box approximations for fast, stable simulation boot.
All units are meters and ordered as (length_x, width_y, height_z).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoxSize:
    x: float
    y: float
    z: float

    @property
    def half_extents(self) -> tuple[float, float, float]:
        return (self.x * 0.5, self.y * 0.5, self.z * 0.5)


# Floors and walls used by room shell generation.
ROOM_FLOOR_THICKNESS = 0.04
ROOM_WALL_HEIGHT = 2.6
ROOM_WALL_THICKNESS = 0.08


# Approximate furniture dimensions by asset id.
LANDMARK_ASSET_SIZES: dict[str, BoxSize] = {
    "table_basic": BoxSize(0.9, 0.6, 0.75),
    "desk_basic": BoxSize(1.2, 0.7, 0.75),
    "shelf_basic": BoxSize(0.9, 0.35, 1.5),
    "bed_basic": BoxSize(2.0, 1.5, 0.55),
    "sofa_basic": BoxSize(1.8, 0.8, 0.85),
}


# Approximate object dimensions by asset id.
OBJECT_ASSET_SIZES: dict[str, BoxSize] = {
    "phone_basic": BoxSize(0.16, 0.08, 0.02),
    "apple_basic": BoxSize(0.08, 0.08, 0.08),
    "charger_basic": BoxSize(0.12, 0.07, 0.03),
    "box_basic": BoxSize(0.16, 0.1, 0.08),
    "watch_basic": BoxSize(0.06, 0.06, 0.02),
    "laptop_basic": BoxSize(0.34, 0.24, 0.025),
    "glasses_basic": BoxSize(0.14, 0.05, 0.03),
    "remote_basic": BoxSize(0.18, 0.05, 0.03),
    "cup_basic": BoxSize(0.08, 0.08, 0.11),
    "book_basic": BoxSize(0.22, 0.15, 0.03),
    "keys_basic": BoxSize(0.08, 0.04, 0.02),
    "tissue_basic": BoxSize(0.22, 0.12, 0.09),
    "earphones_basic": BoxSize(0.1, 0.08, 0.03),
}


PERSON_SIZE = BoxSize(0.4, 0.4, 1.7)
ROBOT_BASE_SIZE = BoxSize(0.55, 0.45, 0.42)


DEFAULT_LANDMARK_SIZE = BoxSize(0.8, 0.5, 0.75)
DEFAULT_OBJECT_SIZE = BoxSize(0.08, 0.08, 0.08)


def get_landmark_size(asset_id: str | None) -> BoxSize:
    if not asset_id:
        return DEFAULT_LANDMARK_SIZE
    return LANDMARK_ASSET_SIZES.get(asset_id, DEFAULT_LANDMARK_SIZE)


def get_object_size(asset_id: str | None) -> BoxSize:
    if not asset_id:
        return DEFAULT_OBJECT_SIZE
    return OBJECT_ASSET_SIZES.get(asset_id, DEFAULT_OBJECT_SIZE)
