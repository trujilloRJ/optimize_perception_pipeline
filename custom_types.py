from typing import Literal, TypedDict


class Detection(TypedDict):
    left: int
    top: int
    right: int
    bottom: int
    type: Literal["car", "truck", "bus", "person"]
    center_x: int
    center_y: int
    width: int
    height: int
    confidence: float    