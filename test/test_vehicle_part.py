"""
Unit test of VehiclePart

Author: Adithya B Shetty
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.append(
    str(Path(__file__).absolute().parent) + "/../src/components/vehicle"
)
from vehicle_part import VehiclePart


def test_transformed_outline_non_steerable_ignores_steering_angle() -> None:
    outline_xy = np.array([[1.0], [0.0]])
    pose = np.array([[0.0], [1.0], [np.pi / 2]])
    part = VehiclePart(
        outline_xy=outline_xy,
        offset_x_m=2.0,
        offset_y_m=1.0,
        steerable=False,
    )

    result = part.transformed_outline(pose=pose, steer_rad=np.pi / 2)

    # With steerable=False, the steering angle is ignored:
    # 1. Part to vehicle frame: (1, 0) + (2, 1) = (3, 1).
    # 2. Vehicle to global frame: rotate (3, 1) by yaw=pi/2 -> (-1, 3),
    #    then translate by vehicle position (0, 1) -> (-1, 4).
    expected = np.array([[-1.0], [4.0]])
    assert result == pytest.approx(expected)


def test_transformed_outline_steerable_rotates_by_steering_angle() -> None:
    outline_xy = np.array([[1.0], [0.0]])
    pose = np.array([[0.0], [1.0], [np.pi / 2]])
    part = VehiclePart(
        outline_xy=outline_xy,
        offset_x_m=2.0,
        offset_y_m=1.0,
        steerable=True,
    )

    result = part.transformed_outline(pose=pose, steer_rad=np.pi / 2)

    # With steerable=True, the outline turns by steer_rad=pi/2 first:
    # 1. Part to vehicle frame: rotate (1, 0) by pi/2 -> (0, 1),
    #    then add offset (2, 1) -> (2, 2).
    # 2. Vehicle to global frame: rotate (2, 2) by yaw=pi/2 -> (-2, 2),
    #    then translate by vehicle position (0, 1) -> (-2, 3).
    expected = np.array([[-2.0], [3.0]])
    assert result == pytest.approx(expected)
