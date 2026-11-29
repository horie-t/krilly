"""保存画像の再生 (``scripts.ahead_replay``) の脚の向きの作り方のテスト。"""

from __future__ import annotations

import math

from scripts.ahead_replay import leg_axes

P = 0.18


def tick(x, y, ref_x, ref_y, phi=math.pi / 2):
    return {"x_m": str(x), "y_m": str(y), "ref_x_m": str(ref_x), "ref_y_m": str(ref_y),
            "ref_phi_rad": str(phi)}


def test_leg_axes_follow_the_reference_through_corners():
    """北向きの機体で N7 -> E7 -> S3: 前 (0) -> 右 (−1) -> 後 (2)。基準点が次の行き先へ
    移った tick から次の脚の向きになる (止まらずに曲がるときの CellMotion と同じ)。"""
    ticks = [tick(0.0, 0.0, 0.0, 7 * P), tick(0.0, 0.5, 0.0, 7 * P),
             tick(0.0, 1.20, 7 * P, 7 * P), tick(0.6, 7 * P, 7 * P, 7 * P),
             tick(1.24, 1.24, 7 * P, 4 * P), tick(7 * P, 1.0, 7 * P, 4 * P)]
    assert leg_axes(ticks, P) == [0, 0, -1, -1, 2, 2]


def test_leg_axes_with_the_body_facing_east():
    """cell_move_demo は φ=0 で始める: 左へ (+y) は +1。"""
    ticks = [tick(0.0, 0.0, 0.0, 6 * P, phi=0.0), tick(0.0, 0.3, 0.0, 6 * P, phi=0.0)]
    assert leg_axes(ticks, P) == [1, 1]
