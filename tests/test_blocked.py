"""前方の見張りで止めた後の段取り (#188、``app.blocked`` と ``RunManager.replan``) のテスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from krilly.app.ahead_watch import AheadWatch, AheadWatchConfig
from krilly.app.blocked import blocked_edge, cell_of, cells_to_edge, direction_of
from krilly.app.run_manager import RunManager, RunPhase
from krilly.perception.ahead import (
    AHEAD_ROBOT_RECT,
    AheadConfig,
    ahead_profiles,
    boundary_fraction,
)
from krilly.perception.axis_yaw import CALIBRATED_ROBOT_RECT
from krilly.perception.wall_detect import CALIBRATED_GEOMETRY, DEFAULT_FRAME_SIZE
from krilly.solver.maze import Direction
from tests.test_explorer import open_maze, run_search

P = 0.18
W, H = DEFAULT_FRAME_SIZE
G = CALIBRATED_GEOMETRY


# --- 方角とセル ----------------------------------------------------------------
@pytest.mark.parametrize("deg, d", [(0, Direction.E), (90, Direction.N), (180, Direction.W),
                                    (-90, Direction.S), (270, Direction.S), (88.5, Direction.N),
                                    (-179, Direction.W)])
def test_direction_of_rounds_to_the_nearest_maze_direction(deg, d):
    assert direction_of(math.radians(deg)) is d


def test_cell_of_rounds_to_the_cell_whose_centre_is_nearest():
    assert cell_of(0.0, 0.0, P) == (0, 0)
    assert cell_of(0.089, 0.091, P) == (0, 1)
    assert cell_of(1.26, 0.52, P) == (7, 3)


def test_blocked_edge_is_the_cell_before_the_boundary():
    # 北へ進んでいて、(0,3)/(0,4) の境目 (y = 3.5 ピッチ) に壁が見えた。横に 15 mm ずれた点。
    assert blocked_edge((0.015, 3.5 * P), math.radians(90), P) == ((0, 3), Direction.N)
    # 西へ進んでいて、(5,4)/(4,4) の境目
    assert blocked_edge((4.5 * P, 4 * P - 0.01), math.pi, P) == ((5, 4), Direction.W)
    # 南へ: (7,6)/(7,5) の境目
    assert blocked_edge((7 * P, 5.5 * P), -math.pi / 2, P) == ((7, 6), Direction.S)


@pytest.mark.parametrize("here, edge, d, n", [
    ((0, 2), (0, 3), Direction.N, 1),      # 1 つ手前で止まった
    ((0, 3), (0, 3), Direction.N, 0),      # 境目のセルで止まった
    ((7, 7), (7, 5), Direction.S, 2),
    ((0, 4), (0, 3), Direction.N, None),   # もう境目の向こうに居る
    ((1, 2), (0, 3), Direction.N, None),   # 列が違う
])
def test_cells_to_edge(here, edge, d, n):
    assert cells_to_edge(here, edge, d) == n


def test_alarm_carries_where_the_wall_is():
    """見張りの警報から、地図のどの辺かまで引けること (見張り → blocked_edge の通し)。"""
    watch = AheadWatch(AheadWatchConfig(min_frames=1))
    img = np.zeros((H, W, 3), np.uint8)
    y = G.cell_center[1] - 150.0 * G.px_per_mm_y      # 前方 150 mm に横切る壁
    img[int(y - 10):int(y + 10), :] = (0, 0, 255)
    prof = ahead_profiles(img)
    # 北向き (φ=+90°) で (0,2) の中央から 120 mm 進んだ所 ((0,3) の中央の 60 mm 手前)、
    # (0,5) へ向かう脚。(0,3)/(0,4) の境目がちょうど 150 mm 先。
    pose = (0.0, 2 * P + 0.120, math.pi / 2)
    alarm = watch.check(prof, pose, (0.0, 5 * P, math.pi / 2), 0, math.pi / 2)
    assert alarm is not None
    assert alarm.distance_m == pytest.approx(0.150)
    assert alarm.point[1] == pytest.approx(3.5 * P)
    assert blocked_edge(alarm.point, alarm.heading_rad, P) == ((0, 3), Direction.N)


# --- 機体の範囲 (後ろ向きの見張り) ---------------------------------------------
def test_ahead_robot_rect_is_narrower_than_the_axis_yaw_one_at_the_back():
    r, old = AHEAD_ROBOT_RECT, CALIBRATED_ROBOT_RECT
    assert r.y + r.h < old.y + old.h
    # 後ろの縁は機体の中心から見張りの最小距離 (80 mm) の所
    back_mm = (r.y + r.h - G.cell_center[1]) / G.px_per_mm_y
    assert back_mm == pytest.approx(AheadWatchConfig().min_distance_m * 1000, abs=2.0)


def test_a_wall_100mm_behind_is_now_judged():
    img = np.zeros((H, W, 3), np.uint8)
    y = G.cell_center[1] + 100.0 * G.px_per_mm_y
    img[int(y - 10):int(y + 10), :] = (0, 0, 255)
    assert boundary_fraction(ahead_profiles(img), 2, 0.100) == pytest.approx(1.0)
    old = AheadConfig(robot_rect=CALIBRATED_ROBOT_RECT)
    assert boundary_fraction(ahead_profiles(img, config=old), 2, 0.100, old) is None


# --- 引き直し ------------------------------------------------------------------
def explored(size: int = 5):
    truth = open_maze(size)
    for y in range(0, size - 1):                 # x=0/1 の間に縦壁 -> 迂回が必要
        truth.set_wall(1, y, Direction.W)
    return run_search(truth)


def test_replan_heads_home_while_returning_and_to_the_goal_while_racing():
    ex = explored()
    m = RunManager(ex)
    m.start_search(0.0)
    home = m.goal_reached(10.0, ex.cell, ex.facing)
    assert home is not None and m.phase is RunPhase.RETURN_HOME
    assert m.replan(ex.cell, ex.facing) == m.return_legs(ex.cell, ex.facing)
    m.home_reached(30.0, ex.facing)
    assert m.phase is RunPhase.SPEED
    legs = m.replan(ex.maze.start, ex.facing)
    assert legs == m.speed_legs(ex.facing)


def test_replan_goes_around_a_wall_added_to_the_map():
    ex = explored()
    m = RunManager(ex)
    m.start_search(0.0)
    m.goal_reached(10.0, ex.cell, ex.facing)
    m.home_reached(30.0, ex.facing)
    before = m.replan(ex.maze.start, ex.facing)
    # 最初の脚の 1 つ目の境目に壁を足すと、別の経路になる (または繋がらない)
    first = before[0].direction
    ex.maze.set_wall(*ex.maze.start, first)
    after = m.replan(ex.maze.start, ex.facing)
    assert after is None or after[0].direction is not first


def test_replan_is_not_for_the_search():
    m = RunManager(explored())
    m.start_search(0.0)
    with pytest.raises(RuntimeError):
        m.replan((0, 0), Direction.N)


def test_plan_approach_combines_edge_and_distance():
    from krilly.app.blocked import plan_approach

    # 北へ (0,1) から走っていて (0,2) の手前 30 mm に居るとき、(0,3)/(0,4) の境目に壁
    a = plan_approach((0.0, 3.5 * P), math.pi / 2, (0.003, 1.5 * P + 0.06), P, size=8)
    assert (a.here, a.edge_cell, a.direction, a.cells) == ((0, 2), (0, 3), Direction.N, 1)
    assert "1 セル進んで" in a.describe()
    # 迷路の外 (手前のセルが外) は行けない
    b = plan_approach((-0.5 * P, 0.0), math.pi, (0.0, 0.0), P, size=8)
    assert b.edge_cell == (0, 0) and b.cells == 0
    c = plan_approach((8.5 * P, 0.0), 0.0, (7 * P, 0.0), P, size=8)
    assert c.edge_cell == (8, 0) and c.cells is None
