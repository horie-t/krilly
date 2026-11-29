"""全面探索 (#217) のシミュレーション: 届くセルの壁がすべて真の迷路と一致するまで走る。"""

from __future__ import annotations

import glob
from collections import deque

import pytest

from krilly.sim.check import map_agrees
from krilly.sim.generate import random_maze
from krilly.sim.sense import sense, sense_neighbors
from krilly.solver.maze import Direction, Maze
from krilly.strategy.explorer import Explorer


def reachable(truth: Maze, start=(0, 0)) -> set[tuple[int, int]]:
    seen = {start}
    q = deque([start])
    while q:
        c = q.popleft()
        for n in truth.open_neighbors(*c):
            if n not in seen:
                seen.add(n)
                q.append(n)
    return seen


def explore(truth: Maze, neighbors: bool = True, pass_cells: int = 2,
            max_stops: int = 2000) -> tuple[Explorer, int]:
    m = Maze(truth.size)
    m.set_outer_walls()
    m.set_goal(truth.goal_min, truth.goal_max)
    ex = Explorer(m, explore_all=True)
    stops = 0
    for _ in range(max_stops):
        ex.observe(sense(truth, ex.cell, ex.facing),
                   sense_neighbors(truth, ex.cell, ex.facing) if neighbors else None)
        steps = ex.plan_leg(pass_cells)
        if not steps:
            return ex, stops
        for s in steps:
            ex.advance(s)
        stops += 1
    pytest.fail(f"{max_stops} 回止まっても終わらない")


def check_complete(truth: Maze, ex: Explorer) -> None:
    cells = reachable(truth)
    assert cells <= ex.known, f"確定していないセル: {sorted(cells - ex.known)[:5]}"
    assert map_agrees(truth, ex.maze, cells) == []


@pytest.mark.parametrize("seed", range(6))
def test_explore_all_finds_every_wall_of_a_random_16x16(seed):
    truth = random_maze(16, seed)
    ex, stops = explore(truth)
    check_complete(truth, ex)
    assert ex.at_goal


def test_explore_all_without_neighbours_still_completes():
    truth = random_maze(8, 1)
    ex, _ = explore(truth, neighbors=False, pass_cells=1)
    check_complete(truth, ex)


def test_explore_all_stops_when_the_rest_is_walled_off():
    """壁で囲まれて届かないセルがあっても、届く所を確定させたら終わる。"""
    truth = random_maze(8, 2)
    for d in Direction:                        # (5,5) を囲う
        truth.set_wall(5, 5, d, True)
    ex, _ = explore(truth)
    check_complete(truth, ex)
    assert (5, 5) not in reachable(truth)


@pytest.mark.parametrize("path", sorted(glob.glob("mazes/contest/*.txt"))[:4])
def test_explore_all_on_contest_mazes(path):
    truth = Maze.from_ascii(open(path, encoding="utf-8").read())
    ex, stops = explore(truth)
    check_complete(truth, ex)


def test_saved_maze_round_trips_with_its_observed_edges(tmp_path):
    from krilly.solver.maze_file import is_observed, load_maze, save_maze

    truth = random_maze(8, 3)
    ex, _ = explore(truth)
    p, side = save_maze(tmp_path / "m.txt", ex.maze, ex.observed, note="test")
    maze, observed = load_maze(p)
    assert maze.to_ascii() == ex.maze.to_ascii()
    for cell in reachable(truth):
        for d in Direction:
            assert is_observed(maze, observed, cell, d)
    # 確定していない辺は確定とみなさない
    m = Maze(8)
    m.set_outer_walls()
    p2, _ = save_maze(tmp_path / "e.txt", m, {(0, 0): {Direction.N}})
    maze2, obs2 = load_maze(p2)
    assert is_observed(maze2, obs2, (0, 0), Direction.N)
    assert not is_observed(maze2, obs2, (0, 0), Direction.E)
    assert is_observed(maze2, obs2, (0, 0), Direction.W)      # 外周
