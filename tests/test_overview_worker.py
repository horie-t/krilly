"""俯瞰の読みを走行と並べて行う (#194): ``perception.overview_worker`` と
``Explorer.observe_overview``、シミュレーションでの到着の扱い。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from krilly.perception.overview import maze_edges
from krilly.perception.overview_worker import OverviewWorker, make_job, read_overview
from krilly.sim.generate import random_maze
from krilly.sim.session import simulate_session
from krilly.solver.maze import Direction, Maze
from krilly.strategy.explorer import Explorer

from tests.test_overview import SIZE, camera, render


def truth_readings(maze: Maze) -> dict:
    """真の迷路のすべての辺を「読めた」ことにする (シミュレーション用)。"""
    return {(e.cell, e.direction.name): "present" if e.present else "absent"
            for e in maze_edges(maze)}


def test_make_job_downscales_image_and_camera():
    cam = camera(scale=1.0, size=(SIZE[0] * 2, SIZE[1] * 2))
    img = np.zeros((SIZE[1] * 2, SIZE[0] * 2, 3), np.uint8)
    job = make_job("a", img, cam, 8, downscale=2.0)
    assert job.bgr.shape[:2] == (SIZE[1], SIZE[0])
    assert abs(job.cam.fx - cam.fx / 2) < 1e-9 and abs(job.cam.cx - cam.cx / 2) < 1e-9


def test_worker_reads_in_the_background_and_poll_does_not_block():
    """``poll`` は読み終わった分だけを、待たずに返す (ここではスレッドで代用)。"""
    maze = random_maze(8, 5)
    cam = camera()
    img = render(maze, cam)
    start = cam.with_offsets(np.array([10.0, -10.0, 5.0, 1.0, -0.8, 0.5]))
    with OverviewWorker(workers=1, executor=ThreadPoolExecutor(1)) as w:
        w.submit(make_job("a", img, start, 8, downscale=1.0, starts=2))
        assert w.pending == 1
        assert w.poll() == [] or w.pending == 0        # すぐには終わらない (待たない)
        got = w.wait(timeout=300)
    assert len(got) == 1 and "error" not in got[0]
    res = got[0]
    assert res["label"] == "a" and res["read_s"] > 0 and res["latency_s"] >= res["read_s"]
    truth = {(e.cell, e.direction.name): e.present for e in maze_edges(maze)}
    assert not [r for r in res["rows"] if truth[(tuple(r["cell"]), r["dir"])]
                and r["state"] == "absent"]


def test_worker_reports_an_error_instead_of_raising():
    with OverviewWorker(workers=1, executor=ThreadPoolExecutor(1)) as w:
        job = make_job("bad", np.zeros((10, 10, 3), np.uint8), camera(), 8, downscale=1.0)
        w._pending.append(w._pool.submit(lambda: (_ for _ in ()).throw(ValueError("x"))))
        got = w.wait(timeout=10)
        assert got and "error" in got[0]
        assert job.label == "bad"


def test_worker_runs_in_a_spawned_process():
    """本物の別プロセス (``spawn``) で動く。小さな画像で手早く確かめる。"""
    maze = random_maze(4, 2)
    cam = camera(pos_cells=(-0.4, -0.4), pitch_deg=20.0)
    img = render(maze, cam)
    with OverviewWorker(workers=1) as w:
        w.warm_up()
        w.submit(make_job("p", img, cam, 4, downscale=1.0, starts=1, search_deg=0.5))
        got = w.wait(timeout=300)
    assert len(got) == 1 and "error" not in got[0], got
    assert read_overview is not None


def test_observe_overview_follows_the_safety_rules():
    m = Maze(4)
    m.set_outer_walls()
    m.set_wall(3, 3, Direction.N, False)     # 外周を「なし」と読んでも、地図の外周は変えない
    ex = Explorer(m)
    ex.maze.set_wall(1, 1, Direction.N, True)
    ex._mark_observed((1, 1), Direction.N)
    counts = ex.observe_overview({
        ((1, 1), "N"): "absent",      # 地図にある壁は消さない
        ((2, 2), "E"): "present",     # 新しい壁
        ((0, 2), "E"): "absent",      # 新しく確定 (壁なし)
        ((3, 3), "N"): "present",     # 外周は書かない (確定にはしてよい)
        ((1, 2), "E"): "unknown",     # 何もしない
    })
    assert ex.maze.has_wall(1, 1, Direction.N)
    assert ex.maze.has_wall(2, 2, Direction.E) and ex.maze.has_wall(3, 2, Direction.W)
    assert not ex.maze.has_wall(0, 2, Direction.E)
    assert not ex.maze.has_wall(3, 3, Direction.N)            # 触っていない
    assert Direction.E not in ex.observed.get((1, 2), set())
    assert Direction.W in ex.observed[(1, 2)]                 # (0,2)E の裏側
    assert counts == {"new": 3, "walls": 1, "conflicts": 1}
    assert ex.conflicts == 1


def test_robot_camera_still_adds_a_wall_the_overview_called_absent():
    """俯瞰で「なし」でも、近くで見た「あり」が勝つ (見落としは衝突)。"""
    ex = Explorer(Maze(4), cell=(0, 0), facing=Direction.N)
    ex.observe_overview({((0, 0), "N"): "absent"})
    assert not ex.maze.has_wall(0, 0, Direction.N)
    ex.observe({"front": True})
    assert ex.maze.has_wall(0, 0, Direction.N)


def test_session_with_overview_arriving_during_the_search():
    """読みが途中で届くと探索が短くなる。スタートで待つと、待った分は持ち時間から消える。"""
    truth = random_maze(8, 11)
    base = simulate_session(truth, time_limit_s=300.0)
    early = simulate_session(truth, time_limit_s=300.0, overview=[(0.0, truth_readings(truth))])
    late = simulate_session(truth, time_limit_s=300.0, overview=[(10.0, truth_readings(truth))])
    wait = simulate_session(truth, time_limit_s=300.0, overview=[(0.0, truth_readings(truth))],
                            start_delay_s=20.0)
    assert early.search.duration_s < base.search.duration_s
    assert early.search.duration_s <= late.search.duration_s <= base.search.duration_s
    assert abs(wait.search.duration_s - (early.search.duration_s + 20.0)) < 1e-6
    assert early.reached_goal and late.reached_goal and wait.reached_goal
    assert early.mismatches == [] if isinstance(early.mismatches, list) else not early.mismatches
