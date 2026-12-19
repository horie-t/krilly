"""俯瞰の撮影実験の解析 (#192、``perception.overview``) のテスト: 合成画像で確かめる。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from krilly.perception.overview import (
    WALL_TOP_Z_MM,
    CameraModel,
    ABSENT,
    PRESENT,
    UNKNOWN,
    FloorLine,
    blind_targets,
    merge_readings,
    read_walls,
    check_known,
    readings_to_maze,
    usable_readings,
    edge_geometry,
    maze_edges,
    refine_pose,
    score_edges,
)
from krilly.sim.generate import random_maze

SIZE = (2304, 1296)          # 全画素の半分 (テストを速くする)


def camera(**kw) -> CameraModel:
    base = dict(model="imx708", size=SIZE, pos_cells=(-0.6, -0.6), height_m=0.38,
                azimuth_deg=45.0, pitch_deg=12.0, scale=0.5)
    base.update(kw)
    return CameraModel.nominal(**base)


def render(maze, cam: CameraModel) -> np.ndarray:
    """壁の上面 (幅 12 mm、柱を含む) を赤で、床を暗い灰色で描く。"""
    img = np.full((SIZE[1], SIZE[0], 3), 25, np.uint8)
    polys = []
    for e in maze_edges(maze):
        if not e.present:
            continue
        mx, my = e.midpoint()
        ax, ay = e.along()
        nx, ny = -ay, ax
        corners = np.array([[mx + s * ax * 96 + t * nx * 6, my + s * ay * 96 + t * ny * 6,
                             WALL_TOP_Z_MM] for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        uv, front = cam.project(corners)
        if front.all():
            polys.append(np.round(uv * 16).astype(np.int32))
    cv2.fillPoly(img, polys, (40, 40, 200), lineType=cv2.LINE_AA, shift=4)
    return cv2.GaussianBlur(img, (0, 0), 0.7)


@pytest.fixture(scope="module")
def scene():
    maze = random_maze(8, 5)
    truth_cam = camera()
    return maze, truth_cam, render(maze, truth_cam)


def test_projection_puts_the_far_corner_in_view(scene):
    maze, cam, _ = scene
    far = [e for e in maze_edges(maze) if e.cell == (7, 7) and e.direction.name == "N"][0]
    g = edge_geometry(cam, far)
    assert 1.9 < g["dist_m"] < 2.2 and g["length_px"] > 10


def test_scores_separate_walls_from_open_edges_with_the_true_pose(scene):
    maze, cam, img = scene
    rows = score_edges(img, cam, maze_edges(maze))
    pres = [r["score"] for r in rows if r["present"]]
    absn = [r["score"] for r in rows if not r["present"]]
    assert len(rows) > 100
    assert min(pres) > 3 * max(absn)


def test_refine_pose_recovers_a_wrong_start(scene):
    maze, truth_cam, img = scene
    start = truth_cam.with_offsets(np.array([15.0, -10.0, 12.0, 1.0, -0.6, 0.5]))
    edges = maze_edges(maze)
    rows0 = score_edges(img, start, edges)
    fitted, info = refine_pose(img, start, edges, near_m=1.2)
    assert info["contrast_after"] > info["contrast_before"]
    assert abs(fitted.pitch_deg - truth_cam.pitch_deg) < 0.15
    assert abs(fitted.azimuth_deg - truth_cam.azimuth_deg) < 0.3
    rows = score_edges(img, fitted, edges)
    pres = [r["score"] for r in rows if r["present"]]
    absn = [r["score"] for r in rows if not r["present"]]
    assert min(pres) > 2 * max(absn)
    # ずれたままだと遠くで取り違える (合わせ直しが必須であることの確かめ)
    p0 = [r["score"] for r in rows0 if r["present"]]
    half = 0.5 * float(np.median(pres))
    assert sum(s < half for s in p0) >= 5          # 壁を見落とす
    assert sum(s < half for s in pres) == 0


def test_overview_report_end_to_end(tmp_path, capsys):
    """撮影の記録 (JSON + PNG) と保存した正解の迷路から、誤り 0 本と出る。"""
    import json

    from krilly.hal.still_camera import StillShot
    from krilly.solver.maze_file import save_maze
    from scripts.overview_report import main
    from scripts.overview_shot import save_shot

    full = (4608, 2592)
    maze = random_maze(8, 7)
    cam = CameraModel.nominal("imx708", full, (-0.6, -0.6), 0.38, 45.0, 12.0)
    global SIZE
    old, SIZE = SIZE, full
    try:
        img = render(maze, cam)
    finally:
        SIZE = old
    settings = {"height_m": 0.38, "pitch_deg": 12.4, "azimuth_deg": 44.5, "pos": (-0.6, -0.6),
                "ev": 0.0, "lens_dioptre": 0.5, "floor": "black", "note": ""}
    save_shot(tmp_path / "s", 0, StillShot(bgr=img, metadata={}, model="imx708"), settings, 1)
    save_maze(tmp_path / "truth.txt", maze, {})          # 確定した辺の記録なし扱いを避けて空 -> 外周だけ
    (tmp_path / "truth.txt.json").unlink()               # 記録なし = 全部確定とみなす
    assert main([str(tmp_path / "s_000.json"), "--truth", str(tmp_path / "truth.txt"),
                 "--downscale", "2", "--near", "1.2", "--out-dir", str(tmp_path / "out")]) == 0
    text = capsys.readouterr().out
    assert "のうち誤り 0 本" in text
    assert (tmp_path / "out" / "s_000_d2.0_overlay.jpg").exists()
    assert json.loads((tmp_path / "s_000.json").read_text())["pitch_deg"] == 12.4


@pytest.mark.parametrize("off", [[-30.0, -30.0, -15.0, -4.0, -5.0, 3.0],
                                 [20.0, 20.0, 20.0, 5.0, 5.0, 0.0]])
def test_refine_pose_from_a_hand_measured_start(scene, off):
    """巻尺 (±3 cm) と傾斜計 (±5°) で測った程度のずれからでも合う (格子の総当たりで、
    1 セルずれた偽の解に落ちない)。"""
    maze, truth_cam, img = scene
    edges = maze_edges(maze)
    fitted, _ = refine_pose(img, truth_cam.with_offsets(np.array(off)), edges, near_m=1.2)
    assert abs(fitted.pitch_deg - truth_cam.pitch_deg) < 0.3
    assert abs(fitted.azimuth_deg - truth_cam.azimuth_deg) < 0.3
    rows = score_edges(img, fitted, edges)
    pres = [r["score"] for r in rows if r["present"]]
    absn = [r["score"] for r in rows if not r["present"]]
    assert min(pres) > 2 * max(absn)


def test_pose_from_corners_recovers_the_camera_up_to_the_square_symmetry():
    """外周の 4 隅から、迷路の対称で 4 通りの候補が出て、そのうち 1 つが正しい。"""
    from krilly.perception.overview import pose_from_corners

    truth = CameraModel.nominal("imx708_wide", (4608, 2592), (-8.0, -8.0), 1.0, 51.7, 19.4)
    truth = truth.with_offsets(np.array([0, 0, 0, 0, 0, -3.7]))
    half, far = 90.0, 7 * 180.0 + 90.0
    obj = np.array([[-half, -half, 50], [far, -half, 50], [far, far, 50], [-half, far, 50]])
    uv, _ = truth.project(obj)
    base = CameraModel.nominal("imx708_wide", (4608, 2592), (0, 0), 0.5, 0, 10)
    cands = pose_from_corners(base, [tuple(p) for p in uv[[2, 3, 0, 1]]], 8)  # 北東から
    assert len(cands) >= 4 and cands[0][0] < 0.5
    hit = [c for e, c in cands if abs(c.x_mm - truth.x_mm) < 1 and abs(c.y_mm - truth.y_mm) < 1]
    assert hit and abs(hit[0].pitch_deg - 19.4) < 0.01 and abs(hit[0].roll_deg + 3.7) < 0.01


def test_auto_threshold_survives_walls_that_read_zero():
    from scripts.overview_report import auto_threshold

    rows = [{"score": s, "present": True} for s in (0.0, 8.0, 12.0, 30.0)] + \
           [{"score": s, "present": False} for s in (0.0, 0.0, 0.0, 1.0)]
    t = auto_threshold(rows, 1.0)
    assert 1.0 < t < 8.0
    assert sum((r["score"] >= t) != r["present"] for r in rows) == 1


def test_blind_targets_are_every_lattice_edge_plus_cell_centre_lines():
    """迷路を知らない当てはめの辺の組 (#194): 格子の全辺 (外周は重み付き) が壁あり側、
    セルの中央の線が壁なし側。"""
    n, w = 8, 4
    t = blind_targets(n, outer_weight=w)
    pres = [e for e in t if e.present]
    floor = [e for e in t if isinstance(e, FloorLine)]
    assert len(pres) == 2 * n * (n - 1) + 4 * n * w
    assert sum(e.outer for e in pres) == 4 * n * w
    assert len(floor) == 2 * n * n and not any(e.present for e in floor)
    # セルの中央の線は格子の線から半セル離れている (壁の上面が乗らない)
    assert all(abs(c % 180.0) < 1e-9 for e in floor for c in e.midpoint())


def test_refine_pose_without_the_maze(scene):
    """正解の迷路を使わず、格子と外周だけで姿勢を合わせても、遠くの壁まで読める (#194)。"""
    maze, truth_cam, img = scene
    start = truth_cam.with_offsets(np.array([12.0, -15.0, 8.0, 1.5, -1.2, 0.8]))
    fitted, _ = refine_pose(img, start, blind_targets(maze.size), near_m=99.0,
                            search_deg=3.0, starts=2, pos_limit_mm=40.0, sample_step_mm=12.0)
    assert abs(fitted.pitch_deg - truth_cam.pitch_deg) < 0.15
    assert abs(fitted.azimuth_deg - truth_cam.azimuth_deg) < 0.3
    rows = score_edges(img, fitted, maze_edges(maze))
    pres = [r["score"] for r in rows if r["present"]]
    absn = [r["score"] for r in rows if not r["present"]]
    assert min(pres) > 2 * max(absn)


def test_pos_limit_keeps_the_position_near_the_start(scene):
    """``pos_limit_mm`` で水平の位置は初期値から ±その値までしか動かない (格子の周期で
    1 セル先に落ちるのを防ぐ、#194)。"""
    maze, truth_cam, img = scene
    start = truth_cam.with_offsets(np.array([30.0, -30.0, 0.0, 0.0, 0.0, 0.0]))
    fitted, info = refine_pose(img, start, blind_targets(maze.size), near_m=99.0,
                               search_deg=1.0, starts=1, pos_limit_mm=5.0, sample_step_mm=12.0)
    assert abs(fitted.x_mm - start.x_mm) <= 5.0 + 1e-6
    assert abs(fitted.y_mm - start.y_mm) <= 5.0 + 1e-6
    assert max(abs(v) for v in info["offsets"][:2]) <= 5.0 + 1e-6


def test_read_walls_never_calls_a_wall_absent(scene):
    """三値の判定 (#194): 合成画像で、壁ありを「なし」と読まない。余計な壁も無く、
    読めた辺の多くは確定する。"""
    maze, cam, img = scene
    truth = {(e.cell, e.direction.name): e.present for e in maze_edges(maze)}
    rows = read_walls(img, cam, maze.size)
    states = [(truth[(tuple(r["cell"]), r["dir"])], r["state"]) for r in rows]
    assert not [1 for p, s in states if p and s == ABSENT]          # 見落としは衝突
    assert not [1 for p, s in states if not p and s == PRESENT]
    assert sum(s != UNKNOWN for _, s in states) > 0.6 * len(states)


def test_read_walls_tolerates_a_wall_that_is_off_the_lattice(scene):
    """手で組んだ壁は上面が格子から 20 mm ずれることがある (会場、2026-12-12)。
    ±25 mm の帯で拾うので「なし」とは読まない (帯なしなら「なし」と読む)。"""
    from dataclasses import replace as dc_replace

    from krilly.perception.overview import ReadConfig

    maze, cam, img0 = scene
    truth = {(e.cell, e.direction.name): e for e in maze_edges(maze)}
    rows0 = read_walls(img0, cam, maze.size)
    pick = [r for r in rows0 if r["state"] == PRESENT and not r["outer"] and r["radius"] < 0.5
            and r["dist_m"] < 1.2 and r["width_px"] > 3][0]
    near = truth[(tuple(pick["cell"]), pick["dir"])]
    img = img0.copy()
    mx, my = near.midpoint()
    ax, ay = near.along()
    nx, ny = -ay, ax

    def quad(shift, half_w, half_l):
        pts = np.array([[mx + s * ax * half_l + (t * half_w + shift) * nx,
                         my + s * ay * half_l + (t * half_w + shift) * ny, WALL_TOP_Z_MM]
                        for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        uv, _ = cam.project(pts)
        return [np.round(uv).astype(np.int32)]

    cv2.fillPoly(img, quad(0.0, 9.0, 80.0), (25, 25, 25))         # 格子の上の壁を消し
    cv2.fillPoly(img, quad(20.0, 6.0, 78.0), (40, 40, 200))       # 20 mm ずらして描く

    def state(cfg):
        rows = read_walls(img, cam, maze.size, cfg)
        return [r for r in rows if tuple(r["cell"]) == near.cell and r["dir"] == pick["dir"]][0]["state"]

    assert state(ReadConfig()) == PRESENT
    assert state(dc_replace(ReadConfig(), band_mm=0.0)) == ABSENT


def test_merge_prefers_present_and_needs_evidence_for_absent():
    a = [{"cell": (0, 0), "dir": "N", "state": ABSENT},
         {"cell": (1, 0), "dir": "N", "state": UNKNOWN},
         {"cell": (2, 0), "dir": "N", "state": ABSENT}]
    b = [{"cell": (0, 0), "dir": "N", "state": PRESENT},
         {"cell": (1, 0), "dir": "N", "state": ABSENT},
         {"cell": (2, 0), "dir": "N", "state": UNKNOWN}]
    m = merge_readings([a, b])
    assert m[((0, 0), "N")] == PRESENT          # 食い違ったら壁あり
    assert m[((1, 0), "N")] == ABSENT
    assert m[((2, 0), "N")] == ABSENT
    assert merge_readings([[{"cell": (3, 0), "dir": "E", "state": UNKNOWN}]])[((3, 0), "E")] == UNKNOWN


def test_readings_to_maze_carries_unknown_in_the_observed_set():
    from krilly.solver.maze import Direction

    merged = {((0, 0), "N"): PRESENT, ((1, 1), "E"): ABSENT, ((2, 2), "N"): UNKNOWN,
              ((0, 0), "S"): PRESENT}                    # 外周は確定に入れない
    maze, observed = readings_to_maze(4, merged)
    assert maze.has_wall(0, 0, Direction.N) and maze.has_wall(0, 1, Direction.S)
    assert not maze.has_wall(1, 1, Direction.E)
    assert Direction.N in observed[(0, 0)] and Direction.S in observed[(0, 1)]
    assert Direction.E in observed[(1, 1)] and Direction.W in observed[(2, 1)]
    assert Direction.N not in observed.get((2, 2), set())      # 不明は確定しない
    assert Direction.S not in observed[(0, 0)]


def test_check_known_rejects_a_pose_that_misreads_the_outer_wall(scene):
    """姿勢が外れると外周 (必ず壁) を「なし」と読む。その画像の読みは全部捨てる。"""
    from krilly.perception.overview import ReadConfig

    maze, cam, img = scene
    cfg = ReadConfig(outer_min_clear=2)          # 合成画像では太く写る外周が 2 本だけ
    rows = read_walls(img, cam, maze.size, cfg)
    assert not check_known(rows)["ok"]           # 既定 (3 本) では確かめられない
    assert check_known(rows, cfg)["ok"]
    assert usable_readings(rows, cfg) == rows
    # 外周の 1 本を「なし」と読んだことにする
    i = next(i for i, r in enumerate(rows) if r["outer"] and r["state"] == PRESENT)
    bad = [dict(r) for r in rows]
    bad[i]["state"] = ABSENT
    chk = check_known(bad, cfg)
    assert not chk["ok"] and chk["wrong"] == 1
    assert all(r["state"] == UNKNOWN for r in usable_readings(bad, cfg))


def test_check_known_needs_enough_clear_edges(scene):
    maze, cam, img = scene
    rows = [r for r in read_walls(img, cam, maze.size) if not r["outer"]]
    assert not check_known(rows)["ok"]                  # 外周が写っていなければ確かめられない


def test_maybe_white_cells_are_never_absent(scene):
    """スタート・ゴールの壁は上面が白いことがある (#125)。赤さが無くても「なし」にしない。"""
    maze, cam, img = scene
    rows = read_walls(img, cam, maze.size)
    cell = next(tuple(r["cell"]) for r in rows if r["state"] == ABSENT)
    rows_w = read_walls(img, cam, maze.size, maybe_white={cell})
    touched = [r for r in rows_w if r["maybe_white"]]
    assert touched and all(r["state"] != ABSENT for r in touched)
