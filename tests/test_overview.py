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


def render(maze, cam: CameraModel, size: tuple[int, int] = SIZE) -> np.ndarray:
    """壁の上面 (幅 12 mm、柱を含む) を赤で、床を暗い灰色で描く。"""
    img = np.full((size[1], size[0], 3), 25, np.uint8)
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
    img = render(maze, cam, full)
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
    assert maze.has_wall(0, 0, Direction.S) and maze.has_wall(3, 3, Direction.E)   # 外周は壁


def test_check_known_rejects_a_pose_that_misreads_the_outer_wall(scene):
    """姿勢が外れると外周 (必ず壁) を「なし」と読む。その画像の読みは全部捨てる。"""
    from krilly.perception.overview import ReadConfig

    maze, cam, img = scene
    cfg = ReadConfig()
    rows = read_walls(img, cam, maze.size, cfg)
    assert check_known(rows, cfg)["ok"]
    assert usable_readings(rows, cfg) == rows
    # 外周の 1 本を「なし」と読んだことにする
    i = next(i for i, r in enumerate(rows) if r["outer"] and r["state"] == PRESENT)
    bad = [dict(r) for r in rows]
    bad[i]["state"] = ABSENT
    chk = check_known(bad, cfg)
    assert not chk["ok"] and chk["wrong"] == 1
    assert all(r["state"] == UNKNOWN for r in usable_readings(bad, cfg))


def test_check_known_needs_enough_known_walls(scene):
    maze, cam, img = scene
    rows = read_walls(img, cam, maze.size)
    assert not check_known([r for r in rows if not r["outer"]])["ok"]   # 外周が写っていない
    outer = [r for r in rows if r["outer"]]
    assert not check_known(outer[:7])["ok"]                             # 7 本では足りない


def test_maybe_white_cells_are_never_absent(scene):
    """スタート・ゴールの壁は上面が白いことがある (#125)。赤さが無くても「なし」にしない。"""
    maze, cam, img = scene
    rows = read_walls(img, cam, maze.size)
    cell = next(tuple(r["cell"]) for r in rows if r["state"] == ABSENT)
    rows_w = read_walls(img, cam, maze.size, maybe_white={cell})
    touched = [r for r in rows_w if r["maybe_white"]]
    assert touched and all(r["state"] != ABSENT for r in touched)


def test_project_matches_opencv_inside_the_image():
    """``CameraModel.project`` は cv2.projectPoints と同じ式 (速さのために numpy で、#194)。"""
    rng = np.random.default_rng(3)
    pts = np.c_[rng.uniform(-300, 2000, (2000, 2)), rng.uniform(0, 60, 2000)]
    for dist in ((0.0,) * 5, (0.05, -0.1, 0.001, -0.002, 0.02)):
        cam = CameraModel(fx=1500, fy=1500, cx=1152, cy=648, x_mm=-100, y_mm=-120, z_mm=400,
                          azimuth_deg=40.0, pitch_deg=15.0, roll_deg=1.0, dist=dist)
        uv, front = cam.project(pts)
        rot = cam.rotation()
        c = np.array([cam.x_mm, cam.y_mm, cam.z_mm])
        rvec, _ = cv2.Rodrigues(rot)
        ref, _ = cv2.projectPoints(pts, rvec, -rot @ c, cam.matrix(), np.array(dist))
        ref = ref.reshape(-1, 2)
        inside = front & (ref[:, 0] >= 0) & (ref[:, 0] < 2304) & (ref[:, 1] >= 0) & (ref[:, 1] < 1296)
        assert inside.sum() > 200
        assert np.abs(uv - ref)[inside].max() < 1e-6


def test_refine_pose_ignores_red_outside_the_maze(scene):
    """迷路の外に、格子 1 つ分ずれた赤い線 (隣の迷路のような物) があっても姿勢は合う
    (迷路の外は切らない、#194)。"""
    maze, truth_cam, img0 = scene
    img = img0.copy()
    # 東の外周の 1 セル外と 2 セル外に、南北に延びる赤い線
    for k in (1, 2):
        x = 7.5 * 180.0 + k * 180.0
        pts = np.array([[x, y, WALL_TOP_Z_MM] for y in np.linspace(-90, 8 * 180 - 90, 60)])
        uv, front = truth_cam.project(pts)
        cv2.polylines(img, [np.round(uv[front]).astype(np.int32)], False, (40, 40, 200), 3)
    start = truth_cam.with_offsets(np.array([12.0, -15.0, 8.0, 1.5, -1.2, 0.8]))
    fitted, _ = refine_pose(img, start, blind_targets(maze.size), near_m=99.0, search_deg=3.0,
                            starts=2, pos_limit_mm=40.0, sample_step_mm=12.0)
    assert abs(fitted.pitch_deg - truth_cam.pitch_deg) < 0.15
    assert abs(fitted.azimuth_deg - truth_cam.azimuth_deg) < 0.3
    rows = read_walls(img, fitted, maze.size)
    truth = {(e.cell, e.direction.name): e.present for e in maze_edges(maze)}
    assert not [r for r in rows if truth[(tuple(r["cell"]), r["dir"])] and r["state"] == ABSENT]


def test_overview_read_end_to_end(tmp_path, scene, capsys):
    """``scripts.overview_read``: 撮影の JSON から、迷路を知らずに読んで迷路のファイルを書く。
    合成画像では太く写る外周が 2 本だけなので、確かめには迷路の壁も使う (``--known``)。"""
    import json

    from scripts import overview_read
    from krilly.solver.maze_file import load_maze

    maze, truth_cam, _ = scene
    full = (SIZE[0] * 2, SIZE[1] * 2)
    cv2.imwrite(str(tmp_path / "shot.png"), render(maze, truth_cam.scaled(2.0), full))
    (tmp_path / "shot.json").write_text(json.dumps({
        "image": "shot.png", "model": "imx708", "height_m": 0.385, "pitch_deg": 13.0,
        "azimuth_deg": 44.0, "pos": [-0.55, -0.62]}), encoding="utf-8")
    truth_path = tmp_path / "truth.txt"
    truth_path.write_text(maze.to_ascii() + "\n", encoding="utf-8")
    out = tmp_path / "read" / "maze.txt"
    rc = overview_read.main([str(tmp_path / "shot.json"), "--size", "8", "--starts", "2",
                             "--truth", str(truth_path), "--known", str(truth_path),
                             "--out", str(out),
                             "--overlay-dir", str(tmp_path / "read")])
    assert rc == 0
    text = capsys.readouterr().out
    assert "危ない 0" in text and "確かめ OK" in text
    got, observed = load_maze(out)
    assert sum(len(v) for v in observed.values()) > 40
    for (x, y), dirs in observed.items():
        for d in dirs:
            assert got.has_wall(x, y, d) == maze.has_wall(x, y, d) or not maze.has_wall(x, y, d)
    assert (tmp_path / "read" / "shot_read.jpg").exists()


def test_check_known_rejects_when_thin_known_walls_do_not_read():
    """太く写る外周は全部「あり」でも、細く写る外周の多くが読めなければ捨てる
    (家の予行 B: 姿勢が外れたのに太い西側 8 本だけ合って、確かめを通った、#194)。"""
    def row(i, width, state):
        return {"cell": (0, i), "dir": "W", "outer": True, "radius": 0.4,
                "width_px": width, "state": state}

    thick = [row(i, 4.0, PRESENT) for i in range(8)]
    thin_bad = [{**row(i, 1.3, UNKNOWN), "cell": (i, 0), "dir": "S"} for i in range(8)] + \
        [{**row(i, 1.3, UNKNOWN), "cell": (i, 7), "dir": "N"} for i in range(8)]
    chk = check_known(thick + thin_bad)
    assert not chk["ok"] and chk["walls_present"] == 8 and chk["walls"] == 24
    thin_ok = [{**r, "state": PRESENT} for r in thin_bad]
    thin_ok[0]["state"] = UNKNOWN                           # 細いものが少し読めないのは構わない
    assert check_known(thick + thin_ok)["ok"]
