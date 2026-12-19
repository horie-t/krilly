#!/usr/bin/env python3
"""俯瞰の画像から、迷路を知らずに壁を三値で読み、迷路のファイルに書く (#194、off-Pi でも Pi でも)。

``scripts.overview_shot`` の画像と JSON (撮影の条件 = 姿勢の初期値) を読み、1 枚ごとに

1. 迷路を知らずに姿勢を合わせる (``refine_pose`` + ``blind_targets``、位置は初期値から
   ``--pos-limit`` まで)
2. 辺ごとに 壁あり / 壁なし / 不明 を読む (``read_walls``)
3. 外周 (と ``--known`` の壁) の読みで姿勢を確かめ、外れた画像は全部不明にする (``check_known``)

複数の画像の読みを合わせ (1 枚でも「あり」なら「あり」)、``--out`` に迷路 (ASCII) と
確定した辺 (``FILE.json``、``search_run --save-maze`` と同じ形) を書く。``--overlay-dir`` に
読みを重ねた画像を書く: **緑 = 壁あり / 水色 = 壁なし / 灰 = 不明**、黄色の点線は見ない範囲
(画面の端)。``--truth`` を渡すと誤りも描く: **赤の太線 = 壁ありを「なし」(危ない) /
紫 = 壁なしを「あり」(回り道)**、と数を出す。

**初期値はロボットが知っている程度 (位置 ±数 cm、角度 ±数度) に近いこと** — 三脚の記録の
値 (位置 7 cm・角度数度のずれ) からでは偽の解に落ちる (docs/claude/overview-camera.md)。
``_fix.json`` のように直した初期値を使う。

白・黄の上面の壁があるセル (規則 2-1、#125) は ``--white`` で渡す (既定はスタート (0,0) と
ゴール)。そこの壁は赤さが無くても「なし」にしない。

例:
    python -m scripts.overview_read survey/overview/v1212_std_004_fix.json \\
        --white "0,15;7,7;7,8;8,7;8,8" --truth mazes/venue1212_cam.txt \\
        --overlay-dir survey/overview/read --out survey/overview/read/venue.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from krilly.perception.overview import (
    ABSENT,
    PRESENT,
    UNKNOWN,
    CameraModel,
    Edge,
    ReadConfig,
    check_known,
    edge_samples,
    maze_edges,
    merge_readings,
    read_walls,
    readings_to_maze,
    usable_readings,
)
from krilly.perception.overview_worker import OverviewJob, OverviewWorker, read_overview
from krilly.solver.maze import Direction, Maze
from krilly.solver.maze_file import load_maze, save_maze
from scripts.overview_report import load_shot

COLORS = {PRESENT: (0, 200, 0), ABSENT: (230, 200, 0), UNKNOWN: (140, 140, 140)}
DANGER = (0, 0, 255)
DETOUR = (255, 0, 255)


def parse_cells(text: str) -> set[tuple[int, int]]:
    """``"x,y;x,y"`` -> セルの集合。"""
    out = set()
    for part in text.split(";"):
        part = part.strip()
        if part:
            x, y = (int(v) for v in part.split(","))
            out.add((x, y))
    return out


def known_walls(path: str) -> dict:
    """迷路のファイル (確定した辺があればそれだけ) を、``check_known`` の形 + 外周にする。"""
    maze, observed = load_maze(path)
    known = {(e.cell, e.direction.name): e.present for e in maze_edges(maze, observed)}
    known.update({(e.cell, e.direction.name): True for e in maze_edges(maze) if e.outer})
    return known


def truth_of(path: str | None) -> dict | None:
    if not path:
        return None
    maze, observed = load_maze(path)
    return {(e.cell, e.direction.name): e.present for e in maze_edges(maze, observed)}


def judge(state: str, present: bool | None) -> str | None:
    """正解と比べた結果: ``"danger"`` / ``"detour"`` / ``"ok"`` / ``"unknown"`` (正解が無ければ None)。"""
    if present is None:
        return None
    if state == UNKNOWN:
        return "unknown"
    if (state == PRESENT) == present:
        return "ok"
    return "danger" if present else "detour"


def draw_readings(img: np.ndarray, cam: CameraModel, rows: list[dict], truth: dict | None,
                  config: ReadConfig, title: str, scale: float = 0.5) -> np.ndarray:
    """読みを重ねた画像 (``scale`` 倍)。"""
    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for r in rows:
        e = Edge(tuple(r["cell"]), Direction[r["dir"]], True, r["outer"])
        uv, front = cam.project(edge_samples(e))
        if not front.all():
            continue
        pts = np.round(uv * scale).astype(np.int32)
        res = judge(r["state"], truth.get((tuple(r["cell"]), r["dir"]))) if truth else None
        if res == "danger":
            cv2.polylines(out, [pts], False, DANGER, 4)
        elif res == "detour":
            cv2.polylines(out, [pts], False, DETOUR, 3)
        else:
            cv2.polylines(out, [pts], False, COLORS[r["state"]],
                          1 if r["state"] == UNKNOWN else 2)
    # 見ない範囲 (画面の中心から半対角の max_radius 倍) の境目
    h, w = out.shape[:2]
    rad = config.max_radius * np.hypot(cam.cx, cam.cy) * scale
    cv2.ellipse(out, (int(cam.cx * scale), int(cam.cy * scale)), (int(rad), int(rad)), 0, 0, 360,
                (0, 220, 255), 1, cv2.LINE_AA)
    for i, line in enumerate(title.split("\n")):
        y = 28 + 26 * i
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return out


def read_unrefined(job: OverviewJob) -> dict:
    """姿勢を合わせずに (初期値のまま) 読む (``--no-refine``)。"""
    t0 = time.time()
    rows = read_walls(job.bgr, job.cam, job.size, job.config, maybe_white=job.white)
    chk = check_known(rows, job.config, job.known)
    return {"label": job.label, "rows": usable_readings(rows, job.config, job.known),
            "raw": rows, "check": chk, "cam": job.cam, "read_s": time.time() - t0}


def count(rows: list[dict], truth: dict) -> dict:
    c = {"ok": 0, "danger": 0, "detour": 0, "unknown": 0}
    for r in rows:
        res = judge(r["state"], truth.get((tuple(r["cell"]), r["dir"])))
        if res:
            c[res] += 1
    return c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("shots", nargs="+", help="overview_shot の JSON (または PNG)")
    ap.add_argument("--size", type=int, default=16, help="迷路の大きさ")
    ap.add_argument("--white", default=None, metavar="x,y;x,y",
                    help="上面が白・黄のことがあるセル (既定: スタート (0,0) とゴール)")
    ap.add_argument("--known", default=None,
                    help="姿勢の確かめに使う、分かっている壁 (迷路のファイル、FILE.json の辺だけ)")
    ap.add_argument("--truth", default=None, help="正解の迷路 (誤りを数えて描くだけ)")
    ap.add_argument("--downscale", type=float, default=2.0,
                    help="画像を縮める倍率 (しきい値は 2 = 半分の解像度で決めた)")
    ap.add_argument("--search", type=float, default=3.0, help="方位 × 俯角の総当たりの幅 [°]")
    ap.add_argument("--starts", type=int, default=4, help="総当たりから詰める候補の数")
    ap.add_argument("--pos-limit", type=float, default=40.0,
                    help="位置 (x, y と高さ) を初期値から動かす上限 [mm]")
    ap.add_argument("--angle-limit", type=float, default=5.0,
                    help="3 つの角度を初期値から動かす上限 [°]")
    ap.add_argument("--step", type=float, default=12.0, help="線に沿って赤さを拾う間隔 [mm]")
    ap.add_argument("--no-refine", action="store_true", help="姿勢を合わせない (初期値のまま)")
    ap.add_argument("--workers", type=int, default=1,
                    help="並べて読む枚数 (別のプロセス。Pi 5 で 3 枚なら 2〜3)")
    ap.add_argument("--out", default=None, help="合わせた迷路の書き出し先 (FILE と FILE.json)")
    ap.add_argument("--overlay-dir", default=None, help="読みを重ねた画像の書き出し先")
    args = ap.parse_args(argv)

    config = ReadConfig()
    goal = Maze(args.size).goal_cells()
    white = parse_cells(args.white) if args.white is not None else {(0, 0), *goal}
    known = known_walls(args.known) if args.known else None
    truth = truth_of(args.truth)
    if args.overlay_dir:
        Path(args.overlay_dir).mkdir(parents=True, exist_ok=True)

    jobs, images = [], {}
    for shot in args.shots:
        img, cam, rec = load_shot(Path(shot), args.downscale)
        label = Path(shot).stem
        images[label] = img
        jobs.append(OverviewJob(label=label, bgr=img, cam=cam, size=args.size,
                                white=frozenset(white), known=known, config=config,
                                search_deg=args.search, starts=args.starts,
                                pos_limit_mm=args.pos_limit, angle_limit_deg=args.angle_limit,
                                sample_step_mm=args.step))

    t_all = time.time()
    if args.no_refine:
        results = [read_unrefined(j) for j in jobs]
    elif args.workers > 1:
        # 走行と同じ仕組みで、別のプロセスに並べて読ませる
        with OverviewWorker(workers=args.workers) as worker:
            worker.warm_up()
            for j in jobs:
                worker.submit(j)
            got = {r["label"]: r for r in worker.wait() if "label" in r}
        results = [got[j.label] for j in jobs if j.label in got]
    else:
        results = [read_overview(j) for j in jobs]

    readings = []
    for res in results:
        label, cam, rows, chk = res["label"], res["cam"], res["raw"], res["check"]
        readings.append(res["rows"])
        n = {s: sum(r["state"] == s for r in rows) for s in (PRESENT, ABSENT, UNKNOWN)}
        line = (f"{label}: {res['read_s']:.1f} s  あり {n[PRESENT]} / なし {n[ABSENT]} / "
                f"不明 {n[UNKNOWN]}  確かめ {'OK' if chk['ok'] else 'NG: ' + chk['reason']}"
                f"  姿勢 ({cam.x_mm:.0f}, {cam.y_mm:.0f}, {cam.z_mm:.0f}) mm "
                f"方位 {cam.azimuth_deg:.2f}° 俯角 {cam.pitch_deg:.2f}° 回転 {cam.roll_deg:.2f}°")
        if truth:
            c = count(rows, truth)
            line += f"  | 正解と: 危ない {c['danger']} / 回り道 {c['detour']}"
            if not chk["ok"]:
                line += " (捨てたので使わない)"
        print(line, flush=True)
        if args.overlay_dir:
            title = f"{label}  check {'OK' if chk['ok'] else 'NG (discarded)'}"
            if truth:
                c = count(rows, truth)
                title += f"\ndanger {c['danger']}  detour {c['detour']}  unknown {c['unknown']}"
            out = draw_readings(images[label], cam, rows, truth, config, title)
            cv2.imwrite(str(Path(args.overlay_dir) / f"{label}_read.jpg"), out)
    print(f"{len(results)} 枚を {time.time() - t_all:.1f} s で読んだ (並べた数 {args.workers})")

    merged = merge_readings(readings)
    maze, observed = readings_to_maze(args.size, merged)
    n = {s: sum(v == s for v in merged.values()) for s in (PRESENT, ABSENT, UNKNOWN)}
    inner = 2 * args.size * (args.size - 1)
    fixed = sum(1 for (cell, d), v in merged.items() if v != UNKNOWN
                and 0 <= cell[0] + Direction[d].delta[0] < args.size
                and 0 <= cell[1] + Direction[d].delta[1] < args.size)
    print(f"合わせた読み: あり {n[PRESENT]} / なし {n[ABSENT]} / 不明 {n[UNKNOWN]}  "
          f"内側の辺 {inner} 本のうち確定 {fixed} 本")
    if truth:
        rows = [{"cell": c, "dir": d, "state": v} for (c, d), v in merged.items()]
        c = count(rows, truth)
        print(f"  正解と: 危ない {c['danger']} / 回り道 {c['detour']} / 正しい {c['ok']} / "
              f"不明 {c['unknown']}")
    if args.out:
        note = "俯瞰の画像から (overview_read): " + ", ".join(Path(s).name for s in args.shots)
        a, b = save_maze(args.out, maze, observed, note=note)
        print(f"書いた: {a} と {b}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
