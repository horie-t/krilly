#!/usr/bin/env python3
"""俯瞰の撮影実験 (#192): 撮った画像で、距離と向きごとに壁を読めるかをまとめる (off-Pi)。

``scripts.overview_shot`` の画像と JSON (撮影の条件) と、正解の迷路
(``search_run --explore-all --save-maze FILE`` で確定させたもの、``FILE.json`` があれば
確定した辺だけで比べる) を読み、

1. 撮影の条件 (位置・高さ・方位・俯角) を初期値に、**近くの辺** (``--near``、既定 1.5 m)
   に赤さが乗るように姿勢を合わせる (``perception.overview.refine_pose``)
2. すべての辺について、壁の上面の中心線に沿った赤さ (``R − G`` の中央値) を測る
3. しきい値 (既定は近くの辺から決める) で壁あり/なしを判定し、**カメラからの距離ごと・
   視線との角度ごと**に、正しく読めた数・見落とし・余計な壁と、壁あり/なしの分かれ方を出す
4. ``--out-dir`` に、判定を色で重ねた画像と、辺ごとの CSV を書く

視線との角度: 0° に近い辺は視線に沿って延びる (長く写る)、90° に近い辺は視線に直交する
(壁の上面の幅 12 mm が奥行き方向につぶれて細く写る、いちばん読みにくい)。

迷路を知らずに姿勢を合わせる (``--blind``、#194) と、走行で実際にできることの成績になる。
初期値はロボットが知っている程度 (位置 ±数 cm、角度 ±数度) に近いこと:

    python -m scripts.overview_report survey/overview/v1212_std_001_fix.json \
        --truth mazes/venue1212_cam.txt --blind --search 3 --starts 4 --downscale 2

例:
    python -m scripts.overview_report survey/overview/home8_000.json --truth mazes/home8.txt
    python -m scripts.overview_report survey/overview/v1212_0*.json --truth mazes/v1212.txt \\
        --out-dir survey/overview/report --downscale 1.8     # Wide の分解能をおおよそ再現
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from krilly.perception.overview import (
    CameraModel,
    blind_targets,
    maze_edges,
    pose_from_corners,
    refine_pose,
    score_edges,
)
from krilly.solver.maze_file import load_maze

DIST_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
ANGLE_CLASSES = (("沿う", 0, 30), ("斜め", 30, 60), ("直交", 60, 91))


def load_shot(path: Path, downscale: float = 1.0, calib: str | None = None):
    """JSON (または同名の PNG) から、画像と初期のカメラを作る。"""
    path = Path(path)
    meta_path = path if path.suffix == ".json" else path.with_suffix(".json")
    rec = json.loads(meta_path.read_text(encoding="utf-8"))
    img = cv2.imread(str(meta_path.with_name(rec["image"])))
    if img is None:
        raise SystemExit(f"画像が読めない: {rec['image']}")
    if downscale != 1.0:
        img = cv2.resize(img, None, fx=1.0 / downscale, fy=1.0 / downscale,
                         interpolation=cv2.INTER_AREA)
    for key in ("height_m", "pitch_deg", "azimuth_deg", "pos"):
        if rec.get(key) is None:
            raise SystemExit(f"{meta_path.name}: 撮影の条件 {key} が無い (overview_shot で記録すること)")
    h, w = img.shape[:2]
    cam = CameraModel.nominal(rec.get("model", "imx708"), (w * downscale, h * downscale),
                              tuple(rec["pos"]), rec["height_m"], rec["azimuth_deg"],
                              rec["pitch_deg"])
    if calib:
        data = np.load(calib)
        k = data["K"]
        cam = CameraModel(k[0, 0], k[1, 1], k[0, 2], k[1, 2], cam.x_mm, cam.y_mm, cam.z_mm,
                          cam.azimuth_deg, cam.pitch_deg, 0.0,
                          tuple(float(v) for v in np.ravel(data["dist"])[:5]))
    if downscale != 1.0:
        cam = cam.scaled(1.0 / downscale)
    return img, cam, rec


def auto_threshold(rows: list[dict], near_m: float) -> float:
    """誤りが最も少なくなるしきい値 (正解から決める。同じ数なら壁ありと壁なしの間の
    すき間が広い所)。**実験の物差しとして**「どこまで分けられるか」を見るためのもので、
    走行で使うしきい値ではない。``near_m`` は互換のために受け取るだけ。

    はじめは「近くの壁ありの下から 5% と壁なしの最大の真ん中」にしていたが、赤さ 0 の
    壁ありが混じるとしきい値が 0 になり、壁なしをすべて壁と数えた (Wide 0.6 m・EV −2 で
    66 本、2026-12-09)。
    """
    scores = sorted({r["score"] for r in rows})
    if not scores:
        return 20.0
    cands = [scores[0] - 1.0] + [(a + b) / 2.0 for a, b in zip(scores, scores[1:])] + [scores[-1] + 1.0]
    best = None
    for t in cands:
        err = sum((r["score"] >= t) != r["present"] for r in rows)
        below = max([r["score"] for r in rows if r["score"] < t], default=t)
        above = min([r["score"] for r in rows if r["score"] >= t], default=t)
        key = (err, -(above - below))
        if best is None or key < best[0]:
            best = (key, t)
    return best[1]


def contrast(rows: list[dict]) -> float:
    """壁ありの赤さの平均 − 壁なしの赤さの平均。"""
    pres = [r["score"] for r in rows if r["present"]]
    absn = [r["score"] for r in rows if not r["present"]]
    if not pres:
        return -1e9
    return float(np.mean(pres)) - (float(np.mean(absn)) if absn else 0.0)


def pick_corner_pose(img, cam: CameraModel, corners: str, truth, edges, downscale: float):
    """4 隅から求めた姿勢の候補のうち、壁の並びがいちばん合うものを返す。"""
    pts = [tuple(float(v) / downscale for v in p.split(",")) for p in corners.split(";")]
    if len(pts) != 4:
        raise SystemExit("--corners は 4 点 (x,y;x,y;x,y;x,y)")
    cands = [c for e, c in pose_from_corners(cam, pts, truth.size) if e < 30.0]   # Wide は歪みで 10 px 余り外れる
    if not cands:
        raise SystemExit("--corners から姿勢を求められない (順番か座標を確かめること)")
    best = max(cands, key=lambda c: contrast(score_edges(img, c, edges)))
    print(f"  4 隅から: 位置 ({best.x_mm / 180:+.2f}, {best.y_mm / 180:+.2f}) セル / 高さ "
          f"{best.z_mm / 1000:.3f} m / 方位 {best.azimuth_deg:.1f}° / 俯角 {best.pitch_deg:.1f}° / "
          f"回転 {best.roll_deg:+.1f}° (候補 {len(cands)} 個)")
    return best


def summarize(rows: list[dict], threshold: float) -> list[str]:
    out = []
    head = (f"{'距離 [m]':>10} {'向き':<4} | {'壁あり':>5} {'最小':>6} {'中央':>6} | "
            f"{'壁なし':>5} {'最大':>6} | {'見落とし':>4} {'余計':>4} | {'壁の幅 px':>8}")
    out.append(head)
    for lo, hi in zip(DIST_BINS[:-1], DIST_BINS[1:]):
        for name, a0, a1 in ANGLE_CLASSES:
            sel = [r for r in rows if lo <= r["dist_m"] < hi and a0 <= r["angle_deg"] < a1]
            if not sel:
                continue
            pres = [r["score"] for r in sel if r["present"]]
            absn = [r["score"] for r in sel if not r["present"]]
            miss = sum(s < threshold for s in pres)
            false = sum(s >= threshold for s in absn)
            width = np.median([r["width_px"] for r in sel])
            out.append(f"{lo:4.1f}〜{hi:<4.1f} {name:<4} | {len(pres):5d} "
                       f"{(min(pres) if pres else float('nan')):6.1f} "
                       f"{(np.median(pres) if pres else float('nan')):6.1f} | {len(absn):5d} "
                       f"{(max(absn) if absn else float('nan')):6.1f} | {miss:4d} {false:4d} | "
                       f"{width:8.2f}")
    return out


def draw_overlay(img: np.ndarray, cam: CameraModel, rows: list[dict], threshold: float,
                 scale: float = 0.33) -> np.ndarray:
    """判定を色で重ねる: 緑 = 壁ありを正しく / 赤 = 見落とし / 灰 = 壁なしを正しく / 紫 = 余計な壁。"""
    from krilly.perception.overview import Edge, edge_samples
    from krilly.solver.maze import Direction

    out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for r in rows:
        e = Edge(tuple(r["cell"]), Direction[r["dir"]], r["present"], r["outer"])
        uv, front = cam.project(edge_samples(e))
        if not front.all():
            continue
        ok = (r["score"] >= threshold) == r["present"]
        color = ((0, 200, 0) if ok else (0, 0, 255)) if r["present"] else \
            ((128, 128, 128) if ok else (255, 0, 255))
        pts = np.round(uv * scale).astype(np.int32)
        cv2.polylines(out, [pts], False, color, 1 if ok and not r["present"] else 2)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("shots", nargs="+", help="overview_shot の JSON (または PNG)")
    ap.add_argument("--truth", required=True, help="正解の迷路 (FILE と、あれば FILE.json)")
    ap.add_argument("--near", type=float, default=1.5, help="姿勢を合わせるのに使う距離 [m]")
    ap.add_argument("--threshold", type=float, default=None,
                    help="壁ありとみなす赤さ (既定: 誤りが最少になる値を正解から決める。実験の物差し)")
    ap.add_argument("--downscale", type=float, default=1.0,
                    help="画像をこの分の 1 に縮めて解析する (標準の画像で Wide を再現するなら 1.8)")
    ap.add_argument("--calib", default=None, help="カメラの較正 (K, dist を持つ .npz)")
    ap.add_argument("--search", type=float, default=12.0,
                    help="姿勢の総当たりの範囲 [±°] (既定 12。初期値が確かなら狭めると速い)")
    ap.add_argument("--starts", type=int, default=8,
                    help="総当たりの上位から詰める候補の数 (既定 8)")
    ap.add_argument("--no-refine", action="store_true", help="姿勢を合わせない (記録の値のまま)")
    ap.add_argument("--blind", action="store_true",
                    help="正解の迷路を使わずに姿勢を合わせる (#194): 格子の全辺と外周だけを手がかりにし、"
                         "位置は --pos-limit までしか動かさない。正解は読みの採点にだけ使う")
    ap.add_argument("--pos-limit", type=float, default=40.0,
                    help="--blind で位置を初期値から動かす上限 [mm] (既定 40。格子は 180 mm ごとに同じ形)")
    ap.add_argument("--step", type=float, default=None,
                    help="線に沿って赤さを拾う間隔 [mm] (既定 4、--blind では 12)")
    ap.add_argument("--corners", default=None, metavar="x,y;x,y;x,y;x,y",
                    help="画像 (全画素の座標) の上の迷路の外周の 4 隅を、周りを回る順に。"
                         "巻尺の位置が当てにならないとき、これから位置と向きを求める "
                         "(どの隅が南西かは、壁の並びがいちばん合うものを選ぶ)。1 枚ずつ指定する")
    ap.add_argument("--out-dir", default=None, help="重ねた画像と CSV の書き出し先")
    args = ap.parse_args(argv)

    truth, observed = load_maze(args.truth)
    edges = maze_edges(truth, observed)
    print(f"正解: {args.truth} ({truth.size}x{truth.size}、確定した辺 {len(edges)} 本"
          f"{'' if observed is not None else '、確定した辺の記録なし = 全部確定とみなす'})")
    all_rows = []
    for shot in args.shots:
        img, cam, rec = load_shot(Path(shot), args.downscale, args.calib)
        if args.corners:
            cam = pick_corner_pose(img, cam, args.corners, truth, edges, args.downscale)
        print(f"\n== {rec['image']} ({rec.get('model')}、高さ {rec['height_m']} m / 俯角 "
              f"{rec['pitch_deg']}° / 方位 {rec['azimuth_deg']}° / 位置 {rec['pos']}"
              f"{'' if args.downscale == 1 else f' / 1/{args.downscale} に縮小'})")
        if not args.no_refine:
            if args.blind:
                cam, info = refine_pose(img, cam, blind_targets(truth.size), near_m=1e9,
                                        search_deg=args.search, starts=args.starts,
                                        pos_limit_mm=args.pos_limit,
                                        sample_step_mm=args.step or 12.0)
            else:
                kw = {} if args.step is None else {"sample_step_mm": args.step}
                cam, info = refine_pose(img, cam, edges, near_m=args.near,
                                        search_deg=args.search, starts=args.starts, **kw)
            off = info.get("offsets")
            if off:
                print("  姿勢の当てはめ: 近くの辺 %d 本 / ずれ x %+.0f y %+.0f z %+.0f mm, 方位 %+.2f° "
                      "俯角 %+.2f° 回転 %+.2f° / 壁あり−なしの赤さ %.1f -> %.1f"
                      % (info["near_edges"], *off, info["contrast_before"], info["contrast_after"]))
            else:
                print(f"  姿勢の当てはめ: {info.get('note')}")
        rows = score_edges(img, cam, edges)
        thr = args.threshold if args.threshold is not None else auto_threshold(rows, args.near)
        n_bad = sum((r["score"] >= thr) != r["present"] for r in rows)
        print(f"  しきい値 {thr:.1f}{' (誤りが最少になる値、正解から)' if args.threshold is None else ''}"
              f" / 辺 {len(rows)} 本のうち誤り {n_bad} 本")
        for line in summarize(rows, thr):
            print("  " + line)
        for r in rows:
            r["image"] = rec["image"]
        all_rows += rows
        if args.out_dir:
            out = Path(args.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            stem = Path(rec["image"]).stem + ("" if args.downscale == 1 else f"_d{args.downscale}")
            cv2.imwrite(str(out / f"{stem}_overlay.jpg"), draw_overlay(img, cam, rows, thr))
            with (out / f"{stem}_edges.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
