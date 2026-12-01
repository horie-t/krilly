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
    maze_edges,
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
    """近くの辺から決める: 壁ありの下から 5% と壁なしの最大の真ん中。"""
    near = [r for r in rows if r["dist_m"] <= near_m]
    pres = [r["score"] for r in near if r["present"]]
    absn = [r["score"] for r in near if not r["present"]]
    if not pres:
        return 20.0
    lo = float(np.percentile(pres, 5))
    hi = max(absn) if absn else 0.0
    return 0.5 * (lo + hi)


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
                    help="壁ありとみなす赤さ (既定: 近くの辺から決める)")
    ap.add_argument("--downscale", type=float, default=1.0,
                    help="画像をこの分の 1 に縮めて解析する (標準の画像で Wide を再現するなら 1.8)")
    ap.add_argument("--calib", default=None, help="カメラの較正 (K, dist を持つ .npz)")
    ap.add_argument("--no-refine", action="store_true", help="姿勢を合わせない (記録の値のまま)")
    ap.add_argument("--out-dir", default=None, help="重ねた画像と CSV の書き出し先")
    args = ap.parse_args(argv)

    truth, observed = load_maze(args.truth)
    edges = maze_edges(truth, observed)
    print(f"正解: {args.truth} ({truth.size}x{truth.size}、確定した辺 {len(edges)} 本"
          f"{'' if observed is not None else '、確定した辺の記録なし = 全部確定とみなす'})")
    all_rows = []
    for shot in args.shots:
        img, cam, rec = load_shot(Path(shot), args.downscale, args.calib)
        print(f"\n== {rec['image']} ({rec.get('model')}、高さ {rec['height_m']} m / 俯角 "
              f"{rec['pitch_deg']}° / 方位 {rec['azimuth_deg']}° / 位置 {rec['pos']}"
              f"{'' if args.downscale == 1 else f' / 1/{args.downscale} に縮小'})")
        if not args.no_refine:
            cam, info = refine_pose(img, cam, edges, near_m=args.near)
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
        print(f"  しきい値 {thr:.1f} / 辺 {len(rows)} 本のうち誤り {n_bad} 本")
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
