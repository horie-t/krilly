#!/usr/bin/env python3
"""保存画像で前方の見張り (#188) を再生し、経路上の開いた境目の赤の割合を数える (off-Pi)。

``--frame-log PREFIX`` と ``--frame-log-save N`` で走った記録 (``PREFIX_ticks.csv`` /
``PREFIX_frames.csv`` / ``PREFIX_frames/``) を使う。保存した各フレームについて、撮影
時点 (遅れ 40 ms を引いた tick) の推定姿勢と今の脚から、``AheadWatch`` と同じ規則で
**今の脚が通る境目**を選び、その赤の割合を測る。

- 脚の向き (``axis_k``) は、tick の基準点 (``ref_x_m`` / ``ref_y_m``) が変わるたびに
  「前の基準点 → 今の基準点」の向きとして作る (``CellMotion`` が止まらずに曲がるとき、
  基準点を次の脚の行き先へ移すのと同じ)。だから角の直後も再生できる。
- **完走した動作が通った境目はすべて開いている**ので、ここで 0.5 (しきい値) に届けば
  誤検出。途中で止まった動作は ``PREFIX@動作名|動作名`` で除く。
- 比べる構成 (``--variants``): ``old`` = 旧い機体範囲 (``axis_yaw.CALIBRATED_ROBOT_RECT``)
  ・横ずれで動かさない、``rect`` = 今の機体範囲・横ずれで動かさない (PR #211 の状態)、
  ``lane`` = 今の機体範囲・横ずれに合わせて数える範囲を動かす (今の ``AheadWatch``)、
  ``white`` = ``lane`` に白・黄の壁上面を足す (``--white-tops`` のとき、黒い床専用)。

例:
    python -m scripts.ahead_replay survey/m7/chain4_c survey/m7/paper_v0.50
    python -m scripts.ahead_replay "survey/m7/paper_v0.50_fix@Eへ3->Nへ3->Wへ7->Sへ7" \\
        --csv open.csv --top 10
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import math
import sys

import cv2
import numpy as np

from krilly.app.ahead_watch import AheadWatchConfig
from krilly.perception.ahead import AheadConfig, ahead_profiles, boundary_fraction
from krilly.perception.axis_yaw import CALIBRATED_ROBOT_RECT
from krilly.perception.wall_detect import CALIBRATED_WHITE_YELLOW

#: 構成名 -> (機体範囲の設定, 横ずれで数える範囲を動かすか)
VARIANTS = {
    "old": (AheadConfig(robot_rect=CALIBRATED_ROBOT_RECT), False),
    "rect": (AheadConfig(), False),
    "lane": (AheadConfig(), True),
    "white": (AheadConfig(white=CALIBRATED_WHITE_YELLOW), True),
}
AXIS_NAME = {0: "前", 2: "後", 1: "左", -1: "右"}


def leg_axes(ticks: list[dict], pitch: float) -> list[int | None]:
    """1 動作の tick 列 -> tick ごとの脚の向き (``axis_k``)。基準点が動くたびに脚が変わる。"""
    phi = float(ticks[0]["ref_phi_rad"])
    prev = (round(float(ticks[0]["x_m"]) / pitch) * pitch,
            round(float(ticks[0]["y_m"]) / pitch) * pitch)
    cur = None
    k = None
    out: list[int | None] = []
    for r in ticks:
        ref = (float(r["ref_x_m"]), float(r["ref_y_m"]))
        if cur is None or math.dist(ref, cur) > 1e-6:
            if cur is not None:
                prev = cur
            cur = ref
            dx, dy = cur[0] - prev[0], cur[1] - prev[1]
            if math.hypot(dx, dy) < 1e-6:
                k = None
            else:
                q = round((math.atan2(dy, dx) - phi) / (math.pi / 2)) % 4
                k = {0: 0, 1: 1, 2: 2, 3: -1}[q]
        out.append(k)
    return out


def replay(prefix: str, exclude: set[str], variants: list[str],
           delay_s: float = 0.040) -> list[dict]:
    """1 走行を再生して、(フレーム, 境目) ごとの行を返す。"""
    w = AheadWatchConfig()
    p = w.pitch_m
    ticks = list(csv.DictReader(open(prefix + "_ticks.csv", encoding="utf-8")))
    # 動作 (label が続く区間) ごとに脚の向きを作る
    axes: list[int | None] = [None] * len(ticks)
    start = 0
    for i in range(1, len(ticks) + 1):
        if i == len(ticks) or ticks[i]["label"] != ticks[start]["label"]:
            if "へ" in ticks[start]["label"]:
                axes[start:i] = leg_axes(ticks[start:i], p)
            start = i
    times = [int(r["t_ns"]) for r in ticks]
    run = prefix.rstrip("/").split("/")[-1]
    out = []
    for f in csv.DictReader(open(prefix + "_frames.csv", encoding="utf-8")):
        if not f.get("saved"):
            continue
        i = bisect.bisect_right(times, int(f["sensor_ts_ns"]) - int(delay_s * 1e9)) - 1
        if i < 0 or axes[i] is None or ticks[i]["label"] in exclude:
            continue
        r, k = ticks[i], axes[i]
        x, y = float(r["x_m"]), float(r["y_m"])
        ref = (float(r["ref_x_m"]), float(r["ref_y_m"]))
        ang = float(r["ref_phi_rad"]) + k * math.pi / 2
        ux, uy = math.cos(ang), math.sin(ang)
        along = (x - round(x / p) * p) * ux + (y - round(y / p) * p) * uy
        remaining = (ref[0] - x) * ux + (ref[1] - y) * uy
        lane = -(x - ref[0]) * uy + (y - ref[1]) * ux
        if abs(lane) > w.max_lane_offset_m:
            continue
        last = remaining + p / 2 - w.end_margin_m
        bs = [b for b in ((j + 0.5) * p - along for j in range(3))
              if w.min_distance_m <= b < last]
        if not bs:
            continue
        img = cv2.imread(f"{prefix}_frames/{f['saved']}")
        if img is None:
            continue
        profs = {}
        for name in variants:
            cfg, _ = VARIANTS[name]
            if id(cfg) not in profs:
                profs[id(cfg)] = ahead_profiles(img, config=cfg)
        for b in bs:
            row = {"run": run, "saved": f["saved"], "label": r["label"], "axis_k": k,
                   "b_m": b, "lane_m": lane, "chained": "->" in r["label"]}
            for name in variants:
                cfg, use_lane = VARIANTS[name]
                row[name] = boundary_fraction(profs[id(cfg)], k, b, cfg,
                                              lane_m=lane if use_lane else 0.0)
            out.append(row)
    return out


def summarize(rows: list[dict], variants: list[str], threshold: float) -> str:
    """構成ごと・脚の向きごと (止まらずに曲がる動作 / 1 区間) の分布。"""
    lines = []
    for name in variants:
        lines.append(f"[{name}]")
        for chained in (False, True):
            for k in (0, 2, 1, -1):
                v = np.array([r[name] for r in rows if r[name] is not None
                              and r["chained"] == chained and r["axis_k"] == k])
                if len(v) == 0:
                    continue
                lines.append(
                    f"  {'角あり' if chained else '1 区間'} {AXIS_NAME[k]}: {len(v):5d} 回  "
                    f"中央 {np.median(v):.2f} / 99% {np.percentile(v, 99):.2f} / 最大 {v.max():.2f}"
                    f"  (>=0.2: {(v >= 0.2).sum()}, >={threshold}: {(v >= threshold).sum()})")
        # 脚 (動作の中の後ろ向きなど) ごとの最大
        ev = collections.defaultdict(float)
        for r in rows:
            if r[name] is not None:
                key = (r["run"], r["label"], r["axis_k"])
                ev[key] = max(ev[key], r[name])
        worst = sorted(ev.items(), key=lambda kv: -kv[1])[:3]
        lines.append("  脚ごとの最大の上位: " + ", ".join(
            f"{v:.2f} ({run} {label} {AXIS_NAME[k]})" for (run, label, k), v in worst))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="+", metavar="PREFIX[@動作名|動作名]",
                    help="--frame-log の前置き。@ の後ろは除く動作 (途中で止まった動作)")
    ap.add_argument("--variants", default="old,rect,lane",
                    help="比べる構成 (old / rect / lane / white をカンマ区切り、既定 old,rect,lane)")
    ap.add_argument("--csv", default=None, help="(フレーム, 境目) ごとの行を書き出す")
    ap.add_argument("--top", type=int, default=0, help="最後の構成で値の高い行をこれだけ出す")
    args = ap.parse_args(argv)
    variants = [v for v in args.variants.split(",") if v]
    for v in variants:
        if v not in VARIANTS:
            ap.error(f"未知の構成 {v!r} (使えるのは {'/'.join(VARIANTS)})")
    rows: list[dict] = []
    for arg in args.runs:
        prefix, _, ex = arg.partition("@")
        rows += replay(prefix, set(ex.split("|")) if ex else set(), variants)
    print(f"{len(args.runs)} 走行 / (フレーム, 境目) {len(rows)} 個 "
          "(完走した動作の境目は開いている。見張りで止めた動作の境目は壁のことがある)")
    print(summarize(rows, variants, AheadWatchConfig().threshold))
    if args.top:
        name = variants[-1]
        for r in sorted((r for r in rows if r[name] is not None), key=lambda r: -r[name])[:args.top]:
            print(f"  {r[name]:.2f}  {r['run']} {r['saved']} {r['label']} {AXIS_NAME[r['axis_k']]} "
                  f"境目 {r['b_m'] * 1000:.0f} mm 先 / 横 {r['lane_m'] * 1000:+.0f} mm  "
                  + " ".join(f"{v}={'-' if r[v] is None else f'{r[v]:.2f}'}" for v in variants))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["run"])
            wr.writeheader()
            wr.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
