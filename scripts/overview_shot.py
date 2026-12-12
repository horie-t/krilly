#!/usr/bin/env python3
"""俯瞰の撮影実験 (#192): 三脚のカメラで迷路を全画素で撮り、撮影条件と一緒に残す (Pi で)。

Enter を押すたびに 1 枚撮る。条件 (高さ・俯角・方位・置いた位置など) はコマンドで変え、
次に変えるまで引き継ぐ。1 枚ごとに ``PREFIX_NNN.png`` (可逆) と ``PREFIX_NNN.json``
(条件 + カメラのメタデータ) を書き、``PREFIX_index.csv`` に 1 行足す。

条件の決め方 (解析 ``scripts.overview_report`` がこの値を初期値に使う):

- ``h`` 高さ [m]: **床からレンズまで**
- ``p`` 俯角 [°]: 水平から下向きを + (真下が 90)
- ``a`` 方位 [°]: 迷路の東 (+x) から反時計回り (北が 90)。スタートの隅から対角を向くなら 45。
  **大きくすると左へ向く**: 45 から右へ 20° 回せば 25、左へ 20° 回せば 65
- ``pos`` 置いた位置 [セル]: 迷路の座標 (セル (i, j) の中央が (i, j))。南西の外の角は (-0.5, -0.5)

コマンド::

    (Enter)          撮る
    h 0.6            高さ                     p 20       俯角
    a 45             方位                     pos -0.6,-0.6   置いた位置
    ev -1            露出の補正 (段)          lens 0.5   焦点を固定 (ディオプトリ、0.5 = 2 m)
    af               1 回だけオートフォーカス  floor black / wood   床
    note 文字列       メモ                     show       今の条件
    q                終わり

例:
    python -m scripts.overview_shot --out survey/overview/home8 --camera 1 --floor black
    python -m scripts.overview_shot --out survey/overview/t1 --height 0.38 --pitch 15 \\
        --azimuth 45 --pos=-0.6,-0.6 --once        # 1 枚だけ撮って終わる (ssh から)。
                                                   # 負の位置は = でつなぐ (--pos -0.6,-0.6 はエラー)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from krilly.logging_config import get_logger, setup_logging

log = get_logger("krilly.overview_shot")

FIELDS = ("height_m", "pitch_deg", "azimuth_deg", "pos", "ev", "lens_dioptre", "floor", "note")


def parse_command(line: str, settings: dict) -> str:
    """1 行のコマンドを解釈して ``settings`` を変える。戻り値は動作
    ("shoot" / "quit" / "show" / "af" / "set" / "error: …")。"""
    line = line.strip()
    if not line:
        return "shoot"
    key, _, value = line.partition(" ")
    value = value.strip()
    try:
        if key == "q":
            return "quit"
        if key == "show":
            return "show"
        if key == "af":
            return "af"
        if key == "h":
            settings["height_m"] = float(value)
        elif key == "p":
            settings["pitch_deg"] = float(value)
        elif key == "a":
            settings["azimuth_deg"] = float(value)
        elif key == "pos":
            x, y = (float(v) for v in value.split(","))
            settings["pos"] = (x, y)
        elif key == "ev":
            settings["ev"] = float(value)
        elif key == "lens":
            settings["lens_dioptre"] = float(value)
        elif key == "floor":
            settings["floor"] = value
        elif key == "note":
            settings["note"] = value
        else:
            return f"error: 知らないコマンド {key!r}"
    except ValueError:
        return f"error: 値が読めない {line!r}"
    return "set"


def describe(settings: dict) -> str:
    pos = settings.get("pos")
    return ("高さ {h} m / 俯角 {p}° / 方位 {a}° / 位置 {pos} / EV {ev} / 焦点 {lens} D / 床 {floor}"
            " / メモ {note}").format(
        h=settings.get("height_m"), p=settings.get("pitch_deg"), a=settings.get("azimuth_deg"),
        pos="-" if pos is None else f"({pos[0]:+.2f}, {pos[1]:+.2f})",
        ev=settings.get("ev"), lens=settings.get("lens_dioptre"),
        floor=settings.get("floor"), note=settings.get("note") or "-")


def _jsonable(meta: dict) -> dict:
    out = {}
    for k, v in meta.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif isinstance(v, (list, tuple)):
            out[k] = [x if isinstance(x, (int, float, str, bool)) else str(x) for x in v]
        else:
            out[k] = str(v)
    return out


def save_shot(prefix: Path, index: int, shot, settings: dict, camera_num: int) -> Path:
    """画像 (PNG) と条件 (JSON) を書き、索引 (CSV) に 1 行足す。画像のパスを返す。"""
    import cv2

    prefix.parent.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix.name}_{index:03d}"
    img = prefix.parent / f"{stem}.png"
    cv2.imwrite(str(img), shot.bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    record = {
        "image": img.name,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "camera_num": camera_num,
        "model": shot.model,
        "size": [int(shot.bgr.shape[1]), int(shot.bgr.shape[0])],
        **{k: settings.get(k) for k in FIELDS},
        "metadata": _jsonable(shot.metadata),
    }
    (prefix.parent / f"{stem}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    index_path = prefix.parent / f"{prefix.name}_index.csv"
    new = not index_path.exists()
    with index_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["image", "time", "model", *FIELDS, "exposure_ms", "gain", "lens_pos"])
        m = shot.metadata
        pos = settings.get("pos")
        w.writerow([img.name, record["time"], shot.model,
                    *[(f"{pos[0]},{pos[1]}" if k == "pos" and pos else settings.get(k))
                      for k in FIELDS],
                    "" if m.get("ExposureTime") is None else f"{m['ExposureTime'] / 1000:.2f}",
                    m.get("AnalogueGain", ""), m.get("LensPosition", "")])
    return img


def next_index(prefix: Path) -> int:
    """同じ前置きで撮った画像があれば、その続きの番号 (上書きしない)。"""
    nums = [int(p.stem.rsplit("_", 1)[1]) for p in prefix.parent.glob(f"{prefix.name}_[0-9][0-9][0-9].png")]
    return max(nums) + 1 if nums else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, metavar="PREFIX",
                    help="保存先の前置き (例 survey/overview/home8 -> home8_000.png …)")
    ap.add_argument("--camera", type=int, default=0, help="カメラの番号 (Pi 5 の 2 つ目の端子は 1)")
    ap.add_argument("--height", type=float, default=None, help="床からレンズまで [m]")
    ap.add_argument("--pitch", type=float, default=None, help="俯角 [°] (水平から下向きが +)")
    ap.add_argument("--azimuth", type=float, default=None, help="方位 [°] (迷路の東から反時計回り)")
    ap.add_argument("--pos", default=None,
                    help="置いた位置 x,y [セル]。負の値は = でつなぐこと (--pos=-8,-8)。"
                         "空白で区切ると argparse が -8,-8 をオプションと取り違える")
    ap.add_argument("--ev", type=float, default=0.0, help="露出の補正 [段]")
    ap.add_argument("--lens", type=float, default=0.5,
                    help="焦点を固定 [ディオプトリ] (既定 0.5 = 2 m。0 = 無限遠)")
    ap.add_argument("--af", action="store_true", help="始めに 1 回だけオートフォーカスする")
    ap.add_argument("--floor", default="", help="床 (black / wood など)")
    ap.add_argument("--note", default="", help="メモ")
    ap.add_argument("--once", action="store_true", help="1 枚だけ撮って終わる")
    args = ap.parse_args(argv)
    setup_logging()

    settings = {
        "height_m": args.height, "pitch_deg": args.pitch, "azimuth_deg": args.azimuth,
        "pos": None if args.pos is None else tuple(float(v) for v in args.pos.split(",")),
        "ev": args.ev, "lens_dioptre": args.lens, "floor": args.floor, "note": args.note,
    }
    prefix = Path(args.out)
    from krilly.hal.still_camera import StillCamera, describe_metadata

    with StillCamera(camera_num=args.camera, lens_dioptre=None if args.af else args.lens,
                     autofocus=args.af, exposure_value=args.ev) as cam:
        log.info("カメラ %d: %s (%s)", args.camera, cam.model or "型番不明",
                 "標準 66°" if cam.model == "imx708" else
                 "Wide 102°" if cam.model == "imx708_wide" else "?")
        if args.af:
            settings["lens_dioptre"] = cam.lens_dioptre
        index = next_index(prefix)
        applied = {"ev": settings["ev"], "lens_dioptre": settings["lens_dioptre"]}
        while True:
            if args.once:
                action = "shoot"
            else:
                try:
                    line = input(f"[{index:03d}] Enter で撮影 (q で終わり) > ")
                except EOFError:
                    break
                action = parse_command(line, settings)
            if action == "quit":
                break
            if action == "show":
                log.info("%s", describe(settings))
                continue
            if action.startswith("error"):
                log.warning("%s", action)
                continue
            if action == "af":
                pos = cam.autofocus_once()
                settings["lens_dioptre"] = cam.lens_dioptre
                log.info("オートフォーカス: %s D", pos)
                continue
            if settings["ev"] != applied["ev"]:
                cam.set_ev(settings["ev"])
                applied["ev"] = settings["ev"]
            if settings["lens_dioptre"] != applied["lens_dioptre"] and settings["lens_dioptre"] is not None:
                cam.set_lens(settings["lens_dioptre"])
                applied["lens_dioptre"] = settings["lens_dioptre"]
            if action == "set":
                log.info("%s", describe(settings))
                continue
            shot = cam.capture()
            path = save_shot(prefix, index, shot, settings, args.camera)
            log.info("撮った: %s / %s / %s", path, describe(settings),
                     describe_metadata(shot.metadata))
            index += 1
            if args.once:
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
