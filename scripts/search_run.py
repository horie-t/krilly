#!/usr/bin/env python3
"""flood-fill 探索ランの実機スクリプト (issue #18).

スタートセルからゴールまで、**1 セル進むごとにカメラで壁を判定 → flood-fill を
塗り直す**探索ランを実行する。未探索セルは「壁なし=通れる」と楽観視されるので、
ゴールへ向かう過程で必要なセルだけを自然に開拓する。

1 ステップ:
    カメラ1枚 -> WallDetector で機体相対の壁 -> Explorer.observe で迷路へ反映
    -> flood-fill -> 次の方角 -> CellMotion で 90°ターン + 1セル前進

例:
    python -m scripts.search_run --size 3            # 3x3 の練習迷路 (ゴール=中央)
    python -m scripts.search_run                     # 16x16 (config/maze.yaml)
    python -m scripts.search_run --size 3 --verbose   # 毎ステップ ASCII 迷路を表示
    python -m scripts.search_run --dry-run --size 3   # 走らせず壁判定だけ確認

前提: **スタートセルの中心に、迷路の北を向いて置く** (迷路グリッドは 東=+x/北=+y、
スタート (0,0)、ゴールは中央 2x2 / 奇数サイズなら中央 1 セル)。
配線: L6470×3 デイジーチェーン + BNO055 (I2C 0x28) + Pi カメラ。
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time
from pathlib import Path

from krilly.config import load_maze_config
from krilly.app.exit_codes import EXIT_ABORTED, run_reporting_spi_lost
from krilly.app.snapshot import save_snapshot
from krilly.app.motion_fusion import add_fusion_args, motion_fusion_from_args
from krilly.app.blocked import plan_approach
from krilly.hal.camera import add_camera_args, camera_kwargs
from krilly.hal.gyro_sampler import GyroSampler
from krilly.hal.imu import Bno055Imu
from krilly.hal.l6470 import SpiLost
from krilly.hal.l6470_chain import L6470Chain
from krilly.kinematics.kiwi import KiwiKinematics
from krilly.localization.estimator import DeadReckoning
from krilly.logging_config import get_logger, setup_logging
from krilly.motion.cell_motion import CellMotion
from krilly.localization.grid import (
    MAX_HEADING_CORRECTION_RAD,
    MAX_HEADING_CORRECTION_RUNNING_RAD,
    apply_axis_heading,
    apply_cell_offset,
)
from krilly.motion.emergency_stop import emergency_stop
from krilly.motion.watch import DEFAULT_IN_MOTION_DEG, RotationWatch, motion_timeout_s
from krilly.motion.tuning import (
    add_tuning_args,
    build_tuning,
    check_limits,
    describe_faults,
    raise_if_spi_lost,
)
from krilly.motion.velocity_driver import VelocityDriver
from krilly.perception.axis_yaw import axis_yaw, calibrated_axis_yaw_config
from krilly.perception.cell_pose import cell_offset
from krilly.perception.survey import FrameRecord, label_run, write_rows
from krilly.perception.wall_detect import (
    BODY_DIRS,
    WHITE_YELLOW,
    body_edge_for,
    WallDetector,
    add_wall_args,
    calibrated_config,
    seed_start_enabled,
    path_block_threshold,
    path_check_slots,
)
from krilly.solver.maze import Direction, Maze
from krilly.solver.maze_file import save_maze
from krilly.strategy.explorer import (
    Explorer,
    Step,
    Unreachable,
    cell_center,
    heading_rad,
    quarter_turns,
)
from krilly.strategy.shortest_path import (
    DEFAULT_COST,
    LEGACY_COST,
    MoveCost,
    describe_legs,
    path_cost,
    path_to_legs,
    shortest_path,
    turns_in,
)

log = get_logger("krilly.search_run")


def _src(reading) -> str:
    """白/黄で拾った読みに付ける印 (#125)。赤なら空。"""
    return "w" if getattr(reading, "source", None) == WHITE_YELLOW else ""

TURN_LABEL = {0: "直進", 1: "左90°", -1: "右90°", 2: "180°"}


def turn_label(turn: int) -> str:
    return TURN_LABEL.get(turn, f"{turn * 90}°")


def build_parser() -> argparse.ArgumentParser:
    """コマンドライン引数の定義。**``main`` と分けてある**のはテストから触るため
    (``tests/test_run_scripts.py`` が「main が読む名前が実在するか」を突き合わせる)。"""
    p = argparse.ArgumentParser(description="flood-fill 探索ラン")
    p.add_argument("--devices", type=int, default=3, help="連結台数")
    p.add_argument("--bus", type=int, default=0, help="SPI バス (既定 0)")
    p.add_argument("--device", type=int, default=0, help="SPI デバイス/CE (既定 0)")
    p.add_argument("--size", type=int, default=None,
                   help="迷路サイズ (既定 maze.yaml の grid_size=16)")
    p.add_argument("--goal", default=None, metavar="X,Y[,X1,Y1]",
                   help="ゴールのセル (既定は中央)。3x3 でゴールを隅に置くときなど (#125)")
    add_tuning_args(p)
    p.add_argument("--dt", type=float, default=0.02, help="制御周期 [s]")
    p.add_argument("--pause", type=float, default=0.4, help="動作の前後で止まる秒数")
    p.add_argument("--max-steps", type=int, default=200, help="打ち切りステップ数")
    p.add_argument("--timeout", type=float, default=10.0, help="1動作の上限秒数")
    p.add_argument("--no-imu", action="store_true", help="ジャイロ融合せずオドメトリのみ")
    p.add_argument("--gyro-sign", type=float, default=1.0, help="ジャイロz符号 (+1/-1)")
    p.add_argument("--gyro-sample", type=float, default=0.005, metavar="秒",
                   help="ジャイロを別スレッドでこの間隔 [s] で連続サンプルし、1 tick 分を"
                        "積分して使う (#81)。0 で従来どおり tick ごとに 1 回だけ読む "
                        "(実測: 点サンプルは 1.32° 化け、連続積分はカメラと 0.009°)")
    p.add_argument("--gyro-scale", type=float, default=None,
                   help="ジャイロzスケール補正 (既定 robot.yaml の gyro_scale_z)")
    p.add_argument("--dry-run", action="store_true",
                   help="走行せず、その場の壁判定と次の1手だけを表示する")
    p.add_argument("--verbose", action="store_true", help="毎ステップ ASCII 迷路を表示")
    p.add_argument("--no-correct", action="store_true",
                   help="カメラによるセル内位置の絶対補正を無効にする (#54)")
    p.add_argument("--correct-weight", type=float, default=1.0,
                   help="位置補正の引き込み率 0..1 (既定 1.0 = 測定値をそのまま採用)")
    p.add_argument("--turn-in-place", action="store_true",
                   help="機体を旋回させて走る従来モード (既定は旋回レス走行 #76)")
    p.add_argument("--max-heading-residual", type=float, default=2.5,
                   help="平行移動で許す方位残差 [deg]。超えたら接触とみなして中止する")
    p.add_argument("--max-heading-in-motion", type=float, default=DEFAULT_IN_MOTION_DEG,
                   help="動作の**最中**に許す指令外の回転 [deg] (#153)。3 tick 続けて超えたら"
                        "その場で止める。終わった後の --max-heading-residual より広い: 正常でも"
                        "コーナーの最中に 2.2° まで振れる (8x8 実測)")
    p.add_argument("--no-front-check", action="store_true",
                   help="前進直前の前方壁チェックを無効にする (既定は有効)")
    p.add_argument("--max-replans", type=int, default=2, metavar="回",
                   help="--ahead-check が走行中に境目の壁を見て止めたあと、その手前のセルで止まって"
                        "読み直し、そこから探索を続ける回数の上限 (#188、既定 2)。"
                        "0 = 走行をやめる (従来)")
    p.add_argument("--no-neighbors", action="store_true",
                   help="左右の隣セルを読まない (#89 を切る。1 セルずつ止まって進む)")
    p.add_argument("--pass-cells", type=int, default=None,
                   help="止まらずに続けて通過してよいセル数の上限 (既定 2、隣を読まないなら 1)")
    p.add_argument("--save-frames", default=None,
                   help="判定フレームの保存先プレフィクス。同時に "
                        "<プレフィクス>_labels.csv へ辺ごとの赤割合と正解ラベルを"
                        "残す (#78。ラベルは走行後に確定した地図から貼る)")
    p.add_argument("--truth-maze", default=None, metavar="FILE",
                   help="正解ラベルに使う既知形状の迷路 (既定: 走行後に確定した地図)")
    p.add_argument("--explore-all", action="store_true",
                   help="全面探索 (#217): ゴールではなく、届くセルの壁をすべて観測するまで走る。"
                        "16x16 で停止 200 回前後 (5 分程度) かかる")
    p.add_argument("--save-maze", default=None, metavar="FILE",
                   help="終わったとき (途中で止めても) 確定した迷路を FILE に ASCII で、"
                        "確定した辺を FILE.json に書く (#217、俯瞰カメラの正解 #192)")
    add_camera_args(p)
    add_wall_args(p)
    add_fusion_args(p)
    return p


def main() -> int:
    return run_reporting_spi_lost(_main, log)


def _main() -> int | None:
    args = build_parser().parse_args()

    setup_logging()
    kin = KiwiKinematics()
    tuning = build_tuning(args)
    maze_cfg = load_maze_config()
    maze = Maze(args.size) if args.size else Maze.from_config(maze_cfg)
    maze.set_outer_walls()
    maze.set_goal_arg(args.goal)
    explorer = Explorer(maze, holonomic=not args.turn_in_place, explore_all=args.explore_all)
    if args.explore_all:
        if args.max_steps == build_parser().get_default("max_steps"):
            args.max_steps = 1000          # 16x16 の全面探索は 200 回では足りない
        log.info("全面探索 (#217): 届くセルの壁をすべて観測するまで走る (上限 %d 回)",
                 args.max_steps)
    heading_anchored = [False]   # 方位補正が 1 回でも通ったか (以降はガードを狭める、#152)
    blocked_alarm: list = [None]  # 前方の見張りで止めた警報 (#188)
    replanned_at: list = [None]   # 止めた後に読み直したセル (探索はそこから続ける、#188)
    replans = [0]
    neighbors = not args.no_neighbors
    detector = WallDetector(calibrated_config(neighbors=neighbors,
                                              white_tops=args.white_tops))
    if args.white_tops:
        log.info("白/黄の壁上面も読む (#125、黒い床専用)")
    if seed_start_enabled(args):
        seeded = explorer.seed_start()
        log.info("始点の壁を規定から書き込んだ: %s (#126、--no-seed-start で無効)",
                 "".join(d.name for d in seeded))
    # 隣を読めるときだけ「進行先が既知なら通過」が効く (既知でなければ結局止まる)。
    pass_cells = args.pass_cells if args.pass_cells else (2 if neighbors else 1)
    yaw_cfg = calibrated_axis_yaw_config()
    gyro_scale = args.gyro_scale if args.gyro_scale is not None else kin.cfg.gyro_scale_z
    # 撮ったフレームの記録 (#78)。ラベルは走行後にまとめて貼るので、ここでは
    # 「どのセルで何が測れたか」だけ溜める。
    survey: list[FrameRecord] = []
    truth = (Maze.from_ascii(Path(args.truth_maze).read_text(encoding="utf-8"))
             if args.truth_maze else None)
    if truth is not None and truth.size != maze.size:
        # サイズが違えばセル座標の意味が変わる。ラベルが 1 セルずつずれた校正データは
        # 無いより悪い (誤判定を数え間違える)。走る前に止める。
        log.error("--truth-maze は %dx%d だが走るのは %dx%d。中止。",
                  truth.size, truth.size, maze.size, maze.size)
        return
    if args.save_frames:
        Path(args.save_frames).parent.mkdir(parents=True, exist_ok=True)

    log.info("迷路 %dx%d / ゴール %s / スタート %s 北向き / %s",
             maze.size, maze.size, maze.goal_cells(), maze.start,
             "旋回して走る (従来モード)" if args.turn_in_place
             else "旋回せず平行移動する (#76)")
    log.info("観測: 自セルの 4 壁%s / 1 動作で最大 %d セル",
             " + 左右の隣セル (#89)" if neighbors else "", pass_cells)
    log.info("チューニング: %s", tuning.describe())
    for warning in check_limits(tuning, kin):
        log.warning("%s", warning)

    with contextlib.ExitStack() as stack:
        from krilly.hal.camera import Camera   # 遅延 import (実機専用の依存)

        camera = stack.enter_context(Camera(**camera_kwargs(args)))
        chain = imu = None
        bias_z = 0.0
        if not args.dry_run:
            chain = stack.enter_context(
                L6470Chain(num_devices=args.devices, bus=args.bus, device=args.device)
            )
            stack.enter_context(
                emergency_stop(chain, on_stop=lambda sig: log.warning(
                    "シグナル %s を受信。モーターを解放した。", sig))
            )
            statuses = chain.configure_all(tuning.profile)
            if any(s in (0x0000, 0xFFFF) for s in statuses):
                log.error("SPI 応答異常 (STATUS=%s)。配線/電源を確認。中止。",
                          [f"0x{s:04X}" for s in statuses])
                return EXIT_ABORTED
            log.info("停止は Ctrl-C (ESC は効かない)。"
                     "強制終了して回り続けたら python -m scripts.motor_stop")
            if not args.no_imu:
                imu = stack.enter_context(Bno055Imu())
                imu.begin()
                log.info("静止のままジャイロバイアス計測中…")
                bias_z = imu.measure_gyro_bias()[2]
                log.info("ジャイロバイアス z=%.3f deg/s / スケール %.4f", bias_z, gyro_scale)

        # スタートセル中心・北向きを初期姿勢にする (基準姿勢も同じ = 理想格子の原点)
        est = DeadReckoning(kin, x=0.0, y=0.0, phi=heading_rad(Direction.N))
        motion = None
        if chain is not None:
            motion = CellMotion(
                VelocityDriver(chain, kin, limits=tuning.limits),
                est,
                config=tuning.motion,
                maze=maze_cfg,
            )
        # #187: 動作の最中もカメラを撮り続けて横ずれを融合する (--fuse のときだけ)。
        # カメラのスレッドは動作の間だけ回し、止まったら止めてから今までどおり撮る。
        fuser = (motion_fusion_from_args(args, camera, detector, est,
                                         kin.cfg.camera_yaw_offset_deg, yaw_cfg)
                 if motion is not None else None)      # --dry-run では動かないので要らない
        if fuser is not None:
            stack.enter_context(fuser)

        if motion is not None:
            # 最初の駆動指令でロータが谷へスナップし車体が最大 0.5° 跳ねる。
            # カメラで壁・位置を測る前に済ませておく (VelocityDriver.energize 参照)。
            motion.driver.energize()
            time.sleep(0.3)

        # #81: BNO055 は NDOF モードで 100Hz 出力しているのに、制御ループは 20ms に
        # 1 回しか読んでいなかった = **チップが出すサンプルの半分を捨てていた**。
        # 1 tick の中で角速度は中央値 5.4°/s・最大 35°/s も振れているので、点サンプルは
        # どこを引くかの賭けになる。実測では同じ走行で 1.32° 化け、連続積分はカメラと
        # 0.009° まで一致した。**方位保持はジャイロで閉じている**ので、この誤差は
        # 補正されないまま横流れになっていた (#81 の「見えない回転」の正体)。
        sampler = None
        if imu is not None and args.gyro_sample > 0.0:
            sampler = stack.enter_context(GyroSampler(
                imu, bias_dps=bias_z, scale=gyro_scale, sign=args.gyro_sign,
                interval_s=args.gyro_sample))
            log.info("ジャイロを %.0fms 間隔で連続サンプルする (#81)",
                     args.gyro_sample * 1000)

        def gyro_rate() -> float | None:
            if imu is None:
                return None
            if sampler is None:
                return math.radians(imu.gyro[2] - bias_z) * args.gyro_sign * gyro_scale
            if sampler.error is not None:
                # 落ちたまま 0 を返し続けると「回っていない」と誤解して走り続ける
                log.error("ジャイロのサンプリングが停止した (%s)。走行を続けると"
                          "方位が黙ってずれる。", sampler.error)
                raise SystemExit(1)
            return sampler.take().rate_rad_s

        def drain_gyro() -> None:
            """溜まっている積分を捨てる (#81)。

            カメラを見ている間も積分は進む。次の 1 回が数秒ぶんの平均になると、
            それを 20ms の tick に掛けたときに回転量が薄まるので、動作を始める
            前に区切り直す。
            """
            if sampler is not None:
                sampler.take()

        watch = RotationWatch(math.radians(args.max_heading_in_motion))

        def snapshot(reason: str) -> None:
            """止まった状態を 1 枚残す (#153)。止める処理が済んでから呼ぶこと。"""
            if args.dry_run:
                return
            try:
                path = save_snapshot(camera.capture(), reason)
            except Exception as e:      # カメラの不調で停止処理を止めない
                log.warning("  停止時の画像を撮れなかった: %s", e)
                return
            if path is not None:
                log.warning("  停止時の画像: %s", path)

        def run_primitive(label: str, cells: int = 0) -> str | None:
            """1 動作を完了 (または timeout) まで回す。update は純計算なので寝るのはここ。

            平行移動の途中で指令外の回転が上限を超え続けたら、その場で止めて
            ``"contact"`` を返す (#153)。時間切れは ``"timeout"``、正常なら None。
            ``cells`` を渡すと制限時間をセル数から決める (0 なら ``--timeout``)。
            """
            drain_gyro()
            watch.reset()
            stopped = None
            if fuser is not None:
                fuser.begin(label)
            timeout = min(args.timeout, motion_timeout_s(cells)) if cells else args.timeout
            t0 = last = time.monotonic()
            while True:
                time.sleep(args.dt)
                now = time.monotonic()
                dt = now - last
                last = now
                fused = fuser.before_update(motion) if fuser is not None else None
                if fuser is not None and fuser.ahead_stop is not None:
                    a = fuser.ahead_stop
                    log.error("%s: 今の脚が通る境目に壁が見える (%.0f mm 先、赤の割合 %.2f)。"
                              "推定のずれか地図の誤り、止める (#188)",
                              label, a.distance_m * 1000, a.fraction)
                    motion.abort()
                    blocked_alarm[0] = a
                    stopped = "blocked"
                    break
                rate = gyro_rate()
                done = motion.update(dt, gyro_rate=rate)
                if fuser is not None:
                    fuser.after_update(dt, motion, rate, fused)
                if done:
                    break
                if (not args.turn_in_place and motion.translating
                        and watch.update(motion.heading_error)):
                    log.error("%s: 動作の途中で指令外の回転 %.2f° (上限 %.2f°)。接触の疑い、"
                              "その場で止める (#153)",
                              label, math.degrees(motion.heading_error),
                              args.max_heading_in_motion)
                    motion.abort()
                    stopped = "contact"
                    break
                if now - t0 > timeout:
                    log.warning("%s: %.1fs で終わらず打ち切り (残量 %.4f)",
                                label, timeout, motion.remaining)
                    motion.abort()
                    stopped = "timeout"
                    break
            fused_note = ""
            if fuser is not None:
                # 止まった状態で撮る前に、カメラのスレッドを止める
                fused_note = " / " + fuser.end().describe()
            statuses = chain.get_status_all()
            # 応答なしはフォールトではなく通信断。続けても指令が届かない (#148)
            try:
                raise_if_spi_lost(chain, statuses, label)
            except SpiLost:
                snapshot("spi_lost")
                raise
            faults = describe_faults(statuses, ignore=("UVLO",))
            if faults:
                log.warning("  %s: L6470 フォールト %s (トルク不足の疑い)", label, faults)
            along, cross, dphi = motion.residual()
            log.info("  %s 完了 %.2fs 残差 前後=%+.4fm 左右=%+.4fm 方位=%+.2f° (動作中の最大 %.2f°)%s",
                     label, time.monotonic() - t0, along, cross, math.degrees(dphi),
                     math.degrees(watch.peak_rad),
                     ("" if motion.retries == 0 else " / やり直し %d 回 (判定時の残量 %+.4f)"
                      % (motion.retries, motion.retry_remaining)) + fused_note)
            return stopped

        def coast(seconds: float) -> None:
            """停止指令のまま update を回して減速しきる (推定も継続)。"""
            drain_gyro()
            last = time.monotonic()
            deadline = last + seconds
            while time.monotonic() < deadline:
                time.sleep(args.dt)
                now = time.monotonic(); dt = now - last; last = now
                motion.update(dt, gyro_rate=gyro_rate())

        def observe_here() -> None:
            """カメラ1枚から壁を判定して迷路へ反映し、セル内位置も補正する (#54)。"""
            frame = camera.capture()
            measured = detector.measure(frame)
            walls_body = {d: measured[d][0] >= detector.cfg.threshold_for(d) for d in BODY_DIRS}
            walls_nb = detector.neighbor_walls(measured) if neighbors else None
            walls_maze = explorer.observe(walls_body, walls_nb)
            saved = None
            if args.save_frames:
                import cv2

                saved = f"{Path(args.save_frames).name}_{explorer.steps:03d}.png"
                cv2.imwrite(f"{args.save_frames}_{explorer.steps:03d}.png", frame)
            # 末尾の w = 白/黄の上面で読んだ帯 (#125。位置補正には使わない)
            log.info("  壁 赤割合 %s -> 迷路 %s",
                     {d: f"{measured[d][0]:.2f}{_src(measured[d])}" for d in BODY_DIRS},
                     {d.name: p for d, p in sorted(walls_maze.items())})
            if walls_nb is not None:
                # 隣セルは 3 値 (壁 / 壁なし / 未確定)。未確定の辺は辞書に入らないので、
                # 4 辺そろわなかった側はそのまま「既知セル」にならず、通過対象から外れる。
                log.info("  隣セル 赤割合 %s -> %s",
                         {k: f"{v[0]:.2f}{_src(v)}" for k, v in measured.items()
                          if k not in BODY_DIRS},
                         {side: {e: w for e, w in sorted(walls.items())}
                          for side, walls in sorted(walls_nb.items())})
            # 迷路軸に対する方位を測って絶対補正する。ジャイロの基準は「走行開始時の
            # 機体の向き」なので、放置すると走行のたびに迷路軸から傾いていく。
            if not args.no_correct:
                yaw = axis_yaw(frame, yaw_cfg)
                if yaw is not None:
                    before = est.phi
                    log.debug("  軸角の根拠: 線分 %d 本 / 総長 %.0fpx",
                              yaw.segments, yaw.total_length_px)
                    # 走り出しの 1 回目は置き方の傾きを吸収するので広く、以降は推定方位
                    # (ジャイロ) との差で狭く判定する (#152)
                    limit = (MAX_HEADING_CORRECTION_RUNNING_RAD if heading_anchored[0]
                             else MAX_HEADING_CORRECTION_RAD)
                    if apply_axis_heading(est, yaw.angle_rad, weight=args.correct_weight,
                                          max_error=limit,
                                          camera_offset_rad=math.radians(kin.cfg.camera_yaw_offset_deg)):
                        heading_anchored[0] = True
                        log.info("  方位補正: 軸から %+.2f° -> φ %+.2f°",
                                 yaw.angle_deg, math.degrees(est.phi - before))
                    else:
                        log.warning("  方位補正: 軸から %+.2f° は推定方位から %.0f° を超えて離れる"
                                    "ので棄却 (線分 %d 本 / 総長 %.0fpx / 軸外で捨てた %.0fpx)。"
                                    "誤測定の疑い。",
                                    yaw.angle_deg, math.degrees(limit), yaw.segments,
                                    yaw.total_length_px, yaw.rejected_length_px)
            # 帯のずれからセル内の位置ずれを測り、推定位置を絶対補正する
            off = cell_offset(frame, detector, measured=measured)
            if saved:
                survey.append(FrameRecord(
                    saved, explorer.cell, explorer.facing, measured,
                    None if off.forward_m is None else off.forward_m * 1e3,
                    None if off.left_m is None else off.left_m * 1e3))
            if off.saturated:
                # フレーム端で頭打ちになった辺は「中央寄り」の嘘を返す (#21)
                log.info("  位置補正: %s は帯がフレーム端で飽和したので不採用",
                         "/".join(off.saturated))
            if not off.measured:
                log.info("  位置補正: 壁が無く測定不能")
                return

            def mm(value):
                return "-" if value is None else f"{value * 1000:+.1f}mm"

            center = cell_center(explorer.cell, maze_cfg.cell_pitch_m)
            before = est.pose[:2]
            applied = (
                not args.no_correct
                and motion is not None
                and apply_cell_offset(est, center, off.forward_m, off.left_m,
                                      weight=args.correct_weight)
            )
            log.info("  位置ずれ 実測 前後=%s 左右=%s (壁 %d/%d 枚) -> %s",
                     mm(off.forward_m), mm(off.left_m), off.walls_y, off.walls_x,
                     f"補正 X{est.pose[0] - before[0]:+.4f} Y{est.pose[1] - before[1]:+.4f}"
                     if applied else "補正なし")

        def path_is_clear(direction: Direction, cells: int = 1,
                          facing: Direction | None = None) -> bool:
            """進む直前に、いま見えている**進行方角の**壁を確認する。

            計画は地図に基づくので、地図が正しければ進路は空いている。ここで壁が
            見えたら**自機の姿勢がずれている**サインなので、突っ込む前に止める。

            見る辺は進行方角から決める (:func:`path_check_slots`)。ホロノミック走行では
            進行方向と機体の向きが一致しないので「前方を見る」では足りない。
            2 セル続けて進むときは**通過するセルの出口も**見る (#89) — 左右方向なら
            隣セルの遠い側の帯として写る。前後方向の 2 セル目は画角の外なので見えない。
            しきい値は必ず ``path_block_threshold`` を使うこと (辺別の壁しきい値と
            進路チェックの下限の大きい方)。

            ``facing`` は**確認する時点の**機体の向き。旋回する走り方では旋回を
            済ませてから確認するので、``explorer.facing`` (まだ更新前) ではなく
            旋回後の向きを渡すこと — でないと見る辺が 90° ずれる。
            """
            if args.no_front_check:
                return True
            slots = path_check_slots(direction, facing or explorer.facing, cells,
                                     neighbors)
            measured = detector.measure(camera.capture())
            for i, slot in enumerate(slots):
                fraction = measured[slot][0]
                threshold = path_block_threshold(detector.cfg, slot)
                if fraction >= threshold:
                    log.error("進行中止: %s 方向 %d セル目 (%s) に壁が見える "
                              "(赤割合 %.2f >= %.2f)。姿勢がずれている可能性が高い。",
                              direction.name, i + 1, slot, fraction, threshold)
                    snapshot("path_blocked")
                    return False
            if len(slots) < cells:
                log.info("  進路確認: %d セル目までしか見えない (残りは観測済みの地図で担保)",
                         len(slots))
            return True

        def come_to_rest(limit_s: float = 2.0) -> None:
            """ランプで減速しきるまで回す (``coast`` は決まった時間だけ回す)。"""
            drain_gyro()
            t_end = time.monotonic() + limit_s
            last = time.monotonic()
            while time.monotonic() < t_end:
                if max(abs(v) for v in motion.driver.current_velocity) < 1e-4:
                    return
                time.sleep(args.dt)
                now = time.monotonic(); dt = now - last; last = now
                motion.update(dt, gyro_rate=gyro_rate())

        def reread_before_edge(facing: Direction) -> tuple[int, int] | None:
            """前方の見張りで止めた後 (#188): 境目の手前のセルまで境目を越えずに進んで止まる。

            戻り値はそのセル (探索はそこから続け、ループの先頭の ``observe_here`` がそのセルの
            壁を止まった状態で読んで地図に入れ、``Explorer`` が引き直す)。続けられなければ
            None。``speed_run`` の ``handle_blocked`` と同じ段取り。
            """
            a = blocked_alarm[0]
            blocked_alarm[0] = None
            if a is None:
                log.error("進行中止: 前方の見張りで止めたが、警報が残っていない。")
                return None
            if replans[0] >= args.max_replans:
                log.error("進行中止: 前方の境目の壁で引き直すのは 1 回の探索で %d 回まで (#188)。",
                          args.max_replans)
                return None
            replans[0] += 1
            come_to_rest()
            pitch = maze_cfg.cell_pitch_m
            plan = plan_approach(a.point, a.heading_rad, est.pose[:2], pitch, size=maze.size)
            log.warning("前方の境目に壁 (#188、%d/%d 回目、見えたのは %.0f mm 先・赤の割合 %.2f): %s",
                        replans[0], args.max_replans, a.distance_m * 1000, a.fraction,
                        plan.describe())
            if plan.cells is None:
                log.error("進行中止: 止まった所 %s から境目の手前 %s へ、境目を越えずに行けない "
                          "(推定が大きく狂っている)。", plan.here, plan.edge_cell)
                return None
            cx, cy = cell_center(plan.here, pitch)
            motion.set_reference(x=cx, y=cy, phi=heading_rad(facing))
            motion.start_move_cells(plan.cells, quarter_turns(facing, plan.direction))
            stopped = run_primitive(f"境目の手前 {plan.edge_cell} へ {plan.cells} セル",
                                    max(plan.cells, 1))
            coast(args.pause)
            residual = abs(math.degrees(motion.residual()[2]))
            if stopped is not None or residual > args.max_heading_residual:
                blocked_alarm[0] = None
                snapshot(stopped or "rotation")
                log.error("進行中止: 境目の手前へ進む動作が正常に終わらなかった (%s、回転 %.2f°)。",
                          stopped or "回転", residual)
                return None
            measured = detector.measure(camera.capture())
            slot = body_edge_for(plan.direction, facing)
            fraction, threshold = measured[slot][0], detector.cfg.threshold_for(slot)
            log.warning("  止まって読むと %s 辺の赤の割合 %.2f (しきい値 %.2f): %s", slot, fraction,
                        threshold, "壁あり -> 地図に入れて引き直す" if fraction >= threshold
                        else "壁なし -> 走行中の誤検出とみなす")
            return plan.edge_cell

        def execute(steps: list[Step]) -> bool:
            """1 区間 (同じ方角へ ``len(steps)`` セル) を 1 動作で実行する。

            旋回レス走行 (#76) では機体を回さず、進行方角へ平行移動する。旧モードでは
            従来どおり「その方角を向いてから前進」。2 セル以上になるのは、通過する
            セルの 4 壁が観測済み (:attr:`Explorer.known`) のときだけ (#89)。
            安全チェックで中止したら False。
            """
            direction, cells = steps[0].direction, len(steps)
            axis = quarter_turns(explorer.facing, direction)
            facing = explorer.facing
            if args.turn_in_place and axis:
                motion.start_turn_left(axis)
                run_primitive(turn_label(axis))
                coast(args.pause)
                facing = direction          # 旋回後は進行方角を向いている
            if not path_is_clear(direction, cells, facing):
                return False
            if args.turn_in_place:
                motion.start_move_cells(cells, 0)      # 旋回済みなので前へ
                stopped = run_primitive(f"{cells}セル前進", cells)
            else:
                motion.start_move_cells(cells, axis)   # 向きは変えずにその方角へ
                stopped = run_primitive(f"{direction.name}へ{cells}セル", cells)
            if stopped == "blocked":
                coast(args.pause)
                snapshot("blocked")
                if args.max_replans <= 0:
                    log.error("進行中止 (前方の境目に壁、#188)。")
                    return False
                replanned_at[0] = reread_before_edge(facing)
                return False
            if stopped == "contact":
                log.error("進行中止: 動作を途中で止めた (動作中の最大の回転 %.2f°)。"
                          "壁との接触の疑い。", math.degrees(watch.peak_rad))
                coast(args.pause)          # 減速しきってから撮る (ぶれを減らす)
                snapshot("contact")
                return False
            if stopped == "timeout":
                log.error("進行中止: 動作が時間内に終わらなかった。進めていない疑い。")
                coast(args.pause)          # 減速しきってから撮る (ぶれを減らす)
                snapshot("timeout")
                return False
            # 平行移動では回転を一切指令しないので、**測れた回転は異常の証拠**。
            # 実機 (#76) では壁に接触した移動が -3.01° を残し、その後カメラの軸角測定が
            # 壊れて走行が崩壊した。通常の移動の残差は 0.9° 以下なので、ここで止める。
            heading_residual = abs(math.degrees(motion.residual()[2]))
            if not args.turn_in_place and heading_residual > args.max_heading_residual:
                log.error("進行中止: 回転を指令していないのに %.2f° 回った "
                          "(上限 %.2f°)。壁との接触かスリップの可能性が高い。",
                          heading_residual, args.max_heading_residual)
                snapshot("rotation")
                return False
            coast(args.pause)
            return True

        # -- 探索ラン本体 ---------------------------------------------------
        stops = 0

        def search_loop() -> None:
            nonlocal stops
            for _ in range(args.max_steps):
                log.info("%s", explorer.progress())
                observe_here()
                if args.verbose:
                    log.info("現在の迷路:\n%s", maze.to_ascii())
                try:
                    steps = explorer.plan_leg(pass_cells)
                except Unreachable as e:
                    log.error("探索中止: %s", e)
                    break
                if not steps:
                    log.info("%s %d 手 / %d 停止 / 訪問 %d セル / 壁が確定 %d セル",
                             "全面探索が終わった (届くセルはすべて確定)。" if args.explore_all
                             else "ゴール到達!",
                             explorer.steps, stops, len(explorer.visited),
                             len(explorer.known))
                    break
                log.info("  次の1手: %s へ %d セル -> %s",
                         steps[0].direction.name, len(steps), steps[-1].to_cell)
                if args.dry_run:
                    log.info("dry-run のため走行しない。終了。")
                    break
                ok = execute(steps)
                if replanned_at[0] is not None:
                    # 前方の境目に壁で止め、手前のセルで止まった (#188)。そこから探索を続ける
                    explorer.relocate(replanned_at[0])
                    replanned_at[0] = None
                    stops += 1
                    continue
                if not ok:
                    log.error("安全チェックで中止した (セル %s 向き %s)。",
                              explorer.cell, explorer.facing.name)
                    break
                stops += 1
                for step in steps:
                    explorer.advance(step)
                x, y = est.pose[0], est.pose[1]
                log.info("  推定 X=%.4f Y=%.4f φ=%+.1f° (セル %s の中心は %s)",
                         x, y, math.degrees(est.pose[2]), explorer.cell,
                         tuple(round(c * maze_cfg.cell_pitch_m, 4) for c in explorer.cell))
            else:
                log.warning("%d 手で終わらなかった (現在 %s)", args.max_steps, explorer.cell)

        try:
            search_loop()
        finally:
            # 途中で止めても (Ctrl-C・中止)、それまでに確定した分は残す (#217)
            if args.save_maze:
                paths = save_maze(args.save_maze, maze, explorer.observed,
                                  note=("全面探索" if args.explore_all else "探索")
                                  + f" / 停止 {stops} 回 / 確定 {len(explorer.known)} セル")
                log.info("確定した迷路を保存した: %s (確定した辺は %s)", *paths)

        log.info("判明した迷路:\n%s", maze.to_ascii())
        if survey:
            write_survey_labels(args.save_frames, survey, truth or maze,
                                labelled_from="既知形状" if truth else "走行後の地図")
        report_shortest_path(explorer, LEGACY_COST if args.turn_in_place else DEFAULT_COST)


def write_survey_labels(prefix: str, survey: list[FrameRecord], maze: Maze,
                        labelled_from: str) -> None:
    """撮ったフレームに正解ラベルを貼って ``<prefix>_labels.csv`` に落とす (#78).

    **ラベルを貼れるのは走り終わってからである。** 探索中の地図は途中までしか
    確定していないので、その場で貼ると「まだ見ていない壁」を壁なしと記録してしまう。
    走行を 1 回増やす必要は無く、判定はいつもどおり行われているので、``wall_survey``
    の鶏と卵 (校正のための走行が、校正していないカメラの位置補正に依存する) も起きない。
    """
    rows, skipped = label_run(survey, maze)
    path = f"{prefix}_labels.csv"
    write_rows(path, rows)
    log.info("校正データ: %s に %d フレーム / %d ラベル (正解は%s)%s",
             path, len(survey), len(rows), labelled_from,
             "" if not skipped else
             f" / 迷路の外を見た {skipped} スロットは正解が無いので除外")
    log.info("  解析: python -m scripts.survey_report %s", path)


def report_shortest_path(explorer: Explorer, cost: MoveCost) -> None:
    """確定した壁情報から最速ランの最短経路を求めて表示する (#19)。

    通すのは**4 壁が確定したセルのみ** (壁が未確定なら最速では走れない)。隣のセルを
    読めば (#89) 入っていないセルも確定するので、``visited`` より広く使える。
    """
    maze = explorer.maze
    path = shortest_path(
        maze,
        maze.start,
        start_facing=Direction.N,
        known=explorer.known,
        cost=cost,
    )
    if not path:
        log.warning("最速経路なし: 壁が確定したセルだけではゴールへ繋がっていない "
                    "(確定 %d セル / 訪問 %d セル)。探索を続ける必要がある。",
                    len(explorer.known), len(explorer.visited))
        return
    legs = path_to_legs(path)
    # 旋回レスでは旋回しないので回数は出さない (区間の本数が時間を決める)
    detail = (f"旋回 {turns_in(legs, Direction.N)} 回" if cost.turn
              else f"区間 {len(legs)} 本")
    log.info("最速経路: %d セル / %s / コスト %.1f",
             len(path) - 1, detail, path_cost(path, Direction.N, cost))
    log.info("  %s", describe_legs(legs))
    log.info("  セル列: %s", " -> ".join(str(c) for c in path))


if __name__ == "__main__":
    sys.exit(main())
