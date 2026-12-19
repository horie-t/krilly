#!/usr/bin/env python3
"""競技の通しラン: 探索 → 復帰 → 最速 ×N (issue #20)。

:class:`krilly.app.run_manager.RunManager` の差配で、7 分・最大 5 走の予算内を
自動で回す。探索ランは :mod:`scripts.search_run` と同じ閉ループ (壁観測 +
flood-fill + 位置補正)。復帰と最速は確定した壁情報から :func:`shortest_path` の
Leg 列 (旋回 + 連続直進) を作り、**複数セルを 1 動作で**走る。

例:
    python -m scripts.speed_run --size 5 --omega 1.0
    python -m scripts.speed_run --size 5 --max-runs 2      # 探索 + 最速 1 本だけ
    python -m scripts.speed_run                            # 16x16 (config/maze.yaml)

前提: **スタートセルの中心に、迷路の北を向いて置く**。停止は Ctrl-C (ESC は効かない)。
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time
from pathlib import Path

from krilly.app.exit_codes import EXIT_ABORTED, run_reporting_spi_lost
from krilly.app.snapshot import save_snapshot
from krilly.app.run_manager import RunManager, RunPhase
from krilly.config import load_maze_config
from krilly.app.motion_fusion import add_fusion_args, motion_fusion_from_args
from krilly.app.blocked import direction_of, plan_approach
from krilly.hal.camera import add_camera_args, camera_kwargs
from krilly.hal.gyro_sampler import GyroSampler
from krilly.hal.imu import Bno055Imu
from krilly.hal.l6470 import SpiLost
from krilly.hal.l6470_chain import L6470Chain
from krilly.kinematics.kiwi import KiwiKinematics
from krilly.localization.estimator import DeadReckoning
from krilly.localization.grid import (
    MAX_HEADING_CORRECTION_RAD,
    MAX_HEADING_CORRECTION_RUNNING_RAD,
    apply_axis_heading,
    apply_cell_offset,
)
from krilly.localization.recovery import (
    RECOVERY_MAX_HEADING_RAD,
    CellVerdict,
    recoverable,
    stopped_cell,
    verify_cell,
    wall_contact,
)
from krilly.logging_config import get_logger, setup_logging
from krilly.motion.cell_motion import CellMotion
from krilly.motion.emergency_stop import emergency_stop
from krilly.motion.watch import DEFAULT_IN_MOTION_DEG, RotationWatch, motion_timeout_s
from krilly.motion.corner import corridor_clearance_m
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
from krilly.perception.lattice import lattice_offset, offset_to_shift_px
from krilly.perception.survey import FrameRecord, label_run, write_rows
from krilly.perception.wall_detect import (
    BODY_DIRS,
    body_edge_for,
    body_walls_to_maze,
    WallDetector,
    add_wall_args,
    calibrated_config,
    seed_start_enabled,
    path_block_threshold,
    path_check_slots,
)
from krilly.solver.maze import Direction, Maze
from krilly.strategy.explorer import (
    Explorer,
    Unreachable,
    cell_center,
    heading_rad,
    quarter_turns,
)
from krilly.strategy.shortest_path import (
    DEFAULT_COST,
    LEGACY_COST,
    Leg,
    chunk_legs,
    describe_legs,
)

log = get_logger("krilly.speed_run")

TURN_LABEL = {0: "直進", 1: "左90°", -1: "右90°", 2: "180°"}


def build_parser() -> argparse.ArgumentParser:
    """コマンドライン引数の定義。**``main`` と分けてある**のはテストから触るため
    (``tests/test_run_scripts.py`` が「main が読む名前が実在するか」を突き合わせる)。"""
    p = argparse.ArgumentParser(description="競技の通しラン (探索 -> 復帰 -> 最速 xN)")
    p.add_argument("--devices", type=int, default=3)
    p.add_argument("--bus", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--size", type=int, default=None,
                   help="迷路サイズ (既定 maze.yaml の grid_size=16)")
    p.add_argument("--goal", default=None, metavar="X,Y[,X1,Y1]",
                   help="ゴールのセル (既定は中央)。3x3 でゴールを隅に置くときなど (#125)")
    add_tuning_args(p)
    p.add_argument("--dt", type=float, default=0.02, help="制御周期 [s]")
    p.add_argument("--pause", type=float, default=0.4, help="動作の前後で止まる秒数")
    p.add_argument("--time-limit", type=float, default=300.0,
                   help="持ち時間 [s] (既定 300 = NTF の大会の 5 分。規定 3-6 の本文は 7 分 = 420)")
    p.add_argument("--max-runs", type=int, default=5, help="最大走行回数")
    p.add_argument("--time-margin", type=float, default=None, metavar="倍率",
                   help="走行を始めるかの判断に掛ける安全率 (既定 1.2、#87)。"
                        "上げると際どい走行を断るようになる — 規定 3-1 では記録は"
                        "最速の 1 走行なので、断る方が高くつくことに注意")
    p.add_argument("--max-steps", type=int, default=400, help="探索の打ち切りステップ数")
    p.add_argument("--timeout", type=float, default=10.0, help="1動作の上限秒数 (直進はセル数で延長)")
    p.add_argument("--no-imu", action="store_true", help="ジャイロ融合なし")
    p.add_argument("--gyro-sign", type=float, default=1.0)
    p.add_argument("--gyro-scale", type=float, default=None)
    p.add_argument("--gyro-sample", type=float, default=0.005, metavar="秒",
                   help="ジャイロを別スレッドでこの間隔 [s] で連続サンプルし、1 tick 分を"
                        "積分して使う (#81)。0 で従来どおり tick ごとに 1 回だけ読む "
                        "(実測: 点サンプルは 1.32° 化け、連続積分はカメラと 0.009°)")
    p.add_argument("--no-correct", action="store_true", help="カメラの位置補正を無効化")
    p.add_argument("--turn-in-place", action="store_true",
                   help="機体を旋回させて走る従来モード (既定は旋回レス走行 #76)")
    p.add_argument("--max-heading-residual", type=float, default=2.5,
                   help="平行移動で許す方位残差 [deg]。超えたら接触とみなして中止する")
    p.add_argument("--max-heading-in-motion", type=float, default=DEFAULT_IN_MOTION_DEG,
                   help="動作の**最中**に許す指令外の回転 [deg] (#153)。3 tick 続けて超えたら"
                        "その場で止める。終わった後の --max-heading-residual より広い: 正常でも"
                        "コーナーの最中に 2.2° まで振れる (8x8 実測)")
    p.add_argument("--no-front-check", action="store_true", help="前進前の前方確認を無効化")
    p.add_argument("--no-recover", action="store_true",
                   help="中断したらその場で終わる (#113 の姿勢作り直しを切る)")
    p.add_argument("--recover-frames", type=int, default=5,
                   help="姿勢を作り直すときに軸角を測るフレーム数 (#113、既定 5)。"
                        "ばらつきも見るので 2 以上が要る")
    p.add_argument("--max-recoveries", type=int, default=1,
                   help="1 セッションで姿勢を作り直す回数の上限 (#113、既定 1)。"
                        "原因不明の異常が繰り返す機体を走らせ続ける方が危険なので、"
                        "既定では 1 回だけ試して 2 回目は諦める")
    p.add_argument("--max-leg-cells", type=int, default=3, metavar="セル",
                   help="1 区間の長さの上限 (既定 3、0 で無制限)。長い直進の間は"
                        "位置補正も進路確認も入らないので横ずれが育つ (#85)")
    p.add_argument("--max-unfixed-stops", type=int, default=2, metavar="回",
                   help="進行方向の位置を補正できない停止がこの回数続いた軸は、次に補正"
                        "できるセル (その軸に直交する壁があるセル) で必ず止まる (#168、"
                        "既定 2、0 で切る)。長い廊下の後の角を補正なしで曲がらないため")
    p.add_argument("--chain-legs", type=int, default=2,
                   help="最速・復帰で止まらずに繋ぐ区間の本数の上限 (#80、既定 2)。"
                        "1 = 区間ごとに停止 (従来)。繋ぐと位置補正の間隔も伸びる")
    p.add_argument("--max-replans", type=int, default=2, metavar="回",
                   help="--ahead-check が走行中に境目の壁を見て止めたあと、その手前のセルで止まって"
                        "読み直し、地図を直して経路を引き直す回数の上限 (#188、既定 2)。"
                        "0 = 引き直さずに走行をやめる (従来)")
    p.add_argument("--no-neighbors", action="store_true",
                   help="左右の隣セルを読まない (#89 を切る。1 セルずつ止まって進む)")
    p.add_argument("--pass-cells", type=int, default=None,
                   help="探索で止まらずに通過してよいセル数の上限 (既定 2、隣を読まないなら 1)")
    p.add_argument("--save-frames", default=None,
                   help="判定フレームの保存先プレフィクス。探索中の観測は "
                        "<プレフィクス>_labels.csv に赤割合と正解ラベルとして残る (#78)")
    p.add_argument("--truth-maze", default=None, metavar="FILE",
                   help="正解ラベルに使う既知形状の迷路 (既定: 走行後に確定した地図)")
    add_camera_args(p)
    add_wall_args(p)
    add_fusion_args(p)
    p.add_argument("--save-run-config", action="store_true",
                   help="**完走したら**このコマンドを当日の走行設定 (config/run.yaml) に保存する "
                        "(#79)。前日の試走で検証したコマンドをそのまま当日ボタンで走らせるため")
    return p


# 走行が中断で終わったときの終了コード EXIT_ABORTED (#79 のランチャが音を変える) は
# krilly.app.exit_codes にある (ランチャと共有するため)。


def run_args_to_save(argv: list[str]) -> list[str]:
    """``--save-run-config`` を除いた引数 (当日はそれ以外をそのまま再現する)。"""
    return [a for a in argv if a != "--save-run-config"]


def main() -> int:
    return run_reporting_spi_lost(_main, log)


def _main() -> int:
    args = build_parser().parse_args()

    setup_logging()
    kin = KiwiKinematics()
    tuning = build_tuning(args)
    maze_cfg = load_maze_config()
    maze = Maze(args.size) if args.size else Maze.from_config(maze_cfg)
    maze.set_outer_walls()
    maze.set_goal_arg(args.goal)
    explorer = Explorer(maze, holonomic=not args.turn_in_place)
    manager = RunManager(explorer, time_limit_s=args.time_limit, max_runs=args.max_runs,
                         holonomic=not args.turn_in_place,
                         **({} if args.time_margin is None
                            else {"time_margin": args.time_margin}),
                         chain_legs=1 if args.turn_in_place else max(1, args.chain_legs),
                         max_leg_cells=max(0, args.max_leg_cells),
                         max_unfixed_stops=max(0, args.max_unfixed_stops),
                         cost=LEGACY_COST if args.turn_in_place else DEFAULT_COST)
    neighbors = not args.no_neighbors
    detector = WallDetector(calibrated_config(neighbors=neighbors,
                                              white_tops=args.white_tops))
    if args.white_tops:
        log.info("白/黄の壁上面も読む (#125、黒い床専用)")
    if seed_start_enabled(args):
        seeded = explorer.seed_start()
        log.info("始点の壁を規定から書き込んだ: %s (#126、--no-seed-start で無効)",
                 "".join(d.name for d in seeded))
    pass_cells = args.pass_cells if args.pass_cells else (2 if neighbors else 1)
    yaw_cfg = calibrated_axis_yaw_config()
    gyro_scale = args.gyro_scale if args.gyro_scale is not None else kin.cfg.gyro_scale_z
    # 探索中に撮ったフレーム (#78)。ラベルは走り終わってから地図で貼る。
    survey: list[FrameRecord] = []
    truth = (Maze.from_ascii(Path(args.truth_maze).read_text(encoding="utf-8"))
             if args.truth_maze else None)
    if truth is not None and truth.size != maze.size:
        # サイズが違えばセル座標の意味が変わる。ラベルが 1 セルずつずれた校正データは
        # 無いより悪い (誤判定を数え間違える)。走る前に止める。
        log.error("--truth-maze は %dx%d だが走るのは %dx%d。中止。",
                  truth.size, truth.size, maze.size, maze.size)
        return 1
    if args.save_frames:
        Path(args.save_frames).parent.mkdir(parents=True, exist_ok=True)
    log.info("迷路 %dx%d / ゴール %s / 持ち時間 %.0fs / 最大 %d 走 / 安全率 %.2f",
             maze.size, maze.size, maze.goal_cells(), args.time_limit, args.max_runs,
             manager.time_margin)
    log.info("探索の観測: 自セルの 4 壁%s / 1 動作で最大 %d セル",
             " + 左右の隣セル (#89)" if neighbors else "", pass_cells)
    log.info("最速・復帰: 1 動作で最大 %d 区間%s / 1 区間は最大 %s",
             args.chain_legs,
             " (止まらずに曲がる #80)" if args.chain_legs > 1 else " (区間ごとに停止)",
             f"{args.max_leg_cells} セル (#85)" if args.max_leg_cells > 0 else "無制限")
    log.info("チューニング: %s", tuning.describe())
    for warning in check_limits(tuning, kin):
        log.warning("%s", warning)

    with contextlib.ExitStack() as stack:
        import cv2

        from krilly.hal.camera import Camera

        camera = stack.enter_context(Camera(**camera_kwargs(args)))
        chain = stack.enter_context(
            L6470Chain(num_devices=args.devices, bus=args.bus, device=args.device)
        )
        stack.enter_context(
            emergency_stop(chain, on_stop=lambda sig: log.warning(
                "シグナル %s を受信。モーターを解放した。", sig))
        )
        statuses = chain.configure_all(tuning.profile)
        if any(s in (0x0000, 0xFFFF) for s in statuses):
            log.error("SPI 応答異常 (STATUS=%s)。中止。", [f"0x{s:04X}" for s in statuses])
            return EXIT_ABORTED     # 0 を返すとランチャが完走の音を鳴らす (#148)
        log.info("停止は Ctrl-C (ESC は効かない)。"
                 "強制終了して回り続けたら python -m scripts.motor_stop")
        imu = None
        bias_z = 0.0
        if not args.no_imu:
            imu = stack.enter_context(Bno055Imu())
            imu.begin()
            log.info("静止のままジャイロバイアス計測中…")
            bias_z = imu.measure_gyro_bias()[2]
            log.info("ジャイロバイアス z=%.3f deg/s / スケール %.4f", bias_z, gyro_scale)

        est = DeadReckoning(kin, x=0.0, y=0.0, phi=heading_rad(Direction.N))
        motion = CellMotion(
            VelocityDriver(chain, kin, limits=tuning.limits), est,
            config=tuning.motion, maze=maze_cfg,
        )
        # #187: 動作の最中もカメラを撮り続けて横ずれを融合する (--fuse のときだけ)。
        # カメラのスレッドは動作の間だけ回し、止まったら止めてから今までどおり撮る。
        fuser = motion_fusion_from_args(args, camera, detector, est,
                                        kin.cfg.camera_yaw_offset_deg, yaw_cfg)
        if fuser is not None:
            stack.enter_context(fuser)
        frame_no = [0]
        saved_name = [""]
        recovered = [0]                 # 姿勢を作り直した回数 (#113)
        heading_anchored = [False]      # 方位補正が 1 回でも通ったか (以降はガードを狭める、#152)
        recovered_cell: list = [None]   # 回復でセルが訂正されたら入る
        blocked_alarm: list = [None]    # 前方の見張りで止めた警報 (#188)
        replans = [0]                   # 止めた後に経路を引き直した回数 (#188)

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

        timings: dict[str, list[float]] = {}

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
            try:
                path = save_snapshot(capture(), reason)
            except Exception as e:      # カメラの不調で停止処理を止めない
                log.warning("  停止時の画像を撮れなかった: %s", e)
                return
            if path is not None:
                log.warning("  停止時の画像: %s", path)

        def run_primitive(label: str, timeout: float, kind: str = "") -> str | None:
            """1 動作を回し、所要時間を記録する (RunManager の見積もり定数の実測用)。

            **平行移動の途中で指令外の回転が上限を超え続けたら、その場で止めて
            ``"contact"`` を返す** (#153)。それまでは動作が終わるまで (最長 ``timeout``)
            指令を出し続けていたので、壁に当たって回った機体がそのまま押し続けた。
            時間切れなら ``"timeout"``、正常に終われば None。
            """
            drain_gyro()
            watch.reset()
            stopped = None
            if fuser is not None:
                fuser.begin(label)
            t0 = last = time.monotonic()
            while True:
                time.sleep(args.dt)
                now = time.monotonic(); dt = now - last; last = now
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
                    log.warning("%s: %.1fs で打ち切り (残量 %.4f)", label, timeout, motion.remaining)
                    motion.abort()
                    stopped = "timeout"
                    break
            elapsed = time.monotonic() - t0
            if kind:
                timings.setdefault(kind, []).append(elapsed)
            fused_note = ""
            if fuser is not None:
                # 止まった状態で撮る前に、カメラのスレッドを止める
                fused_note = " / " + fuser.end().describe()
            statuses = chain.get_status_all()
            # 応答なしはフォールトではなく通信断。回復 (#113) に渡さず打ち切る (#148)
            try:
                raise_if_spi_lost(chain, statuses, label)
            except SpiLost:
                snapshot("spi_lost")
                raise
            faults = describe_faults(statuses, ignore=("UVLO",))
            if faults:
                log.warning("    %s: L6470 フォールト %s (トルク不足の疑い)", label, faults)
            along, cross, dphi = motion.residual()
            log.info("    %s 完了 %.2fs 残差 前後=%+.4fm 左右=%+.4fm 方位=%+.2f° (動作中の最大 %.2f°)%s",
                     label, elapsed, along, cross, math.degrees(dphi),
                     math.degrees(watch.peak_rad),
                     ("" if motion.retries == 0 else " / やり直し %d 回 (判定時の残量 %+.4f)"
                      % (motion.retries, motion.retry_remaining)) + fused_note)
            deadline = time.monotonic() + args.pause
            while time.monotonic() < deadline:
                time.sleep(args.dt)
                now = time.monotonic(); dt = now - last; last = now
                motion.update(dt, gyro_rate=gyro_rate())
            return stopped

        def capture():
            frame = camera.capture()
            if args.save_frames:
                frame_no[0] += 1
                saved_name[0] = f"{Path(args.save_frames).name}_{frame_no[0]:03d}.png"
                cv2.imwrite(f"{args.save_frames}_{frame_no[0]:03d}.png", frame)
            return frame

        def correct_at(cell: tuple[int, int], facing: Direction, frame=None,
                       measured=None):
            """停止中に方位と位置を絶対補正する (強い帯のみ、#54/#65)。

            戻り値は測ったセル内位置 (校正データに残すため、#78)。補正を切って
            いれば None。
            """
            if args.no_correct:
                return None
            frame = capture() if frame is None else frame
            # 方位: ジャイロの基準は走行開始時の向きなので、迷路軸へ引き戻す
            yaw = axis_yaw(frame, yaw_cfg)
            if yaw is not None:
                # 走り出しの 1 回目は置き方の傾きを吸収するので広く、以降は推定方位
                # (ジャイロ) との差で狭く判定する (#152: 迷路の中の斜めの壁で +4.39°)
                limit = (MAX_HEADING_CORRECTION_RUNNING_RAD if heading_anchored[0]
                         else MAX_HEADING_CORRECTION_RAD)
                if apply_axis_heading(est, yaw.angle_rad, max_error=limit,
                                      camera_offset_rad=math.radians(kin.cfg.camera_yaw_offset_deg)):
                    heading_anchored[0] = True
                else:
                    log.warning("  方位補正: 軸角 %+.2f° は推定方位から %.0f° を超えて離れるので棄却 "
                                "(線分 %d 本 / 総長 %.0fpx / 軸外で捨てた %.0fpx)。誤測定の疑い。",
                                yaw.angle_deg, math.degrees(limit), yaw.segments,
                                yaw.total_length_px, yaw.rejected_length_px)
            off = cell_offset(frame, detector, measured=measured)
            if off.saturated:
                log.info("  位置補正: %s は帯がフレーム端で飽和したので不採用",
                         "/".join(off.saturated))
            # 補正できたかを覚える (#126)。始点・終点で補正できないと、次の経路の
            # その側のまとまりを 1 区間に切る (RunManager.chunks)。
            if (cell in manager.unfixable) != (not off.measured):
                log.info("  位置補正: セル %s は%s", cell,
                         "補正できる" if off.measured else
                         "補正できない (白/黄の壁か壁なし) -> ここに出入りするまとまりは 1 区間")
            manager.mark_fix(cell, off.measured)

            def mm(value):
                return "-" if value is None else f"{value * 1000:+.1f}mm"

            # **停止ごとに測った値と当てた補正を必ず残す** (2026-10-17 の会場: 最速走行で
            # 壁に寄ったまま次へ進んでいるように見えたが、ログに値が無く切り分けられなかった)
            before = est.pose[:2]
            applied = off.measured and apply_cell_offset(
                est, cell_center(cell, maze_cfg.cell_pitch_m),
                off.forward_m, off.left_m, phi=heading_rad(facing))
            log.info("  停止 %s: 軸角 %s / 位置ずれ 実測 前後=%s 左右=%s (壁 %d/%d 枚%s) -> %s",
                     cell, "-" if yaw is None else f"{math.degrees(yaw.angle_rad):+.2f}°",
                     mm(off.forward_m), mm(off.left_m), off.walls_y, off.walls_x,
                     f"、飽和 {'/'.join(off.saturated)}" if off.saturated else "",
                     f"補正 X{est.pose[0] - before[0]:+.4f} Y{est.pose[1] - before[1]:+.4f}"
                     if applied else ("補正なし (ガードで棄却)" if off.measured else "補正なし"))
            return off

        def path_is_clear(direction: Direction, facing: Direction,
                          cells: int = 1) -> bool:
            """進む直前に、進行方角の壁が見えていないか確認する。

            見る辺は進行方角から決める (ホロノミック走行では進行方向と機体の向きが
            一致しない)。2 セル以上進むときは通過するセルの出口も見る — ただし
            左右方向だけで、前後方向の 2 セル目は画角の外 (:func:`path_check_slots`)。
            しきい値は ``path_block_threshold`` (辺別の壁しきい値と進路チェックの
            下限の大きい方) を使う。
            """
            if args.no_front_check:
                return True
            measured = detector.measure(capture())
            for i, slot in enumerate(path_check_slots(direction, facing, cells,
                                                      neighbors)):
                fraction = measured[slot][0]
                threshold = path_block_threshold(detector.cfg, slot)
                if fraction >= threshold:
                    log.error("進行中止: %s 方向 %d セル目 (%s) に壁が見える "
                              "(赤割合 %.2f >= %.2f)。姿勢ずれの可能性。",
                              direction.name, i + 1, slot, fraction, threshold)
                    return False
            return True

        def move_was_clean(label: str, timeout: float | None = None,
                           kind: str = "", cell: tuple[int, int] | None = None,
                           travel: Direction | None = None) -> bool:
            """移動を回し、**指令していない回転**が出ていないかを見る。

            平行移動では回転を一切指令しないので、測れた回転は異常の証拠になる
            (実機 #76: 壁に接触した移動が -3.01° を残し、その後カメラの軸角測定が
            壊れて走行が崩壊した)。旋回する走り方では旋回を指令するので判定しない。
            """
            stopped = run_primitive(label, timeout if timeout is not None else args.timeout,
                                    kind=kind)
            if args.turn_in_place:
                return True
            residual_rad = motion.residual()[2]
            residual = abs(math.degrees(residual_rad))
            if residual <= args.max_heading_residual and not stopped:
                return True
            if stopped == "blocked":
                # 当たる前に止めた。回復 (#113) は接触を前提にしているので使わない。
                # 呼び出し側が blocked_alarm を見て、手前で読み直して引き直す (handle_blocked)
                snapshot("blocked")
                if args.max_replans <= 0:
                    log.error("進行中止 (前方の境目に壁、#188)。")
                return False
            if stopped == "contact":
                log.error("動作を途中で止めた (動作中の最大の回転 %.2f°)。壁との接触の疑い。",
                          math.degrees(watch.peak_rad))
            elif stopped == "timeout":
                log.error("動作が時間内に終わらなかった (残量 %.4f)。進めていない疑い。",
                          motion.remaining)
            else:
                log.error("回転を指令していないのに %.2f° 回った (上限 %.2f°)。"
                          "壁との接触かスリップの可能性が高い。",
                          residual, args.max_heading_residual)
            snapshot(stopped or "rotation")
            if args.no_recover or cell is None or travel is None:
                log.error("進行中止。")
                return False
            here = recover_pose(cell, travel, residual_rad)
            if here is None:
                return False
            recovered_cell[0] = here      # 呼び出し側が ±1 の訂正を受け取る
            return True

        def come_to_rest(limit_s: float = 2.0) -> None:
            """ランプで減速しきるまで回す。``abort`` は目標を 0 にするだけなので、
            その後で止まらずに撮ったり次の動作を始めたりすると、まだ動いている。"""
            t_end = time.monotonic() + limit_s
            last = time.monotonic()
            while time.monotonic() < t_end:
                if max(abs(v) for v in motion.driver.current_velocity) < 1e-4:
                    return
                time.sleep(args.dt)
                now = time.monotonic(); dt = now - last; last = now
                motion.update(dt, gyro_rate=gyro_rate())

        def handle_blocked(facing: Direction) -> tuple[int, int] | None:
            """前方の見張りで止めた後 (#188): 境目の手前のセルで止まって読み直し、地図を直す。

            戻り値は止まったセル (呼び出し側がそこから引き直す)。続けられなければ None。

            - 境目を越えない向きに、手前のセルの中央まで進む (止まった所が手前のセルなら
              その中央へ戻る)。そこでは壁の帯が自セルの辺として、止まった状態で読める。
            - **壁があれば地図に足す** — 見落とした壁は衝突、余計な壁は回り道。読みには
              壁の判定のしきい値 (低い方) を使う。止まって読んでも無ければ走行中の誤検出と
              して記録する (地図は変えない。同じ所でまた止まれば上限で走行をやめる)。
            """
            a = blocked_alarm[0]
            blocked_alarm[0] = None
            if a is None:
                log.error("進行中止: 前方の見張りで止めたが、警報が残っていない。")
                return None
            if replans[0] >= args.max_replans:
                log.error("進行中止: 前方の境目の壁で引き直すのは 1 セッション %d 回まで (#188)。",
                          args.max_replans)
                return None
            replans[0] += 1
            come_to_rest()
            pitch = maze_cfg.cell_pitch_m
            plan = plan_approach(a.point, a.heading_rad, est.pose[:2], pitch, size=maze.size)
            here, edge_cell, d, n = plan.here, plan.edge_cell, plan.direction, plan.cells
            log.warning("前方の境目に壁 (#188、%d/%d 回目、見えたのは %.0f mm 先・赤の割合 %.2f): %s",
                        replans[0], args.max_replans, a.distance_m * 1000, a.fraction,
                        plan.describe())
            if n is None:
                log.error("進行中止: 止まった所 %s から境目の手前 %s へ、境目を越えずに行けない "
                          "(推定が大きく狂っている)。", here, edge_cell)
                return None
            cx, cy = cell_center(here, pitch)
            motion.set_reference(x=cx, y=cy, phi=heading_rad(facing))
            motion.start_move_cells(n, quarter_turns(facing, d))
            recovered_cell[0] = None
            if not move_was_clean(f"境目の手前 {edge_cell} へ {n} セル",
                                  timeout=min(args.timeout, motion_timeout_s(max(n, 1)))):
                blocked_alarm[0] = None
                log.error("進行中止: 境目の手前へ進む動作が正常に終わらなかった。")
                return None
            frame = capture()
            measured = detector.measure(frame)
            slot = body_edge_for(d, facing)
            fraction = measured[slot][0]
            threshold = detector.cfg.threshold_for(slot)
            correct_at(edge_cell, facing, frame=frame, measured=measured)
            if fraction >= threshold:
                maze.set_wall(*edge_cell, d, True)
                log.warning("  止まって読んでも壁 (%s 辺、赤の割合 %.2f >= %.2f): 地図の %s の %s "
                            "側に壁を足して経路を引き直す。", slot, fraction, threshold,
                            edge_cell, d.name)
            else:
                log.warning("  止まって読むと壁なし (%s 辺、赤の割合 %.2f < %.2f): 走行中の誤検出と"
                            "みなす。地図は変えずに引き直す。", slot, fraction, threshold)
            return edge_cell

        def recover_pose(cell: tuple[int, int], travel: Direction,
                         residual_rad: float) -> tuple[int, int] | None:
            """中断の後、**その場で**姿勢を作り直して続行を試みる (#113)。

            中断は必ず停止中に起きている (残差の判定は整定後) のでカメラが使える。
            方位は ``axis_yaw`` で厳密に測れ、セル内位置は ``cell_offset`` で測れる。
            回復できないのは**どのセルに居るか**だけなので、そこは**壁のパターン**を
            学習済みマップと照合して決める (:func:`verify_cell`)。

            規定 3-5 の「走行中止の申し出」は操作者によるものなので、機体が自力で
            姿勢を作り直して走り続けるのは違反ではない。**スタートへ戻る必要も
            再スタートも走行回数の消費も無い。**
            """
            if recovered[0] >= args.max_recoveries:
                log.error("進行中止: 回復は 1 セッション %d 回まで "
                          "(原因不明の異常が繰り返す機体を走らせ続ける方が危険)。",
                          args.max_recoveries)
                return None
            frames = [capture() for _ in range(max(2, args.recover_frames))]
            yaws = [y for y in (axis_yaw(f, yaw_cfg) for f in frames) if y is not None]
            spread = (max(y.angle_rad for y in yaws) - min(y.angle_rad for y in yaws)
                      if len(yaws) >= 2 else None)
            why = recoverable(residual_rad, spread)
            if why is not None:
                log.error("進行中止: 回復できない (%s)。軸角の測定: %d/%d フレーム成功 "
                          "/ 線分 %s 本 %s px。",
                          why, len(yaws), len(frames),
                          yaws[-1].segments if yaws else "-",
                          f"{yaws[-1].total_length_px:.0f}" if yaws else "-")
                return None
            yaw = sorted(yaws, key=lambda y: y.angle_rad)[len(yaws) // 2]

            # **まず格子でセル内位置を測る** (#85)。ROI はセル中央を前提に置いてあり、
            # 探索は ±40px = ±23.5mm しかないので、それを超えてずれていると帯を
            # 見失って**幽霊の壁が生える** — 実機で壁に食い込んだとき、真は {E} だけ
            # なのに {N, E} と読んで「迷子」になった。格子の位相なら ROI の位置に
            # 関係なく測れるので、そのぶん ROI を動かしてから読み直す。
            #
            # **どこに居るか分かっても、そのまま走ってよいとは限らない。** ずれが
            # 廊下の余裕 (21.4mm) を超えていて、その側に壁があるなら接触している。
            lattice = lattice_offset(frames[-1], yaw.angle_rad)
            shift = offset_to_shift_px(lattice)
            log.warning("  格子から測ったセル内位置: %s -> ROI を (%+d, %+d)px 動かす",
                        lattice.describe(), *shift)
            if not detector.shift_fits(shift, frames[-1].shape[1::-1], names=BODY_DIRS):
                # 動かした ROI がフレームの外へ出る = その辺は見えていない。見えない辺を
                # 「壁なし」として照合すると、居るセルを取り違えたまま走り出す。
                # (2026-10-17 の会場: 27.7° 回った後、隣セルの ROI がフレーム外に出て
                # 例外で落ちた。隣セルは照合に使わないので、見るのは自セルの 4 辺だけ)
                log.error("進行中止: セル内のずれが大きすぎて壁が視野に入らない "
                          "(ROI を %+d, %+d px 動かすとフレームの外)。**機体を持ち上げて"
                          "置き直すこと**。", *shift)
                return None
            measured = detector.measure(frames[-1], shift)
            body_walls = {d: measured[d][0] >= detector.cfg.threshold_for(d)
                          for d in BODY_DIRS}
            touching = wall_contact(lattice, body_walls,
                                    corridor_clearance_m())
            if touching is not None:
                log.error("進行中止: %s。**機体を持ち上げて外すこと** "
                          "(この姿勢から走り出すと壁を倒す)。", touching)
                return None
            observed = body_walls_to_maze(body_walls, explorer.facing)
            # **照合の基準は行き先ではなく、止まった所** (#181)。動作は途中で止めるので
            # (#153)、行き先は何セルも先のことがある。
            dest = cell
            cell, gap = stopped_cell(est.pose[:2], heading_rad(explorer.facing),
                                     lattice.forward_m, lattice.left_m, maze_cfg.cell_pitch_m)
            log.warning("  止まった所: 推定 (%.2f, %.2f) セル -> %s (格子との食い違い %.0f mm、"
                        "行き先は %s)", est.pose[0] / maze_cfg.cell_pitch_m,
                        est.pose[1] / maze_cfg.cell_pitch_m, cell, gap * 1e3, dest)
            if cell is None or not maze.in_bounds(*cell):
                log.error("進行中止: 止まった所のセルを決められない (推定と格子が %.0f mm "
                          "食い違う)。", gap * 1e3)
                return None
            travel = direction_of(heading_rad(explorer.facing) + motion.axis_k * math.pi / 2)
            verdict = verify_cell(maze, cell, travel, observed,
                                  known_edges=explorer.observed)
            if not verdict.ok and verdict.unverifiable:
                # **探索中は地図が未完成なので、照合材料が無いのが普通。** 推定位置と格子の
                # 測定が合っている (stopped_cell が通った) ので、1 セルずれは無いとみなす。
                verdict = CellVerdict(cell, 0, f"照合できないが推定と格子の食い違いが "
                                               f"{gap * 1e3:.0f}mm なので 1 セルずれは無い")
            if not verdict.ok:
                log.error("進行中止: 居るセルを確定できない (%s)。", verdict.reason)
                return None

            # 姿勢を作り直す。**ガードは正常運転より広い** — 姿勢が狂っているのは
            # 既に分かっているので前提が反転する (#113)
            here = verdict.cell
            if not apply_axis_heading(est, yaw.angle_rad, camera_offset_rad=math.radians(kin.cfg.camera_yaw_offset_deg),
                                      max_error=RECOVERY_MAX_HEADING_RAD):
                log.error("進行中止: 方位補正が回復用のガードにも入らない。")
                return None
            # **測り方を混ぜない。** ROI を動かしたときは ROI 基準で測る
            # `cell_offset` がそのぶんずれる (ROI の中心が左右のゼロ点なので) ので、
            # 動かしたなら格子で測った値をそのまま使う。動かしていなければ従来どおり。
            off = (cell_offset(frames[-1], detector, measured=measured)
                   if shift == (0, 0) else lattice)
            if off.measured:
                apply_cell_offset(est, cell_center(here, maze_cfg.cell_pitch_m),
                                  off.forward_m, off.left_m,
                                  phi=heading_rad(explorer.facing))
            # **基準姿勢を、確定したセルの理想格子へ置き直す。** セル番号が ±1
            # 訂正されていれば基準も 1 ピッチずれているので、ここを直さないと次の
            # 移動が 1 セル分ずれたまま走る。通常の停止では基準は既に正しいので
            # correct_at は触らない (そこが回復との違い)。
            cx, cy = cell_center(here, maze_cfg.cell_pitch_m)
            motion.set_reference(x=cx, y=cy, phi=heading_rad(explorer.facing))
            recovered[0] += 1
            # 線分の本数と総長も出す: **ばらつきが大きい回が「壁が少ないセル」なのか
            # 「何か異常」なのかは、これが無いと後から区別できない** (実機 1 本目で
            # 1.03° が出たとき、まさにそれが分からなかった)。
            log.warning("姿勢を作り直して続行する (%d/%d 回目): %s / 軸角 %+.2f° "
                        "(ばらつき %.2f° / 線分 %d 本 %.0fpx) / セル内 前後=%s 左右=%s",
                        recovered[0], args.max_recoveries, verdict.reason,
                        yaw.angle_deg, math.degrees(spread),
                        yaw.segments, yaw.total_length_px,
                        "測れず" if off.forward_m is None else f"{off.forward_m*1e3:+.1f}mm",
                        "測れず" if off.left_m is None else f"{off.left_m*1e3:+.1f}mm")
            # **走り出す前に、その場で向きと位置を中央へ直す** (#181)。傾いたまま次の動作を
            # 始めると、見張り (#153) が残りの傾きに反応してすぐ止める (2026-12-12 の会場:
            # 7.6° 傾いたまま始めて 0.2 s で停止)。向き -> 前後 -> 左右の順。
            for name, start in (("向き", lambda: motion.start_turn(0.0)),
                                ("前後", lambda: motion.start_move(0.0, 0)),
                                ("左右", lambda: motion.start_move(0.0, 1))):
                start()
                if run_primitive(f"{here} の中央へ ({name})", args.timeout) is not None:
                    log.error("進行中止: 回復の後、セルの中央へ戻れなかった (%s)。", name)
                    snapshot("recenter")
                    return None
            return here

        def turn_to(facing: Direction, target: Direction) -> Direction:
            turn = quarter_turns(facing, target)
            if turn:
                motion.start_turn_left(turn)
                run_primitive(TURN_LABEL.get(turn, str(turn)), args.timeout,
                              kind=f"turn{abs(turn)}")
            return target

        # -- 探索ラン (search_run と同じ閉ループ) ------------------------------
        def search_to_goal() -> tuple[tuple[int, int], Direction] | None:
            stops = 0
            for _ in range(args.max_steps):
                frame = capture()
                measured = detector.measure(frame)
                walls_body = {d: measured[d][0] >= detector.cfg.threshold_for(d)
                              for d in BODY_DIRS}
                explorer.observe(walls_body,
                                 detector.neighbor_walls(measured) if neighbors
                                 else None)
                off = correct_at(explorer.cell, explorer.facing, frame=frame,
                                 measured=measured)
                if args.save_frames:
                    survey.append(FrameRecord(
                        saved_name[0], explorer.cell, explorer.facing, measured,
                        None if off is None or off.forward_m is None
                        else off.forward_m * 1e3,
                        None if off is None or off.left_m is None
                        else off.left_m * 1e3))
                try:
                    steps = explorer.plan_leg(pass_cells)
                except Unreachable as e:
                    log.error("探索中止: %s", e)
                    return None
                if not steps:
                    log.info("ゴール到達! %d 手 / %d 停止 / 訪問 %d セル / 壁が確定 %d セル",
                             explorer.steps, stops, len(explorer.visited),
                             len(explorer.known))
                    return (explorer.cell, explorer.facing)
                direction, cells = steps[0].direction, len(steps)
                axis = quarter_turns(explorer.facing, direction)
                facing = explorer.facing
                if args.turn_in_place:
                    facing = turn_to(explorer.facing, direction)   # 旋回後の向きで確認する
                    axis = 0
                if not path_is_clear(direction, facing, cells):
                    return None
                motion.start_move_cells(cells, axis)
                recovered_cell[0] = None
                if not move_was_clean(f"{direction.name}へ{cells}セル",
                                      timeout=min(args.timeout, motion_timeout_s(cells)),
                                      cell=steps[-1].to_cell, travel=direction):
                    if blocked_alarm[0] is None or args.max_replans <= 0:
                        return None
                    # 前方の境目に壁 (#188): 手前で止まって読み直し、そこから探索を続ける
                    # (ループの先頭でそのセルの壁を観測し、Explorer が引き直す)
                    here = handle_blocked(facing)
                    if here is None:
                        return None
                    explorer.relocate(here)
                    stops += 1
                    continue
                stops += 1
                if recovered_cell[0] is not None:
                    # 途中で止まって回復した (#181): 進んだことにせず、居る所から引き直す
                    log.warning("  探索の現在セルを %s に置き直して続ける (行き先は %s だった)",
                                recovered_cell[0], steps[-1].to_cell)
                    explorer.relocate(recovered_cell[0])
                    continue
                for step in steps:
                    explorer.advance(step)
            log.error("探索が %d 手で終わらなかった", args.max_steps)
            return None

        # -- Leg 列の実行 (復帰・最速: 複数セルを 1 動作で) ---------------------
        def leg_chunks(legs: list[Leg], origin: tuple[int, int]) -> list[list[Leg]]:
            """止まらずに走る区間のまとまりに切る (#80)。

            旋回する走り方では繋がない (区間の間に旋回が入るので必ず止まる)。
            まとまりの**先頭でしか位置補正もカメラの進路確認もできない**ので、
            長くするほど誤差の蓄積に賭けることになる。

            :meth:`RunManager.chunks` は **見積もりと同じもの**を使う。別々に
            持つと「見積もりは繋ぐつもりの数、実機は繋がない数」で静かにずれる。
            補正できない始点・終点の側を 1 区間にする切り方 (#126) もそこに入っている。
            """
            if args.turn_in_place:
                return chunk_legs(legs, 1)
            return manager.chunks(legs, origin)

        def execute_legs(
            legs: list[Leg], cell: tuple[int, int], facing: Direction, label: str
        ) -> tuple[tuple[int, int], Direction] | None:
            while True:
                result = run_legs(legs, cell, facing, label)
                if result is None:
                    return None
                if isinstance(result, tuple):
                    cell = result[0]
                    break
                # 前方の境目に壁で止めた (#188) か、途中で止まって回復した (#181)。
                # result = [止まったセル]
                cell = result[0]
                legs = manager.replan(cell, facing)
                if legs is None:
                    log.error("進行中止: 足した壁で行き先へ繋がらなくなった (観測済みのセルだけ"
                              "では経路が無い)。")
                    return None
                if not legs:
                    break                       # もう行き先に居る
                label = "引き直した経路"
            correct_at(cell, facing)
            return (cell, facing)

        def run_legs(
            legs: list[Leg], cell: tuple[int, int], facing: Direction, label: str
        ) -> tuple[tuple[int, int], Direction] | list | None:
            """Leg 列を走る。完走なら (セル, 向き)、前方の見張りで止めて手前で読み直したら
            [止まったセル] (呼び出し側が引き直す)、続けられなければ None。"""
            log.info("%s: %s", label, describe_legs(legs))
            chunks = leg_chunks(legs, cell)
            for stop, axis in ([] if args.turn_in_place else manager.forced_stops):
                log.info("  補正のため停止 (#168): %s で%sを補正してから進む", stop, axis)
            for chunk in chunks:
                head = chunk[0]
                if args.turn_in_place:
                    facing = turn_to(facing, head.direction)
                correct_at(cell, facing)
                # 進路確認は**いま居るセルから見える範囲だけ**。まとまりの 2 本目以降は
                # 画角の外なので、観測済みの地図に賭けることになる (#89 と同じ扱い)。
                if not path_is_clear(head.direction, facing, head.cells):
                    return None
                motion.start_path_cells([
                    (leg.cells, 0 if args.turn_in_place
                     else quarter_turns(facing, leg.direction))
                    for leg in chunk
                ])
                cells = sum(leg.cells for leg in chunk)
                # 実測の集計は**進行軸で分ける**。旋回レスでは南北が機体の前後軸、
                # 東西が左右軸になり、所要時間が違いうる (時間定数の校正に要る)。
                # 繋いだ動作は軸が混ざるので別の名前で数える。
                if len(chunk) > 1:
                    kind = f"chain{len(chunk)}"
                else:
                    axis_name = ("ns" if head.direction in (Direction.N, Direction.S)
                                 else "ew")
                    kind = f"{axis_name}{head.cells}"
                dest = cell
                for leg in chunk:
                    for _ in range(leg.cells):
                        dest = maze.neighbor(*dest, leg.direction)
                recovered_cell[0] = None
                if not move_was_clean(
                        "->".join(f"{leg.direction.name}へ{leg.cells}" for leg in chunk),
                        timeout=motion_timeout_s(cells, corners=len(chunk) - 1), kind=kind,
                        cell=dest, travel=chunk[-1].direction):
                    if blocked_alarm[0] is None or args.max_replans <= 0:
                        return None
                    here = handle_blocked(facing)
                    return None if here is None else [here]
                if len(chunk) > 1:
                    log.info("  止まらずに曲がった回数 %d", motion.corners)
                if recovered_cell[0] is not None:
                    return [recovered_cell[0]]      # 回復した所から引き直す (#181)
                cell = dest
            return (cell, facing)

        # -- 状態機械を回す -----------------------------------------------------
        t_run = time.monotonic()
        manager.start_search(time.monotonic())
        log.info("[走行 1] 探索ラン開始")
        pose = search_to_goal()
        log.info("探索ラン %.1fs", time.monotonic() - t_run)
        aborted = pose is None
        if pose is None:
            manager.abort()
        while manager.phase is not RunPhase.FINISHED:
            cell, facing = pose
            home = manager.goal_reached(time.monotonic(), cell, facing)
            if home is None:
                break
            log.info("復帰 (%s)", manager.summary(time.monotonic()))
            pose = execute_legs(home, cell, facing, "復帰経路")
            if pose is None:
                aborted = True
                manager.abort()
                break
            legs = manager.home_reached(time.monotonic(), pose[1])
            if legs is None:
                break
            # 競技規定 3-4: 始点に戻って自動的に再スタートする場合、始点で 2 秒以上
            # 停止しなければならない。持ち時間から確実に引かれるが、削ってはいけない。
            log.info("[走行 %d] 始点で %.1fs 停止 (規定 3-4)",
                     manager.runs_used, manager.restart_dwell_s)
            time.sleep(manager.restart_dwell_s)
            log.info("[走行 %d] 最速ラン開始 (見積 %.1fs)",
                     manager.runs_used, manager.estimate_s(legs, origin=maze.start))
            t_run = time.monotonic()
            pose = execute_legs(legs, maze.start, pose[1], "最速経路")
            if pose is None:
                aborted = True
                manager.abort()
                break
            log.info("[走行 %d] 最速ラン %.1fs", manager.runs_used, time.monotonic() - t_run)

        if aborted:
            snapshot("aborted")        # 中断で終わった最後の状態 (#153)
        log.info("終了: %s", manager.summary(time.monotonic()))
        if timings:
            log.info("動作あたりの実測時間 (RunManager の見積もり定数の校正用):")
            for kind in sorted(timings):
                vals = timings[kind]
                per = ""
                for prefix in ("cells", "ns", "ew"):
                    if kind.startswith(prefix) and kind[len(prefix):].isdigit():
                        n = int(kind[len(prefix):])
                        per = f" / 1セルあたり {sum(vals) / len(vals) / n:.2f}s"
                log.info("  %-8s n=%2d 平均 %.2fs (最小 %.2f 最大 %.2f)%s",
                         kind, len(vals), sum(vals) / len(vals), min(vals), max(vals), per)
            # 時間定数の当てはめ: 同じ軸の 1 セルと n セルから「1 セルあたり」と
            # 「区間 1 本あたりの固定費」を分ける (連続直進はランプの固定費を償却する)
            for axis, name in (("ns", "南北 (前後軸)"), ("ew", "東西 (左右軸)")):
                points = sorted((int(k[len(axis):]), sum(v) / len(v))
                                for k, v in timings.items()
                                if k.startswith(axis) and k[len(axis):].isdigit())
                if len(points) >= 2:
                    (n1, t1), (n2, t2) = points[0], points[-1]
                    per_cell = (t2 - t1) / (n2 - n1)
                    fixed = t1 - per_cell * n1
                    log.info("  -> %s: 1セルあたり %.2fs + 区間あたり %.2fs "
                             "(%dセルと%dセルから)", name, per_cell, fixed, n1, n2)
        log.info("判明した迷路:\n%s", maze.to_ascii())
        if survey:
            # 探索中の観測に、確定した地図から正解ラベルを貼る (#78)。走行を
            # 増やさずに校正データが 1 セッションぶん貯まる。
            rows, skipped = label_run(survey, truth or maze)
            path = f"{args.save_frames}_labels.csv"
            write_rows(path, rows)
            log.info("校正データ: %s に %d フレーム / %d ラベル (正解は%s)%s",
                     path, len(survey), len(rows),
                     "既知形状" if truth else "走行後の地図",
                     "" if not skipped else
                     f" / 迷路の外を見た {skipped} スロットは除外")
            log.info("  解析: python -m scripts.survey_report %s", path)
        if aborted:
            log.error("中断で終わった (終了コード %d)", EXIT_ABORTED)
            return EXIT_ABORTED
        if args.save_run_config:
            save_this_run(sys.argv[1:])
    return 0


def save_this_run(argv: list[str]) -> None:
    """完走したコマンドを当日の走行設定に書く (#79)。ピンの上書きは既存から引き継ぐ。"""
    import dataclasses
    import datetime

    from krilly.config.loader import (
        RUN_CONFIG_PATH,
        RunConfig,
        load_run_config,
        save_run_config,
    )

    cfg = RunConfig("speed_run", run_args_to_save(argv),
                    saved_at=datetime.datetime.now().isoformat(timespec="seconds"))
    if RUN_CONFIG_PATH.exists():
        try:
            old = load_run_config()
            cfg = dataclasses.replace(cfg, button_gpio=old.button_gpio,
                                      buzzer_gpio=old.buzzer_gpio,
                                      buzzer_passive=old.buzzer_passive)
        except (ValueError, KeyError, OSError):
            pass
    path = save_run_config(cfg)
    log.info("当日の走行設定を保存した: %s", path)
    log.info("  python -m scripts.speed_run %s", " ".join(cfg.args))


if __name__ == "__main__":
    sys.exit(main())
