"""前方の境目の見張り (#188) のテスト。"""

from __future__ import annotations

import math

import numpy as np
import pytest

from krilly.app.ahead_watch import AheadWatch, AheadWatchConfig
from krilly.perception.ahead import ahead_profiles, boundary_fraction
from krilly.perception.wall_detect import CALIBRATED_GEOMETRY, DEFAULT_FRAME_SIZE

W, H = DEFAULT_FRAME_SIZE
G = CALIBRATED_GEOMETRY
RED = (0, 0, 255)


def frame_with_crossing_wall(ahead_mm: float) -> np.ndarray:
    """車体の前方 ``ahead_mm`` に、通り道を横切る壁の帯 (12 mm) を描く。"""
    img = np.zeros((H, W, 3), np.uint8)
    y = G.cell_center[1] - ahead_mm * G.px_per_mm_y
    img[int(y - 10):int(y + 10), :] = RED
    return img


def test_crossing_wall_is_read_at_its_distance_and_not_elsewhere():
    prof = ahead_profiles(frame_with_crossing_wall(150.0))
    assert boundary_fraction(prof, 0, 0.150) == pytest.approx(1.0)
    assert boundary_fraction(prof, 0, 0.090) == pytest.approx(0.0)    # 60 mm 手前には無い
    assert boundary_fraction(prof, 2, 0.150) == pytest.approx(0.0)    # 後ろには無い


def test_wall_hidden_by_the_robot_is_not_judged():
    prof = ahead_profiles(frame_with_crossing_wall(10.0))              # 機体の真上
    assert boundary_fraction(prof, 0, 0.010) is None


def watch_step(watch, wall_mm, x=0.0, ref_x=0.36):
    """東向き (φ=0) に進む機体。``wall_mm`` 先に壁の帯が写っている 1 フレーム。"""
    prof = ahead_profiles(frame_with_crossing_wall(wall_mm))
    return watch.check(prof, (x, 0.0, 0.0), (ref_x, 0.0, 0.0), 0, 0.0)


def test_wall_on_the_path_stops_after_two_frames():
    watch = AheadWatch()
    # 機体はセル中央 (x=0)、行き先は 2 セル先 → 90 mm と 270 mm 先の境目は通り道
    assert watch_step(watch, 90.0) is None              # 1 フレーム目はまだ
    alarm = watch_step(watch, 90.0)
    assert alarm is not None and alarm.distance_m == pytest.approx(0.09)
    assert watch.alarm is alarm


def test_wall_beyond_the_destination_is_ignored():
    watch = AheadWatch()
    # 行き先は 1 セル先 (x=0.18) → その向こうの境目 (270 mm 先) は見ない
    for _ in range(3):
        assert watch_step(watch, 270.0, ref_x=0.18) is None
    assert watch.alarm is None


def test_observe_only_records_but_does_not_ask_to_stop():
    from krilly.app.motion_fusion import MotionFusion
    from krilly.localization.delayed_fusion import FusionConfig
    from krilly.localization.estimator import DeadReckoning

    class FakeLogger:
        def __init__(self, *a, **k):
            self.frames = 0
        def start(self):
            pass
        def stop(self):
            pass

    watch = AheadWatch(AheadWatchConfig(observe_only=True))
    fuser = MotionFusion(None, None, DeadReckoning(), FusionConfig(), ahead=watch,
                         logger_factory=FakeLogger)
    watch_step(watch, 90.0)
    watch_step(watch, 90.0)
    assert watch.alarm is not None and fuser.ahead_stop is None
    watch.cfg = AheadWatchConfig(observe_only=False)
    assert fuser.ahead_stop is watch.alarm


def test_not_judged_while_still_off_the_new_legs_lane():
    """止まらずに曲がるとき: 次の脚の向きに切り替わっても、通り道に乗るまでは見ない。"""
    watch = AheadWatch()
    prof = ahead_profiles(frame_with_crossing_wall(90.0))
    # 次の脚は東向き (φ=0) で y=0 を通る。機体はまだ 60 mm 南 (前の脚の上)
    for _ in range(3):
        assert watch.check(prof, (0.0, -0.06, 0.0), (0.36, 0.0, 0.0), 0, 0.0) is None
    assert watch.alarm is None and watch.off_lane == 3
    # 通り道に乗ったら見る
    watch.check(prof, (0.0, -0.01, 0.0), (0.36, 0.0, 0.0), 0, 0.0)
    assert watch.check(prof, (0.0, -0.01, 0.0), (0.36, 0.0, 0.0), 0, 0.0) is not None


# --- 横ずれに合わせて数える範囲を動かす (2026-11-29) ------------------------------
def frame_with_side_piece(axis_k: int, dist_mm: float, side: int) -> np.ndarray:
    """``axis_k`` の向きに ``dist_mm`` 先の境目の位置に、数える範囲の片側 (``side``: −1 =
    画像の左/上、+1 = 右/下) の縁から 48 px (約 29 mm) だけ入り込んだ壁の切れ端 (隣のセルの
    壁の端) を描く。横に 35 mm ずれていれば、入り込む幅はそれより小さい。"""
    img = np.zeros((H, W, 3), np.uint8)
    if axis_k in (0, 2):
        y = G.cell_center[1] + (-1 if axis_k == 0 else 1) * dist_mm * G.px_per_mm_y
        x0, x1 = (300, 395) if side < 0 else (562, 660)
        img[int(y - 10):int(y + 10), x0:x1] = RED
    else:
        x = G.cell_center[0] + (-1 if axis_k == 1 else 1) * dist_mm * G.px_per_mm_x
        y0, y1 = (190, 286) if side < 0 else (455, 550)
        img[y0:y1, int(x - 10):int(x + 10)] = RED
    return img


@pytest.mark.parametrize("axis_k, lane_mm, side", [
    # 後ろへ進んでいて、通り道の右 (lane < 0) にずれている: 通り道は進む向きの左 =
    # 後ろ向きでは画像の右に写るので、範囲は右へ動き、画像の左に入り込んだ端は外れる
    # (2026-11-29 の再生の最悪の例: (7,7) から南へ、横 −35 mm)
    (2, -35.0, -1),
    (0, +35.0, -1),     # 前へ、通り道の左にずれている -> 通り道は右 -> 範囲は右へ、左の端は外れる
    (1, +35.0, +1),     # 左へ、通り道の左 (= 機体の後ろ) -> 通り道は前 = 画像の上 -> 下の端は外れる
    (-1, +35.0, -1),    # 右へ、通り道の左 (= 機体の前) -> 通り道は後ろ = 画像の下 -> 上の端は外れる
])
def test_lane_shift_drops_the_neighbours_wall_end(axis_k, lane_mm, side):
    """角の直後に横にずれているとき、隣のセルの壁の端を経路上の境目と取り違えない。"""
    prof = ahead_profiles(frame_with_side_piece(axis_k, 90.0, side))
    fixed = boundary_fraction(prof, axis_k, 0.090)
    moved = boundary_fraction(prof, axis_k, 0.090, lane_m=lane_mm / 1000.0)
    assert fixed is not None and fixed >= 0.15          # 範囲を動かさないと拾う
    assert moved is not None and moved < 0.05           # 動かせば外れる
    # 逆向きにずれていたら、その端はむしろ範囲の奥へ入る (符号の確かめ)
    assert boundary_fraction(prof, axis_k, 0.090, lane_m=-lane_mm / 1000.0) > fixed


@pytest.mark.parametrize("axis_k", [0, 2])
@pytest.mark.parametrize("lane_mm", [-40.0, 0.0, +40.0])
def test_a_wall_across_the_path_is_read_whatever_the_lane_offset(axis_k, lane_mm):
    img = np.zeros((H, W, 3), np.uint8)
    y = G.cell_center[1] + (-1 if axis_k == 0 else 1) * 150.0 * G.px_per_mm_y
    img[int(y - 10):int(y + 10), :] = RED
    frac = boundary_fraction(ahead_profiles(img), axis_k, 0.150, lane_m=lane_mm / 1000.0)
    assert frac == pytest.approx(1.0)


# --- 白い壁上面 (#125、2026-12-12 の会場でゴールの白い壁に衝突) ------------------
@pytest.mark.parametrize("axis_k", [0, 2, 1, -1])
def test_white_wall_is_seen_only_with_white_tops(axis_k):
    from krilly.perception.ahead import AheadConfig
    from krilly.perception.wall_detect import CALIBRATED_WHITE_YELLOW

    img = np.full((H, W, 3), 30, np.uint8)
    if axis_k in (0, 2):
        y = G.cell_center[1] + (-1 if axis_k == 0 else 1) * 120.0 * G.px_per_mm_y
        img[int(y - 10):int(y + 10), :] = (230, 230, 230)
    else:
        x = G.cell_center[0] + (-1 if axis_k == 1 else 1) * 120.0 * G.px_per_mm_x
        img[:, int(x - 10):int(x + 10)] = (230, 230, 230)
    cfg = AheadConfig(white=CALIBRATED_WHITE_YELLOW)
    assert boundary_fraction(ahead_profiles(img), axis_k, 0.120) == pytest.approx(0.0)
    assert boundary_fraction(ahead_profiles(img, config=cfg), axis_k, 0.120) > 0.9


def test_a_broad_bright_wall_face_is_not_a_white_top():
    """壁の白い側面のような幅の広い明るい面は、上面と数えない (トップハット)。"""
    from krilly.perception.ahead import AheadConfig
    from krilly.perception.wall_detect import CALIBRATED_WHITE_YELLOW

    img = np.full((H, W, 3), 30, np.uint8)
    y = G.cell_center[1] - 120.0 * G.px_per_mm_y
    img[int(y - 40):int(y + 40), :] = (200, 200, 200)
    prof = ahead_profiles(img, config=AheadConfig(white=CALIBRATED_WHITE_YELLOW))
    assert boundary_fraction(prof, 0, 0.120) < 0.1


def test_motion_fusion_follows_the_detectors_white_tops():
    from krilly.app.motion_fusion import MotionFusion
    from krilly.localization.delayed_fusion import FusionConfig
    from krilly.localization.estimator import DeadReckoning
    from krilly.perception.wall_detect import WallDetector, calibrated_config

    seen = []

    class FakeLogger:
        def __init__(self, *a, **k):
            seen.extend(v for v in (*a, *k.values()) if hasattr(v, "do_ahead"))

    for white in (False, True):
        MotionFusion(None, WallDetector(calibrated_config(white_tops=white)), DeadReckoning(),
                     FusionConfig(), ahead=AheadWatch(), logger_factory=FakeLogger)
    assert seen[0].ahead is None and seen[1].ahead.white is not None
