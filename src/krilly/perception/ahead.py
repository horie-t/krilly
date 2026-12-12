"""走りながら、これから通るセルの境目に壁が写っていないかを確かめる (issue #188)。

止まらずに走ると、動き出す前の進路チェック (``path_is_clear``) だけでは足りない —
長い直線の途中で推定がずれていたり、地図が間違っていたりすると、次の境目の壁に
そのまま突っ込む。そこで**毎フレーム**、進む向きの境目の位置に壁の帯が写って
いないかを見る。

**計画した経路は開いている境目しか通らない**ので、経路上の境目に壁が見えたら、
地図と照らし合わせるまでもなく異常 (推定のずれか地図の誤り)。行き先のセルの向こう
側の境目は正当に壁がありうるので、呼び出し側が対象から外す。

画面の中央には**機体自身**が写っている (:data:`AHEAD_ROBOT_RECT`)。境目の
帯は「セルの内側」(左右の帯の間、または前後の帯の間) で測り、機体とテープ (緑) の
画素は数えない。前進なら機体から約 70 mm より遠い境目しか見えない — 0.30 m/s で止まる
のに 75 mm、遅れの分 (約 70 ms) が 21 mm なので、境目が約 200 mm 先に見え始めてから
約 110 mm になるまでの間 (約 10 フレーム) に見つけることになる。

ここは純計算: :func:`ahead_profiles` が 1 枚から「行ごと・列ごとの赤の画素と見えて
いる画素の数」を作り、:func:`boundary_fraction` が、機体からの距離を与えられた境目の
位置の赤の割合を返す。どの境目を見るか (経路上か、どれだけ先か) は呼び出し側が決める。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from krilly.perception.red_wall import (
    RedDetectorConfig,
    WhiteYellowConfig,
    red_mask,
    white_yellow_mask,
)
from krilly.perception.wall_detect import (
    BACK,
    CALIBRATED_BANDS,
    CALIBRATED_GEOMETRY,
    CALIBRATED_RED,
    FRONT,
    LEFT,
    RIGHT,
    CameraGeometry,
    Roi,
)


#: 前方の見張りで数えない機体の範囲 (960x720 の画素)。**``axis_yaw.CALIBRATED_ROBOT_RECT``
#: (x 350〜635 / y 255〜600) を使い回さない**: あれは線分の検出から機体まわりを広めに
#: 除くためのもので、下側が実物より 110 px (約 65 mm) 広く、後ろ向きに動くときに
#: 機体から 140 mm より近い境目が見えなかった (南へ 1 セルの動作で確かめた回数 0)。
#: 保存画像 (2026-11-28、黒い紙の迷路) で写っている機体は x 377〜585 / y 257〜490
#: (下端の黒い縁を含む)。そこから 5〜15 px の余裕を取った。機体の中心からの距離に直すと
#: 前 72 / 後ろ 80 / 左右 68〜69 mm で、後ろの縁は ``AheadWatchConfig.min_distance_m``
#: (80 mm) と同じ。旧い範囲は ``axis_yaw.CALIBRATED_ROBOT_RECT``。
AHEAD_ROBOT_RECT = Roi(365, 250, 230, 255)


@dataclass(frozen=True)
class AheadConfig:
    red: RedDetectorConfig = CALIBRATED_RED
    #: セルの内側として使う範囲を、左右 (前後) の帯の内側の縁からさらに内へ寄せる量 [px]
    #: (横の壁の帯や柱を数えないため)。
    inset_px: int = 8
    #: 境目の位置の前後に探す幅 [px]。推定の進行方向の誤り (#187: 7 セルで 13〜20 mm) と
    #: 帯の幅 (12 mm ≈ 20 px) を見込む。
    window_px: int = 30
    #: 見えている画素がこの割合に満たない行 (列) は判定に使わない (機体に隠れている)。
    min_visible: float = 0.25
    #: 数えない機体の範囲。
    robot_rect: Roi = AHEAD_ROBOT_RECT
    #: 白・黄の壁上面も数える (始点・終点の周り、#125。**黒い床専用**)。None なら赤だけ。
    #: 止まって読む :class:`WallDetector` と同じ設定を渡すこと (``--white-tops``)。
    white: WhiteYellowConfig | None = None
    #: 横に数える範囲を塊に分ける幅 [px] (横ずれに合わせて範囲を動かす単位、約 5 mm)。
    block_px: int = 8
    #: 横ずれに合わせて範囲を動かせる量 [mm]。``AheadWatchConfig.max_lane_offset_m``
    #: (40 mm) を超えている間は見ないので、それより少し広く数えておく。
    max_shift_mm: float = 45.0


@dataclass
class AheadProfiles:
    """1 枚から作る、帯に沿った赤の画素と見えている画素の数。

    前後に進むときの境目は横向きの線 (画像の行)、左右に進むときは縦向きの線 (列)。
    **横方向は ``block_px`` ごとの塊に分けて数えておく** — 機体が通り道から横にずれて
    いると、通り道の上の境目は画像の上でもずれて写るので、数える範囲をそのぶん
    動かす (:func:`boundary_fraction` の ``lane_m``)。固定の範囲で数えると、角の直後に
    横にずれている間、**隣のセルの壁 (正しく在る壁) の端が範囲に入った** (後ろ向きで
    最大 0.33、2026-11-29 の再生)。

    - ``rows_red`` / ``rows_vis``: (行, 塊) — 前後に進むとき。塊 ``i`` は列
      ``rows_x0 + i * block_px`` から ``block_px`` 列。
    - ``cols_red`` / ``cols_vis``: (塊, 列) — 左右に進むとき。塊 ``i`` は行
      ``cols_y0 + i * block_px`` から。
    - ``rows_base`` / ``cols_base``: 横ずれ 0 のときに数える範囲 [始め, 終わり) (画素)。
    """

    rows_red: np.ndarray
    rows_vis: np.ndarray
    rows_x0: int
    rows_base: tuple[int, int]
    cols_red: np.ndarray
    cols_vis: np.ndarray
    cols_y0: int
    cols_base: tuple[int, int]
    block_px: int


def _red_and_visible(bgr: np.ndarray, x0: int, y0: int,
                     cfg: AheadConfig) -> tuple[np.ndarray, np.ndarray]:
    """切り出した ``bgr`` (元の画像の (x0, y0) から) の赤のマスクと、数えてよい画素
    (機体とテープを除く)。どちらも uint8 (0/1)。"""
    h, w = bgr.shape[:2]
    red = (red_mask(bgr, cfg.red) > 0).view(np.uint8)
    # テープ (``wall_end.tape_mask`` と同じ範囲: H は両端を含まず、S は下限を含まない)。
    # numpy の比較より inRange の方が速い (全画面で 3.1 -> 約 0.3 ms、Pi 5)
    from krilly.perception.wall_end import TAPE_H, TAPE_S_MIN

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    tape = cv2.inRange(hsv, np.array([TAPE_H[0] + 1, TAPE_S_MIN + 1, 0], np.uint8),
                       np.array([TAPE_H[1] - 1, 255, 255], np.uint8))
    vis = (tape == 0).view(np.uint8)
    r = cfg.robot_rect
    ry0, ry1 = max(0, r.y - y0), max(0, min(h, r.y + r.h - y0))
    rx0, rx1 = max(0, r.x - x0), max(0, min(w, r.x + r.w - x0))
    vis[ry0:ry1, rx0:rx1] = 0
    return red, vis


def _block_sum(m: np.ndarray, bp: int, axis: int) -> np.ndarray:
    """0/1 の画像を ``axis`` の向きに ``bp`` 画素ずつ足す (resize の面積平均 × bp、整数で正確)。"""
    f = m.astype(np.float32)
    h, w = f.shape
    size = (w // bp, h) if axis == 1 else (w, h // bp)
    return np.rint(cv2.resize(f, size, interpolation=cv2.INTER_AREA) * bp).astype(np.float32)


def _span(lo: int, hi: int, margin: int, block: int, limit: int) -> tuple[int, int]:
    """[lo, hi) を左右に ``margin`` 広げ、塊の幅の倍数にそろえて [0, limit) に収める。"""
    a = max(0, lo - margin)
    b = min(limit, hi + margin)
    b = a + (b - a) // block * block
    return a, b


def ahead_profiles(bgr: np.ndarray, shifts_px: dict[str, int] | None = None,
                   config: AheadConfig | None = None) -> AheadProfiles:
    """1 枚から、セルの内側の行ごと・列ごとの赤の画素と見えている画素の数を作る。

    ``shifts_px`` は帯のずれ (旧い使い方)。横ずれは :func:`boundary_fraction` の
    ``lane_m`` で扱うので、ふつうは渡さない (両方使うと二重にずらす)。
    """
    cfg = config or AheadConfig()
    sh = shifts_px or {}
    h, w = bgr.shape[:2]
    bp = cfg.block_px
    # 横ずれ 0 のときのセルの内側: 左右の帯の内側の縁の間 (列)、前後の帯の内側の縁の間 (行)
    c0 = max(0, CALIBRATED_BANDS[LEFT][1] + sh.get(LEFT, 0) + cfg.inset_px)
    c1 = min(w, CALIBRATED_BANDS[RIGHT][0] + sh.get(RIGHT, 0) - cfg.inset_px)
    r0 = max(0, CALIBRATED_BANDS[FRONT][1] + sh.get(FRONT, 0) + cfg.inset_px)
    r1 = min(h, CALIBRATED_BANDS[BACK][0] + sh.get(BACK, 0) - cfg.inset_px)
    # 横ずれのぶん動かせるように、両側に余分に数えておく
    margin = int(np.ceil(cfg.max_shift_mm * max(CALIBRATED_GEOMETRY.px_per_mm_x,
                                                CALIBRATED_GEOMETRY.px_per_mm_y)))
    xa, xb = _span(c0, c1, margin, bp, w)
    ya, yb = _span(r0, r1, margin, bp, h)
    # 赤と見えている画素は全画面で 1 回だけ求めて切り出す (2 本の帯は中央で重なるので)
    red, vis = _red_and_visible(bgr, 0, 0, cfg)
    red_c, vis_c = red[:, xa:xb], vis[:, xa:xb]                    # 前後に進むとき (行)
    red_r, vis_r = red[ya:yb, :], vis[ya:yb, :]                    # 左右に進むとき (列)
    if cfg.white is not None:
        # 白は帯に**直交する**向きのトップハットで読む (#125) ので、帯の向きごとに作る。
        # 境目の帯は、前後に進むとき横長・左右に進むとき縦長
        # 帯に**沿った**向きは 4 画素おきで足りる (16.6 -> 13.2 ms/枚、Pi 5。赤だけなら 8.6)
        st = 4
        wc = white_yellow_mask(np.ascontiguousarray(bgr[:, xa:xb:st]), cfg.white, False) > 0
        wr = white_yellow_mask(np.ascontiguousarray(bgr[ya:yb:st, :]), cfg.white, True) > 0
        red_c = red_c | np.repeat(wc, st, axis=1)[:, :xb - xa]
        red_r = red_r | np.repeat(wr, st, axis=0)[:yb - ya, :]
    rc = _block_sum(red_c & vis_c, bp, axis=1)      # (行, 塊)
    vc = _block_sum(vis_c, bp, axis=1)
    rr = _block_sum(red_r & vis_r, bp, axis=0)      # (塊, 列)
    vr = _block_sum(vis_r, bp, axis=0)
    return AheadProfiles(rows_red=rc, rows_vis=vc, rows_x0=xa, rows_base=(c0, c1),
                         cols_red=rr, cols_vis=vr, cols_y0=ya, cols_base=(r0, r1),
                         block_px=bp)


#: 主軸の向き (``CellMotion`` の ``axis_k``: 0=前 / +1=左 / -1=右 / 2=後) -> (行か列か, 符号)
#: 画像の上が車体の前 (+x)、左が車体の左 (+y)。
_AXIS = {0: ("rows", -1), 2: ("rows", +1), 1: ("cols", -1), -1: ("cols", +1), 3: ("cols", +1)}

#: 主軸の向き -> 横ずれ ``lane_m`` (進む向きの左を + とした、通り道からのずれ) を、数える
#: 範囲を動かす画素の向きに直す符号。機体が通り道の左にずれていれば、通り道は機体から
#: 見て右に写る。前へ進むとき右は画像の右 (+列)、後ろへ進むときは画像の左、左へ進む
#: ときは画像の上 (−行)、右へ進むときは画像の下。
_LANE_SIGN = {0: +1, 2: -1, 1: -1, -1: +1}


def boundary_fraction(prof: AheadProfiles, axis_k: int, distance_m: float,
                      config: AheadConfig | None = None,
                      geometry: CameraGeometry | None = None,
                      lane_m: float = 0.0) -> float | None:
    """主軸 ``axis_k`` の向きに ``distance_m`` 先の境目の位置の、赤の割合 (0〜1)。

    境目の位置の ±``window_px`` の行 (列) のうち、見えている画素が十分ある所の
    「赤の画素 / 見えている画素」の最大。画面の外か、機体に隠れていて見えなければ None。

    ``lane_m`` は機体の通り道からの横ずれ (進む向きの左が +、``AheadWatch`` が推定から
    出す)。数える範囲 (セルの内側) をそのぶん通り道の側へ動かす。
    """
    cfg = config or AheadConfig()
    g = geometry or CALIBRATED_GEOMETRY
    k = ((axis_k + 1) % 4) - 1                       # 0 / +1 / 2 / -1 にそろえる
    kind, sign = _AXIS[k]
    if kind == "rows":
        center, ppm = g.cell_center[1], g.px_per_mm_y
        cross_ppm, origin, base = g.px_per_mm_x, prof.rows_x0, prof.rows_base
        red, vis = prof.rows_red, prof.rows_vis          # (行, 塊)
    else:
        center, ppm = g.cell_center[0], g.px_per_mm_x
        cross_ppm, origin, base = g.px_per_mm_y, prof.cols_y0, prof.cols_base
        red, vis = prof.cols_red.T, prof.cols_vis.T      # (列, 塊)
    # 横に数える範囲: 横ずれ 0 の範囲を通り道の側へ動かし、塊の単位で選ぶ
    shift = _LANE_SIGN[k] * lane_m * 1000.0 * cross_ppm
    bp = prof.block_px
    b0 = int(round((base[0] + shift - origin) / bp))
    b1 = int(round((base[1] + shift - origin) / bp))
    b0, b1 = max(0, b0), min(red.shape[1], b1)
    if b1 <= b0:
        return None
    red = red[:, b0:b1].sum(axis=1)
    vis = vis[:, b0:b1].sum(axis=1)
    # 境目の位置の前後
    pos = center + sign * distance_m * 1000.0 * ppm
    lo, hi = int(round(pos)) - cfg.window_px, int(round(pos)) + cfg.window_px + 1
    if hi <= 0 or lo >= len(red):
        return None
    lo, hi = max(0, lo), min(len(red), hi)
    full = float(vis.max()) if len(vis) else 0.0
    if full <= 0:
        return None
    ok = vis[lo:hi] >= cfg.min_visible * full
    if not ok.any():
        return None
    return float((red[lo:hi][ok] / vis[lo:hi][ok]).max())
