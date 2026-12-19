"""俯瞰の撮影実験 (#192): 高い位置から斜めに撮った迷路の画像で、辺ごとに壁を読めるかを測る。

純計算 (画像と迷路と姿勢を受け取る)。撮影は ``scripts.overview_shot``、まとめは
``scripts.overview_report``。

座標: 迷路の座標 [mm] でセル (i, j) の中央が (i·180, j·180)、東が +x・北が +y・上が +z。
壁の上面はすべて高さ 50 mm の平面にあり、カメラはそれより高いので**上面は隠れない**
(読めるかは解像度で決まる、#192)。

- :class:`CameraModel`: 内部 (焦点距離・中心・歪み) と外部 (位置・方位・俯角・回転) から
  迷路の点を画像へ写す。内部の既定値は公称値 (Camera Module 3 の標準 4.74 mm / Wide
  2.75 mm、画素 1.4 µm)。Wide は歪みが大きいので、正しく測るには較正した値を渡すこと
- :func:`edge_score`: 辺の壁の上面の中心線に沿って「赤さ」(``R − G``) を拾い、中央値を返す。
  柱 (両端 12 mm + 余裕) は数えない — 柱の上面は会場で白のことがある
- :func:`refine_pose`: **近くの**辺 (正解の迷路で壁あり/なしが分かっているもの) に赤さが
  乗るように姿勢を合わせる (Nelder–Mead)。#194 で実際にやる「近くで向きを当てはめて
  遠くを読む」と同じ形。mm-7 の記録では「仰角 0.2° のずれが 1 セルのずれ」なので、
  撮った画像ごとに合わせ直すのは必須
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from krilly.solver.maze import Direction, Maze

PITCH_MM = 180.0
WALL_TOP_Z_MM = 50.0
WALL_WIDTH_MM = 12.0
#: 中心線のうち数える範囲 (辺の中央から ±、柱 6 mm と余裕を除く)
SAMPLE_HALF_MM = 72.0
SAMPLE_STEP_MM = 4.0

#: 公称の焦点距離 [mm] (センサーの型番 -> 焦点距離)。画素は 1.4 µm。
NOMINAL_FOCAL_MM = {"imx708": 4.74, "imx708_wide": 2.75}
PIXEL_MM = 0.0014


@dataclass(frozen=True)
class CameraModel:
    """ピンホール + 歪み (OpenCV の k1, k2, p1, p2, k3)。"""

    fx: float
    fy: float
    cx: float
    cy: float
    x_mm: float
    y_mm: float
    z_mm: float
    azimuth_deg: float      # 迷路の東から反時計回り
    pitch_deg: float        # 水平から下向きが +
    roll_deg: float = 0.0
    dist: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def nominal(cls, model: str, size: tuple[int, int], pos_cells: tuple[float, float],
                height_m: float, azimuth_deg: float, pitch_deg: float,
                scale: float = 1.0) -> "CameraModel":
        """公称の内部パラメータと、撮影の記録 (``overview_shot`` の JSON) から作る。"""
        f_mm = NOMINAL_FOCAL_MM.get(model, NOMINAL_FOCAL_MM["imx708"])
        f = f_mm / PIXEL_MM * scale
        w, h = size
        return cls(f, f, w / 2.0, h / 2.0, pos_cells[0] * PITCH_MM, pos_cells[1] * PITCH_MM,
                   height_m * 1000.0, azimuth_deg, pitch_deg)

    def rotation(self) -> np.ndarray:
        """迷路 -> カメラ (OpenCV: x 右 / y 下 / z 前) の回転行列。"""
        a, p, r = (math.radians(v) for v in (self.azimuth_deg, self.pitch_deg, self.roll_deg))
        fwd = np.array([math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), -math.sin(p)])
        right = np.array([math.sin(a), -math.cos(a), 0.0])
        down = np.cross(fwd, right)
        rot = np.stack([right, down, fwd])
        cr, sr = math.cos(r), math.sin(r)
        roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])
        return roll @ rot

    def matrix(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]])

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) [mm] -> (N, 2) 画素と、カメラの前にあるか (N,)。"""
        # cv2.projectPoints と同じ式を numpy で (#194: 呼び出しの手間が重く、姿勢合わせの
        # 時間の 6 割を占めていた)。カメラの後ろの点も同じように割る (front で捨てること)
        rot = self.rotation()
        c = np.array([self.x_mm, self.y_mm, self.z_mm])
        cam = (np.asarray(pts, dtype=np.float64) - c) @ rot.T
        z = cam[:, 2]
        front = z > 10.0
        z = np.where(z == 0.0, 1e-12, z)
        x, y = cam[:, 0] / z, cam[:, 1] / z
        k1, k2, p1, p2, k3 = (tuple(self.dist) + (0.0,) * 5)[:5]
        if k1 or k2 or p1 or p2 or k3:
            r2 = x * x + y * y
            radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
                    y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y)
        return np.stack([self.fx * x + self.cx, self.fy * y + self.cy], axis=1), front

    def with_offsets(self, d: np.ndarray) -> "CameraModel":
        """(dx, dy, dz [mm], d方位, d俯角, d回転 [°]) だけずらしたもの。"""
        return replace(self, x_mm=self.x_mm + d[0], y_mm=self.y_mm + d[1], z_mm=self.z_mm + d[2],
                       azimuth_deg=self.azimuth_deg + d[3], pitch_deg=self.pitch_deg + d[4],
                       roll_deg=self.roll_deg + d[5])

    def scaled(self, s: float) -> "CameraModel":
        """画像を ``s`` 倍に縮めた (拡げた) ときの内部パラメータ。"""
        return replace(self, fx=self.fx * s, fy=self.fy * s, cx=self.cx * s, cy=self.cy * s)


# -- 迷路の辺 ------------------------------------------------------------------
@dataclass(frozen=True)
class Edge:
    cell: tuple[int, int]
    direction: Direction            # N か E (共有の辺を 1 回ずつ数える) か、外周の S / W
    present: bool
    outer: bool

    def midpoint(self) -> tuple[float, float]:
        x, y = self.cell[0] * PITCH_MM, self.cell[1] * PITCH_MM
        dx, dy = self.direction.delta
        return x + dx * PITCH_MM / 2.0, y + dy * PITCH_MM / 2.0

    def along(self) -> tuple[float, float]:
        """辺の向き (単位ベクトル)。N/S の辺は東西に、E/W の辺は南北に延びる。"""
        return (1.0, 0.0) if self.direction in (Direction.N, Direction.S) else (0.0, 1.0)


def maze_edges(maze: Maze, observed=None) -> list[Edge]:
    """迷路のすべての辺を 1 回ずつ (内側は N と E、外周は 4 方向)。``observed`` を渡すと
    確定した辺だけ (``solver.maze_file.is_observed``)。"""
    from krilly.solver.maze_file import is_observed

    out = []
    n = maze.size
    for x in range(n):
        for y in range(n):
            for d in Direction:
                nb = maze.neighbor(x, y, d)
                outer = not maze.in_bounds(*nb)
                if not outer and d not in (Direction.N, Direction.E):
                    continue
                if not is_observed(maze, observed, (x, y), d):
                    continue
                out.append(Edge((x, y), d, maze.has_wall(x, y, d), outer))
    return out


@dataclass(frozen=True)
class FloorLine:
    """セルの中央を通る線 (``Edge`` と同じ形で使える)。壁の上面は格子の線の上にしか無い
    ので、ここには**どの迷路でも**壁が無い (迷路を知らない当てはめの「壁なし」の側、#194)。"""

    center: tuple[float, float]
    horizontal: bool
    present: bool = False
    outer: bool = False

    def midpoint(self) -> tuple[float, float]:
        return self.center

    def along(self) -> tuple[float, float]:
        return (1.0, 0.0) if self.horizontal else (0.0, 1.0)


def blind_targets(size: int, outer_weight: int = 4) -> list:
    """迷路を知らずに姿勢を合わせるための辺の組 (#194)。

    - 壁ありの側: **格子のすべての辺** (内側の辺は壁が有っても無くてもよい — 壁の上面は
      格子の線の上にしか無いので、合っていれば赤さが線に乗り、ずれれば床に落ちる)。
      外周の辺は必ず壁なので ``outer_weight`` 回数える (格子は周期的で、外周が無いと
      1 セルずれた所でも合う)
    - 壁なしの側: 各セルの中央を通る東西・南北の線 (:class:`FloorLine`)
    """
    walls = Maze(size)            # 外周だけ壁
    out: list = []
    for e in maze_edges(walls):
        e = replace(e, present=True)
        out += [e] * (outer_weight if e.outer else 1)
    out += [FloorLine((x * PITCH_MM, y * PITCH_MM), h)
            for x in range(size) for y in range(size) for h in (True, False)]
    return out


def edge_samples(edge: Edge, across_mm: float = 0.0,
                 step_mm: float = SAMPLE_STEP_MM) -> np.ndarray:
    """壁の上面の中心線 (から ``across_mm`` ずらした線) の上の点 (N, 3) [mm]。"""
    mx, my = edge.midpoint()
    ax, ay = edge.along()
    nx, ny = -ay, ax
    t = np.arange(-SAMPLE_HALF_MM, SAMPLE_HALF_MM + 1e-6, step_mm)
    return np.stack([mx + t * ax + across_mm * nx, my + t * ay + across_mm * ny,
                     np.full_like(t, WALL_TOP_Z_MM)], axis=1)


# -- 画像 ----------------------------------------------------------------------
def redness_map(bgr: np.ndarray, spread_px: int = 1) -> np.ndarray:
    """赤さ ``R − G`` (0 未満は 0、float32)。``spread_px`` の幅で最大値を広げる
    (細い壁の中心線が姿勢の誤差で 1 px ずれても拾えるように)。

    ``R − max(G, B)`` にしないこと (昼の光で壁の上面がマゼンタ寄りに写る、
    ``wall_end.redness`` と同じ理由)。2 値のマスクも使わない — 遠くの壁の上面は
    1 px より細く写り、薄まった赤がしきい値の下に落ちる。
    """
    g = bgr[..., 1].astype(np.int16)
    r = bgr[..., 2].astype(np.int16)
    red = np.clip(r - g, 0, 255).astype(np.float32)
    if spread_px > 0:
        k = 2 * spread_px + 1
        red = cv2.dilate(red, np.ones((k, k), np.uint8))
    return red


def _bilinear(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """画素の間を線形に補間して拾う。画面の外は端の値 (呼ぶ側で捨てること)。"""
    if img.dtype == np.float32 and img.ndim == 2 and len(uv) and img.shape[0] > 1 and img.shape[1] > 1:
        # 1 行に並べる ((N, 1) の縦長より 2.5 倍速い、Pi 5)
        m = np.ascontiguousarray(uv, dtype=np.float32).reshape(1, -1, 2)
        return cv2.remap(img, m, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(-1).astype(np.float64)
    h, w = img.shape[:2]
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - u0, v - v0
    return ((1 - fu) * (1 - fv) * img[v0, u0] + fu * (1 - fv) * img[v0, u0 + 1]
            + (1 - fu) * fv * img[v0 + 1, u0] + fu * fv * img[v0 + 1, u0 + 1])


def edge_score(red: np.ndarray, cam: CameraModel, edge: Edge) -> float | None:
    """辺の中心線に沿った赤さの中央値。画面の外 (半分以上) かカメラの後ろなら None。"""
    uv, front = cam.project(edge_samples(edge))
    h, w = red.shape[:2]
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if inside.sum() < 0.5 * len(inside):
        return None
    return float(np.median(_bilinear(red, uv[inside])))


def edge_geometry(cam: CameraModel, edge: Edge) -> dict:
    """辺の見え方: カメラからの水平距離 [m]、視線と辺の角度 [°] (0 = 視線に沿う / 90 = 直交)、
    画面の上での長さと壁の上面の幅 [px]。"""
    mx, my = edge.midpoint()
    dx, dy = mx - cam.x_mm, my - cam.y_mm
    dist = math.hypot(dx, dy)
    ax, ay = edge.along()
    cosang = abs(dx * ax + dy * ay) / max(dist, 1e-6)
    angle = math.degrees(math.acos(min(1.0, cosang)))
    ends = np.array([[mx - ax * 84, my - ay * 84, WALL_TOP_Z_MM],
                     [mx + ax * 84, my + ay * 84, WALL_TOP_Z_MM],
                     [mx - ay * 6, my + ax * 6, WALL_TOP_Z_MM],
                     [mx + ay * 6, my - ax * 6, WALL_TOP_Z_MM]])
    uv, _ = cam.project(ends)
    line = uv[1] - uv[0]
    length = float(np.linalg.norm(line))
    across = uv[3] - uv[2]
    # 壁の上面の太さは、画面の上の壁の線に**直交する**成分 (斜めに見た辺では、12 mm の
    # 横幅の大部分が線に沿った向きに写り、太さには効かない)
    if length > 1e-9:
        u = line / length
        width = float(np.linalg.norm(across - np.dot(across, u) * u))
    else:
        width = float(np.linalg.norm(across))
    return {"dist_m": dist / 1000.0, "angle_deg": angle, "length_px": length, "width_px": width}


# -- 姿勢の当てはめ ---------------------------------------------------------------
def nelder_mead(f, x0: np.ndarray, step: np.ndarray, iters: int = 300, tol: float = 1e-4):
    """小さな Nelder–Mead (最小化)。scipy に頼らない。"""
    n = len(x0)
    pts = [x0.astype(float)] + [x0 + np.eye(n)[i] * step[i] for i in range(n)]
    vals = [f(p) for p in pts]
    for _ in range(iters):
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) <= tol * (abs(vals[0]) + 1e-9):
            break
        cen = np.mean(pts[:-1], axis=0)
        xr = cen + (cen - pts[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = cen + 2.0 * (cen - pts[-1])
            fe = f(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            xc = cen + 0.5 * (pts[-1] - cen)
            fc = f(xc)
            if fc < vals[-1]:
                pts[-1], vals[-1] = xc, fc
            else:
                pts = [pts[0]] + [pts[0] + 0.5 * (p - pts[0]) for p in pts[1:]]
                vals = [vals[0]] + [f(p) for p in pts[1:]]
    i = int(np.argmin(vals))
    return pts[i], vals[i]


def _batch_scores(red: np.ndarray, cam: CameraModel, samples: np.ndarray,
                  n_per: int) -> np.ndarray:
    """辺ごとの赤さの中央値を一度の射影でまとめて出す (``samples`` は辺ごとに ``n_per`` 点ずつ)。
    半分以上が画面の外かカメラの後ろの辺は NaN。"""
    uv, front = cam.project(samples)
    h, w = red.shape[:2]
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    vals = _bilinear(red, uv).reshape(-1, n_per)
    ok = inside.reshape(-1, n_per)
    n_ok = ok.sum(axis=1)
    med = np.full(len(vals), np.nan)
    full = n_ok == n_per                      # ほとんどの辺はこちら (nanmedian は遅い)
    if full.any():
        med[full] = np.median(vals[full], axis=1)
    part = (n_ok >= 0.5 * n_per) & ~full
    if part.any():
        med[part] = np.nanmedian(np.where(ok[part], vals[part], np.nan), axis=1)
    return med


def refine_pose(bgr: np.ndarray, cam: CameraModel, edges: list[Edge],
                near_m: float = 1.5, search_deg: float = 12.0,
                starts: int = 8, pos_limit_mm: float | None = None,
                sample_step_mm: float = SAMPLE_STEP_MM,
                angle_limit_deg: float | None = None) -> tuple[CameraModel, dict]:
    """近くの辺 (水平距離 ``near_m`` 以内) に赤さが乗るように姿勢を合わせる。

    目的関数 = (壁ありの辺の赤さの平均) − (壁なしの辺の赤さの平均)。

    手で測った初期値は、角度で数度・位置で数 cm ずれる。**迷路の格子はほぼ周期的なので、
    俯角が数度ずれると遠くの行が 1 セルずれた所でもそれらしく合ってしまう** (合成画像で
    俯角 +4〜6° の偽の解に 4/12 回落ちた)。そこで:

    1. 強くぼかした赤さで、方位 × 俯角を ±``search_deg`` の格子で総当たり (位置は巻尺の値)。
       家の予行 (2026-12-05) では三脚の方位が目で合わせて 4〜11° ずれていたので ±12°
    2. 上位 ``starts`` 個それぞれから 6 つ全部を Nelder–Mead で詰め、いちばん合うものを選ぶ
    3. ぼかしを弱めながら 6 つ全部 (各段で単体を作り直して 2 回)

    ``pos_limit_mm`` を与えると、水平の位置 (x, y) は初期値から ±その値までしか動かさない。
    **迷路を知らずに合わせるとき (:func:`blind_targets`) は必須**: 格子は 180 mm ごとに
    同じ形なので、外周に重みを付けても、ちょうど 1 セルずれた位置に落ちることがある
    (2026-12-12 の会場の 9 枚、ずらして 3 回ずつで 27 回中 5 回)。ロボットは自分の位置を
    数 mm で知っているので、初期値の位置を信じてよい。高さ (z) も同じ幅に縛る (縛らないと、
    家の予行 B の Wide で高さが 1 m 外れた所まで流れた)。``angle_limit_deg`` を与えると、
    3 つの角度も初期値から ±その値までに縛る。

    ``sample_step_mm`` は線に沿って赤さを拾う間隔 (粗くすると速い)。

    **迷路の外の赤は切らない** (#194、2026-12-19): 初期値の姿勢で迷路の外を切ると、浅い
    角度で床を見るので、俯角が 1° 違うだけで遠い側の境目が数十 cm 動き、本物の外周まで
    切って方位が 0.37° ずれた (合成画像、切らなければ 0.07〜0.14°)。切らなくても、外周の
    1〜2 セル外の赤い線では外れず (0.07〜0.09°)、会場・家の画像でも切る・切らないで
    結果は変わらなかった。読み (:func:`read_walls`) は線の左右 ±``band_mm`` しか見ない
    ので、外周の 25 mm より外は初めから使っていない。

    戻り値は (合わせた姿勢, 記録)。
    """
    near = [e for e in edges
            if math.hypot(e.midpoint()[0] - cam.x_mm, e.midpoint()[1] - cam.y_mm) <= near_m * 1000.0]
    pres = [e for e in near if e.present]
    absn = [e for e in near if not e.present]
    if not pres:
        return cam, {"near_edges": len(near), "note": "近くに壁が無いので合わせない"}
    base = redness_map(bgr, spread_px=1)
    n_p = len(pres)

    def clip(d):
        d = d.copy()
        if pos_limit_mm is not None:
            d[:3] = np.clip(d[:3], -pos_limit_mm, pos_limit_mm)
        if angle_limit_deg is not None:
            d[3:] = np.clip(d[3:], -angle_limit_deg, angle_limit_deg)
        return d

    def sampled(step_mm):
        n = len(edge_samples(pres[0], step_mm=step_mm))
        return n, np.concatenate([edge_samples(e, step_mm=step_mm) for e in pres + absn])

    fine = sampled(sample_step_mm)
    # 強くぼかした段 (1・2) では拾う間隔を倍にする (#194: 評価の 6 割がこの段、ぼかしが
    # 13 px あれば間隔を粗くしても目的関数はほとんど変わらない)
    coarse = sampled(2.0 * sample_step_mm)

    def objective_for(red, which=fine):
        n_per, samples = which

        def f(d):
            if pos_limit_mm is not None or angle_limit_deg is not None:
                d = clip(d)
            med = _batch_scores(red, cam.with_offsets(d), samples, n_per)
            sp, sa = med[:n_p], med[n_p:]
            sp, sa = sp[~np.isnan(sp)], sa[~np.isnan(sa)]
            if len(sp) < max(3, n_p // 3):
                return 1e6
            return -(float(np.mean(sp)) - (float(np.mean(sa)) if len(sa) else 0.0))
        return f

    d = np.zeros(6)
    before = -objective_for(base)(d)
    h = base.shape[0]
    big = max(4.0, h / 100.0)                # 1296 px で 13 px、2592 px で 26 px
    # 1. 方位 × 俯角の総当たり。上位の何個かを残す (位置が数 cm ずれていると、1 位が
    #    偽の解のことがある — 2026-12-12 の会場の 16x16 で位置が 70 mm ずれていた)
    red = cv2.GaussianBlur(base, (0, 0), big)
    f = objective_for(red, coarse)
    grid = np.arange(-search_deg, search_deg + 1e-9, 0.5)
    table = sorted((f(np.array([0, 0, 0, da, dp, 0.0])), float(da), float(dp))
                   for da in grid for dp in grid)
    seeds: list[tuple[float, float, float]] = []
    for v, da, dp in table:
        if all(max(abs(da - a), abs(dp - b)) >= 1.5 for _, a, b in seeds):
            seeds.append((v, da, dp))
        if len(seeds) >= starts:
            break
    # 2. 候補ごとに、ぼかしたまま 6 つを動かして詰め、いちばん合うものを選ぶ
    half_red = cv2.GaussianBlur(base, (0, 0), big / 2.0)
    f_half = objective_for(half_red, coarse)
    trials = []
    for _, da, dp in seeds:
        d0 = np.array([0, 0, 0, da, dp, 0.0])
        # 候補を比べるだけなので、詰め切らない (tol を 10 倍)。詰めるのは 3. で
        for fo, step in ((f, np.array([40, 40, 20, 1.0, 1.0, 1.0])),
                         (f_half, np.array([30, 30, 20, 0.7, 0.7, 0.7]))):
            d0, v = nelder_mead(fo, d0, step, tol=1e-3)
        trials.append((v, d0))
    best_v, d = min(trials, key=lambda t: t[0])
    best = next(((v, a, b) for (v, a, b), t in zip(seeds, trials) if t[1] is d), seeds[0])
    # 3. 6 つ全部
    for sigma, step in ((big / 2.0, np.array([40, 40, 40, 1.0, 1.0, 1.0])),
                        (6.0 * h / 1296, np.array([20, 20, 20, 0.5, 0.5, 0.5])),
                        (2.0, np.array([6, 6, 6, 0.3, 0.3, 0.3])),
                        (0.0, np.array([2, 2, 2, 0.1, 0.1, 0.1]))):
        red = cv2.GaussianBlur(base, (0, 0), sigma) if sigma > 0 else base
        for _ in range(2):
            d, _ = nelder_mead(objective_for(red), d, step)
    d = clip(d)
    after = -objective_for(base)(d)
    return cam.with_offsets(d), {"near_edges": len(near), "offsets": [float(v) for v in d],
                                 "contrast_before": float(before), "contrast_after": float(after),
                                 "grid_best_deg": [float(best[1]), float(best[2])]}


def pose_from_rt(base: CameraModel, rot: np.ndarray, tvec: np.ndarray) -> CameraModel:
    """OpenCV の回転 (迷路 -> カメラ) と並進から、位置・方位・俯角・回転を取り出す
    (:meth:`CameraModel.rotation` の逆)。内部パラメータは ``base`` のまま。"""
    c = -rot.T @ np.ravel(tvec)
    fwd = rot[2]
    az = math.degrees(math.atan2(fwd[1], fwd[0]))
    pitch = math.degrees(-math.asin(max(-1.0, min(1.0, fwd[2]))))
    level = replace(base, azimuth_deg=az, pitch_deg=pitch, roll_deg=0.0).rotation()
    rr = rot @ level.T
    roll = math.degrees(math.atan2(rr[1, 0], rr[0, 0]))
    return replace(base, x_mm=float(c[0]), y_mm=float(c[1]), z_mm=float(c[2]),
                   azimuth_deg=az, pitch_deg=pitch, roll_deg=roll)


def pose_from_corners(base: CameraModel, corners_px: list[tuple[float, float]],
                      maze_size: int) -> list[tuple[float, CameraModel]]:
    """画像の上の迷路の外周の 4 隅 (柱の上面) から、カメラの位置と向きを求める。

    巻尺で位置を測れないとき (会場、三脚を遠くに置いたとき) の初期値。``corners_px`` は
    外周の 4 隅を**画像の上で周りを回る順に** (どの隅から始めても、どちら回りでもよい)。
    迷路のどの隅に当たるかは分からないので、8 通り (4 つの始まり × 2 つの回り方) を
    解いて、再投影の誤差が小さい順に (誤差 [px], 姿勢) を返す。カメラの後ろに来る解は除く。
    """
    half = PITCH_MM / 2.0
    far = (maze_size - 1) * PITCH_MM + half
    world = [(-half, -half), (far, -half), (far, far), (-half, far)]    # 南西・南東・北東・北西
    obj = np.array([[x, y, WALL_TOP_Z_MM] for x, y in world], dtype=np.float64)
    img = np.array(corners_px, dtype=np.float64)
    out = []
    for order in (img, img[::-1]):
        for k in range(4):
            pts = np.roll(order, k, axis=0)
            ok, rvec, tvec = cv2.solvePnP(obj, pts, base.matrix(),
                                          np.array(base.dist, dtype=np.float64),
                                          flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                continue
            rot, _ = cv2.Rodrigues(rvec)
            cam = pose_from_rt(base, rot, tvec)
            uv, front = cam.project(obj)
            if not front.all() or cam.z_mm <= WALL_TOP_Z_MM:
                continue
            err = float(np.sqrt(np.mean(np.sum((uv - pts) ** 2, axis=1))))
            out.append((err, cam))
    return sorted(out, key=lambda t: t[0])


def score_edges(bgr: np.ndarray, cam: CameraModel, edges: list[Edge]) -> list[dict]:
    """辺ごとの赤さと見え方。"""
    red = redness_map(bgr, spread_px=1)
    rows = []
    for e in edges:
        s = edge_score(red, cam, e)
        if s is None:
            continue
        rows.append({"cell": e.cell, "dir": e.direction.name, "present": e.present,
                     "outer": e.outer, "score": s, **edge_geometry(cam, e)})
    return rows


# -- 三値の判定 (#194) -------------------------------------------------------------
PRESENT, ABSENT, UNKNOWN = "present", "absent", "unknown"


@dataclass(frozen=True)
class ReadConfig:
    """辺ごとの三値の判定の設定 (#194)。**値は半分の解像度 (2304×1296、標準の Camera
    Module 3) で決めたもの** — 赤さは画素の太さに、太さの条件は画像の大きさに依存する。

    見落とした壁は衝突、余計な壁は回り道なので、「なし」にだけ強い証拠を求める:

    - ``band_mm``: 中心線の左右 ±この幅で、いちばん赤い線を使う。会場の壁は手で組んで
      あり、上面が格子から 20 mm ずれていた (傾いて立った壁、2026-12-12)。±1 px の線だけ
      では近くの壁を「なし」と強く読んだ
    - 壁あり = 赤さ ``present_min`` 以上
    - 壁なし = 赤さ ``absent_max`` 未満**かつ**画面の上の壁の上面の太さが
      ``absent_min_width_px`` 以上 (壁があればはっきり写るはずの辺だけ)
    - それ以外と、画面の中心から半対角の ``max_radius`` 倍より外 (歪みを較正していない
      ので位置がずれる) は不明
    """

    band_mm: float = 25.0
    band_step_mm: float = 2.5
    present_min: float = 8.0
    absent_max: float = 3.0
    #: 2 px では、会場の傾いた壁 (2,7)N を Wide で「なし」と読んだ (幅 2.1 px、±25 mm の
    #: 帯でも赤さ 0)。3 px で会場 23 枚・家 11 枚とも両カメラで 0 本 (2026-12-15)
    absent_min_width_px: float = 3.0
    max_radius: float = 0.8
    sample_step_mm: float = SAMPLE_STEP_MM
    #: 姿勢の確かめ (:func:`check_known`): はっきり写る分かっている辺が「壁あり」と読めた
    #: 割合の下限 (はっきり写る辺が無ければ問わない)
    outer_min_present: float = 0.8
    #: 画面に入る分かっている壁の最少数 (これより少なければ確かめられないので捨てる)。
    #: 太い辺だけで数えると、1 m の高さから撮った画像は外周がどれも 3 px より細く、全部
    #: 読めていても捨てていた (会場の std_004)
    known_min_walls: int = 8
    #: 画面に入る (半径の内の) 分かっている壁**すべて** (細いものも) のうち、「壁あり」と
    #: 読めた割合の下限。合った画像は 0.82 以上、外れた画像は 0.25〜0.73 (2026-12-19)
    known_min_present: float = 0.8


def band_scores(red: np.ndarray, cam: CameraModel, edges: list,
                band_mm: float, step_mm: float = 2.5,
                sample_step_mm: float = SAMPLE_STEP_MM) -> np.ndarray:
    """辺ごとに、中心線から ±``band_mm`` ずらした線の赤さ (中央値) の最大。画面の外は NaN。"""
    if not edges:
        return np.zeros(0)
    n_per = len(edge_samples(edges[0], step_mm=sample_step_mm))
    offs = np.arange(-band_mm, band_mm + 1e-9, step_mm) if band_mm > 0 else np.zeros(1)
    cols = []
    for a in offs:
        samples = np.concatenate([edge_samples(e, a, sample_step_mm) for e in edges])
        cols.append(_batch_scores(red, cam, samples, n_per))
    stack = np.stack(cols, axis=1)
    centre = stack[:, len(offs) // 2]
    out = np.full(len(edges), np.nan)
    ok = ~np.isnan(centre)                     # 中心線が画面に入っている辺だけ
    if ok.any():
        out[ok] = np.nanmax(stack[ok], axis=1)
    return out


def read_walls(bgr: np.ndarray, cam: CameraModel, size: int,
               config: ReadConfig = ReadConfig(),
               maybe_white: frozenset | set = frozenset()) -> list[dict]:
    """1 枚の画像から、迷路の辺ごとに壁を三値 (``PRESENT`` / ``ABSENT`` / ``UNKNOWN``) で読む。

    ``cam`` は合わせた後の姿勢 (:func:`refine_pose`)。画面に入らない辺は返さない。
    外周の辺も返す (必ず壁なので、読みの確かめに使える)。

    ``maybe_white`` は壁の上面が白・黄のことがあるセル (スタートとゴール、規則 2-1、#125)。
    その壁は赤さが無くても ``ABSENT`` にしない (``UNKNOWN``) — 白い壁を「なし」と読めば
    衝突する (2026-12-12 の会場で、スタートの外周の壁を赤さ 0 と読んだ)。
    """
    edges = maze_edges(Maze(size))
    red = redness_map(bgr, spread_px=1)
    scores = band_scores(red, cam, edges, config.band_mm, config.band_step_mm,
                         config.sample_step_mm)
    half_diag = math.hypot(cam.cx, cam.cy)
    mids = np.array([[*e.midpoint(), WALL_TOP_Z_MM] for e in edges])
    uv, _ = cam.project(mids)
    rad = np.hypot(uv[:, 0] - cam.cx, uv[:, 1] - cam.cy) / half_diag
    rows = []
    white = {tuple(c) for c in maybe_white}
    for e, s, r in zip(edges, scores, rad):
        if np.isnan(s):
            continue
        geo = edge_geometry(cam, e)
        nb = e.cell[0] + e.direction.delta[0], e.cell[1] + e.direction.delta[1]
        is_white = e.cell in white or nb in white
        if r > config.max_radius:
            state = UNKNOWN
        elif s >= config.present_min:
            state = PRESENT
        elif (s < config.absent_max and geo["width_px"] >= config.absent_min_width_px
              and not is_white):
            state = ABSENT
        else:
            state = UNKNOWN
        rows.append({"cell": e.cell, "dir": e.direction.name, "outer": e.outer,
                     "maybe_white": is_white, "state": state, "score": float(s), "radius": float(r), **geo})
    return rows


def check_known(rows: list[dict], config: ReadConfig = ReadConfig(),
                known: dict | None = None) -> dict:
    """もう分かっている壁の読みで、姿勢が合っているかを確かめる (#194)。

    ``known`` は ``{((x, y), "N"): 壁があるか}``。省略すると外周 (必ず壁)。ロボットなら
    下向きのカメラで読んだ自分の周りの壁も足せる — 迷路の対角を向いた画像では外周が
    遠くて細く、外周だけでは確かめられない (会場の 23 枚中 2 枚)。

    姿勢が外れると、壁の上面から外れた床で赤さを測り、はっきり写る辺を「壁なし」と
    **強い証拠で**読んでしまう (家の予行 B、Wide・0.38 m・EV −2: 俯角 0.7〜3.5° の
    外れで壁ありを「なし」と 28 本)。そのとき外周の壁も「なし」と読んでいた (6 本)。
    姿勢の合った画像では、白い上面の壁を除けば、外周を「なし」と読んだことは無い。

    **太い辺だけでは足りない**: 家の予行 B (Wide・0.38 m・EV −2) で、高さ +82 mm・俯角
    +2.5°・回転 −2.5° 外れた姿勢が、太く写る外周 8 本 (西側だけ) を全部「あり」と読んで
    確かめを通り、壁ありを「なし」と 9 本読んだ。そのとき細く写る南・北・東の外周は
    赤さ 0〜3 で、見えている外周 32 本のうち「あり」は 8 本だった。そこで、画面に入る
    分かっている壁 (細いものも) の ``known_min_present`` 以上が「あり」であることも求める。
    ちょうど 1 セルずれた会場の std_009 (外周の線が内側の壁の線に重なる) も、外周の
    0.72〜0.73 しか「あり」にならず、これで捨てる。位置を ``refine_pose`` の
    ``pos_limit_mm`` でロボットが知っている位置に縛ることは、引き続き前提。

    ``ok`` が偽なら、その画像の読みは使わないこと (:func:`usable_readings`)。
    """
    if known is None:
        known = {(tuple(r["cell"]), r["dir"]): True for r in rows if r["outer"]}
    cand = [r for r in rows if (tuple(r["cell"]), r["dir"]) in known
            and r["radius"] <= config.max_radius and not r.get("maybe_white", False)]
    clear = [r for r in cand if r["width_px"] >= config.absent_min_width_px]
    walls = [r for r in cand if known[(tuple(r["cell"]), r["dir"])]]
    walls_present = sum(r["state"] == PRESENT for r in walls)
    frac_all = walls_present / len(walls) if walls else 0.0
    wrong = [r for r in cand if r["state"] != UNKNOWN
             and (r["state"] == PRESENT) != known[(tuple(r["cell"]), r["dir"])]]
    agree = sum(r["state"] != UNKNOWN
                and (r["state"] == PRESENT) == known[(tuple(r["cell"]), r["dir"])] for r in clear)
    frac = agree / len(clear) if clear else 0.0
    if wrong:
        reason = f"分かっている壁を {len(wrong)} 本読み違えた"
    elif len(walls) < config.known_min_walls:
        reason = f"画面に入る分かっている壁が {len(walls)} 本しかない (確かめられない)"
    elif clear and frac < config.outer_min_present:
        reason = f"はっきり写る分かっている辺のうち合ったのは {agree}/{len(clear)}"
    elif frac_all < config.known_min_present:
        reason = f"画面に入る分かっている壁のうち「あり」と読めたのは {walls_present}/{len(walls)}"
    else:
        reason = ""
    return {"ok": not reason, "reason": reason, "wrong": len(wrong),
            "clear": len(clear), "agree": agree,
            "walls": len(walls), "walls_present": walls_present}


def usable_readings(rows: list[dict], config: ReadConfig = ReadConfig(),
                    known: dict | None = None) -> list[dict]:
    """:func:`check_known` を通らない画像の読みを、すべて ``UNKNOWN`` にして返す。"""
    if check_known(rows, config, known)["ok"]:
        return rows
    return [{**r, "state": UNKNOWN} for r in rows]


def merge_readings(readings: list[list[dict]]) -> dict[tuple[tuple[int, int], str], str]:
    """複数の画像の読みを辺ごとに合わせる。1 枚でも ``PRESENT`` なら ``PRESENT``
    (見落としは衝突)。``ABSENT`` は、``PRESENT`` と読んだ画像が無く、少なくとも 1 枚が
    ``ABSENT`` と読んだときだけ。それ以外は ``UNKNOWN``。"""
    out: dict[tuple[tuple[int, int], str], str] = {}
    for rows in readings:
        for r in rows:
            key = (tuple(r["cell"]), r["dir"])
            cur = out.get(key, UNKNOWN)
            if r["state"] == PRESENT or cur == PRESENT:
                out[key] = PRESENT
            elif r["state"] == ABSENT or cur == ABSENT:
                out[key] = ABSENT
            else:
                out[key] = UNKNOWN
    return out


def readings_to_maze(size: int, merged: dict[tuple[tuple[int, int], str], str]
                     ) -> tuple[Maze, dict[tuple[int, int], set[Direction]]]:
    """合わせた読みを ``Maze`` と確定した辺 (``solver.maze_file`` と同じ形) に直す。

    ``Maze`` は三値を持たないので、不明の辺は ``Maze`` では壁なしになる — **使う側は
    必ず確定した辺の集合を一緒に見ること** (docs/claude/search-and-planning.md)。
    外周は ``Maze`` が最初から壁なので、確定した辺には入れない。
    """
    maze = Maze(size)
    maze.set_outer_walls()                 # ``Maze()`` は外周も壁なしで始まる
    observed: dict[tuple[int, int], set[Direction]] = {}
    for (cell, dname), state in merged.items():
        if state == UNKNOWN:
            continue
        d = Direction[dname]
        nb = maze.neighbor(*cell, d)
        if not maze.in_bounds(*nb):
            continue
        maze.set_wall(*cell, d, state == PRESENT)
        observed.setdefault(tuple(cell), set()).add(d)
        observed.setdefault(tuple(nb), set()).add(d.opposite)
    return maze, observed
