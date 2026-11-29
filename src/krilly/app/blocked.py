"""前方の見張り (#188) で止めた後に、どこで確かめて、どこから経路を引き直すかを決める。

走りながら今の脚の境目に壁が見えたら (:class:`~krilly.app.ahead_watch.AheadAlarm`)、
機体はその境目の手前で止まっている。そのまま走行をやめると、誤検出 1 回で走行が
終わり、本物の壁 (地図の誤り) なら回り道できたはずの走行も終わる。そこで:

1. 境目の**手前のセル** (:func:`blocked_edge`) まで、境目を越えない向きに進んで止まる
   (:func:`cells_to_edge`)。そこでは壁の帯が自セルの辺として、止まった状態で読める。
2. 止まって読んだ結果で地図を直す。**壁があれば足す** (見落とした壁は衝突、余計な壁は
   回り道 — 足す側に倒れてよい)。止まって読んでも無ければ走行中の誤検出として記録する。
3. そのセルから経路を引き直す (呼び出し側、``RunManager.replan``)。

ここは純計算。止める・動かす・撮るのは呼び出し側。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from krilly.solver.maze import Direction

#: 進む向き (世界座標の角度) -> 迷路の方角。E=0 / N=+90° / W=180° / S=−90° (``explorer.heading_rad``)。
_BY_QUARTER = {0: Direction.E, 1: Direction.N, 2: Direction.W, 3: Direction.S}


def direction_of(heading_rad: float) -> Direction:
    """世界座標の角度に最も近い迷路の方角。"""
    return _BY_QUARTER[round(heading_rad / (math.pi / 2.0)) % 4]


def cell_of(x: float, y: float, pitch_m: float) -> tuple[int, int]:
    """位置 [m] が中に入るセル (セル (i, j) の中央が (i·pitch, j·pitch))。"""
    return (round(x / pitch_m), round(y / pitch_m))


def blocked_edge(point: tuple[float, float], heading_rad: float,
                 pitch_m: float) -> tuple[tuple[int, int], Direction]:
    """壁が見えた境目を「手前のセル」と「そのセルから見た方角」で返す。

    ``point`` は境目の上の点 (通り道の上なので、境目の中央から横に数 cm 以内)。
    境目から進む向きに半セル戻った所が手前のセルの中央。
    """
    d = direction_of(heading_rad)
    dx, dy = d.delta
    x, y = point
    return cell_of(x - dx * pitch_m / 2.0, y - dy * pitch_m / 2.0, pitch_m), d


def cells_to_edge(here: tuple[int, int], edge_cell: tuple[int, int],
                  direction: Direction) -> int | None:
    """今いるセルから、境目の手前のセルまで ``direction`` へ何セル進むか (0 以上)。

    同じ列 (行) に無いか、手前のセルが後ろにある (= もう境目を越えた側に居る) なら None。
    どちらも推定が大きく狂っているということなので、呼び出し側は走行をやめること。
    """
    dx, dy = direction.delta
    ox, oy = edge_cell[0] - here[0], edge_cell[1] - here[1]
    along = ox * dx + oy * dy
    cross = ox * dy - oy * dx
    if cross != 0 or along < 0:
        return None
    return along


@dataclass(frozen=True)
class Approach:
    """止めた後に、どこからどこまで進んで読み直すか (:func:`plan_approach`)。"""

    here: tuple[int, int]           # 止まった所のセル
    edge_cell: tuple[int, int]      # 境目の手前のセル (ここで止まって読み直す)
    direction: Direction            # そのセルから見た境目の方角
    cells: int | None               # here -> edge_cell に進むセル数。None なら行けない

    def describe(self) -> str:
        return (f"{self.edge_cell} の {self.direction.name} 側。いま {self.here} に居るので、"
                + ("境目を越えずに手前へ行けない" if self.cells is None
                   else f"{self.cells} セル進んで止まって読み直す"))


def plan_approach(point: tuple[float, float], heading_rad: float,
                  pose_xy: tuple[float, float], pitch_m: float,
                  size: int | None = None) -> Approach:
    """警報 (境目の位置と進む向き) と今の推定位置から、読み直す段取りを決める。

    ``size`` を渡すと、手前のセルが迷路の外なら行けないとする。
    """
    edge_cell, d = blocked_edge(point, heading_rad, pitch_m)
    here = cell_of(pose_xy[0], pose_xy[1], pitch_m)
    n = cells_to_edge(here, edge_cell, d)
    if size is not None and not (0 <= edge_cell[0] < size and 0 <= edge_cell[1] < size):
        n = None
    return Approach(here, edge_cell, d, n)
