"""動作の途中で止めた後、居るセルを決める (#181)。"""
import math

import pytest

from krilly.localization.recovery import stopped_cell

P = 0.18
N = math.pi / 2


def test_venue_2026_12_12_is_not_mistaken_for_the_destination():
    """会場の 16x16: (5,7) から南へ下る途中で停止。行き先は (8,4) だった。"""
    cell, err = stopped_cell((5.00 * P, 6.17 * P), N, 0.0314, -0.0053)
    assert cell == (5, 6) and err < 0.01


@pytest.mark.parametrize("y, forward, want", [
    (6.49, +0.088, 6), (6.49, -0.088, 7), (6.51, +0.088, 6), (6.51, -0.088, 7)])
def test_the_lattice_decides_which_side_of_a_boundary(y, forward, want):
    assert stopped_cell((5 * P, y * P), N, forward, 0.0)[0] == (5, want)


def test_disagreement_or_an_unmeasured_boundary_gives_up():
    assert stopped_cell((5 * P, 6.0 * P), N, 0.085, 0.0)[0] is None     # 推定は中央、格子は境目
    assert stopped_cell((5 * P, 6.45 * P), N, None, 0.0)[0] is None     # 前後が測れず境目の近く
    assert stopped_cell((5 * P, 6.1 * P), N, None, None)[0] == (5, 6)


def test_left_is_west_when_facing_north_and_north_when_facing_east():
    assert stopped_cell((4.8 * P, 6 * P), N, 0.0, 0.036) [0] == (5, 6)
    cell, err = stopped_cell((5 * P, 6.2 * P), 0.0, 0.0, 0.036)
    assert cell == (5, 6) and err < 1e-6
