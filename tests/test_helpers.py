"""Unit tests for the pure helper functions in main.py.

main.py only imports math at module level, so these run without the
Kaggle simulator installed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from main import _fib, _fib_sum, manhattan, shed_tiles, step_toward


def test_fib_matches_hire_cost_sequence():
    assert [_fib(n) for n in range(8)] == [1, 1, 2, 3, 5, 8, 13, 21]


def test_fib_sum_is_total_hire_cost():
    assert _fib_sum(0) == 0
    assert _fib_sum(1) == 1
    assert _fib_sum(5) == 1 + 1 + 2 + 3 + 5
    assert _fib_sum(12) == sum(_fib(n) for n in range(12))


def test_manhattan_distance():
    assert manhattan((0, 0), (0, 0)) == 0
    assert manhattan((1, 2), (4, 6)) == 7
    assert manhattan((5, 5), (2, 1)) == 7


def test_step_toward_picks_dominant_axis():
    assert step_toward((5, 5), (5, 5)) is None
    assert step_toward((5, 5), (8, 6)) == "EAST"
    assert step_toward((5, 5), (2, 6)) == "WEST"
    assert step_toward((5, 5), (6, 9)) == "SOUTH"
    assert step_toward((5, 5), (6, 1)) == "NORTH"


def test_shed_tiles_are_the_center_four():
    assert shed_tiles(10) == [(4, 4), (5, 4), (4, 5), (5, 5)]
