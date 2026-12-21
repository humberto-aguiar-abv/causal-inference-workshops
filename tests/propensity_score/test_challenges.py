"""Tests for workshop challenges."""

import numpy as np

from src.propensity_score.challenges import challenge_1_solution, challenge_2_solution


def test_challenge_1_solution_structure():
    res = challenge_1_solution(seed=42)
    assert "n_matched" in res
    assert "att" in res
    assert "true_ate" in res
    assert "all_balanced" in res
    assert res["true_ate"] == 1500.0
    assert isinstance(res["all_balanced"], bool)


def test_challenge_2_solution_structure():
    res = challenge_2_solution(seed=42)
    assert "ht_ate" in res
    assert "hajek_ate" in res
    assert "hajek_truncated_ate" in res
    assert "true_ate" in res
    assert res["true_ate"] == 1500.0


def test_challenges_reproducible():
    r1 = challenge_1_solution(seed=7)
    r2 = challenge_1_solution(seed=7)
    assert r1["att"] == r2["att"]
