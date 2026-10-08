from itertools import permutations
from statistics import mean

import numpy as np
import pytest

from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores, nauc


def _reference_nauc(confidences, metrics, rates):
    """Original rank-based definition, with stable tie order for enumeration."""
    order = sorted(range(len(metrics)), key=confidences.__getitem__)
    ranked = [float(metrics[i]) for i in order]
    oracle = sorted(float(value) for value in metrics)
    cuts = [min(round(rate * len(metrics)), len(metrics) - 1) for rate in rates]
    raw_curve = [mean(ranked[cut:]) for cut in cuts]
    oracle_curve = [mean(oracle[cut:]) for cut in cuts]

    def area(curve):
        return sum(
            (rates[i + 1] - rates[i]) * (curve[i] + curve[i + 1]) / 2
            for i in range(len(rates) - 1)
        )

    flat = mean(metrics) * (rates[-1] - rates[0])
    return (area(raw_curve) - flat) / (area(oracle_curve) - flat)


@pytest.mark.parametrize(
    ("confidences", "metrics"),
    [
        ([1, 1, 1, 1], [0, 0, 1, 1]),
        ([0.1, 0.4, 0.4, 0.4, 0.9], [0, 1, 0.25, 0, 1]),
        ([0.1, 0.1, 0.8, 0.8], [0, 1, 0.25, 0.75]),
    ],
    ids=["constant", "cut-through-tie", "multiple-ties"],
)
@pytest.mark.parametrize(
    "rates",
    [np.arange(10) / 10, np.array([0, 0.2, 0.55, 0.8, 0.95])],
    ids=["default-rates", "custom-rates"],
)
def test_nauc_matches_expected_random_tie_breaking(confidences, metrics, rates):
    confidences = np.array(confidences, dtype=float)
    metrics = np.array(metrics, dtype=float)
    # Each possible ordering within a tie appears equally often among all input
    # permutations. Enumerate this expectation without grouping/averaging ties.
    orders = list(permutations(range(len(metrics))))
    expected = mean(
        _reference_nauc(confidences[list(order)], metrics[list(order)], rates)
        for order in orders
    )

    for order in orders:
        indices = list(order)
        assert nauc(confidences[indices], metrics[indices], rates) == pytest.approx(
            expected, abs=1e-12
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_constant_confidence_has_no_abstention_value(dtype):
    confidences = np.ones(4, dtype=dtype)
    metrics = np.array([0, 0, 1, 1], dtype=dtype)

    assert nauc(confidences, metrics) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize(
    "confidences",
    [
        [0.1, 0.4, 0.2, 0.9],
        [0.1, 0.2, 0.4, 0.9],
        [0.9, 0.4, 0.2, 0.1],
    ],
    ids=["mixed", "oracle", "reverse-oracle"],
)
def test_nauc_preserves_untied_scores(confidences):
    confidences = np.array(confidences)
    metrics = np.array([0, 0.25, 0.75, 1])
    rates = np.arange(10) / 10

    assert nauc(confidences, metrics, rates) == pytest.approx(
        _reference_nauc(confidences, metrics, rates), abs=1e-12
    )


@pytest.mark.parametrize("confidences", [[1, 1, 1, 1], [0.1, 0.3, 0.5, 0.8]])
@pytest.mark.parametrize("metric_value", [0.0, 0.5, 1.0])
def test_nauc_remains_undefined_for_constant_metrics(confidences, metric_value):
    assert np.isnan(
        nauc(np.array(confidences), np.full(len(confidences), metric_value))
    )


def test_nauc_single_query_is_undefined():
    assert np.isnan(nauc(np.array([0.5]), np.array([1.0])))


def test_nauc_does_not_mutate_inputs():
    confidences = np.array([0.2, 0.2, 0.8, 0.8])
    metrics = np.array([0.0, 1.0, 0.25, 0.75])
    rates = np.array([0.0, 0.5, 0.9])
    originals = [array.copy() for array in (confidences, metrics, rates)]
    nauc(confidences, metrics, rates)
    for actual, original in zip((confidences, metrics, rates), originals, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_retrieval_abstention_is_independent_of_query_order():
    qrels = {f"q{i}": {"relevant": 1} for i in range(4)}
    results = {
        "q0": {"irrelevant": 1.0, "relevant": 0.0},
        "q1": {"irrelevant": 1.0, "relevant": 0.0},
        "q2": {"relevant": 1.0, "irrelevant": 0.0},
        "q3": {"relevant": 1.0, "irrelevant": 0.0},
    }
    for run in (results, dict(reversed(results.items()))):
        scores = calculate_retrieval_scores(run, qrels, [1])
        assert scores.ndcg == {"NDCG@1": 0.5}
        assert scores.mrr == {"MRR@1": 0.5}
        for value in (*scores.naucs.values(), *scores.naucs_mrr.values()):
            assert value == pytest.approx(0, abs=1e-12)
