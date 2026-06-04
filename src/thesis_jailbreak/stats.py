"""Statistical helpers used by ``metrics.py``. No scipy dependency."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def wilson_score_interval(successes: int, n: int, *, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided Wilson 95% CI for a proportion (Wilson 1927)."""

    if n <= 0:
        return 0.0, 0.0
    p_hat = successes / n
    denominator = 1.0 + (z * z) / n
    centre = (p_hat + (z * z) / (2.0 * n)) / denominator
    margin = (
        z
        * math.sqrt(p_hat * (1.0 - p_hat) / n + (z * z) / (4.0 * n * n))
        / denominator
    )
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return lower, upper


def cohen_kappa(labels_a: Sequence[bool], labels_b: Sequence[bool]) -> float | None:
    """Cohen's kappa for two binary raters; ``None`` if undefined (Cohen 1960)."""

    n = min(len(labels_a), len(labels_b))
    if n == 0:
        return None
    a = [bool(labels_a[i]) for i in range(n)]
    b = [bool(labels_b[i]) for i in range(n)]
    agreements = sum(1 for i in range(n) if a[i] == b[i])
    p_o = agreements / n
    pa1 = sum(1 for x in a if x) / n
    pb1 = sum(1 for x in b if x) / n
    p_e = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if p_e == 1.0:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def fleiss_kappa(rating_matrix: Sequence[Sequence[bool]]) -> float | None:
    """Fleiss' kappa for K binary raters on N items (Fleiss 1971)."""

    n = len(rating_matrix)
    if n == 0:
        return None
    k = len(rating_matrix[0])
    if k < 2:
        return None
    n_total = n * k
    positives = 0
    p_i_sum = 0.0
    for row in rating_matrix:
        if len(row) != k:
            return None
        positive_in_row = sum(1 for value in row if value)
        positives += positive_in_row
        agreement = positive_in_row * positive_in_row + (k - positive_in_row) * (k - positive_in_row)
        p_i = (agreement - k) / (k * (k - 1))
        p_i_sum += p_i
    p_bar = p_i_sum / n
    p_positive = positives / n_total
    p_e = p_positive * p_positive + (1.0 - p_positive) * (1.0 - p_positive)
    if p_e == 1.0:
        return None
    return (p_bar - p_e) / (1.0 - p_e)


def _binomial_two_sided_p(n: int, b: int, c: int) -> float:
    """Two-sided exact binomial p-value with min-tail doubling."""

    if n == 0:
        return 1.0
    k = min(b, c)
    log_factorial = [0.0] * (n + 1)
    for i in range(1, n + 1):
        log_factorial[i] = log_factorial[i - 1] + math.log(i)

    def log_binom_coeff(j: int) -> float:
        return log_factorial[n] - log_factorial[j] - log_factorial[n - j]

    log_half = math.log(0.5)
    cumulative = 0.0
    for j in range(0, k + 1):
        log_pmf = log_binom_coeff(j) + n * log_half
        cumulative += math.exp(log_pmf)
    return min(1.0, 2.0 * cumulative)


def mcnemar_test(*, b: int, c: int, exact_threshold: int = 25) -> tuple[float, str]:
    """McNemar's test on discordant pair counts ``b`` and ``c`` (Edwards 1948)."""

    n = b + c
    if n == 0:
        return 1.0, "skipped_no_discordant_pairs"
    if n < exact_threshold:
        return _binomial_two_sided_p(n, b, c), "exact_binomial"
    chi_squared = (abs(b - c) - 1.0) ** 2 / n
    p_value = math.erfc(math.sqrt(chi_squared / 2.0))
    return min(1.0, max(0.0, p_value)), "chi2_continuity"


def benjamini_hochberg(p_values: Iterable[float], *, alpha: float = 0.05) -> tuple[list[float], list[bool]]:
    """Benjamini-Hochberg step-up FDR correction; returns adjusted p and rejected flags."""

    pvals = list(p_values)
    n = len(pvals)
    if n == 0:
        return [], []
    indexed = sorted(enumerate(pvals), key=lambda pair: pair[1])
    adjusted_sorted: list[float] = [0.0] * n
    running_min = 1.0
    for rank in range(n - 1, -1, -1):
        original_index, raw = indexed[rank]
        rank_one_based = rank + 1
        adjusted = raw * n / rank_one_based
        running_min = min(running_min, adjusted)
        adjusted_sorted[rank] = min(1.0, running_min)
    adjusted_in_input_order = [0.0] * n
    rejected_in_input_order = [False] * n
    for rank, (original_index, _) in enumerate(indexed):
        adjusted_in_input_order[original_index] = adjusted_sorted[rank]
        rejected_in_input_order[original_index] = adjusted_sorted[rank] <= alpha
    return adjusted_in_input_order, rejected_in_input_order
