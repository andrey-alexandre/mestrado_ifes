"""Métricas do protocolo de reanálise (seção 7) -- distinto do F1 de
`src.evaluation.stage6_metrics` (que exige precisão E sensibilidade
definidas). Aqui F1 = 2*TP / (2*TP + FP + FN) diretamente: pode valer 0
quando o denominador é positivo mesmo com precisão isoladamente
indefinida (TP=0, FP=0 -> precisão indefinida, mas 2*TP+FP+FN pode ainda
ser > 0 via FN); só é indefinido (None) quando 2*TP+FP+FN == 0.

Nenhum denominador zero é substituído por zero -- sempre None.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

MELANOMA = "melanoma"
NAO_MELANOMA = "nao_melanoma"


def safe_div(numerator: float, denominator: float) -> Optional[float]:
    return (numerator / denominator) if denominator > 0 else None


_safe_div = safe_div  # alias retrocompatível interno a este módulo


@dataclass
class BinaryCounts:
    tp: int
    tn: int
    fp: int
    fn: int

    @property
    def n_binary(self) -> int:
        return self.tp + self.tn + self.fp + self.fn


def compute_binary_counts(
    decisions: list[tuple[str, str]],  # [(lesion_id, "melanoma"/"nao_melanoma"), ...] -- só positivo/negativo
    real_by_lesion: dict[str, str],
) -> BinaryCounts:
    tp = tn = fp = fn = 0
    for lesion_id, decisao in decisions:
        real = real_by_lesion.get(lesion_id)
        pred_positive = decisao == MELANOMA
        real_positive = real == MELANOMA
        if real_positive and pred_positive:
            tp += 1
        elif (not real_positive) and (not pred_positive):
            tn += 1
        elif (not real_positive) and pred_positive:
            fp += 1
        elif real_positive and (not pred_positive):
            fn += 1
    return BinaryCounts(tp=tp, tn=tn, fp=fp, fn=fn)


@dataclass
class MetricSet:
    f1: Optional[float]
    precision: Optional[float]
    sensitivity: Optional[float]
    specificity: Optional[float]
    accuracy: Optional[float]
    balanced_accuracy: Optional[float]
    n_binary: int
    tp: int
    tn: int
    fp: int
    fn: int


def compute_metric_set(counts: BinaryCounts) -> MetricSet:
    tp, tn, fp, fn = counts.tp, counts.tn, counts.fp, counts.fn
    precision = _safe_div(tp, tp + fp)
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    accuracy = _safe_div(tp + tn, counts.n_binary)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    ba = (
        (sensitivity + specificity) / 2.0
        if sensitivity is not None and specificity is not None
        else None
    )
    return MetricSet(
        f1=f1, precision=precision, sensitivity=sensitivity, specificity=specificity,
        accuracy=accuracy, balanced_accuracy=ba, n_binary=counts.n_binary,
        tp=tp, tn=tn, fp=fp, fn=fn,
    )


@dataclass
class CoverageIndicators:
    n_total: int
    n1_melanoma: int
    n0_nao_melanoma: int
    coverage_binary: Optional[float]
    coverage_melanoma: Optional[float]
    coverage_nao_melanoma: Optional[float]
    hits_over_total: Optional[float]  # (TP+TN)/N
    melanomas_corretos_sobre_classe: Optional[float]  # TP/N1
    nao_melanomas_corretos_sobre_classe: Optional[float]  # TN/N0


def compute_coverage_indicators(
    universe_lesion_ids: list[str],
    decided_lesion_ids: set[str],  # lesion_ids com decisão binária (positivo ou negativo) neste sistema
    counts: BinaryCounts,
    real_by_lesion: dict[str, str],
) -> CoverageIndicators:
    n_total = len(universe_lesion_ids)
    n1 = sum(1 for lid in universe_lesion_ids if real_by_lesion.get(lid) == MELANOMA)
    n0 = n_total - n1
    decided_melanoma = sum(
        1 for lid in universe_lesion_ids if lid in decided_lesion_ids and real_by_lesion.get(lid) == MELANOMA
    )
    decided_nao_melanoma = sum(
        1 for lid in universe_lesion_ids if lid in decided_lesion_ids and real_by_lesion.get(lid) == NAO_MELANOMA
    )
    return CoverageIndicators(
        n_total=n_total, n1_melanoma=n1, n0_nao_melanoma=n0,
        coverage_binary=_safe_div(len(decided_lesion_ids & set(universe_lesion_ids)), n_total),
        coverage_melanoma=_safe_div(decided_melanoma, n1),
        coverage_nao_melanoma=_safe_div(decided_nao_melanoma, n0),
        hits_over_total=_safe_div(counts.tp + counts.tn, n_total),
        melanomas_corretos_sobre_classe=_safe_div(counts.tp, n1),
        nao_melanomas_corretos_sobre_classe=_safe_div(counts.tn, n0),
    )
