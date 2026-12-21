"""Motor dos contrastes do protocolo (seções 4.2, 6, 8): combina seleção
da CNN em cobertura equivalente, métricas (F1 primário) e bootstrap
compartilhado. Usado tanto para a estimativa pontual (amostra observada)
quanto para cada réplica bootstrap -- a MESMA lógica de seleção/métrica,
só mudando a lista de IDs (universo observado, sem repetição, vs. uma
réplica, com repetição).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from src.evaluation.reanalise_pre_defesa.bootstrap_numpy import (
    MIN_VALID_REPLICAS,
    percentile_one_sided_lower,
    percentile_two_sided,
)
from src.evaluation.reanalise_pre_defesa.cnn_confidence import CnnRow
from src.evaluation.reanalise_pre_defesa.metrics import (
    MELANOMA,
    NAO_MELANOMA,
    BinaryCounts,
    MetricSet,
    compute_binary_counts,
    compute_metric_set,
)
from src.evaluation.reanalise_pre_defesa.selection import (
    select_top_k_occurrences_in_replica,
    select_top_k_observed,
)
from src.evaluation.stage6_operational_status import OP_NEGATIVO, OP_POSITIVO


def vlm_decisions_in_ids(
    lesion_ids: list[str], operational_status_by_lesion: dict[str, str],
) -> list[tuple[str, str]]:
    """``lesion_ids`` pode ter repetição (ocorrências de uma réplica
    bootstrap) ou ser único (amostra observada) -- cada ocorrência conta
    independentemente, sem deduplicar."""
    decisions: list[tuple[str, str]] = []
    for lid in lesion_ids:
        status = operational_status_by_lesion.get(lid)
        if status == OP_POSITIVO:
            decisions.append((lid, MELANOMA))
        elif status == OP_NEGATIVO:
            decisions.append((lid, NAO_MELANOMA))
    return decisions


@dataclass
class ContrastPointEstimate:
    k: int
    vlm_counts: BinaryCounts
    vlm_metrics: MetricSet
    cnn_feasible: bool
    cnn_infeasible_reason: Optional[str]
    cnn_counts: Optional[BinaryCounts]
    cnn_metrics: Optional[MetricSet]
    difference_f1: Optional[float]  # vlm.f1 - cnn.f1, só se ambos definidos


def compute_point_estimate(
    universe_ids: list[str],
    vlm_status: dict[str, str],
    cnn_rows: dict[str, CnnRow],
    tiebreak: dict[str, int],
    real_by_lesion: dict[str, str],
) -> ContrastPointEstimate:
    vlm_decisions = vlm_decisions_in_ids(universe_ids, vlm_status)
    k = len(vlm_decisions)
    vlm_counts = compute_binary_counts(vlm_decisions, real_by_lesion)
    vlm_metrics = compute_metric_set(vlm_counts)

    selection = select_top_k_observed(universe_ids, k, cnn_rows, tiebreak)
    if not selection.feasible:
        return ContrastPointEstimate(
            k=k, vlm_counts=vlm_counts, vlm_metrics=vlm_metrics,
            cnn_feasible=False, cnn_infeasible_reason=selection.reason_if_infeasible,
            cnn_counts=None, cnn_metrics=None, difference_f1=None,
        )

    cnn_decisions = [
        (lid, cnn_rows[lid].predicted_binary_target) for lid in selection.selected_lesion_ids
    ]
    cnn_counts = compute_binary_counts(cnn_decisions, real_by_lesion)
    cnn_metrics = compute_metric_set(cnn_counts)
    diff = (
        vlm_metrics.f1 - cnn_metrics.f1
        if vlm_metrics.f1 is not None and cnn_metrics.f1 is not None
        else None
    )
    return ContrastPointEstimate(
        k=k, vlm_counts=vlm_counts, vlm_metrics=vlm_metrics,
        cnn_feasible=True, cnn_infeasible_reason=None,
        cnn_counts=cnn_counts, cnn_metrics=cnn_metrics, difference_f1=diff,
    )


# ---------------------------------------------------------------------------
# Motor genérico, reutilizado por H2/H3 (duas configurações completas,
# cada uma em suas próprias ocorrências binárias -- protocolo seção 8.1,
# "sem igualar artificialmente as coberturas") e pela triagem (seção 9) --
# a MESMA máquina de réplicas compartilhadas, parametrizada por um
# extrator de métrica (``MetricExtractor``) em vez de reimplementar o
# laço de réplicas para cada métrica/contraste.
# ---------------------------------------------------------------------------
MetricExtractor = Callable[[list[str], dict[str, str], dict[str, str]], Optional[float]]


def extract_binary_f1(
    universe_ids: list[str], status_by_lesion: dict[str, str], real_by_lesion: dict[str, str],
) -> Optional[float]:
    decisions = vlm_decisions_in_ids(universe_ids, status_by_lesion)
    return compute_metric_set(compute_binary_counts(decisions, real_by_lesion)).f1


@dataclass
class GenericSingleConfigBootstrapResult:
    n_replicas_total: int
    n_replicas_valid: int
    enough_valid: bool
    point_values_sample: Optional[float]  # preenchido pelo chamador com a estimativa observada
    ci95_bilateral: tuple[Optional[float], Optional[float]]


def run_bootstrap_single_config(
    replicas: list[list[str]],
    status_by_lesion: dict[str, str],
    real_by_lesion: dict[str, str],
    metric_extractor: MetricExtractor,
) -> GenericSingleConfigBootstrapResult:
    values = [
        v for v in (metric_extractor(r, status_by_lesion, real_by_lesion) for r in replicas) if v is not None
    ]
    enough = len(values) >= MIN_VALID_REPLICAS
    return GenericSingleConfigBootstrapResult(
        n_replicas_total=len(replicas), n_replicas_valid=len(values), enough_valid=enough,
        point_values_sample=None,
        ci95_bilateral=percentile_two_sided(values) if enough else (None, None),
    )


@dataclass
class GenericPairedDifferenceBootstrapResult:
    n_replicas_total: int
    n_replicas_valid: int
    enough_valid: bool
    ci95_bilateral: tuple[Optional[float], Optional[float]]
    lower95_unilateral: Optional[float]


def run_bootstrap_paired_difference(
    replicas: list[list[str]],
    status_a: dict[str, str],
    status_b: dict[str, str],
    real_by_lesion: dict[str, str],
    metric_extractor: MetricExtractor,
) -> GenericPairedDifferenceBootstrapResult:
    """Diferença A - B em CADA réplica compartilhada, cada configuração
    em suas próprias ocorrências binárias dessa réplica (sem interseção
    nem cobertura igualada). Réplica inválida quando A ou B é indefinida
    nela."""
    diffs: list[float] = []
    for r in replicas:
        a = metric_extractor(r, status_a, real_by_lesion)
        b = metric_extractor(r, status_b, real_by_lesion)
        if a is not None and b is not None:
            diffs.append(a - b)
    enough = len(diffs) >= MIN_VALID_REPLICAS
    return GenericPairedDifferenceBootstrapResult(
        n_replicas_total=len(replicas), n_replicas_valid=len(diffs), enough_valid=enough,
        ci95_bilateral=percentile_two_sided(diffs) if enough else (None, None),
        lower95_unilateral=percentile_one_sided_lower(diffs) if enough else None,
    )


@dataclass
class BootstrapContrastResult:
    n_replicas_total: int
    n_replicas_valid: int
    min_required: int
    enough_valid: bool
    vlm_f1_ci95: tuple[Optional[float], Optional[float]]
    cnn_f1_ci95: tuple[Optional[float], Optional[float]]
    difference_f1_ci95_bilateral: tuple[Optional[float], Optional[float]]
    difference_f1_lower95_unilateral: Optional[float]
    infeasible_replica_reasons: dict[str, int] = field(default_factory=dict)


def run_bootstrap_contrast(
    replicas: list[list[str]],
    vlm_status: dict[str, str],
    cnn_rows: dict[str, CnnRow],
    tiebreak: dict[str, int],
    real_by_lesion: dict[str, str],
) -> BootstrapContrastResult:
    """Recalcula, em CADA réplica compartilhada: k_b (ocorrências
    binárias do VLM na réplica), a seleção top-k_b da CNN restrita à
    réplica, e a diferença F1_vlm - F1_cnn (protocolo seção 8.1). Uma
    réplica é inválida para um dado valor (VLM, CNN ou diferença) quando
    o denominador correspondente é indefinido ou a seleção é inviável
    (k_b maior que o número de ocorrências elegíveis na réplica) --
    nunca substituída por zero."""
    vlm_f1_values: list[float] = []
    cnn_f1_values: list[float] = []
    diff_values: list[float] = []
    infeasible_reasons: dict[str, int] = {}

    for replica_ids in replicas:
        vlm_decisions = vlm_decisions_in_ids(replica_ids, vlm_status)
        k_b = len(vlm_decisions)
        vlm_counts = compute_binary_counts(vlm_decisions, real_by_lesion)
        vlm_metrics = compute_metric_set(vlm_counts)

        selected_indices = select_top_k_occurrences_in_replica(replica_ids, k_b, cnn_rows, tiebreak)
        if len(selected_indices) < k_b:
            infeasible_reasons["cnn_insuficiente_na_replica"] = infeasible_reasons.get(
                "cnn_insuficiente_na_replica", 0,
            ) + 1
            cnn_metrics = None
        else:
            cnn_decisions = [
                (replica_ids[i], cnn_rows[replica_ids[i]].predicted_binary_target)
                for i in selected_indices
            ]
            cnn_counts = compute_binary_counts(cnn_decisions, real_by_lesion)
            cnn_metrics = compute_metric_set(cnn_counts)

        if vlm_metrics.f1 is not None:
            vlm_f1_values.append(vlm_metrics.f1)
        if cnn_metrics is not None and cnn_metrics.f1 is not None:
            cnn_f1_values.append(cnn_metrics.f1)
        if vlm_metrics.f1 is not None and cnn_metrics is not None and cnn_metrics.f1 is not None:
            diff_values.append(vlm_metrics.f1 - cnn_metrics.f1)

    n_valid = len(diff_values)
    enough = n_valid >= MIN_VALID_REPLICAS
    return BootstrapContrastResult(
        n_replicas_total=len(replicas),
        n_replicas_valid=n_valid,
        min_required=MIN_VALID_REPLICAS,
        enough_valid=enough,
        vlm_f1_ci95=percentile_two_sided(vlm_f1_values) if len(vlm_f1_values) >= MIN_VALID_REPLICAS else (None, None),
        cnn_f1_ci95=percentile_two_sided(cnn_f1_values) if len(cnn_f1_values) >= MIN_VALID_REPLICAS else (None, None),
        difference_f1_ci95_bilateral=percentile_two_sided(diff_values) if enough else (None, None),
        difference_f1_lower95_unilateral=percentile_one_sided_lower(diff_values) if enough else None,
        infeasible_replica_reasons=infeasible_reasons,
    )
