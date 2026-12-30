"""Motor dos contrastes do protocolo -- ATUALIZADO (2026-12-29) pelo
enquadramento vinculante de triagem, que PASSA A SER a comparação
principal (prevalece sobre a formulação anterior, puramente
diagnóstica, do protocolo_reanalise_pre_defesa.md original).

Mapeamento de triagem, único e vinculante:
  melanoma (positivo) -> encaminhar
  indeterminado explícito -> encaminhar
  não melanoma (negativo) -> não encaminhar
Estados sem decisão operacional (recusa, resposta inválida, falha
técnica, ausência de execução, máscara vazia) NUNCA entram como
encaminhamento nem como não encaminhamento -- ver
`src.evaluation.reanalise_pre_defesa.triage.triage_decision` (fonte
única desta regra, reutilizada aqui, nunca reimplementada em paralelo).

A cobertura-alvo da seleção da CNN agora é a COBERTURA OPERACIONAL do
VLM (positivo + negativo + indeterminado), não mais só a cobertura
binária diagnóstica (positivo + negativo). Se a cobertura operacional
for 100% do universo, a seleção da CNN abrange todas as suas ocorrências
elegíveis -- nenhuma abstenção artificial é criada para igualar um
número menor. O limiar/checkpoint da CNN permanecem os originais; a
saída positiva da CNN (``predicted_binary_target == "melanoma"``)
corresponde diretamente a encaminhamento (a CNN nunca produz
"indeterminado").

As células VP/FN/FP/VN descritas aqui são de TRIAGEM (melanoma
encaminhado/não encaminhado; não-melanoma encaminhado/não encaminhado),
nunca confirmação diagnóstica.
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
from src.evaluation.reanalise_pre_defesa.triage import (
    ENCAMINHAR,
    SEM_DECISAO_OPERACIONAL,
    triage_decision,
)
from src.evaluation.stage6_operational_status import OP_NEGATIVO, OP_POSITIVO


def vlm_triage_decisions_in_ids(
    lesion_ids: list[str], operational_status_by_lesion: dict[str, str],
) -> list[tuple[str, str]]:
    """Decisões OPERACIONAIS de triagem (não mais só positivo/negativo
    diagnóstico): para cada ocorrência em ``lesion_ids`` (pode repetir --
    réplica bootstrap -- ou ser único -- amostra observada), devolve
    ``(lesion_id, "melanoma")`` quando a decisão de triagem é ENCAMINHAR
    (positivo OU indeterminado explícito) e ``(lesion_id, "nao_melanoma")``
    quando é NÃO ENCAMINHAR (negativo). Ocorrências sem decisão
    operacional (recusa/inválida/falha/ausência/máscara vazia) são
    excluídas -- nunca contam como encaminhamento nem como não
    encaminhamento. As strings "melanoma"/"nao_melanoma" aqui denotam
    SEMPRE a decisão de encaminhar/não encaminhar (reaproveitando o
    vocabulário de `compute_binary_counts`), nunca uma confirmação
    diagnóstica -- ver docstring do módulo."""
    decisions: list[tuple[str, str]] = []
    for lid in lesion_ids:
        status = operational_status_by_lesion.get(lid)
        decision = triage_decision(status) if status is not None else SEM_DECISAO_OPERACIONAL
        if decision == SEM_DECISAO_OPERACIONAL:
            continue
        decisions.append((lid, MELANOMA if decision == ENCAMINHAR else NAO_MELANOMA))
    return decisions


def vlm_diagnostic_binary_decisions_in_ids_secondary(
    lesion_ids: list[str], operational_status_by_lesion: dict[str, str],
) -> list[tuple[str, str]]:
    """SECUNDÁRIO/LEGADO -- preservado só para referência/comparação
    documental (ex.: seção "controle de mudanças" do relatório), NUNCA
    usado pela comparação principal após a atualização de 2026-12-29.
    Positivo/negativo apenas (exclui indeterminado), a definição anterior
    de ``vlm_decisions_in_ids``. Não alimenta nenhum bootstrap/contraste
    principal deste módulo."""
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
    k: int  # cobertura OPERACIONAL do VLM (positivo+negativo+indeterminado)
    vlm_counts: BinaryCounts  # células de TRIAGEM: tp=melanoma encaminhado, fn=melanoma nao encaminhado, fp=nao_melanoma encaminhado, tn=nao_melanoma nao encaminhado
    vlm_metrics: MetricSet
    cnn_feasible: bool
    cnn_infeasible_reason: Optional[str]
    cnn_counts: Optional[BinaryCounts]  # mesmas células de triagem, para a CNN selecionada
    cnn_metrics: Optional[MetricSet]
    difference_f1: Optional[float]  # vlm.f1 - cnn.f1, só se ambos definidos (F1 da classe "encaminhar")


def compute_point_estimate(
    universe_ids: list[str],
    vlm_status: dict[str, str],
    cnn_rows: dict[str, CnnRow],
    tiebreak: dict[str, int],
    real_by_lesion: dict[str, str],
) -> ContrastPointEstimate:
    """Comparação principal (triagem): k = cobertura OPERACIONAL do VLM
    (não mais só cobertura binária diagnóstica). A CNN seleciona as k
    ocorrências de maior confiança (mesma regra aprovada), e sua saída
    positiva/negativa já representa diretamente encaminhar/não
    encaminhar -- nenhuma conversão adicional é necessária do lado da
    CNN."""
    vlm_decisions = vlm_triage_decisions_in_ids(universe_ids, vlm_status)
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
# cada uma em suas próprias ocorrências operacionais -- "sem igualar
# artificialmente as coberturas") -- a MESMA máquina de réplicas
# compartilhadas, parametrizada por um extrator de métrica
# (``MetricExtractor``). Desde 2026-12-29, o extrator padrão para H2/H3
# é `src.evaluation.reanalise_pre_defesa.triage.extract_triage_f1`
# (triagem), não mais um extrator diagnóstico binário separado definido
# aqui -- ver nota de migração no relatório.
# ---------------------------------------------------------------------------
MetricExtractor = Callable[[list[str], dict[str, str], dict[str, str]], Optional[float]]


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
    em suas próprias ocorrências operacionais dessa réplica (sem
    interseção nem cobertura igualada). Réplica inválida quando A ou B é
    indefinida nela."""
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
    OPERACIONAIS -- positivo+negativo+indeterminado -- do VLM na
    réplica), a seleção top-k_b da CNN restrita à réplica, e a diferença
    F1_vlm - F1_cnn (F1 da classe "encaminhar" de triagem). Uma réplica é
    inválida para um dado valor (VLM, CNN ou diferença) quando o
    denominador correspondente é indefinido ou a seleção é inviável
    (k_b maior que o número de ocorrências elegíveis na réplica) --
    nunca substituída por zero."""
    vlm_f1_values: list[float] = []
    cnn_f1_values: list[float] = []
    diff_values: list[float] = []
    infeasible_reasons: dict[str, int] = {}

    for replica_ids in replicas:
        vlm_decisions = vlm_triage_decisions_in_ids(replica_ids, vlm_status)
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
