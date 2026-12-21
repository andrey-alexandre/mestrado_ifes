"""Triagem com indeterminado como encaminhamento (protocolo seção 9) --
outra leitura dos MESMOS registros/réplicas, não um novo sorteio.

Decisão operacional: positivo -> encaminhar; indeterminado -> encaminhar;
negativo -> não encaminhar. Recusa, resposta inválida, falha técnica,
ausência de execução e máscara vazia permanecem SEM decisão operacional
(contabilizadas separadamente, nunca convertidas em encaminhamento).

A CNN usa suas decisões ORIGINAIS no limiar congelado para a triagem
(nunca a abstenção criada para a análise seletiva, que é exclusiva da
comparação principal por cobertura equivalente).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.evaluation.reanalise_pre_defesa.metrics import (
    BinaryCounts,
    MELANOMA,
    NAO_MELANOMA,
    MetricSet,
    compute_metric_set,
    safe_div as _safe_div,
)
from src.evaluation.stage6_operational_status import (
    OP_INDETERMINADO,
    OP_NEGATIVO,
    OP_POSITIVO,
)

ENCAMINHAR = "encaminhar"
NAO_ENCAMINHAR = "nao_encaminhar"
SEM_DECISAO_OPERACIONAL = "sem_decisao_operacional"


def triage_decision(operational_status: str) -> str:
    if operational_status in (OP_POSITIVO, OP_INDETERMINADO):
        return ENCAMINHAR
    if operational_status == OP_NEGATIVO:
        return NAO_ENCAMINHAR
    return SEM_DECISAO_OPERACIONAL


@dataclass
class TriageIndicators:
    n_total: int
    n_operational_valid: int  # positivo + negativo + indeterminado
    n_encaminhados: int
    n_nao_encaminhados: int
    n_sem_decisao: int
    coverage_operational: Optional[float]
    coverage_operational_melanoma: Optional[float]
    coverage_operational_nao_melanoma: Optional[float]
    encaminhados_sobre_n: Optional[float]
    encaminhados_sobre_saidas_validas: Optional[float]
    melanomas_encaminhados_sobre_n1: Optional[float]
    nao_melanomas_nao_encaminhados_sobre_n0: Optional[float]
    metric_set: MetricSet  # sens/espec/precisao/F1/BA/acc tratando encaminhar=positivo
    missing_by_reason: dict[str, int]


def compute_triage_indicators(
    universe_lesion_ids: list[str],
    operational_status_by_lesion: dict[str, str],  # lesion_id -> status operacional (8 estados)
    real_by_lesion: dict[str, str],
) -> TriageIndicators:
    n_total = len(universe_lesion_ids)
    n1 = sum(1 for lid in universe_lesion_ids if real_by_lesion.get(lid) == MELANOMA)
    n0 = n_total - n1

    tp = tn = fp = fn = 0
    n_encaminhados = n_nao_encaminhados = n_sem_decisao = 0
    melanomas_encaminhados = 0
    nao_melanomas_nao_encaminhados = 0
    missing_by_reason: dict[str, int] = {}

    for lid in universe_lesion_ids:
        op_status = operational_status_by_lesion.get(lid)
        decision = triage_decision(op_status) if op_status is not None else SEM_DECISAO_OPERACIONAL
        real = real_by_lesion.get(lid)
        real_positive = real == MELANOMA

        if decision == ENCAMINHAR:
            n_encaminhados += 1
            if real_positive:
                tp += 1
                melanomas_encaminhados += 1
            else:
                fp += 1
        elif decision == NAO_ENCAMINHAR:
            n_nao_encaminhados += 1
            if real_positive:
                fn += 1
            else:
                tn += 1
                nao_melanomas_nao_encaminhados += 1
        else:
            n_sem_decisao += 1
            missing_by_reason[op_status or "sem_registro"] = missing_by_reason.get(op_status or "sem_registro", 0) + 1

    n_operational_valid = n_encaminhados + n_nao_encaminhados
    counts = BinaryCounts(tp=tp, tn=tn, fp=fp, fn=fn)
    metric_set = compute_metric_set(counts)

    return TriageIndicators(
        n_total=n_total, n_operational_valid=n_operational_valid,
        n_encaminhados=n_encaminhados, n_nao_encaminhados=n_nao_encaminhados, n_sem_decisao=n_sem_decisao,
        coverage_operational=_safe_div(n_operational_valid, n_total),
        coverage_operational_melanoma=_safe_div(
            sum(1 for lid in universe_lesion_ids if real_by_lesion.get(lid) == MELANOMA and triage_decision(operational_status_by_lesion.get(lid, "")) != SEM_DECISAO_OPERACIONAL),
            n1,
        ),
        coverage_operational_nao_melanoma=_safe_div(
            sum(1 for lid in universe_lesion_ids if real_by_lesion.get(lid) == NAO_MELANOMA and triage_decision(operational_status_by_lesion.get(lid, "")) != SEM_DECISAO_OPERACIONAL),
            n0,
        ),
        encaminhados_sobre_n=_safe_div(n_encaminhados, n_total),
        encaminhados_sobre_saidas_validas=_safe_div(n_encaminhados, n_operational_valid),
        melanomas_encaminhados_sobre_n1=_safe_div(melanomas_encaminhados, n1),
        nao_melanomas_nao_encaminhados_sobre_n0=_safe_div(nao_melanomas_nao_encaminhados, n0),
        metric_set=metric_set,
        missing_by_reason=missing_by_reason,
    )


def extract_triage_f1(
    universe_ids: list[str], operational_status_by_lesion: dict[str, str], real_by_lesion: dict[str, str],
) -> Optional[float]:
    """Compatível com `contrasts.MetricExtractor` -- reaproveitado pelo
    motor bootstrap genérico para IC de F1 de triagem (ponto único ou
    diferença pareada), sem reimplementar o laço de réplicas."""
    return compute_triage_indicators(universe_ids, operational_status_by_lesion, real_by_lesion).metric_set.f1


def common_operational_domain(
    lesion_ids: list[str],
    status_a: dict[str, str],
    status_b: dict[str, str],
) -> list[str]:
    """Para diferenças de métricas de triagem entre dois sistemas:
    restringe às lesões com decisão operacional válida (encaminhar ou não
    encaminhar) EM AMBOS os sistemas -- só para compatibilizar
    denominadores na triagem (protocolo seção 9), nunca a interseção
    binária diagnóstica, e inclui indeterminados encaminhados."""
    def has_operational_decision(status_map: dict[str, str], lid: str) -> bool:
        return triage_decision(status_map.get(lid, "")) != SEM_DECISAO_OPERACIONAL

    return [
        lid for lid in lesion_ids
        if has_operational_decision(status_a, lid) and has_operational_decision(status_b, lid)
    ]
