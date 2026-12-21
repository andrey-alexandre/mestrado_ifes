"""Seleção top-k da CNN em cobertura equivalente (protocolo seções 6.2 e
8.1): ordenação por confiança decrescente + posição de desempate
crescente, seleção exata de k ocorrências (nunca porcentagem arredondada,
nunca cota de classe), tanto na amostra observada (lesion_id únicos)
quanto em cada réplica bootstrap (ocorrências, com repetição).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.evaluation.reanalise_pre_defesa.cnn_confidence import CnnRow


@dataclass
class SelectionResult:
    selected_lesion_ids: list[str]  # prefixo do ranking fixo
    k_requested: int
    k_available_eligible: int
    feasible: bool  # False se k_available_eligible < k_requested
    reason_if_infeasible: Optional[str]


def rank_eligible_lesion_ids(
    candidate_lesion_ids: list[str],
    cnn_rows: dict[str, CnnRow],
    tiebreak_positions: dict[str, int],
) -> list[str]:
    """``candidate_lesion_ids`` ordenados por confiança CNN decrescente,
    desempate por posição fixa crescente. IDs sem CNN elegível (ausente de
    ``cnn_rows`` ou com ``confidence is None``) são excluídos do ranking
    (não recebem confiança inventada)."""
    eligible = [
        lid for lid in candidate_lesion_ids
        if lid in cnn_rows and cnn_rows[lid].confidence is not None
    ]
    eligible.sort(key=lambda lid: (-cnn_rows[lid].confidence, tiebreak_positions[lid]))
    return eligible


def select_top_k_observed(
    universe_lesion_ids: list[str],
    k: int,
    cnn_rows: dict[str, CnnRow],
    tiebreak_positions: dict[str, int],
) -> SelectionResult:
    """Seleção observada (amostra real, sem repetição): ``universe_lesion_ids``
    é o universo elegível (manifesto principal, ou o subconjunto com CNN
    disponível). Protocolo seção 6.2: "se houver menos de k escores
    elegíveis, não calcular aquele contraste como se tivesse cobertura
    equivalente: reportar inviabilidade e o motivo"."""
    ranked = rank_eligible_lesion_ids(universe_lesion_ids, cnn_rows, tiebreak_positions)
    k_available = len(ranked)
    if k_available < k:
        return SelectionResult(
            selected_lesion_ids=[], k_requested=k, k_available_eligible=k_available,
            feasible=False,
            reason_if_infeasible=(
                f"apenas {k_available} escores CNN elegíveis disponíveis; "
                f"cobertura-alvo exige k={k} -- contraste reportado como inviável, "
                f"denominador/cobertura-alvo não reduzidos silenciosamente"
            ),
        )
    return SelectionResult(
        selected_lesion_ids=ranked[:k], k_requested=k, k_available_eligible=k_available,
        feasible=True, reason_if_infeasible=None,
    )


def select_top_k_occurrences_in_replica(
    replica_lesion_ids: list[str],
    k: int,
    cnn_rows: dict[str, CnnRow],
    tiebreak_positions: dict[str, int],
) -> list[int]:
    """``replica_lesion_ids`` é UMA réplica bootstrap (lista com
    repetição). Devolve os ÍNDICES (posições na réplica) das k ocorrências
    selecionadas -- não lesion_ids únicos, porque a mesma lesão pode
    aparecer mais de uma vez e cada ocorrência é uma observação bootstrap
    distinta (protocolo seção 8.1: "uma fronteira top-k pode selecionar
    apenas parte das cópias de um mesmo ID; são ocorrências bootstrap, não
    novas decisões de inferência"). Desempate, nesta ordem: confiança
    decrescente, posição fixa de desempate crescente, posição da
    ocorrência na réplica crescente (para cópias do mesmo ID com a mesma
    confiança)."""
    eligible_indices = [
        i for i, lid in enumerate(replica_lesion_ids)
        if lid in cnn_rows and cnn_rows[lid].confidence is not None
    ]
    eligible_indices.sort(
        key=lambda i: (
            -cnn_rows[replica_lesion_ids[i]].confidence,
            tiebreak_positions[replica_lesion_ids[i]],
            i,
        )
    )
    return eligible_indices[:k]
