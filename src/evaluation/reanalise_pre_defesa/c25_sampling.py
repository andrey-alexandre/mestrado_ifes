"""Amostragem da subamostra de repetibilidade C25 (protocolo seção 11):
100 lesões (50 melanomas + 50 não-melanomas, vagas de não-melanoma
distribuídas pelos seis `dx` elegíveis pelo método de Hamilton,
desempate lexicográfico), sem reposição, universo = lesões do manifesto
principal com S2 disponível, sem seleção por acerto/resposta/
estabilidade anteriores. Gerador NumPy PCG64, semente 20261118.

Este módulo só SORTEIA uma subamostra -- não faz nenhuma chamada a
LLM/API.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

C25_SAMPLING_SEED = 20261118
N_MELANOMA = 50
N_NAO_MELANOMA = 50
MELANOMA_DX = "mel"


def hamilton_apportionment(population_by_category: dict[str, int], total_seats: int) -> dict[str, int]:
    """Método de Hamilton (maiores restos): cota exata =
    total_seats * pop_categoria / pop_total; cada categoria recebe o
    piso da cota exata; os assentos restantes (``total_seats - soma dos
    pisos``) vão, um a um, às categorias com maior parte fracionária.
    Desempate lexicográfico pelo NOME da categoria (determinístico, sem
    aleatoriedade) quando partes fracionárias empatam exatamente."""
    total_population = sum(population_by_category.values())
    exact_quotas = {
        cat: total_seats * pop / total_population for cat, pop in population_by_category.items()
    }
    seats = {cat: int(q) for cat, q in exact_quotas.items()}
    remainders = {cat: exact_quotas[cat] - seats[cat] for cat in population_by_category}

    remaining_seats = total_seats - sum(seats.values())
    ordered_categories = sorted(
        population_by_category.keys(), key=lambda cat: (-remainders[cat], cat),
    )
    for cat in ordered_categories[:remaining_seats]:
        seats[cat] += 1

    assert sum(seats.values()) == total_seats, "Hamilton: soma dos assentos != total_seats"
    for cat, seat_count in seats.items():
        assert seat_count <= population_by_category[cat], (
            f"Hamilton: categoria {cat} recebeu {seat_count} vagas mas só tem "
            f"{population_by_category[cat]} lesões elegíveis -- inviável sem substituição de regra"
        )
    return seats


@dataclass
class C25Sample:
    melanoma_lesion_ids: list[str]
    nao_melanoma_lesion_ids: list[str]
    seats_by_dx: dict[str, int]
    inclusion_probability_by_lesion: dict[str, float]


def draw_c25_sample(
    eligible_lesion_ids_by_dx: dict[str, list[str]],  # dx -> lesion_ids elegíveis (S2 disponível), ordenados
    seed: int = C25_SAMPLING_SEED,
) -> C25Sample:
    """``eligible_lesion_ids_by_dx`` deve conter TODAS as sete categorias
    `dx` (incluindo ``mel``), cada lista já em ordem fixa determinística
    (ex. ordem do manifesto) -- a ordem de entrada afeta qual PCG64
    stream consome cada sorteio, então deve ser fixada pelo chamador."""
    rng = np.random.Generator(np.random.PCG64(seed))

    melanoma_pool = eligible_lesion_ids_by_dx[MELANOMA_DX]
    if len(melanoma_pool) < N_MELANOMA:
        raise ValueError(f"Apenas {len(melanoma_pool)} melanomas elegíveis; C25 exige {N_MELANOMA}")
    melanoma_idx = rng.choice(len(melanoma_pool), size=N_MELANOMA, replace=False)
    melanoma_ids = [melanoma_pool[i] for i in sorted(melanoma_idx)]

    non_melanoma_dx = [dx for dx in eligible_lesion_ids_by_dx if dx != MELANOMA_DX]
    population_by_dx = {dx: len(eligible_lesion_ids_by_dx[dx]) for dx in non_melanoma_dx}
    seats_by_dx = hamilton_apportionment(population_by_dx, N_NAO_MELANOMA)

    nao_melanoma_ids: list[str] = []
    for dx in sorted(non_melanoma_dx):
        pool = eligible_lesion_ids_by_dx[dx]
        k = seats_by_dx[dx]
        if k == 0:
            continue
        idx = rng.choice(len(pool), size=k, replace=False)
        nao_melanoma_ids.extend(pool[i] for i in sorted(idx))

    inclusion_probability: dict[str, float] = {}
    for lid in melanoma_pool:
        inclusion_probability[lid] = N_MELANOMA / len(melanoma_pool)
    for dx in non_melanoma_dx:
        pool = eligible_lesion_ids_by_dx[dx]
        k = seats_by_dx[dx]
        prob = (k / len(pool)) if pool else 0.0
        for lid in pool:
            inclusion_probability[lid] = prob

    return C25Sample(
        melanoma_lesion_ids=melanoma_ids,
        nao_melanoma_lesion_ids=nao_melanoma_ids,
        seats_by_dx=seats_by_dx,
        inclusion_probability_by_lesion=inclusion_probability,
    )
