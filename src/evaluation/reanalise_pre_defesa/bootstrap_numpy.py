"""Réplica bootstrap compartilhada (protocolo seção 8.1): NumPy PCG64,
semente 42, 5.000 réplicas, estratificadas por `dx`, em ordem fixa de
`dx` e de IDs. Gerador DISTINTO de `src.evaluation.stage6_bootstrap`
(que usa `random.Random` da stdlib): o protocolo desta reanálise exige
explicitamente NumPy PCG64, que não produz a mesma sequência que o
gerador da stdlib mesmo com a "mesma" semente -- não há equivalência
bit-a-bit entre os dois, e esta reanálise não tenta reproduzir as
réplicas da v1/v2 Wilson, que usam outra metodologia (bootstrap sobre a
interseção binária fixa, não sobre seleção recalculada por réplica).

Uma única lista de 5.000 réplicas é gerada aqui e reutilizada, sem
modificação, para TODOS os contrastes do mesmo manifesto (principal de
3.000 ou complementar de 300) -- nunca resampleada por sistema.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

N_REPLICAS = 5000
BOOTSTRAP_SEED = 42
MIN_VALID_REPLICAS = 4750  # protocolo seção 8.2


def generate_stratified_replica(
    lesion_ids_by_category: dict[str, list[str]], rng: np.random.Generator
) -> list[str]:
    """Uma réplica: para cada categoria `dx` (em ordem alfabética fixa),
    sorteia com reposição exatamente tantas ocorrências quanto a
    categoria tem no manifesto original (cota preservada exatamente).
    A ordem de iteração das categorias é fixa (`sorted`), e dentro de
    cada categoria o pool de IDs é usado na ordem recebida (o chamador
    deve fornecer os IDs em ordem fixa, p.ex. a ordem do manifesto) --
    garante reprodutibilidade dado numpy/PCG64/seed fixos."""
    replica: list[str] = []
    for category in sorted(lesion_ids_by_category):
        pool = lesion_ids_by_category[category]
        idx = rng.integers(0, len(pool), size=len(pool))
        replica.extend(pool[i] for i in idx)
    return replica


def generate_replicas(
    lesion_ids_by_category: dict[str, list[str]],
    n_replicas: int = N_REPLICAS,
    seed: int = BOOTSTRAP_SEED,
) -> list[list[str]]:
    rng = np.random.Generator(np.random.PCG64(seed))
    return [generate_stratified_replica(lesion_ids_by_category, rng) for _ in range(n_replicas)]


def percentile_two_sided(values: list[float], confidence: float = 0.95) -> tuple[Optional[float], Optional[float]]:
    """IC bilateral: percentis 2,5/97,5 (interpolação linear, `numpy`
    default `method="linear"`). ``values`` deve conter só estimativas
    válidas (não-None) -- o chamador decide separadamente se o número de
    réplicas válidas atinge `MIN_VALID_REPLICAS`."""
    if not values:
        return None, None
    alpha = (1.0 - confidence) / 2.0
    lo = float(np.percentile(values, 100 * alpha, method="linear"))
    hi = float(np.percentile(values, 100 * (1 - alpha), method="linear"))
    return lo, hi


def percentile_one_sided_lower(values: list[float], confidence: float = 0.95) -> Optional[float]:
    """Limite inferior unilateral de 95%: percentil 5 (protocolo seção
    8.2). Convenção [L95; +infinito) -- o chamador documenta a escala
    limitada da diferença separadamente."""
    if not values:
        return None
    alpha = 1.0 - confidence
    return float(np.percentile(values, 100 * alpha, method="linear"))
