"""Confiança heurística da CNN para a seleção em cobertura equivalente
(protocolo seção 6.1) e permutação fixa de desempate (protocolo seção 6.2).

confidence_i = |logit(clip(p_i)) - logit(t0)|, escala de log-odds, log
natural, float64. O clipping é proteção numérica para a ordenação -- nunca
altera o escore salvo (``predicted_score``) nem a predição original
(``predicted_binary_target``) lidos de
``experiments/cnn_baseline/s0_ham10000_eval/s0_cnn_scores.csv``.

Esta regra é uma convenção operacional aprovada para ORDENAR candidatos à
abstenção/seleção, não uma recalibração: nenhum parâmetro é ajustado,
nenhum rótulo de teste é usado para ordenar.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

EPS = 1e-7


def logit(x: float) -> float:
    return math.log(x) - math.log(1.0 - x)


def compute_confidence(score_probability: float, threshold: float) -> float:
    """``score_probability`` deve já estar na escala de probabilidade
    (confirmado no inventário: `s0_cnn_scores.csv::predicted_score` é
    probabilidade, não logit -- comparado diretamente ao limiar 0,0811).
    Não aplicar esta função a um valor que já seja logit."""
    p_clip = min(max(float(score_probability), EPS), 1.0 - EPS)
    t_clip = min(max(float(threshold), EPS), 1.0 - EPS)
    return abs(logit(p_clip) - logit(t_clip))


@dataclass
class CnnRow:
    lesion_id: str
    image_id: str
    dx: str
    true_binary_target: str
    status: str  # "ok" ou outro (falha técnica da CNN, nunca descartado)
    predicted_score: Optional[float]
    predicted_binary_target: Optional[str]
    confidence: Optional[float]  # None quando não elegível (ver eligibility_reason)
    eligibility_reason: Optional[str]  # None quando elegível; motivo quando não


def load_cnn_rows_with_confidence(csv_path: str | Path, threshold: float) -> dict[str, CnnRow]:
    """``lesion_id -> CnnRow``. Preserva TODAS as linhas do arquivo no
    denominador total (mesmo não elegíveis para seleção por confiança) --
    protocolo seção 6.2: "escores não finitos, ausentes ou fora de [0,1]
    não recebem confiança inventada... mantidos no denominador total e
    identificados como indisponibilidade da CNN"."""
    rows: dict[str, CnnRow] = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            lesion_id = raw["lesion_id"]
            status = raw["status"]
            if status != "ok":
                rows[lesion_id] = CnnRow(
                    lesion_id=lesion_id, image_id=raw["image_id"], dx=raw["dx"],
                    true_binary_target=raw["true_binary_target"], status=status,
                    predicted_score=None, predicted_binary_target=None,
                    confidence=None, eligibility_reason=f"status_cnn_nao_ok:{status}",
                )
                continue

            try:
                score = float(raw["predicted_score"])
            except (TypeError, ValueError):
                rows[lesion_id] = CnnRow(
                    lesion_id=lesion_id, image_id=raw["image_id"], dx=raw["dx"],
                    true_binary_target=raw["true_binary_target"], status=status,
                    predicted_score=None, predicted_binary_target=raw.get("predicted_binary_target"),
                    confidence=None, eligibility_reason="escore_nao_numerico",
                )
                continue

            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                rows[lesion_id] = CnnRow(
                    lesion_id=lesion_id, image_id=raw["image_id"], dx=raw["dx"],
                    true_binary_target=raw["true_binary_target"], status=status,
                    predicted_score=score, predicted_binary_target=raw.get("predicted_binary_target"),
                    confidence=None, eligibility_reason="escore_fora_de_[0,1]_ou_nao_finito",
                )
                continue

            confidence = compute_confidence(score, threshold)
            rows[lesion_id] = CnnRow(
                lesion_id=lesion_id, image_id=raw["image_id"], dx=raw["dx"],
                true_binary_target=raw["true_binary_target"], status=status,
                predicted_score=score, predicted_binary_target=raw["predicted_binary_target"],
                confidence=confidence, eligibility_reason=None,
            )
    return rows


# ---------------------------------------------------------------------------
# Permutação fixa de desempate (protocolo seção 6.2): gerador NumPy PCG64,
# semente 20261106, sobre os IDs de lesão ORDENADOS (ordem determinística de
# entrada) -- depende só dos IDs, nunca de rótulo, acerto, modelo favorecido
# ou ordem de chegada dos resultados.
# ---------------------------------------------------------------------------
TIEBREAK_SEED = 20261106


def build_tiebreak_positions(all_lesion_ids: list[str]) -> dict[str, int]:
    """``lesion_id -> posição fixa`` (0 = desempate mais favorável, ou
    seja, escolhido primeiro). Construída UMA vez sobre a lista ordenada
    de IDs do manifesto completo (3000 lesões); reutilizada, sem recriar,
    em toda seleção observada e em toda réplica bootstrap."""
    sorted_ids = sorted(set(all_lesion_ids))
    rng = np.random.Generator(np.random.PCG64(TIEBREAK_SEED))
    permuted_positions = rng.permutation(len(sorted_ids))
    # permuted_positions[i] é a posição de desempate atribuída ao i-ésimo
    # id da lista ordenada -- determinístico dado numpy/PCG64/seed fixos.
    return {lesion_id: int(permuted_positions[i]) for i, lesion_id in enumerate(sorted_ids)}


NUMPY_VERSION = np.__version__
