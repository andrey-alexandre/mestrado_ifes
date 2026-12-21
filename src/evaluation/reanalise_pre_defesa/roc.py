"""ROC/AUC da CNN e comparação retrospectiva de pontos operacionais do VLM
(protocolo seção 10). Implementação sem dependência de scikit-learn (não
é dependência atual do projeto) -- ROC por varredura de limiares
distintos presentes nos escores, AUC por regra do trapézio.

Mantém distintos, nunca confundidos: (1) ROC/AUC global da CNN nas 3.000
lesões elegíveis; (2) painel operacional compatível (CNN restrita às
lesões com saída operacional válida do VLM e escore CNN disponível);
(3) ponto do VLM (1-especificidade, sensibilidade), nunca uma curva/AUC
inventada do VLM; (4) busca retrospectiva do ponto da CNN de maior
sensibilidade com FPR <= FPR do VLM, com empates resolvidos por FPR
menor e, persistindo, por limiar numérico maior.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

MELANOMA = "melanoma"


@dataclass
class RocPoint:
    threshold: float
    fpr: float
    tpr: float


@dataclass
class RocResult:
    points: list[RocPoint]  # ordenados por threshold decrescente
    auc: Optional[float]
    n_positive: int
    n_negative: int


def compute_roc(scores_and_labels: list[tuple[float, bool]]) -> RocResult:
    """``scores_and_labels``: lista de (escore de melanoma em [0,1],
    rótulo real é melanoma?). Limiares candidatos = escores distintos
    observados (mais +inf/-inf para fechar a curva em (0,0) e (1,1))."""
    n_positive = sum(1 for _, is_pos in scores_and_labels if is_pos)
    n_negative = len(scores_and_labels) - n_positive
    if n_positive == 0 or n_negative == 0:
        return RocResult(points=[], auc=None, n_positive=n_positive, n_negative=n_negative)

    thresholds = sorted({s for s, _ in scores_and_labels}, reverse=True)
    thresholds = [float("inf")] + thresholds + [float("-inf")]

    points: list[RocPoint] = []
    for t in thresholds:
        tp = sum(1 for s, is_pos in scores_and_labels if is_pos and s >= t)
        fp = sum(1 for s, is_pos in scores_and_labels if (not is_pos) and s >= t)
        tpr = tp / n_positive
        fpr = fp / n_negative
        points.append(RocPoint(threshold=t, fpr=fpr, tpr=tpr))

    # Regra do trapézio manual (evita depender de `np.trapz`/`np.trapezoid`,
    # cujo nome muda entre versões de NumPy). `points` está em ordem de
    # threshold decrescente, logo fpr/tpr são não decrescentes ao longo da
    # lista -- a curva já está na ordem correta para a soma de trapézios.
    auc = 0.0
    for prev, curr in zip(points, points[1:]):
        auc += (curr.fpr - prev.fpr) * (curr.tpr + prev.tpr) / 2.0
    return RocResult(points=points, auc=float(auc), n_positive=n_positive, n_negative=n_negative)


@dataclass
class OperatingPoint:
    fpr: float
    sensitivity: float  # = tpr
    specificity: float


def vlm_operating_point(tp: int, fn: int, tn: int, fp: int) -> Optional[OperatingPoint]:
    if (tp + fn) == 0 or (tn + fp) == 0:
        return None
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    return OperatingPoint(fpr=1.0 - specificity, sensitivity=sensitivity, specificity=specificity)


@dataclass
class RetrospectiveMatch:
    cnn_threshold: float
    cnn_fpr: float
    cnn_sensitivity: float
    vlm_fpr: float
    fpr_residual: float  # cnn_fpr - vlm_fpr (deve ser <= 0)
    feasible: bool
    reason_if_infeasible: Optional[str]


def retrospective_same_specificity_point(
    roc: RocResult, vlm_point: OperatingPoint,
) -> RetrospectiveMatch:
    """Ponto da CNN de maior sensibilidade com FPR <= FPR do VLM.
    Empate de sensibilidade: menor FPR; persistindo, maior limiar
    numérico (permite o ponto de não encaminhar ninguém, threshold=+inf).
    Blocos de escores empatados são preservados (nenhuma interpolação
    probabilística)."""
    candidates = [p for p in roc.points if p.fpr <= vlm_point.fpr]
    if not candidates:
        return RetrospectiveMatch(
            cnn_threshold=float("nan"), cnn_fpr=float("nan"), cnn_sensitivity=float("nan"),
            vlm_fpr=vlm_point.fpr, fpr_residual=float("nan"), feasible=False,
            reason_if_infeasible="nenhum ponto da ROC da CNN tem FPR <= FPR do VLM",
        )
    best = max(candidates, key=lambda p: (p.tpr, -p.fpr, p.threshold))
    return RetrospectiveMatch(
        cnn_threshold=best.threshold, cnn_fpr=best.fpr, cnn_sensitivity=best.tpr,
        vlm_fpr=vlm_point.fpr, fpr_residual=best.fpr - vlm_point.fpr, feasible=True,
        reason_if_infeasible=None,
    )
