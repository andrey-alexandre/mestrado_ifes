"""Etapa 3 (protocolo pré-defesa) -- disponibilidade de informações de
COR nos pareceres ABCD já existentes, nas 3.000 lesões, Gemini e GPT,
condições S0/S1/S2 (role `diagnostic_abcd`). Responde à parte de C15
sobre limitação do contorno: o contorno vermelho é desenhado sobre uma
imagem colorida em TODAS as condições (S0 inclusive) -- esta análise
verifica se o campo "cor" do protocolo ABCD é de fato preenchido pelo
modelo nas respostas já salvas, não se o contorno em si carrega cor
diagnóstica.

NÃO faz nenhuma chamada nova. Reusa, sem modificar,
`src.evaluation.five_axes_complement.analyze_abcd_record` (o mesmo
extrator já auditado em `docs/reconstruction/37_*`/`38_*`, antes
restrito às 300 lesões complementares) e
`src.evaluation.stage6_sources.select_official_call_records` (mesma
seleção de tentativa oficial do pipeline quantitativo). Não decide
correção clínica: só relata se o campo existe/é interpretável no texto.

ESTE SCRIPT NÃO FOI EXECUTADO por esta entrega -- rode-o e devolva
`experiments/evaluation/reanalise_pre_defesa_2026_12/cor_disponibilidade_pareceres.csv`.

Uso:
    python scripts/run_cor_disponibilidade_pareceres.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.five_axes_complement import analyze_abcd_record  # noqa: E402
from src.evaluation.reanalise_pre_defesa.loading import (  # noqa: E402
    GEMINI_CALL_LOG,
    GEMINI_MODEL,
    GEMINI_REPROCESSED,
    GPT_CALL_LOG,
    GPT_MODEL,
    MANIFEST_3000,
    load_vlm_official_selection,
)
from src.evaluation.stage6_sources import (  # noqa: E402
    build_lesion_events_for_role_condition,
    load_manifest_rows,
)

ROLE_ABCD = "diagnostic_abcd"
OUTPUT_PATH = (
    REPO_ROOT / "experiments" / "evaluation" / "reanalise_pre_defesa_2026_12"
    / "cor_disponibilidade_pareceres.csv"
)


def main() -> None:
    manifest_rows = load_manifest_rows(MANIFEST_3000)

    selections = {
        "gemini": load_vlm_official_selection(GEMINI_MODEL, GEMINI_CALL_LOG, GEMINI_REPROCESSED),
        "gpt": load_vlm_official_selection(GPT_MODEL, GPT_CALL_LOG, None),
    }

    rows: list[dict] = []
    for model_label, selection in selections.items():
        for condition in ("s0", "s1", "s2"):
            events = build_lesion_events_for_role_condition(selection, ROLE_ABCD, condition, manifest_rows)
            n_total = len(manifest_rows)
            n_sem_registro = 0
            status_counts: dict[str, int] = {}
            cor_values: list[float] = []
            for row in manifest_rows:
                record = events.get(row["lesion_id"])
                if record is None:
                    n_sem_registro += 1
                    continue
                raw_text = record.get("raw_response_text")
                result = analyze_abcd_record(raw_text)
                if result is None:
                    status_counts["formato_nao_reconhecido"] = status_counts.get("formato_nao_reconhecido", 0) + 1
                    continue
                cor_extraction = result.extractions.get("cor")
                status = cor_extraction.status if cor_extraction else "sem_extracao_abcd"
                status_counts[status] = status_counts.get(status, 0) + 1
                if cor_extraction and cor_extraction.numeric_value is not None:
                    cor_values.append(cor_extraction.numeric_value)

            n_cor_ok = status_counts.get("ok", 0)
            rows.append({
                "modelo": model_label, "condicao": condition,
                "n_total_manifesto": n_total,
                "n_sem_registro_oficial_abcd": n_sem_registro,
                "n_cor_extraida_ok": n_cor_ok,
                "taxa_cor_extraida_ok": n_cor_ok / n_total if n_total else None,
                "cor_valor_medio_quando_extraida": (sum(cor_values) / len(cor_values)) if cor_values else None,
                "cor_valor_min": min(cor_values) if cor_values else None,
                "cor_valor_max": max(cor_values) if cor_values else None,
                "distribuicao_status_campo_cor": dict(sorted(status_counts.items())),
            })

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"OK -- {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
