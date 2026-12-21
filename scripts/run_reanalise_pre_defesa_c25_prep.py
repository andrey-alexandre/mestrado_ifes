"""Preparação da repetibilidade C25 (protocolo seção 11) -- amostra de
100 lesões (50 melanomas + 50 não-melanomas via Hamilton), manifesto com
probabilidades de inclusão, e um orçamento APROXIMADO de chamadas usando
só os registros já existentes (sem token/custo logados -- ver nota no
JSON de saída). NÃO dispara nenhuma chamada de API/Ollama.

ESTE SCRIPT NÃO FOI EXECUTADO por esta entrega. Rode-o e devolva o
conteúdo de `experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/`
para a preparação do orçamento real e aprovação antes da API.

Uso:
    python scripts/run_reanalise_pre_defesa_c25_prep.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.reanalise_pre_defesa.c25_sampling import (  # noqa: E402
    C25_SAMPLING_SEED,
    N_MELANOMA,
    N_NAO_MELANOMA,
    draw_c25_sample,
)
from src.evaluation.reanalise_pre_defesa.loading import (  # noqa: E402
    GEMINI_CALL_LOG,
    GEMINI_MODEL,
    GEMINI_REPROCESSED,
    MANIFEST_3000,
    ROLE_SUMMARY,
    S0_S1_S2_MANIFEST,
    load_manifest_data,
    load_vlm_official_selection,
)
from src.evaluation.stage6_sources import build_lesion_events_for_role_condition  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "experiments" / "evaluation" / "reanalise_pre_defesa_2026_12" / "c25_repetibilidade"


def main() -> None:
    manifest_data = load_manifest_data(MANIFEST_3000, S0_S1_S2_MANIFEST)

    eligible_by_dx: dict[str, list[str]] = {}
    for dx, lesion_ids in manifest_data.lesion_ids_by_category.items():
        eligible_by_dx[dx] = [
            lid for lid in lesion_ids
            if manifest_data.s2_availability.status_by_lesion.get(lid) == "disponivel"
        ]

    sample = draw_c25_sample(eligible_by_dx, seed=C25_SAMPLING_SEED)
    selected_ids = set(sample.melanoma_lesion_ids) | set(sample.nao_melanoma_lesion_ids)

    manifest_by_id = {row["lesion_id"]: row for row in manifest_data.manifest_rows}
    manifest_rows_out = []
    for lid, inclusion_prob in sample.inclusion_probability_by_lesion.items():
        row = manifest_by_id[lid]
        manifest_rows_out.append({
            "lesion_id": lid, "image_id": row["image_id"], "dx": row["dx"],
            "binary_target": row["binary_target"],
            "selecionada_c25": lid in selected_ids,
            "probabilidade_inclusao": inclusion_prob,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Manifesto completo do universo elegível, com probabilidade de
    # inclusão (necessário para a ponderação por estrato da seção 11,
    # mesmo para as lesões NÃO selecionadas).
    with open(OUTPUT_DIR / "c25_universo_elegivel_com_probabilidades.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows_out)

    # Manifesto só das 100 selecionadas -- este é o arquivo a passar para
    # `--subset-manifest` do executor existente.
    selected_rows = [r for r in manifest_rows_out if r["selecionada_c25"]]
    assert len(selected_rows) == N_MELANOMA + N_NAO_MELANOMA
    with open(OUTPUT_DIR / "c25_manifesto_100_lesoes.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["lesion_id", "image_id", "dx", "binary_target"])
        writer.writeheader()
        for r in selected_rows:
            writer.writerow({k: r[k] for k in ("lesion_id", "image_id", "dx", "binary_target")})

    with open(OUTPUT_DIR / "c25_registro_amostragem.json", "w", encoding="utf-8") as f:
        json.dump({
            "seed_pcg64": C25_SAMPLING_SEED,
            "n_melanoma": N_MELANOMA,
            "n_nao_melanoma": N_NAO_MELANOMA,
            "seats_hamilton_por_dx": sample.seats_by_dx,
            "n_elegiveis_por_dx": {dx: len(ids) for dx, ids in eligible_by_dx.items()},
            "nota": (
                "Amostra enriquecida (nao representa a prevalencia original); "
                "probabilidades de inclusao salvas para ponderacao por estrato se necessario."
            ),
        }, f, ensure_ascii=False, indent=2)

    # -----------------------------------------------------------------
    # Orçamento aproximado -- SEM token/custo logados historicamente
    # (confirmado: `CallRecord`, src/multiagent/vlm_direct.py, não tem
    # nenhum campo de token/custo/preço -- só `elapsed_s` e o texto bruto
    # já salvo). Os proxies abaixo são aproximações explícitas, não
    # contagens de token reais.
    # -----------------------------------------------------------------
    selection = load_vlm_official_selection(GEMINI_MODEL, GEMINI_CALL_LOG, GEMINI_REPROCESSED)
    events = build_lesion_events_for_role_condition(
        selection, ROLE_SUMMARY, "s2", manifest_data.manifest_rows,
    )
    elapsed_values = []
    response_char_lengths = []
    for record in events.values():
        if record is None:
            continue
        if record.get("elapsed_s") is not None:
            elapsed_values.append(record["elapsed_s"])
        text = record.get("raw_response_text")
        if text:
            response_char_lengths.append(len(text))

    n_calls_planned = (N_MELANOMA + N_NAO_MELANOMA) * 3 * 4  # 1200, protocolo seção 11

    budget = {
        "chamadas_de_papel_planejadas_antes_de_retentativas": n_calls_planned,
        "formula": "100 lesoes x 3 execucoes x 4 papeis (3 diagnosticos + 1 sintese)",
        "aviso": (
            "CallRecord nao loga tokens/custo/preco em nenhuma chamada historica -- "
            "proxies abaixo sao aproximacoes (latencia e tamanho de texto em "
            "caracteres), NAO contagem de token real. Tarifas vigentes do modelo "
            "(gemini-3.1-flash-lite) e precos por categoria de token DEVEM ser "
            "verificados na preparacao da execucao, nao presumidos aqui."
        ),
        "proxy_latencia_historica_summary_s2_segundos": {
            "n_amostras": len(elapsed_values),
            "media": statistics.mean(elapsed_values) if elapsed_values else None,
            "mediana": statistics.median(elapsed_values) if elapsed_values else None,
            "min": min(elapsed_values) if elapsed_values else None,
            "max": max(elapsed_values) if elapsed_values else None,
        },
        "proxy_tamanho_resposta_historica_summary_s2_caracteres": {
            "n_amostras": len(response_char_lengths),
            "media": statistics.mean(response_char_lengths) if response_char_lengths else None,
            "mediana": statistics.median(response_char_lengths) if response_char_lengths else None,
        },
        "campos_a_preencher_pelo_pesquisador_antes_da_api": {
            "preco_por_1k_tokens_entrada_usd": None,
            "preco_por_1k_tokens_saida_usd": None,
            "preco_por_imagem_ou_tokens_de_imagem_usd": None,
            "politica_de_retentativa_historica_confirmada": None,
            "identificador_de_modelo_disponivel_atualmente": None,
        },
    }
    with open(OUTPUT_DIR / "c25_orcamento_aproximado.json", "w", encoding="utf-8") as f:
        json.dump(budget, f, ensure_ascii=False, indent=2)

    print(f"OK -- saidas em {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
