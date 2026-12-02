"""Complemento dos cinco eixos da qualificação (estrutura, aritmética
ABCD, coerência escore/limiar/classificação, concordância inter-métodos,
categoria de resposta x diagnóstico de referência) sobre o corpus já
existente das 300 lesões S2 x 4 modelos (Gemini/GPT/Qwen3-VL/MedGemma).

Preserva integralmente a revisão qualitativa de fidelidade textual já
concluída (`review_template.csv`, não lido nem escrito aqui) e os
artefatos oficiais (call logs, manifestos, reprocessamento do Gemini) --
SÓ LEITURA desses artefatos, via `src.evaluation.stage6_sources` (mesma
seleção oficial de tentativa usada pelos resultados quantitativos
finais). Nenhuma chamada nova a LLM/API/Ollama. Nenhuma escrita fora de
`experiments/evaluation/five_axes_complement/` (diretório novo, separado
de tudo que já existe).

Ver metodologia completa, limitações e correspondência com os cinco
eixos originais em
`docs/reconstruction/37_five_axes_complement_implementation.md`.

Usage:
    python scripts/run_five_axes_complement_survey.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation import five_axes_complement as fx  # noqa: E402
from src.evaluation.stage6_sources import (  # noqa: E402
    load_call_log_rows,
    load_manifest_rows,
    load_s2_availability,
    merge_gemini_reprocessed_decisao_final,
    select_official_call_records,
)

MANIFEST_300 = REPO_ROOT / "experiments" / "multiagent" / "local_300_s2_subset" / "local_300_s2_subset_manifest.csv"
S0_S1_S2_MANIFEST = REPO_ROOT / "experiments" / "multiagent" / "s0_s1_s2_preparation_manifest.csv"

GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_CALL_LOG = REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GEMINI_MODEL / "call_log_main.jsonl"
GEMINI_REPROCESSED = (
    REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GEMINI_MODEL / "reprocessing"
    / "call_log_main.decisao_final_reprocessed.jsonl"
)
GPT_MODEL = "gpt-5.4-nano"
GPT_CALL_LOG = REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GPT_MODEL / "call_log_main.jsonl"
MEDGEMMA_MODEL = "medgemma1.5:4b-it-q4_K_M"
MEDGEMMA_CALL_LOG = (
    REPO_ROOT / "experiments" / "multiagent" / "local_300_s2_subset_matrix" / "medgemma1.5_4b-it-q4_K_M"
    / "call_log_main.jsonl"
)
# CORREÇÃO (apontada pelo pesquisador, 2026-11-26; mesma regra JÁ usada
# pelo script oficial `scripts/run_final_quantitative_analysis_v2_wilson.py:100-120`,
# ver `docs/reconstruction/34_consolidated_dissertation_status_report.md`,
# seção "Reconciliação 2026-11-20"): o MedGemma rodou uma vez na escala
# completa de 3.000 lesões ANTES da redução de escopo para 300. 22 das
# 300 lesões têm sua tentativa oficial de summary/S2 SÓ nesse log antigo
# (nunca reexecutadas no log novo). Sem este log extra, esta análise
# perdia 7 decisões "melanoma" históricas (90 oficiais -> 83 sem este
# log) -- NUNCA tratar `full_scale_matrix/medgemma.../call_log_main.jsonl`
# como "tentativa abandonada": é fonte oficial COMPLEMENTAR, só para
# MedGemma (Gemini/GPT não têm essa divisão de escopo; Qwen3-VL nunca
# rodou em escala 3.000).
MEDGEMMA_HISTORICAL_CALL_LOG = (
    REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / "medgemma1.5_4b-it-q4_K_M"
    / "call_log_main.jsonl"
)
QWEN_MODEL = "qwen3-vl:8b-instruct-q4_K_M"
QWEN_CALL_LOG = (
    REPO_ROOT / "experiments" / "multiagent" / "local_300_s2_subset_matrix" / "qwen3-vl_8b-instruct-q4_K_M"
    / "call_log_main.jsonl"
)

CONDITION = "s2"
OUTPUT_DIR = REPO_ROOT / "experiments" / "evaluation" / "five_axes_complement"
# Fonte oficial para reconciliação (matriz de confusão já publicada,
# `tabela_operacional`/`matrizes_confusao.csv` do fechamento quantitativo
# final) -- NUNCA regenerada aqui, só lida.
OFFICIAL_CONFUSAO_CSV = (
    REPO_ROOT / "experiments" / "evaluation" / "final_quantitative_analysis_v2_wilson" / "matrizes_confusao.csv"
)
# Rótulo exato de cada config no CSV oficial (restrito às 300 lesões) --
# conferido manualmente contra `scripts/run_final_quantitative_analysis_v2_wilson.py`.
OFFICIAL_CONFUSAO_LABEL_BY_MODEL = {
    "Gemini": "Gemini multiagente S2 (300)",
    "GPT": "GPT multiagente S2 (300)",
    "Qwen3-VL": "Qwen3-VL multiagente S2",
    "MedGemma": "MedGemma multiagente S2",
}

MODELS = {
    # real_label -> (model_name, call_log_path, reprocessed_path_or_None, extra_call_log_paths)
    "Gemini": (GEMINI_MODEL, GEMINI_CALL_LOG, GEMINI_REPROCESSED, ()),
    "GPT": (GPT_MODEL, GPT_CALL_LOG, None, ()),
    "Qwen3-VL": (QWEN_MODEL, QWEN_CALL_LOG, None, ()),
    "MedGemma": (MEDGEMMA_MODEL, MEDGEMMA_CALL_LOG, None, (MEDGEMMA_HISTORICAL_CALL_LOG,)),
}


def _load_official_records(model_name, call_log_path, reprocessed_path, extra_call_log_paths=()):
    if not call_log_path.exists():
        return None
    rows = load_call_log_rows(call_log_path)
    for extra_path in extra_call_log_paths:
        if extra_path.exists():
            rows = rows + load_call_log_rows(extra_path)
    if reprocessed_path is not None and reprocessed_path.exists():
        rows = merge_gemini_reprocessed_decisao_final(rows, reprocessed_path)
    return select_official_call_records(rows, model_name)


def _load_official_confusion_matrix() -> dict[str, dict[str, int]]:
    """Lê (só leitura) o fechamento quantitativo oficial já publicado --
    nunca regenerado aqui. Devolve ``label -> {tp,tn,fp,fn,n_binary}``."""
    if not OFFICIAL_CONFUSAO_CSV.exists():
        return {}
    out: dict[str, dict[str, int]] = {}
    with open(OFFICIAL_CONFUSAO_CSV, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["sistema_condicao"]] = {
                "tp": int(row["tp"]), "tn": int(row["tn"]), "fp": int(row["fp"]),
                "fn": int(row["fn"]), "n_binary": int(row["n_binary"]),
            }
    return out


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = load_manifest_rows(MANIFEST_300)
    lesion_ids_300 = [r["lesion_id"] for r in manifest_rows]
    image_id_by_lesion = {r["lesion_id"]: r["image_id"] for r in manifest_rows}
    dx_by_lesion = {r["lesion_id"]: r["dx"] for r in manifest_rows}
    binary_target_by_lesion = {r["lesion_id"]: r["binary_target"] for r in manifest_rows}
    s2_availability = load_s2_availability(S0_S1_S2_MANIFEST)

    print(f"{len(lesion_ids_300)} lesões carregadas de {MANIFEST_300}.")

    loaded = {}
    for real_label, (model_name, call_log_path, reprocessed_path, extra_paths) in MODELS.items():
        selection = _load_official_records(model_name, call_log_path, reprocessed_path, extra_paths)
        loaded[real_label] = selection
        n = len(selection.record_by_key) if selection else 0
        print(f"{real_label}: {n} registros oficiais carregados (todos os papéis/condições do log"
              f"{' + log historico' if extra_paths else ''}).")

    # -----------------------------------------------------------------
    # Reconciliação preliminar (cobertura por call_status): para cada
    # modelo/papel, quantas das 300 lesões (restritas às estruturalmente
    # disponíveis em S2) têm um registro oficial `call_status == "ok"`.
    # Isto NÃO é a reconciliação final -- só confirma que a seleção
    # encontrou registros. A reconciliação automática contra os totais
    # oficiais (tp/tn/fp/fn/n_binary) vem depois do loop principal, pois
    # depende da decisão oficial do sumarizador já resolvida.
    # -----------------------------------------------------------------
    disponiveis_s2 = [lid for lid in lesion_ids_300 if s2_availability.status_by_lesion.get(lid) == "disponivel"]
    reconciliation_lines = [
        f"Lesões no manifesto de 300: {len(lesion_ids_300)}",
        f"Lesões estruturalmente disponíveis em S2 (status_s2=='disponivel'): {len(disponiveis_s2)}",
        "",
        "--- Cobertura por call_status (preliminar) ---",
    ]
    for real_label in MODELS:
        selection = loaded[real_label]
        for role in ("diagnostic_abcd", "diagnostic_menzies", "diagnostic_spcl", "summary"):
            n_ok = 0
            for lid in disponiveis_s2:
                iid = image_id_by_lesion[lid]
                rec = selection.record_by_key.get((role, CONDITION, lid, iid)) if selection else None
                if rec is not None and rec.get("call_status") == "ok":
                    n_ok += 1
            reconciliation_lines.append(
                f"{real_label} / {role}: {n_ok}/{len(disponiveis_s2)} com call_status==ok dentre as 300 lesões"
            )

    # -----------------------------------------------------------------
    # Eixos 1-3: registro por lesão x modelo, com extrações/achados.
    # -----------------------------------------------------------------
    record_rows: list[dict] = []
    # Para o Eixo 4/5: sentido por método e decisão oficial do sumarizador.
    axis4_rows: list[dict] = []

    for real_label in MODELS:
        selection = loaded[real_label]
        for lid in lesion_ids_300:
            iid = image_id_by_lesion[lid]
            disponivel_s2 = s2_availability.status_by_lesion.get(lid) == "disponivel"
            reason_s2 = s2_availability.reason_by_lesion.get(lid, "")

            def _get(role):
                return selection.record_by_key.get((role, CONDITION, lid, iid)) if selection else None

            abcd_rec, menzies_rec, spcl_rec, summary_rec = (
                _get("diagnostic_abcd"), _get("diagnostic_menzies"), _get("diagnostic_spcl"), _get("summary")
            )

            row = {
                "model_real": real_label, "lesion_id": lid, "image_id": iid, "dx": dx_by_lesion[lid],
                "binary_target": binary_target_by_lesion[lid],
                "s2_estruturalmente_disponivel": disponivel_s2, "reason_s2": reason_s2,
            }

            def _eligibility_and_result(rec, analyze_fn):
                """Distingue falha de chamada (call_status!=ok), registro
                ausente, conteúdo inutilizável mesmo após remover bloco de
                template (ver `fx.preprocess_raw_text`), e sucesso real --
                nunca confunde falha de extração com "parecer ausente"."""
                if rec is None:
                    return "sem_registro_oficial", None
                if rec.get("call_status") != "ok":
                    return f"falha_chamada:{rec.get('call_status')}/{rec.get('failure_cause')}", None
                result = analyze_fn(rec.get("raw_response_text"))
                if result is None:
                    _, problem = fx.preprocess_raw_text(rec.get("raw_response_text"))
                    return f"conteudo_ausente_ou_invalido_apos_template:{problem}", None
                return "ok", result

            abcd_elig, abcd_result = _eligibility_and_result(abcd_rec, fx.analyze_abcd_record)
            row["abcd_elegibilidade"] = abcd_elig
            if abcd_result is not None:
                row["abcd_serialization_format"] = abcd_result.serialization_format
                for f, e in abcd_result.extractions.items():
                    row[f"abcd_{f}_status"] = e.status
                    row[f"abcd_{f}_valor"] = e.numeric_value
                row["abcd_recomputado"] = abcd_result.recomputed_score
                row["abcd_declarado"] = abcd_result.declared_score
                row["abcd_declarado_precisao_casas"] = abcd_result.declared_score_precision_decimals
                row["abcd_comparacao_status"] = abcd_result.score_comparison_status
                row["abcd_achados"] = ";".join(abcd_result.arithmetic_findings)
                row["abcd_classificacao_declarada_texto"] = abcd_result.declared_classification_text
                row["abcd_classificacao_derivada"] = abcd_result.derived_classification

            menzies_elig, menzies_result = _eligibility_and_result(menzies_rec, fx.analyze_menzies_record)
            row["menzies_elegibilidade"] = menzies_elig
            if menzies_result is not None:
                row["menzies_serialization_format"] = menzies_result.serialization_format
                row["menzies_positivas_count"] = menzies_result.positivas_count
                row["menzies_negativas_presentes_count"] = menzies_result.negativas_presentes_count
                row["menzies_classificacao_declarada_texto"] = menzies_result.declared_classification_text
                row["menzies_classificacao_derivada"] = menzies_result.derived_classification

            spcl_elig, spcl_result = _eligibility_and_result(spcl_rec, fx.analyze_spcl_record)
            row["spcl_elegibilidade"] = spcl_elig
            if spcl_result is not None:
                row["spcl_serialization_format"] = spcl_result.serialization_format
                row["spcl_recomputado"] = spcl_result.recomputed_score
                row["spcl_classificacao_declarada_texto"] = spcl_result.declared_classification_text
                row["spcl_classificacao_derivada"] = spcl_result.derived_classification

            if summary_rec is None:
                row["sumarizador_elegibilidade"] = "sem_registro_oficial"
                sumarizador_decisao, sumarizador_detalhe = fx.SUMARIZADOR_DECISAO_CONTRATO_INVALIDO, "sem_registro"
            elif summary_rec.get("call_status") != "ok":
                row["sumarizador_elegibilidade"] = f"falha_chamada:{summary_rec.get('call_status')}/{summary_rec.get('failure_cause')}"
                sumarizador_decisao, sumarizador_detalhe = fx.SUMARIZADOR_DECISAO_CONTRATO_INVALIDO, "falha_chamada"
            else:
                row["sumarizador_elegibilidade"] = "ok"
                sumarizador_decisao, sumarizador_detalhe = fx.resolve_sumarizador_decisao_oficial(
                    summary_rec.get("decision_status"), summary_rec.get("decisao_final")
                )
            row["sumarizador_decisao_oficial"] = sumarizador_decisao
            row["sumarizador_decision_status_detalhe"] = sumarizador_detalhe

            record_rows.append(row)

            # NOTA DE RASTREABILIDADE (pedida explicitamente): o "sentido"
            # normalizado abaixo é calculado a partir da classificação
            # DERIVADA (recomputada dos componentes), NUNCA da declarada
            # pelo próprio agente -- por isso as colunas
            # "*_classificacao_declarada_texto"/"*_classificacao_derivada"
            # são preservadas aqui também, lado a lado, para quem quiser
            # conferir ou usar a declarada em vez da derivada.
            abcd_derived_label = abcd_result.derived_classification if abcd_result else "sem_resultado"
            menzies_derived_label = menzies_result.derived_classification if menzies_result else "sem_resultado"
            spcl_derived_label = spcl_result.derived_classification if spcl_result else "sem_resultado"
            abcd_sent = fx.abcd_sentido(abcd_derived_label)
            menzies_sent = fx.menzies_sentido(menzies_derived_label)
            spcl_sent = fx.spcl_sentido(spcl_derived_label)
            sumarizador_sent = fx.sumarizador_sentido(sumarizador_decisao)
            pattern = fx.concordance_pattern(abcd_sent, menzies_sent, spcl_sent)
            axis4_rows.append({
                "model_real": real_label, "lesion_id": lid, "dx": dx_by_lesion[lid],
                "binary_target": binary_target_by_lesion[lid],
                "base_da_normalizacao": "classificacao_derivada",
                "abcd_classificacao_derivada": abcd_derived_label,
                "abcd_classificacao_declarada_texto": abcd_result.declared_classification_text if abcd_result else "sem_resultado",
                "menzies_classificacao_derivada": menzies_derived_label,
                "menzies_classificacao_declarada_texto": menzies_result.declared_classification_text if menzies_result else "sem_resultado",
                "spcl_classificacao_derivada": spcl_derived_label,
                "spcl_classificacao_declarada_texto": spcl_result.declared_classification_text if spcl_result else "sem_resultado",
                "abcd_sentido": abcd_sent, "menzies_sentido": menzies_sent, "spcl_sentido": spcl_sent,
                "padrao_3_metodos": pattern,
                "sumarizador_decisao_oficial": sumarizador_decisao, "sumarizador_sentido": sumarizador_sent,
            })

    # -----------------------------------------------------------------
    # Reconciliação AUTOMÁTICA contra os totais oficiais já publicados
    # (NUNCA regenerados aqui) -- substitui a simples listagem de
    # call_status por uma conferência real de contagens (tp/tn/fp/fn/
    # n_binary), pedida explicitamente pelo pesquisador após a execução
    # anterior ter divergido (MedGemma: 83 vs 90 binárias, por FALTAR o
    # log histórico -- corrigido acima via `extra_call_log_paths`).
    # "Melanoma"/"nao_melanoma" aqui usam EXCLUSIVAMENTE
    # `sumarizador_decisao_oficial` (contrato, sem fallback lexical) --
    # mesma fonte usada no resto deste script, nunca uma via paralela.
    # -----------------------------------------------------------------
    official_matrix = _load_official_confusion_matrix()
    reconciliation_lines.append("")
    reconciliation_lines.append("--- Reconciliação automática contra matrizes_confusao.csv (fechamento oficial) ---")
    reconciliation_ok = True
    if not official_matrix:
        reconciliation_lines.append(
            f"AVISO: {OFFICIAL_CONFUSAO_CSV} não encontrado -- reconciliação NÃO realizada, "
            "resultados abaixo NÃO devem ser interpretados sem essa conferência."
        )
        reconciliation_ok = False
    for real_label in MODELS:
        official_label = OFFICIAL_CONFUSAO_LABEL_BY_MODEL[real_label]
        official = official_matrix.get(official_label)
        rows_m = [r for r in axis4_rows if r["model_real"] == real_label]
        melanoma_rows = [r for r in rows_m if r["sumarizador_decisao_oficial"] == "melanoma"]
        nao_melanoma_rows = [r for r in rows_m if r["sumarizador_decisao_oficial"] == "nao_melanoma"]
        mine_tp = sum(1 for r in melanoma_rows if r["binary_target"] == "melanoma")
        mine_fp = sum(1 for r in melanoma_rows if r["binary_target"] == "nao_melanoma")
        mine_tn = sum(1 for r in nao_melanoma_rows if r["binary_target"] == "nao_melanoma")
        mine_fn = sum(1 for r in nao_melanoma_rows if r["binary_target"] == "melanoma")
        mine_n_binary = len(melanoma_rows) + len(nao_melanoma_rows)
        if official is None:
            reconciliation_lines.append(
                f"{real_label}: label '{official_label}' não encontrado em matrizes_confusao.csv -- "
                f"NÃO reconciliado (meus números: tp={mine_tp} tn={mine_tn} fp={mine_fp} fn={mine_fn} n_binary={mine_n_binary})."
            )
            reconciliation_ok = False
            continue
        mine = {"tp": mine_tp, "tn": mine_tn, "fp": mine_fp, "fn": mine_fn, "n_binary": mine_n_binary}
        diffs = {k: mine[k] - official[k] for k in official}
        if all(v == 0 for v in diffs.values()):
            reconciliation_lines.append(f"{real_label} ({official_label}): OK -- {mine} == oficial.")
        else:
            reconciliation_lines.append(
                f"{real_label} ({official_label}): DIVERGENTE -- meu={mine} oficial={official} diff={diffs} "
                "-- NÃO declarar reconciliação concluída; investigar antes de interpretar os eixos 4/5 deste modelo."
            )
            reconciliation_ok = False
    reconciliation_lines.append("")
    reconciliation_lines.append(
        "RECONCILIACAO_GERAL: " + ("CONCLUIDA (todos os modelos batem com o fechamento oficial)" if reconciliation_ok
                                    else "NAO CONCLUIDA -- ha divergencia(s) nao explicada(s), ver acima.")
    )
    (OUTPUT_DIR / "reconciliacao_fonte_oficial.txt").write_text("\n".join(reconciliation_lines), encoding="utf-8")
    print("\n".join(reconciliation_lines))
    print(f"\nReconciliação salva em {OUTPUT_DIR / 'reconciliacao_fonte_oficial.txt'} -- "
          "confira ANTES de interpretar os resultados abaixo.")
    if not reconciliation_ok:
        print("\nAVISO: reconciliação NÃO concluída -- as saídas abaixo ainda serão escritas para inspeção, "
              "mas NÃO devem ser tratadas como resultado final até a divergência ser explicada.")

    # -----------------------------------------------------------------
    # Saída 1: registros por lesão x modelo (Eixo 1/2/3).
    # -----------------------------------------------------------------
    all_fieldnames: list[str] = []
    seen = set()
    for row in record_rows:
        for k in row:
            if k not in seen:
                seen.add(k)
                all_fieldnames.append(k)
    with open(OUTPUT_DIR / "registros_eixo1_2_3.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=all_fieldnames)
        w.writeheader()
        for row in record_rows:
            w.writerow(row)
    print(f"\n{len(record_rows)} linhas escritas em registros_eixo1_2_3.csv "
          f"({len(lesion_ids_300)} lesões x {len(MODELS)} modelos).")

    # -----------------------------------------------------------------
    # Saída 2: Eixo 4 -- detalhe por lesão x modelo + agregado por modelo.
    # -----------------------------------------------------------------
    with open(OUTPUT_DIR / "eixo4_concordancia_detalhe.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(axis4_rows[0].keys()))
        w.writeheader()
        w.writerows(axis4_rows)

    # Quando há unanimidade binária entre os 3 métodos, a relação com o
    # sumarizador é sempre um de 4 buckets MUTUAMENTE EXCLUSIVOS e
    # EXAUSTIVOS (pedido explícito do pesquisador -- indeterminação
    # nunca conta como divergência binária, e "suspeita" dos métodos
    # nunca é equiparada a "indeterminado" do sumarizador: são conceitos
    # de vocabulários diferentes, comparados aqui só via o campo
    # `sumarizador_decisao_oficial`, nunca via o `sentido` normalizado
    # dos métodos):
    #   concordante        -- sumarizador_sentido == sentido unânime (positivo/negativo)
    #   oposto_binario      -- sumarizador_sentido é o OUTRO sentido binário
    #   indeterminado       -- decisao_oficial == "indeterminado" (sentido=intermediario)
    #   ausente_ou_invalido -- decisao_oficial == "contrato_ausente_ou_invalido"
    _OUTRO_SENTIDO_BINARIO = {fx.SENTIDO_POSITIVO: fx.SENTIDO_NEGATIVO, fx.SENTIDO_NEGATIVO: fx.SENTIDO_POSITIVO}

    agg_rows = []
    for real_label in MODELS:
        rows_m = [r for r in axis4_rows if r["model_real"] == real_label]
        pattern_counts = Counter(r["padrao_3_metodos"] for r in rows_m)
        for pattern, n in sorted(pattern_counts.items()):
            sub = [r for r in rows_m if r["padrao_3_metodos"] == pattern]
            sumarizador_dist = Counter(r["sumarizador_decisao_oficial"] for r in sub)
            if pattern == "unanimidade_binaria":
                sentido_unanime = sub[0]["abcd_sentido"]
                outro = _OUTRO_SENTIDO_BINARIO[sentido_unanime]
                n_concordante = sum(1 for r in sub if r["sumarizador_sentido"] == sentido_unanime)
                n_oposto_binario = sum(1 for r in sub if r["sumarizador_sentido"] == outro)
                n_indeterminado = sum(1 for r in sub if r["sumarizador_decisao_oficial"] == "indeterminado")
                n_ausente_ou_invalido = sum(
                    1 for r in sub if r["sumarizador_decisao_oficial"] == fx.SUMARIZADOR_DECISAO_CONTRATO_INVALIDO
                )
                assert n_concordante + n_oposto_binario + n_indeterminado + n_ausente_ou_invalido == n, (
                    f"{real_label}/{pattern}: 4 buckets nao somam n_casos -- bug de particao"
                )
                concordancia_definida = True
            else:
                sentido_unanime = None
                n_concordante = n_oposto_binario = n_indeterminado = n_ausente_ou_invalido = None
                concordancia_definida = False
            agg_rows.append({
                "model_real": real_label, "padrao_3_metodos": pattern, "n_casos": n,
                "sentido_unanime_quando_aplicavel": sentido_unanime,
                "concordancia_com_sumarizador_definida": concordancia_definida,
                "n_sumarizador_concordante": n_concordante,
                "n_sumarizador_decisao_binaria_oposta": n_oposto_binario,
                "n_sumarizador_indeterminado": n_indeterminado,
                "n_sumarizador_ausente_ou_invalido": n_ausente_ou_invalido,
                "distribuicao_sumarizador_decisao_oficial": dict(sumarizador_dist),
            })
    with open(OUTPUT_DIR / "eixo4_agregado_por_modelo.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
        w.writeheader()
        w.writerows(agg_rows)
    print(f"Eixo 4: {len(axis4_rows)} linhas de detalhe, {len(agg_rows)} linhas agregadas por modelo/padrão.")

    # -----------------------------------------------------------------
    # Saída 3: Eixo 5 -- categoria de resposta oficial x binary_target,
    # por modelo (NUNCA agregado entre modelos), + detalhe por dx.
    # -----------------------------------------------------------------
    eixo5_rows = []
    eixo5_por_dx_rows = []
    for real_label in MODELS:
        rows_m = [r for r in axis4_rows if r["model_real"] == real_label]
        by_decisao: dict[str, list[dict]] = defaultdict(list)
        for r in rows_m:
            by_decisao[r["sumarizador_decisao_oficial"]].append(r)
        for decisao, sub in sorted(by_decisao.items()):
            n_total = len(sub)
            n_melanoma_real = sum(1 for r in sub if r["binary_target"] == "melanoma")
            n_nao_melanoma_real = sum(1 for r in sub if r["binary_target"] == "nao_melanoma")
            prop_melanoma = (n_melanoma_real / n_total) if n_total else None
            eixo5_rows.append({
                "model_real": real_label, "sumarizador_decisao_oficial": decisao, "n_total": n_total,
                "n_binary_target_melanoma": n_melanoma_real, "n_binary_target_nao_melanoma": n_nao_melanoma_real,
                "proporcao_observada_melanoma": prop_melanoma,
            })
            by_dx = Counter(r["dx"] for r in sub)
            for dx, n_dx in sorted(by_dx.items()):
                eixo5_por_dx_rows.append({
                    "model_real": real_label, "sumarizador_decisao_oficial": decisao, "dx": dx, "n_casos": n_dx,
                })
    with open(OUTPUT_DIR / "eixo5_categoria_x_referencia_por_modelo.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eixo5_rows[0].keys()))
        w.writeheader()
        w.writerows(eixo5_rows)
    with open(OUTPUT_DIR / "eixo5_detalhe_por_dx.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(eixo5_por_dx_rows[0].keys()))
        w.writeheader()
        w.writerows(eixo5_por_dx_rows)
    print(f"Eixo 5: {len(eixo5_rows)} linhas por modelo/categoria, {len(eixo5_por_dx_rows)} linhas por dx.")

    # -----------------------------------------------------------------
    # Saída 4: denominadores explícitos (elegível/avaliável/não-avaliável
    # com motivo) por eixo x modelo -- nenhuma exclusão silenciosa.
    # -----------------------------------------------------------------
    denom_rows = []
    for real_label in MODELS:
        rows_m = [r for r in record_rows if r["model_real"] == real_label]
        n_total = len(rows_m)
        for axis_name, elig_key, extra_status_key, extra_ok_values in (
            ("abcd_aritmetica", "abcd_elegibilidade", "abcd_comparacao_status", ("consistente", "inconsistencia_aritmetica")),
            ("menzies_classificacao", "menzies_elegibilidade", "menzies_classificacao_derivada",
             ("melanoma", "suspeita", "benigna")),
            ("spcl_classificacao", "spcl_elegibilidade", "spcl_classificacao_derivada", ("suspeita", "menor_probabilidade")),
            ("sumarizador_decisao", "sumarizador_elegibilidade", "sumarizador_decisao_oficial",
             ("melanoma", "nao_melanoma", "indeterminado")),
        ):
            n_elegivel = sum(1 for r in rows_m if r.get(elig_key) == "ok")
            n_sem_registro_ou_falha = n_total - n_elegivel
            n_avaliavel = sum(1 for r in rows_m if r.get(elig_key) == "ok" and r.get(extra_status_key) in extra_ok_values)
            n_nao_avaliavel_apos_elegivel = n_elegivel - n_avaliavel
            motivos_nao_avaliavel = Counter(
                r.get(extra_status_key) for r in rows_m
                if r.get(elig_key) == "ok" and r.get(extra_status_key) not in extra_ok_values
            )
            denom_rows.append({
                "model_real": real_label, "eixo": axis_name, "n_lesoes_300": n_total,
                "n_elegivel_chamada_ok": n_elegivel, "n_sem_registro_ou_falha_chamada": n_sem_registro_ou_falha,
                "n_avaliavel": n_avaliavel, "n_nao_avaliavel_apos_elegivel": n_nao_avaliavel_apos_elegivel,
                "motivos_nao_avaliavel": dict(motivos_nao_avaliavel),
            })
    with open(OUTPUT_DIR / "denominadores_por_eixo.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(denom_rows[0].keys()))
        w.writeheader()
        w.writerows(denom_rows)
    print(f"Denominadores: {len(denom_rows)} linhas em denominadores_por_eixo.csv.")

    print(f"\nTodas as saídas em {OUTPUT_DIR}. Nenhum arquivo fora deste diretório foi escrito. "
          f"Parser version: {fx.PARSER_VERSION}.")


if __name__ == "__main__":
    main()
