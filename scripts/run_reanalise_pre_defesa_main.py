"""Reanálises pré-defesa -- protocolo estatístico aprovado em
`protocolo_reanalise_pre_defesa.md` (dezembro de 2026), com a
ATUALIZAÇÃO VINCULANTE de 2026-12-29: a TRIAGEM substitui a avaliação
diagnóstica como comparação principal (prevalece sobre as passagens
conflitantes do protocolo original -- ver `relatorio_reanalises_pre_
defesa.md`, seção "Atualização vinculante", para o detalhamento e o
controle de mudanças frente à entrega anterior).

Mapeamento de triagem (único, vinculante): positivo (melanoma) ->
encaminhar; indeterminado explícito -> encaminhar; negativo (não
melanoma) -> não encaminhar. Recusa/resposta inválida/falha técnica/
ausência de execução/máscara vazia permanecem SEM decisão operacional
(nunca viram encaminhamento nem não encaminhamento).

Implementa, sobre os artefatos REAIS já existentes (nenhuma chamada nova,
nenhum retreinamento, nenhuma alteração de checkpoint/limiar/prompt):

  - PRIMEIRO PASSO: tabela de cobertura/composição/triagem por sistema e
    condição, ANTES de qualquer contraste (ver seção 4 do código).
  - Comparação principal (triagem): Gemini multiagente S2 e GPT
    multiagente S2, cada um contra a CNN S0 em COBERTURA OPERACIONAL
    equivalente (positivo+negativo+indeterminado do VLM, não mais só
    positivo+negativo), com seleção própria da CNN por distância logit
    ao limiar, F1 da classe "encaminhar" como métrica primária,
    bootstrap compartilhado (NumPy PCG64, semente 42, 5000 réplicas,
    estratificado por dx, seleção da CNN recalculada em cada réplica).
    A saída positiva original da CNN já corresponde a encaminhamento --
    nenhuma abstenção artificial é criada quando a cobertura do VLM é
    100%.
  - H2 (multiagente vs. direto) e H3 (S1/S2 vs. S0), por modelo, agora
    também em termos de triagem, sem restringir à interseção.
  - ROC/AUC da CNN com escores originais e pontos de TRIAGEM dos VLMs
    (não mais pontos diagnósticos), com denominadores compatíveis.
  - Cobertura, composição e estados operacionais (8 categorias).

ESTE SCRIPT NÃO FOI EXECUTADO por esta entrega (modo de operação vigente:
nenhuma execução autônoma de código/teste pelo assistente). Rode-o você
mesmo e devolva o conteúdo de `OUTPUT_DIR` para análise.

Uso:
    python scripts/run_reanalise_pre_defesa_main.py
    python scripts/run_reanalise_pre_defesa_main.py --n-replicas 200   # smoke test, NAO oficial

Dependências: numpy, scipy (já em requirements.txt). Nenhuma dependência
nova. Tempo estimado: a geração de 5000 réplicas sobre 3000 lesões, com
reclassificação top-k em cada uma para 2 VLMs x 1 CNN, é O(replicas *
n_lesoes * log n_lesoes) -- minutos em hardware comum, não horas; não
verificado nesta entrega.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from src.evaluation.reanalise_pre_defesa.bootstrap_numpy import (  # noqa: E402
    BOOTSTRAP_SEED,
    MIN_VALID_REPLICAS,
    N_REPLICAS,
    generate_replicas,
)
from src.evaluation.reanalise_pre_defesa.cnn_confidence import (  # noqa: E402
    NUMPY_VERSION,
    TIEBREAK_SEED,
    build_tiebreak_positions,
    load_cnn_rows_with_confidence,
)
from src.evaluation.reanalise_pre_defesa.contrasts import (  # noqa: E402
    compute_point_estimate,
    run_bootstrap_contrast,
    run_bootstrap_paired_difference,
    run_bootstrap_single_config,
)
from src.evaluation.reanalise_pre_defesa.loading import (  # noqa: E402
    CNN_S0_SCORES,
    CNN_THRESHOLD,
    GEMINI_CALL_LOG,
    GEMINI_MODEL,
    GEMINI_REPROCESSED,
    GPT_CALL_LOG,
    GPT_MODEL,
    MANIFEST_3000,
    ROLE_SUMMARY,
    ROLE_VLM_DIRETO,
    S0_S1_S2_MANIFEST,
    classify_condition,
    load_manifest_data,
    load_vlm_official_selection,
)
from src.evaluation.reanalise_pre_defesa.roc import (  # noqa: E402
    compute_roc,
    retrospective_same_specificity_point,
    vlm_operating_point,
)
from src.evaluation.reanalise_pre_defesa.triage import (  # noqa: E402
    common_operational_domain,
    compute_triage_indicators,
    extract_triage_f1,
)
from src.evaluation.stage6_operational_status import (  # noqa: E402
    ALL_OPERATIONAL_STATUSES,
)

OUTPUT_DIR = REPO_ROOT / "experiments" / "evaluation" / "reanalise_pre_defesa_2026_12"
METHODOLOGY_VERSION = (
    "reanalise_pre_defesa_protocolo_2026_12_f1_primario_cnn_seletiva"
    "_ATUALIZADO_2026_12_29_triagem_substitui_diagnostico"
)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-replicas", type=int, default=N_REPLICAS)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. Carregamento (fonte oficial reconciliada -- protocolo seção 5)
    # -----------------------------------------------------------------
    manifest_data = load_manifest_data(MANIFEST_3000, S0_S1_S2_MANIFEST)
    manifest_rows = manifest_data.manifest_rows
    all_lesion_ids = [row["lesion_id"] for row in manifest_rows]
    real_by_lesion = manifest_data.real_by_lesion

    cnn_rows = load_cnn_rows_with_confidence(CNN_S0_SCORES, CNN_THRESHOLD)
    tiebreak = build_tiebreak_positions(all_lesion_ids)

    gemini_selection = load_vlm_official_selection(GEMINI_MODEL, GEMINI_CALL_LOG, GEMINI_REPROCESSED)
    gpt_selection = load_vlm_official_selection(GPT_MODEL, GPT_CALL_LOG, None)

    configs: dict[str, dict[str, str]] = {}  # label -> operational_status_by_lesion
    for model_label, selection in (("gemini", gemini_selection), ("gpt", gpt_selection)):
        direto = classify_condition(
            f"{model_label}_direto_s0", manifest_rows, selection, ROLE_VLM_DIRETO, "s0", None,
        )
        configs[f"{model_label}_direto_s0"] = direto.operational_status_by_lesion
        for condition in ("s0", "s1", "s2"):
            cond = classify_condition(
                f"{model_label}_multi_{condition}", manifest_rows, selection, ROLE_SUMMARY, condition,
                manifest_data.s2_availability,
            )
            configs[f"{model_label}_multi_{condition}"] = cond.operational_status_by_lesion

    # CNN em suas decisões ORIGINAIS (limiar congelado, sem a abstenção
    # seletiva) -- usada na triagem e nas tabelas de cobertura como mais
    # um "sistema", ao lado dos 8 configs VLM. A saída positiva da CNN
    # já É a decisão de encaminhar (a CNN nunca produz "indeterminado").
    cnn_status_original: dict[str, str] = {}
    for lid in all_lesion_ids:
        row = cnn_rows.get(lid)
        if row is None or row.predicted_binary_target is None:
            cnn_status_original[lid] = "falha_tecnica"
        elif row.predicted_binary_target == "melanoma":
            cnn_status_original[lid] = "positivo"
        else:
            cnn_status_original[lid] = "negativo"
    triage_configs = dict(configs)
    triage_configs["cnn_s0_original"] = cnn_status_original

    # -----------------------------------------------------------------
    # 2. Réplicas bootstrap compartilhadas (geradas UMA vez, reutilizadas
    #    por todos os contrastes do manifesto de 3.000 -- protocolo 8.1)
    # -----------------------------------------------------------------
    replicas = generate_replicas(
        manifest_data.lesion_ids_by_category, n_replicas=args.n_replicas, seed=BOOTSTRAP_SEED,
    )

    # -----------------------------------------------------------------
    # 3. Base longa por lesão (estado operacional de cada sistema/condição
    #    + escore/confiança da CNN)
    # -----------------------------------------------------------------
    long_rows = []
    for row in manifest_rows:
        lid = row["lesion_id"]
        cnn_row = cnn_rows.get(lid)
        out = {
            "lesion_id": lid, "image_id": row["image_id"], "dx": row["dx"],
            "binary_target": row["binary_target"],
            "cnn_predicted_score": cnn_row.predicted_score if cnn_row else None,
            "cnn_predicted_binary_target": cnn_row.predicted_binary_target if cnn_row else None,
            "cnn_confidence": cnn_row.confidence if cnn_row else None,
            "cnn_eligibility_reason": cnn_row.eligibility_reason if cnn_row else "ausente_do_arquivo",
            "cnn_tiebreak_position": tiebreak.get(lid),
        }
        for label, status_map in configs.items():
            out[f"status_{label}"] = status_map.get(lid)
        long_rows.append(out)
    write_csv(OUTPUT_DIR / "base_longa_por_lesao.csv", long_rows)

    # -----------------------------------------------------------------
    # 4. Cobertura/composição/estados operacionais por sistema-condição
    #    (inclui a CNN original como mais uma linha)
    # -----------------------------------------------------------------
    operational_rows = []
    for label, status_map in triage_configs.items():
        counts = {s: 0 for s in ALL_OPERATIONAL_STATUSES}
        counts_mel = {s: 0 for s in ALL_OPERATIONAL_STATUSES}
        counts_nmel = {s: 0 for s in ALL_OPERATIONAL_STATUSES}
        for lid in all_lesion_ids:
            status = status_map.get(lid)
            counts[status] = counts.get(status, 0) + 1
            if real_by_lesion.get(lid) == "melanoma":
                counts_mel[status] = counts_mel.get(status, 0) + 1
            else:
                counts_nmel[status] = counts_nmel.get(status, 0) + 1
        row = {"config": label, "n_total": len(all_lesion_ids)}
        for s in ALL_OPERATIONAL_STATUSES:
            row[f"n_{s}"] = counts[s]
            row[f"n_{s}_melanoma"] = counts_mel[s]
            row[f"n_{s}_nao_melanoma"] = counts_nmel[s]
        assert sum(counts.values()) == len(all_lesion_ids), f"{label}: soma dos 8 estados != N"
        operational_rows.append(row)
    write_csv(OUTPUT_DIR / "tabela_estados_operacionais.csv", operational_rows)

    # -----------------------------------------------------------------
    # 4b. PRIMEIRO PASSO (atualização vinculante 2026-12-29): tabela de
    #     cobertura/triagem por sistema e condição, ANTES de recalcular
    #     qualquer contraste. Os indeterminados agora integram a
    #     cobertura operacional -- esta tabela NÃO reutiliza os antigos
    #     percentuais de cobertura binária diagnóstica.
    # -----------------------------------------------------------------
    primeiro_passo_rows = []
    for label, status_map in triage_configs.items():
        ind = compute_triage_indicators(all_lesion_ids, status_map, real_by_lesion)
        primeiro_passo_rows.append({
            "sistema_condicao": label,
            "n_total_manifesto": ind.n_total,
            "n_positivo_melanoma": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "positivo"),
            "n_negativo_nao_melanoma": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "negativo"),
            "n_indeterminado_explicito": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "indeterminado"),
            "n_recusa": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "recusa"),
            "n_resposta_invalida": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "resposta_invalida"),
            "n_falha_tecnica": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "falha_tecnica"),
            "n_ausencia_execucao": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "ausencia_execucao"),
            "n_mascara_vazia": sum(1 for lid in all_lesion_ids if status_map.get(lid) == "mascara_vazia"),
            "n_encaminhados": ind.n_encaminhados,
            "n_nao_encaminhados": ind.n_nao_encaminhados,
            "n_sem_decisao_operacional": ind.n_sem_decisao,
            "cobertura_operacional_total": ind.coverage_operational,
            "cobertura_operacional_melanoma": ind.coverage_operational_melanoma,
            "cobertura_operacional_nao_melanoma": ind.coverage_operational_nao_melanoma,
        })
    write_csv(OUTPUT_DIR / "tabela_triagem_cobertura_por_sistema_PRIMEIRO_PASSO.csv", primeiro_passo_rows)

    # -----------------------------------------------------------------
    # 5. Contraste principal (TRIAGEM, atualização vinculante 2026-12-29):
    #    {gemini,gpt}_multi_s2 vs CNN em cobertura OPERACIONAL equivalente.
    #    VP = melanoma encaminhado; FN = melanoma não encaminhado;
    #    FP = não melanoma encaminhado; VN = não melanoma não encaminhado.
    #    Estas células descrevem a triagem, não confirmação diagnóstica.
    # -----------------------------------------------------------------
    principal_rows = []
    for model_label in ("gemini", "gpt"):
        vlm_label = f"{model_label}_multi_s2"
        vlm_status = configs[vlm_label]
        point = compute_point_estimate(all_lesion_ids, vlm_status, cnn_rows, tiebreak, real_by_lesion)
        boot = run_bootstrap_contrast(replicas, vlm_status, cnn_rows, tiebreak, real_by_lesion)
        principal_rows.append({
            "contraste": f"{vlm_label}_vs_cnn_s0_seletiva_triagem",
            "k_cobertura_operacional_vlm": point.k,
            "cnn_selecao_viavel": point.cnn_feasible,
            "cnn_selecao_motivo_inviabilidade": point.cnn_infeasible_reason,
            "vp_melanoma_encaminhado_vlm": point.vlm_counts.tp,
            "fn_melanoma_nao_encaminhado_vlm": point.vlm_counts.fn,
            "fp_nao_melanoma_encaminhado_vlm": point.vlm_counts.fp,
            "vn_nao_melanoma_nao_encaminhado_vlm": point.vlm_counts.tn,
            "vp_melanoma_encaminhado_cnn": point.cnn_counts.tp if point.cnn_counts else None,
            "fn_melanoma_nao_encaminhado_cnn": point.cnn_counts.fn if point.cnn_counts else None,
            "fp_nao_melanoma_encaminhado_cnn": point.cnn_counts.fp if point.cnn_counts else None,
            "vn_nao_melanoma_nao_encaminhado_cnn": point.cnn_counts.tn if point.cnn_counts else None,
            "f1_triagem_vlm": point.vlm_metrics.f1,
            "f1_triagem_cnn": point.cnn_metrics.f1 if point.cnn_metrics else None,
            "diferenca_f1_vlm_menos_cnn": point.difference_f1,
            "sensibilidade_triagem_vlm": point.vlm_metrics.sensitivity,
            "sensibilidade_triagem_cnn": point.cnn_metrics.sensitivity if point.cnn_metrics else None,
            "especificidade_triagem_vlm": point.vlm_metrics.specificity,
            "especificidade_triagem_cnn": point.cnn_metrics.specificity if point.cnn_metrics else None,
            "precisao_triagem_vlm": point.vlm_metrics.precision,
            "precisao_triagem_cnn": point.cnn_metrics.precision if point.cnn_metrics else None,
            "acuracia_triagem_vlm": point.vlm_metrics.accuracy,
            "acuracia_triagem_cnn": point.cnn_metrics.accuracy if point.cnn_metrics else None,
            "ba_triagem_vlm": point.vlm_metrics.balanced_accuracy,
            "ba_triagem_cnn": point.cnn_metrics.balanced_accuracy if point.cnn_metrics else None,
            "n_replicas_validas": boot.n_replicas_valid,
            "n_replicas_total": boot.n_replicas_total,
            "replicas_minimas_exigidas": boot.min_required,
            "ic95_f1_vlm_bilateral": boot.vlm_f1_ci95,
            "ic95_f1_cnn_bilateral": boot.cnn_f1_ci95,
            "ic95_diferenca_f1_bilateral": boot.difference_f1_ci95_bilateral,
            "limite_inferior_unilateral_95_diferenca_f1": boot.difference_f1_lower95_unilateral,
            "superioridade_sustentada_vlm": (
                boot.difference_f1_lower95_unilateral is not None
                and boot.difference_f1_lower95_unilateral > 0.0
            ),
            "motivos_replica_cnn_inviavel": boot.infeasible_replica_reasons,
        })
    write_csv(OUTPUT_DIR / "tabela_contraste_principal.csv", principal_rows)

    # -----------------------------------------------------------------
    # 6. H2 (multiagente S0 vs direto S0) e H3 (S1-S0, S2-S0), por modelo
    #    -- agora em termos de TRIAGEM, sem CNN, sem restringir à
    #    interseção (cada configuração em suas próprias ocorrências
    #    operacionais).
    # -----------------------------------------------------------------
    h2_h3_rows = []
    for model_label in ("gemini", "gpt"):
        pairs = [
            ("h2_multiagente_vs_direto", f"{model_label}_multi_s0", f"{model_label}_direto_s0"),
            ("h3_s1_vs_s0", f"{model_label}_multi_s1", f"{model_label}_multi_s0"),
            ("h3_s2_vs_s0", f"{model_label}_multi_s2", f"{model_label}_multi_s0"),
            ("descritiva_s2_vs_s1", f"{model_label}_multi_s2", f"{model_label}_multi_s1"),
        ]
        for hyp_label, label_a, label_b in pairs:
            status_a, status_b = configs[label_a], configs[label_b]
            ind_a = compute_triage_indicators(all_lesion_ids, status_a, real_by_lesion)
            ind_b = compute_triage_indicators(all_lesion_ids, status_b, real_by_lesion)
            diff = run_bootstrap_paired_difference(replicas, status_a, status_b, real_by_lesion, extract_triage_f1)
            h2_h3_rows.append({
                "modelo": model_label, "hipotese": hyp_label,
                "config_a": label_a, "config_b": label_b,
                "k_operacional_a": ind_a.n_operational_valid, "k_operacional_b": ind_b.n_operational_valid,
                "f1_triagem_a": ind_a.metric_set.f1, "f1_triagem_b": ind_b.metric_set.f1,
                "diferenca_f1_a_menos_b": (
                    ind_a.metric_set.f1 - ind_b.metric_set.f1
                    if ind_a.metric_set.f1 is not None and ind_b.metric_set.f1 is not None
                    else None
                ),
                "n_replicas_validas": diff.n_replicas_valid,
                "ic95_diferenca_bilateral": diff.ci95_bilateral,
                "limite_inferior_unilateral_95": diff.lower95_unilateral,
                "cobertura_operacional_a": ind_a.coverage_operational,
                "cobertura_operacional_b": ind_b.coverage_operational,
            })
    write_csv(OUTPUT_DIR / "tabela_h2_h3_descritiva.csv", h2_h3_rows)

    # -----------------------------------------------------------------
    # 7. Métricas de triagem por sistema/condição (F1/BA/etc. com IC
    #    bootstrap), incluindo a CNN original -- complementa (não repete)
    #    a tabela de cobertura do passo 4b.
    # -----------------------------------------------------------------
    triage_rows = []
    for label, status_map in triage_configs.items():
        ind = compute_triage_indicators(all_lesion_ids, status_map, real_by_lesion)
        single_boot = run_bootstrap_single_config(replicas, status_map, real_by_lesion, extract_triage_f1)
        triage_rows.append({
            "config": label,
            "n_total": ind.n_total, "n_operacional_valido": ind.n_operational_valid,
            "n_encaminhados": ind.n_encaminhados, "n_nao_encaminhados": ind.n_nao_encaminhados,
            "n_sem_decisao": ind.n_sem_decisao,
            "cobertura_operacional": ind.coverage_operational,
            "cobertura_operacional_melanoma": ind.coverage_operational_melanoma,
            "cobertura_operacional_nao_melanoma": ind.coverage_operational_nao_melanoma,
            "encaminhados_sobre_n": ind.encaminhados_sobre_n,
            "encaminhados_sobre_saidas_validas": ind.encaminhados_sobre_saidas_validas,
            "melanomas_encaminhados_sobre_n1": ind.melanomas_encaminhados_sobre_n1,
            "nao_melanomas_nao_encaminhados_sobre_n0": ind.nao_melanomas_nao_encaminhados_sobre_n0,
            "f1_triagem": ind.metric_set.f1,
            "sensibilidade_triagem": ind.metric_set.sensitivity,
            "especificidade_triagem": ind.metric_set.specificity,
            "ba_triagem": ind.metric_set.balanced_accuracy,
            "n_replicas_validas_f1": single_boot.n_replicas_valid,
            "ic95_f1_triagem_bilateral": single_boot.ci95_bilateral,
            "ausencias_por_motivo": ind.missing_by_reason,
        })
    write_csv(OUTPUT_DIR / "tabela_triagem.csv", triage_rows)

    # Diferenças de triagem entre sistemas (principal: gemini_multi_s2 vs
    # gpt_multi_s2 vs cnn_s0_original), no domínio operacional comum do par.
    triage_diff_rows = []
    triage_pairs = [
        ("gemini_multi_s2", "cnn_s0_original"),
        ("gpt_multi_s2", "cnn_s0_original"),
        ("gemini_multi_s2", "gpt_multi_s2"),
    ]
    for label_a, label_b in triage_pairs:
        status_a, status_b = triage_configs[label_a], triage_configs[label_b]
        common_domain = common_operational_domain(all_lesion_ids, status_a, status_b)
        diff = run_bootstrap_paired_difference(replicas, status_a, status_b, real_by_lesion, extract_triage_f1)
        triage_diff_rows.append({
            "config_a": label_a, "config_b": label_b,
            "n_dominio_comum_observado": len(common_domain),
            "f1_a_dominio_comum": extract_triage_f1(common_domain, status_a, real_by_lesion),
            "f1_b_dominio_comum": extract_triage_f1(common_domain, status_b, real_by_lesion),
            "n_replicas_validas": diff.n_replicas_valid,
            "ic95_diferenca_bilateral": diff.ci95_bilateral,
            "limite_inferior_unilateral_95": diff.lower95_unilateral,
        })
    write_csv(OUTPUT_DIR / "tabela_triagem_diferencas.csv", triage_diff_rows)

    # -----------------------------------------------------------------
    # 8. ROC/AUC da CNN + pontos de triagem dos VLMs + busca retrospectiva
    # -----------------------------------------------------------------
    roc_scores_labels = [
        (cnn_rows[lid].predicted_score, real_by_lesion.get(lid) == "melanoma")
        for lid in all_lesion_ids
        if cnn_rows.get(lid) is not None and cnn_rows[lid].predicted_score is not None
    ]
    roc_global = compute_roc(roc_scores_labels)

    roc_output = {
        "n_elegiveis": len(roc_scores_labels),
        "n_total_manifesto": len(all_lesion_ids),
        "auc_global": roc_global.auc,
        "limiar_historico": CNN_THRESHOLD,
        "pontos_vlm": {},
    }
    for label in ("gemini_multi_s2", "gpt_multi_s2"):
        status_map = triage_configs[label]
        domain = [
            lid for lid in all_lesion_ids
            if status_map.get(lid) in ("positivo", "negativo", "indeterminado")
            and cnn_rows.get(lid) is not None and cnn_rows[lid].predicted_score is not None
        ]
        ind = compute_triage_indicators(domain, status_map, real_by_lesion)
        bm = ind.metric_set
        point = vlm_operating_point(bm.tp, bm.fn, bm.tn, bm.fp)
        domain_roc = compute_roc([
            (cnn_rows[lid].predicted_score, real_by_lesion.get(lid) == "melanoma") for lid in domain
        ])
        retro = (
            retrospective_same_specificity_point(domain_roc, point) if point is not None else None
        )
        roc_output["pontos_vlm"][label] = {
            "n_dominio_operacional_compativel": len(domain),
            "fpr_vlm": point.fpr if point else None,
            "sensibilidade_vlm": point.sensitivity if point else None,
            "especificidade_vlm": point.specificity if point else None,
            "auc_cnn_no_mesmo_dominio": domain_roc.auc,
            "ponto_retrospectivo_cnn": asdict(retro) if retro else None,
        }
    write_json(OUTPUT_DIR / "roc_auc.json", roc_output)
    write_csv(
        OUTPUT_DIR / "roc_curva_global_cnn.csv",
        [{"threshold": p.threshold, "fpr": p.fpr, "tpr": p.tpr} for p in roc_global.points],
    )

    # -----------------------------------------------------------------
    # 9. Metadados do protocolo/reprodução
    # -----------------------------------------------------------------
    write_json(OUTPUT_DIR / "config_protocolo.json", {
        "methodology_version": METHODOLOGY_VERSION,
        "generated_by": "scripts/run_reanalise_pre_defesa_main.py",
        "n_replicas": args.n_replicas,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "min_valid_replicas": MIN_VALID_REPLICAS,
        "tiebreak_seed": TIEBREAK_SEED,
        "numpy_version": NUMPY_VERSION,
        "cnn_threshold": CNN_THRESHOLD,
        "manifest_path": str(MANIFEST_3000),
        "cnn_scores_path": str(CNN_S0_SCORES),
        "gemini_call_log": str(GEMINI_CALL_LOG),
        "gemini_reprocessed": str(GEMINI_REPROCESSED),
        "gpt_call_log": str(GPT_CALL_LOG),
        "n_lesions_manifest": len(all_lesion_ids),
        "percentile_method": "numpy.percentile(method='linear')",
        "enquadramento_vinculante_triagem_2026_12_29": True,
        "mapeamento_triagem": {
            "positivo_melanoma": "encaminhar",
            "indeterminado_explicito": "encaminhar",
            "negativo_nao_melanoma": "nao_encaminhar",
            "recusa_resposta_invalida_falha_tecnica_ausencia_execucao_mascara_vazia": "sem_decisao_operacional",
        },
        "NAO_EXECUTADO_PELO_ASSISTENTE": True,
    })

    print(f"OK -- saidas em {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
