"""Exportação pura de apresentação (CSV + LaTeX), enquadramento de
TRIAGEM (atualização vinculante 2026-12-29) -- NENHUM bootstrap/seleção
é recalculado aqui. Lê exclusivamente as saídas já geradas por
``scripts/run_reanalise_pre_defesa_main.py`` em
``experiments/evaluation/reanalise_pre_defesa_2026_12/`` (já executado,
resultados reais) e as reformata em tabelas LaTeX no mesmo estilo de
casa usado em `experiments/evaluation/complemento_revisores/tabelas/` e
`experiments/evaluation/final_quantitative_analysis_v2_wilson/
dissertation_paired_tables/` (booktabs/longtable, vírgula decimal,
marcador explícito de limite exatamente zero).

Saída em diretório NOVO:
``experiments/evaluation/reanalise_pre_defesa_2026_12/dissertation_tables_triagem/``

  - ``distribuicao_triagem_3000.tex`` -- substitui as linhas de
    "Cobertura binária" de `distribuicao_3000.tex` por "Cobertura
    operacional" e "Encaminhados"/"Não encaminhados" (indeterminado
    agora integra a cobertura operacional).
  - ``tabela_contraste_principal_triagem.tex`` -- F1/sensibilidade/
    especificidade/precisão/acurácia/BA de triagem, VLM vs. CNN
    seletiva (cobertura operacional equivalente), com IC95% e limite
    unilateral da diferença.
  - ``tabela_h2_h3_triagem.tex`` -- H2 (multiagente vs. direto) e H3
    (S1/S2 vs. S0), F1 de triagem, com IC95% e limite unilateral.
  - ``tabela_roc_triagem.tex`` -- AUC global da CNN, ponto de triagem
    do VLM, ponto retrospectivo da CNN à mesma especificidade
    aproximada.
  - CSVs irmãos de cada tabela (mesmos dados, sem formatação LaTeX),
    para D não precisar reparsear o `.tex`.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SOURCE_DIR = REPO_ROOT / "experiments" / "evaluation" / "reanalise_pre_defesa_2026_12"
OUTPUT_DIR = SOURCE_DIR / "dissertation_tables_triagem"

# Rótulos de sistema idênticos aos já usados em
# `experiments/evaluation/complemento_revisores/tabelas/distribuicao_3000.tex`
# -- mesma identificação de sistema entre tabelas antigas e novas.
SYSTEM_LABELS = {
    "cnn_s0_original": "CNN S0 (3000)",
    "gemini_direto_s0": "Gemini VLM-direto S0",
    "gemini_multi_s0": "Gemini multiagente S0",
    "gemini_multi_s1": "Gemini multiagente S1",
    "gemini_multi_s2": "Gemini multiagente S2",
    "gpt_direto_s0": "GPT VLM-direto S0",
    "gpt_multi_s0": "GPT multiagente S0",
    "gpt_multi_s1": "GPT multiagente S1",
    "gpt_multi_s2": "GPT multiagente S2",
}
SYSTEM_ORDER = list(SYSTEM_LABELS.keys())

OPERATIONAL_STATES = (
    "positivo", "negativo", "indeterminado", "recusa",
    "resposta_invalida", "falha_tecnica", "ausencia_execucao", "mascara_vazia",
)


def _fmt_value(x: float) -> str:
    if x == 0.0:
        return "0,00"
    if round(x, 2) == 0.0:
        return f"{x:.4f}".replace(".", ",") + "†"
    return f"{x:.2f}".replace(".", ",")


def _fmt_ci_cell(point, ci_low, ci_high, n_valid, n_total, min_required) -> str:
    point_str = _fmt_value(point) if point is not None else "indefinida"
    if ci_low is None or ci_high is None or n_valid < min_required:
        return f"{point_str} (IC não reportado; {n_valid}/{n_total} réplicas válidas)"
    low_marker = " (=0)" if ci_low == 0.0 else ""
    high_marker = " (=0)" if ci_high == 0.0 else ""
    return f"{point_str} [{_fmt_value(ci_low)}{low_marker}; {_fmt_value(ci_high)}{high_marker}]"


def _pct(n: int, d: int) -> float:
    return (100.0 * n / d) if d else float("nan")


def load_base_longa() -> list[dict]:
    path = SOURCE_DIR / "base_longa_por_lesao.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não encontrado -- rode scripts/run_reanalise_pre_defesa_main.py primeiro.")
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def status_for_system(row: dict, system_key: str) -> str:
    if system_key == "cnn_s0_original":
        predicted = row.get("cnn_predicted_binary_target")
        if not predicted:
            return "falha_tecnica"
        return "positivo" if predicted == "melanoma" else "negativo"
    return row[f"status_{system_key}"]


def triage_decision(status: str) -> str:
    if status in ("positivo", "indeterminado"):
        return "encaminhar"
    if status == "negativo":
        return "nao_encaminhar"
    return "sem_decisao"


def export_distribuicao_triagem(rows: list[dict]) -> None:
    lines = [
        r"\begingroup\small",
        r"\begin{longtable}{p{3cm}lrp{4cm}p{3cm}}",
        r"\hline",
        r"Sistema e condi\c{c}\~ao & Classe real & N & Categoria ou indicador & Contagem (\%) ou \% \\",
        r"\hline",
        r"\endfirsthead",
        r"\hline",
        r"Sistema e condi\c{c}\~ao & Classe real & N & Categoria ou indicador & Contagem (\%) ou \% \\",
        r"\hline",
        r"\endhead",
    ]
    csv_rows = []
    for system_key in SYSTEM_ORDER:
        label = SYSTEM_LABELS[system_key]
        for classe_real, classe_label in (("melanoma", "melanoma"), ("nao_melanoma", "nao\\_melanoma")):
            subset = [r for r in rows if r["binary_target"] == classe_real]
            n = len(subset)
            statuses = [status_for_system(r, system_key) for r in subset]
            for state in OPERATIONAL_STATES:
                count = sum(1 for s in statuses if s == state)
                pct = _pct(count, n)
                lines.append(
                    f"{label} & {classe_label} & {n} & {state.replace('_', chr(92)+'_')} & "
                    f"{count} ({pct:.10f}\\%) \\\\"
                )
                csv_rows.append({
                    "sistema": label, "classe_real": classe_real, "n_classe": n,
                    "categoria": state, "contagem": count, "percentual": pct,
                })
            n_encaminhados = sum(1 for s in statuses if triage_decision(s) == "encaminhar")
            n_nao_encaminhados = sum(1 for s in statuses if triage_decision(s) == "nao_encaminhar")
            n_sem_decisao = n - n_encaminhados - n_nao_encaminhados
            cobertura_operacional = _pct(n_encaminhados + n_nao_encaminhados, n)
            lines.append(
                f"{label} & {classe_label} & {n} & Encaminhados & "
                f"{n_encaminhados} ({_pct(n_encaminhados, n):.10f}\\%) \\\\"
            )
            lines.append(
                f"{label} & {classe_label} & {n} & N\\~ao encaminhados & "
                f"{n_nao_encaminhados} ({_pct(n_nao_encaminhados, n):.10f}\\%) \\\\"
            )
            lines.append(
                f"{label} & {classe_label} & {n} & Cobertura operacional "
                f"(positivo+negativo+indeterminado) & {cobertura_operacional:.10f}\\% \\\\"
            )
            csv_rows.append({
                "sistema": label, "classe_real": classe_real, "n_classe": n,
                "categoria": "encaminhados", "contagem": n_encaminhados,
                "percentual": _pct(n_encaminhados, n),
            })
            csv_rows.append({
                "sistema": label, "classe_real": classe_real, "n_classe": n,
                "categoria": "nao_encaminhados", "contagem": n_nao_encaminhados,
                "percentual": _pct(n_nao_encaminhados, n),
            })
            csv_rows.append({
                "sistema": label, "classe_real": classe_real, "n_classe": n,
                "categoria": "cobertura_operacional", "contagem": None,
                "percentual": cobertura_operacional,
            })
            if classe_real == "melanoma":
                lines.append(
                    f"{label} & {classe_label} & {n} & Melanomas do manifesto encaminhados & "
                    f"{_pct(n_encaminhados, n):.10f}\\% \\\\"
                )
            else:
                lines.append(
                    f"{label} & {classe_label} & {n} & N\\~ao-melanomas do manifesto "
                    f"n\\~ao encaminhados & {_pct(n_nao_encaminhados, n):.10f}\\% \\\\"
                )
    lines += [r"\hline", r"\end{longtable}", r"\endgroup"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "distribuicao_triagem_3000.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUTPUT_DIR / "distribuicao_triagem_3000.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def _parse_tuple_str(s: str):
    s = s.strip()
    if s in ("", "None", "(None, None)"):
        return None, None
    s = s.strip("()")
    parts = [p.strip() for p in s.split(",")]
    vals = [None if p == "None" else float(p) for p in parts]
    return vals[0], vals[1]


def export_contraste_principal(rows: list[dict]) -> None:
    lines = [
        r"% Gerado por scripts/export_dissertation_tables_triagem.py -- exportacao pura, sem recalculo.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Compara\c{c}\~ao principal de triagem: cobertura operacional equivalente, VLM multiagente S2 vs. CNN S0 seletiva}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Sistema & $k$ operacional & F1 triagem [IC95\%] & Sensibilidade & Especificidade \\",
        r"\midrule",
    ]
    csv_rows = []
    for row in rows:
        contraste = row["contraste"]
        vlm_key = contraste.split("_vs_cnn")[0]
        vlm_label = SYSTEM_LABELS.get(vlm_key, vlm_key.replace("_", " "))
        k = row["k_cobertura_operacional_vlm"]
        f1_vlm = float(row["f1_triagem_vlm"])
        ci_lo, ci_hi = _parse_tuple_str(row["ic95_f1_vlm_bilateral"])
        n_valid = int(row["n_replicas_validas"])
        n_total = int(row["n_replicas_total"])
        min_req = int(row["replicas_minimas_exigidas"])
        f1_cnn = float(row["f1_triagem_cnn"])
        ci_lo_cnn, ci_hi_cnn = _parse_tuple_str(row["ic95_f1_cnn_bilateral"])
        lines.append(
            f"{vlm_label} & {k} & {_fmt_ci_cell(f1_vlm, ci_lo, ci_hi, n_valid, n_total, min_req)} & "
            f"{_fmt_value(float(row['sensibilidade_triagem_vlm']) * 100)}\\% & "
            f"{_fmt_value(float(row['especificidade_triagem_vlm']) * 100)}\\% \\\\"
        )
        lines.append(
            f"CNN S0 seletiva (mesma cobertura de {vlm_label}) & {k} & "
            f"{_fmt_ci_cell(f1_cnn, ci_lo_cnn, ci_hi_cnn, n_valid, n_total, min_req)} & "
            f"{_fmt_value(float(row['sensibilidade_triagem_cnn']) * 100)}\\% & "
            f"{_fmt_value(float(row['especificidade_triagem_cnn']) * 100)}\\% \\\\"
        )
        diff = float(row["diferenca_f1_vlm_menos_cnn"])
        diff_lo, diff_hi = _parse_tuple_str(row["ic95_diferenca_f1_bilateral"])
        lower_uni = float(row["limite_inferior_unilateral_95_diferenca_f1"])
        sustained = row["superioridade_sustentada_vlm"] in ("True", "true", True)
        csv_rows.append({
            "contraste": contraste, "k_operacional": k,
            "f1_vlm": f1_vlm, "ic95_vlm": (ci_lo, ci_hi),
            "f1_cnn": f1_cnn, "ic95_cnn": (ci_lo_cnn, ci_hi_cnn),
            "diferenca_f1": diff, "ic95_diferenca": (diff_lo, diff_hi),
            "limite_inferior_unilateral_95": lower_uni,
            "superioridade_sustentada_vlm": sustained,
        })
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{flushleft}\footnotesize $k$ = cobertura OPERACIONAL do VLM "
        r"(positivo+negativo+indeterminado); a CNN seleciona exatamente $k$ "
        r"ocorr\^encias de maior confian\c{c}a (dist\^ancia logit ao limiar "
        r"original). C\'elulas de triagem (encaminhar/n\~ao encaminhar), n\~ao "
        r"confirma\c{c}\~ao diagn\'ostica. Bootstrap NumPy PCG64, semente 42, "
        r"5000 r\'eplicas, estratificado por dx.\end{flushleft}",
        r"\end{table}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "tabela_contraste_principal_triagem.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUTPUT_DIR / "tabela_contraste_principal_triagem.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def export_h2_h3(rows: list[dict]) -> None:
    lines = [
        r"% Gerado por scripts/export_dissertation_tables_triagem.py -- exportacao pura, sem recalculo.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{H2 (multiagente vs. direto) e H3 (contorno S1/S2 vs. S0), F1 de triagem}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Hip\'otese & Par (A $-$ B) & $\Delta$ F1 triagem [IC95\%] & Limite unilateral 95\% \\",
        r"\midrule",
    ]
    csv_rows = []
    for row in rows:
        diff = float(row["diferenca_f1_a_menos_b"])
        ci_lo, ci_hi = _parse_tuple_str(row["ic95_diferenca_bilateral"])
        n_valid = int(row["n_replicas_validas"])
        label_a = SYSTEM_LABELS.get(row["config_a"], row["config_a"].replace("_", " "))
        label_b = SYSTEM_LABELS.get(row["config_b"], row["config_b"].replace("_", " "))
        pair = f"{label_a} $-$ {label_b}"
        lines.append(
            f"{row['hipotese'].replace('_', chr(92)+'_')} & {pair} & "
            f"{_fmt_ci_cell(diff, ci_lo, ci_hi, n_valid, 5000, 4750)} & "
            f"{_fmt_value(float(row['limite_inferior_unilateral_95']))} \\\\"
        )
        csv_rows.append({
            "modelo": row["modelo"], "hipotese": row["hipotese"],
            "config_a": row["config_a"], "config_b": row["config_b"],
            "diferenca_f1": diff, "ic95_diferenca": (ci_lo, ci_hi),
            "limite_inferior_unilateral_95": float(row["limite_inferior_unilateral_95"]),
            "n_replicas_validas": n_valid,
        })
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "tabela_h2_h3_triagem.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUTPUT_DIR / "tabela_h2_h3_triagem.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def export_roc() -> None:
    path = SOURCE_DIR / "roc_auc.json"
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    lines = [
        r"% Gerado por scripts/export_dissertation_tables_triagem.py -- exportacao pura, sem recalculo.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{ROC/AUC da CNN e ponto de triagem dos VLMs (dom\'inio operacional compat\'ivel)}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"VLM & $N$ dom\'inio & FPR VLM & Sensib. VLM & Sensib. CNN (mesmo FPR aprox.) \\",
        r"\midrule",
    ]
    csv_rows = []
    for label, d in data["pontos_vlm"].items():
        retro = d["ponto_retrospectivo_cnn"]
        display_label = SYSTEM_LABELS.get(label, label.replace("_", " "))
        lines.append(
            f"{display_label} & {d['n_dominio_operacional_compativel']} & "
            f"{_fmt_value(d['fpr_vlm'] * 100)}\\% & {_fmt_value(d['sensibilidade_vlm'] * 100)}\\% & "
            f"{_fmt_value(retro['cnn_sensitivity'] * 100)}\\% \\\\"
        )
        csv_rows.append({
            "vlm": label, "n_dominio": d["n_dominio_operacional_compativel"],
            "fpr_vlm": d["fpr_vlm"], "sensibilidade_vlm": d["sensibilidade_vlm"],
            "especificidade_vlm": d["especificidade_vlm"],
            "auc_cnn_mesmo_dominio": d["auc_cnn_no_mesmo_dominio"],
            "cnn_sensibilidade_retrospectiva": retro["cnn_sensitivity"],
            "cnn_fpr_retrospectivo": retro["cnn_fpr"],
        })
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        rf"\begin{{flushleft}}\footnotesize AUC global da CNN (3000/3000 escores eleg\'iveis): "
        rf"{_fmt_value(data['auc_global'])}. Ponto do VLM = (1$-$especificidade, sensibilidade) "
        rf"em seu pr\'oprio dom\'inio operacional; ponto da CNN \'e retrospectivo (maior "
        rf"sensibilidade com FPR $\le$ FPR do VLM), n\~ao um limiar validado "
        rf"independentemente.\end{{flushleft}}",
        r"\end{table}",
    ]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "tabela_roc_triagem.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(OUTPUT_DIR / "tabela_roc_triagem.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)


def main() -> None:
    base_rows = load_base_longa()
    export_distribuicao_triagem(base_rows)

    with open(SOURCE_DIR / "tabela_contraste_principal.csv", encoding="utf-8", newline="") as f:
        principal_rows = list(csv.DictReader(f))
    export_contraste_principal(principal_rows)

    with open(SOURCE_DIR / "tabela_h2_h3_descritiva.csv", encoding="utf-8", newline="") as f:
        h2_h3_rows = list(csv.DictReader(f))
    export_h2_h3(h2_h3_rows)

    export_roc()
    print(f"OK -- saidas em {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
