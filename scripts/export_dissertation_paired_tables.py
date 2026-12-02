"""Exportação pura de apresentação (CSV + LaTeX) das 20 comparações
pareadas já calculadas por `scripts/run_final_quantitative_analysis_v2_wilson.py`
-- NENHUM bootstrap/Wilson é recalculado aqui. Lê exclusivamente
``experiments/evaluation/final_quantitative_analysis_v2_wilson/
resultados_completos_nao_arredondados.json`` (bloco ``pairwise_table``),
a mesma fonte não arredondada já conferida contra o protocolo (5.000
réplicas/seed 42, Wilson nas proporções individuais -- não usado aqui,
bootstrap pareado estratificado nas diferenças, mínimo 4.750 réplicas
válidas, interseção binária fixa por par, cobertura/acertos sobre o
manifesto completo).

Gera, em um diretório NOVO (nunca sobrescreve as saídas oficiais):
  - ``analise_1.csv`` .. ``analise_6.csv`` -- uma linha por par, 5
    métricas completas (acurácia/precisão/sensibilidade/especificidade/
    F1), cada uma com ponto + IC95% + réplicas válidas + se o IC foi
    reportado.
  - ``todas_as_comparacoes.csv`` -- as 20 linhas juntas, mesmas colunas.
  - ``cobertura_e_acertos_sobre_total.csv`` -- as 20 linhas, só os dois
    diffs calculados no manifesto completo (não na interseção).
  - ``tabela_pareada_analises_1_a_5_parte_a.tex`` /
    ``..._parte_b.tex``, ``tabela_pareada_analise_6_parte_a.tex`` /
    ``..._parte_b.tex``, ``tabela_cobertura_acertos.tex`` -- blocos
    LaTeX (booktabs), divididos para largura de página, mesma
    identificação de par em cada bloco.

Formatação de limite exatamente zero (NUNCA arredondado para "parecer"
excluir ou incluir por engano): se um limite de IC é exatamente 0.0,
aparece como ``0,00 (=0)`` na tabela -- explicitamente marcado como
IC que INCLUI zero (fronteira), nunca como "quase excluindo". Se um
valor não nulo arredondaria para 0,00 em 2 casas decimais, a célula
usa 4 casas decimais em vez de esconder o sinal.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SOURCE_JSON = (
    REPO_ROOT / "experiments" / "evaluation" / "final_quantitative_analysis_v2_wilson"
    / "resultados_completos_nao_arredondados.json"
)
OUTPUT_DIR = (
    REPO_ROOT / "experiments" / "evaluation" / "final_quantitative_analysis_v2_wilson"
    / "dissertation_paired_tables"
)

METRIC_ORDER = ("accuracy", "precision", "sensitivity", "specificity", "f1")
METRIC_LABELS_PT = {
    "accuracy": "Acurácia", "precision": "Precisão", "sensitivity": "Sensibilidade",
    "specificity": "Especificidade", "f1": "F1",
}

# As 20 comparações aprovadas, na ordem do protocolo -- usado só para
# ORDENAR a saída (nunca para filtrar: se uma estiver ausente da fonte,
# o script PARA com erro explícito, nunca a omite silenciosamente).
APPROVED_PAIRS_IN_ORDER: list[tuple[int, str, str]] = [
    (1, "Gemini multiagente S2", "CNN S0 (3000)"),
    (1, "GPT multiagente S2", "CNN S0 (3000)"),
    (2, "Gemini multiagente S0", "Gemini VLM-direto S0"),
    (2, "GPT multiagente S0", "GPT VLM-direto S0"),
    (3, "Gemini multiagente S1", "Gemini multiagente S0"),
    (3, "GPT multiagente S1", "GPT multiagente S0"),
    (4, "Gemini multiagente S2", "Gemini multiagente S0"),
    (4, "GPT multiagente S2", "GPT multiagente S0"),
    (5, "Gemini multiagente S2", "Gemini multiagente S1"),
    (5, "GPT multiagente S2", "GPT multiagente S1"),
    (6, "CNN S0 (300)", "Gemini multiagente S2 (300)"),
    (6, "CNN S0 (300)", "GPT multiagente S2 (300)"),
    (6, "CNN S0 (300)", "Qwen3-VL multiagente S2"),
    (6, "CNN S0 (300)", "MedGemma multiagente S2"),
    (6, "Gemini multiagente S2 (300)", "GPT multiagente S2 (300)"),
    (6, "Gemini multiagente S2 (300)", "Qwen3-VL multiagente S2"),
    (6, "Gemini multiagente S2 (300)", "MedGemma multiagente S2"),
    (6, "GPT multiagente S2 (300)", "Qwen3-VL multiagente S2"),
    (6, "GPT multiagente S2 (300)", "MedGemma multiagente S2"),
    (6, "Qwen3-VL multiagente S2", "MedGemma multiagente S2"),
]


def _fmt_value(x: float) -> str:
    if x == 0.0:
        return "0,00"
    if round(x, 2) == 0.0:
        return f"{x:.4f}".replace(".", ",") + "†"  # nao nulo, arredondaria para 0,00 em 2 casas
    return f"{x:.2f}".replace(".", ",")


def _fmt_ci_cell(point: float, ci_low: float | None, ci_high: float | None, ci_reported: bool,
                  n_valid: int, n_total: int = 5000) -> str:
    point_str = _fmt_value(point) if point is not None else "indefinida"
    if not ci_reported:
        return f"{point_str} (IC não reportado; {n_valid}/{n_total} réplicas válidas)"
    low_marker = " (=0)" if ci_low == 0.0 else ""
    high_marker = " (=0)" if ci_high == 0.0 else ""
    return f"{point_str} [{_fmt_value(ci_low)}{low_marker}; {_fmt_value(ci_high)}{high_marker}]"


def load_pairwise_rows() -> list[dict[str, Any]]:
    if not SOURCE_JSON.exists():
        raise FileNotFoundError(
            f"{SOURCE_JSON} não encontrado -- rode scripts/run_final_quantitative_analysis_v2_wilson.py "
            "primeiro (este script não recalcula nada, só exporta um resultado já existente)."
        )
    with open(SOURCE_JSON, encoding="utf-8") as f:
        data = json.load(f)
    rows = data.get("pairwise_table")
    if not rows:
        raise ValueError(f"{SOURCE_JSON} não tem 'pairwise_table' -- fonte inesperada, abortando.")
    return rows


def index_rows_by_pair(rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(r["primeiro_sistema"], r["segundo_sistema"]): r for r in rows}


def build_metrics_row(analysis_n: int, row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "analise": analysis_n,
        "primeiro_sistema": row["primeiro_sistema"],
        "segundo_sistema": row["segundo_sistema"],
        "direcao": f"{row['primeiro_sistema']} - {row['segundo_sistema']}",
        "n_intersecao": row["n_intersecao"],
        "n_melanoma_intersecao": row["n_melanoma_intersecao"],
        "n_nao_melanoma_intersecao": row["n_nao_melanoma_intersecao"],
    }
    for metric in METRIC_ORDER:
        out[f"diff_{metric}_pp"] = row[f"diff_{metric}_pp"]
        out[f"diff_{metric}_ci_low_pp"] = row[f"diff_{metric}_ci_low_pp"]
        out[f"diff_{metric}_ci_high_pp"] = row[f"diff_{metric}_ci_high_pp"]
        out[f"diff_{metric}_ci_reported"] = row[f"diff_{metric}_ci_reported"]
        out[f"diff_{metric}_n_valid_replicas"] = row[f"diff_{metric}_n_valid_replicas"]
    return out


def build_coverage_row(analysis_n: int, row: dict[str, Any], manifest_n: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "analise": analysis_n,
        "direcao": f"{row['primeiro_sistema']} - {row['segundo_sistema']}",
        "manifesto_n": manifest_n,
    }
    for metric in ("coverage_binary", "accuracy_over_total"):
        out[f"diff_{metric}_pp"] = row[f"diff_{metric}_pp"]
        out[f"diff_{metric}_ci_low_pp"] = row[f"diff_{metric}_ci_low_pp"]
        out[f"diff_{metric}_ci_high_pp"] = row[f"diff_{metric}_ci_high_pp"]
        out[f"diff_{metric}_ci_reported"] = row[f"diff_{metric}_ci_reported"]
        out[f"diff_{metric}_n_valid_replicas"] = row[f"diff_{metric}_n_valid_replicas"]
    return out


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _latex_escape(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%")


def write_latex_metric_block(path: Path, rows: list[dict[str, Any]], metrics: tuple[str, ...], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = "l" + "c" * len(metrics)
    header = "Par (1º $-$ 2º)" + "".join(f" & $\\Delta$ {METRIC_LABELS_PT[m]} [IC95\\%]" for m in metrics)
    lines = [
        "% Gerado por scripts/export_dissertation_paired_tables.py -- exportacao pura, sem recalculo.",
        "% Fonte: experiments/evaluation/final_quantitative_analysis_v2_wilson/resultados_completos_nao_arredondados.json",
        "\\begin{table}[ht]", "\\centering", f"\\caption{{{title}}}",
        f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header + " \\\\", "\\midrule",
    ]
    for r in rows:
        cells = [_latex_escape(r["direcao"])]
        for m in metrics:
            cell = _fmt_ci_cell(
                r[f"diff_{m}_pp"], r[f"diff_{m}_ci_low_pp"], r[f"diff_{m}_ci_high_pp"],
                r[f"diff_{m}_ci_reported"], r[f"diff_{m}_n_valid_replicas"],
            )
            cells.append(cell)
        lines.append(" & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule", "\\end{tabular}",
        "\\begin{flushleft}\\footnotesize (=0) indica limite do IC exatamente igual a zero "
        "-- o intervalo INCLUI zero (ausência de evidência de diferença detectável), nunca "
        "lido como quase excluindo. † indica valor não nulo que arredondaria para 0,00 em 2 "
        "casas decimais; mostrado com 4 casas para preservar o sinal.\\end{flushleft}",
        "\\end{table}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_latex_coverage_block(path: Path, rows: list[dict[str, Any]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Gerado por scripts/export_dissertation_paired_tables.py -- exportacao pura, sem recalculo.",
        "\\begin{table}[ht]", "\\centering", f"\\caption{{{title}}}",
        "\\begin{tabular}{llcc}", "\\toprule",
        "Par (1º $-$ 2º) & $N$ manifesto & $\\Delta$ Cobertura binária [IC95\\%] & $\\Delta$ Acertos/total [IC95\\%] \\\\",
        "\\midrule",
    ]
    for r in rows:
        cov = _fmt_ci_cell(r["diff_coverage_binary_pp"], r["diff_coverage_binary_ci_low_pp"],
                            r["diff_coverage_binary_ci_high_pp"], r["diff_coverage_binary_ci_reported"],
                            r["diff_coverage_binary_n_valid_replicas"])
        acc = _fmt_ci_cell(r["diff_accuracy_over_total_pp"], r["diff_accuracy_over_total_ci_low_pp"],
                            r["diff_accuracy_over_total_ci_high_pp"], r["diff_accuracy_over_total_ci_reported"],
                            r["diff_accuracy_over_total_n_valid_replicas"])
        lines.append(f"{_latex_escape(r['direcao'])} & {r['manifesto_n']} & {cov} & {acc} \\\\")
    lines += [
        "\\bottomrule", "\\end{tabular}",
        "\\begin{flushleft}\\footnotesize Diferenças calculadas sobre o manifesto completo "
        "(3.000 ou 300 lesões, conforme a análise), não sobre a interseção binária -- "
        "denominador distinto do das 5 métricas condicionais.\\end{flushleft}",
        "\\end{table}",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    rows = load_pairwise_rows()
    by_pair = index_rows_by_pair(rows)

    metrics_rows_by_analysis: dict[int, list[dict[str, Any]]] = {n: [] for n in range(1, 7)}
    coverage_rows_by_analysis: dict[int, list[dict[str, Any]]] = {n: [] for n in range(1, 7)}
    all_metrics_rows: list[dict[str, Any]] = []
    all_coverage_rows: list[dict[str, Any]] = []
    missing: list[tuple[int, str, str]] = []

    for analysis_n, first, second in APPROVED_PAIRS_IN_ORDER:
        key = (first, second)
        if key not in by_pair:
            missing.append((analysis_n, first, second))
            continue
        row = by_pair[key]
        manifest_n = 300 if analysis_n == 6 else 3000
        m_row = build_metrics_row(analysis_n, row)
        c_row = build_coverage_row(analysis_n, row, manifest_n)
        metrics_rows_by_analysis[analysis_n].append(m_row)
        coverage_rows_by_analysis[analysis_n].append(c_row)
        all_metrics_rows.append(m_row)
        all_coverage_rows.append(c_row)

    if missing:
        raise RuntimeError(
            f"{len(missing)} das 20 comparações aprovadas NÃO foram encontradas na fonte -- "
            f"abortando sem gerar nada incompleto: {missing}"
        )
    if len(all_metrics_rows) != 20:
        raise RuntimeError(f"Esperado exatamente 20 comparações, encontrado {len(all_metrics_rows)}.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for n in range(1, 7):
        write_csv(OUTPUT_DIR / f"analise_{n}.csv", metrics_rows_by_analysis[n])
    write_csv(OUTPUT_DIR / "todas_as_comparacoes.csv", all_metrics_rows)
    write_csv(OUTPUT_DIR / "cobertura_e_acertos_sobre_total.csv", all_coverage_rows)

    analyses_1_to_5 = [r for n in range(1, 6) for r in metrics_rows_by_analysis[n]]
    analysis_6 = metrics_rows_by_analysis[6]
    write_latex_metric_block(
        OUTPUT_DIR / "tabela_pareada_analises_1_a_5_parte_a.tex", analyses_1_to_5,
        ("accuracy", "precision"), "Diferenças pareadas -- Análises 1-5 (3.000 lesões), parte A",
    )
    write_latex_metric_block(
        OUTPUT_DIR / "tabela_pareada_analises_1_a_5_parte_b.tex", analyses_1_to_5,
        ("sensitivity", "specificity", "f1"), "Diferenças pareadas -- Análises 1-5 (3.000 lesões), parte B",
    )
    write_latex_metric_block(
        OUTPUT_DIR / "tabela_pareada_analise_6_parte_a.tex", analysis_6,
        ("accuracy", "precision"), "Diferenças pareadas -- Análise 6 complementar (300 lesões), parte A",
    )
    write_latex_metric_block(
        OUTPUT_DIR / "tabela_pareada_analise_6_parte_b.tex", analysis_6,
        ("sensitivity", "specificity", "f1"), "Diferenças pareadas -- Análise 6 complementar (300 lesões), parte B",
    )
    write_latex_coverage_block(
        OUTPUT_DIR / "tabela_cobertura_acertos.tex", all_coverage_rows,
        "Diferenças de cobertura binária e de acertos sobre o total (manifesto completo)",
    )

    print(f"20/20 comparações exportadas em {OUTPUT_DIR}")
    print("CSV: analise_1.csv .. analise_6.csv, todas_as_comparacoes.csv, cobertura_e_acertos_sobre_total.csv")
    print("LaTeX: tabela_pareada_analises_1_a_5_parte_{a,b}.tex, tabela_pareada_analise_6_parte_{a,b}.tex, tabela_cobertura_acertos.tex")
    print("Nenhum bootstrap/Wilson foi recalculado -- exportação pura da fonte já existente.")


if __name__ == "__main__":
    main()
