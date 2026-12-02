"""Aplica decisoes de revisao qualitativa (lote) ao review_template.csv.

Nao executa inferencia nem julgamento algum: apenas grava, celula a celula,
o status/evidencia/comentario ja decididos manualmente (ou por IA assistida,
sob leitura humana) em um arquivo de decisoes separado.

Uso:
    python scripts/apply_qualitative_review_decisions.py <decisions.csv> [--apply]

Sem --apply, roda em modo de simulacao (dry-run): nao grava nada, apenas
produz o relatorio do que seria alterado.

Formato esperado de <decisions.csv> (cabecalho obrigatorio):
    lesion_id,model_label_neutral,criterion_id,status,evidence_excerpt,reviewer_comment

Regras de seguranca:
  - So altera celulas cuja chave (lesion_id, model_label_neutral, criterion_id)
    exista no CSV principal.
  - So altera celulas que estejam realmente pendentes (status atual vazio).
    Se a celula ja tiver qualquer status preenchido, o script INTERROMPE sem
    gravar nada (nao sobrescreve julgamento existente).
  - Se a chave do arquivo de decisoes nao existir no CSV principal, o script
    INTERROMPE sem gravar nada.
  - Nunca toca em reviewer_id/review_date (ficam vazios = nao validado por
    humano), nem em colunas fora das listadas acima.
  - Antes de gravar (modo --apply), cria uma copia de seguranca do CSV
    principal com timestamp.
  - Gera um relatorio texto (dry-run ou aplicado) listando cada alteracao.
"""
import csv
import sys
import shutil
from pathlib import Path
from datetime import datetime

REVIEW_CSV = Path("experiments/evaluation/qualitative_review/review_template.csv")
FIELDNAMES = [
    "lesion_id", "model_label_neutral", "criterion_id", "criterion_label",
    "status", "evidence_excerpt", "source_reference", "reviewer_comment",
    "reviewer_id", "review_date",
]
DECISION_REQUIRED_COLS = [
    "lesion_id", "model_label_neutral", "criterion_id", "status",
    "evidence_excerpt", "reviewer_comment",
]
ALLOWED_STATUS = {"presente", "ausente", "nao_avaliavel"}


def load_decisions(path: Path):
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = [c for c in DECISION_REQUIRED_COLS if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"ERRO: arquivo de decisoes sem colunas obrigatorias: {missing}")
        rows = list(reader)
    seen_keys = set()
    for i, r in enumerate(rows, start=2):
        key = (r["lesion_id"], r["model_label_neutral"], r["criterion_id"])
        if key in seen_keys:
            sys.exit(f"ERRO: chave duplicada no arquivo de decisoes (linha {i}): {key}")
        seen_keys.add(key)
        if r["status"].strip() not in ALLOWED_STATUS:
            sys.exit(f"ERRO: status invalido '{r['status']}' na linha {i} (chave {key})")
        if r["status"].strip() == "presente" and not r["evidence_excerpt"].strip():
            sys.exit(f"ERRO: status 'presente' sem evidence_excerpt na linha {i} (chave {key})")
    return rows


def main():
    args = sys.argv[1:]
    apply_mode = "--apply" in args
    args = [a for a in args if a != "--apply"]
    if len(args) != 1:
        sys.exit(__doc__)
    decisions_path = Path(args[0])
    if not decisions_path.exists():
        sys.exit(f"ERRO: arquivo de decisoes nao encontrado: {decisions_path}")
    if not REVIEW_CSV.exists():
        sys.exit(f"ERRO: CSV principal nao encontrado: {REVIEW_CSV}")

    decisions = load_decisions(decisions_path)

    with REVIEW_CSV.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDNAMES:
            sys.exit(f"ERRO: cabecalho do CSV principal nao corresponde ao esperado.\n"
                      f"Esperado: {FIELDNAMES}\nEncontrado: {reader.fieldnames}")
        main_rows = list(reader)

    index = {}
    for i, r in enumerate(main_rows):
        key = (r["lesion_id"], r["model_label_neutral"], r["criterion_id"])
        if key in index:
            sys.exit(f"ERRO: chave duplicada no CSV principal: {key} (linhas {index[key]} e {i})")
        index[key] = i

    changes = []
    for d in decisions:
        key = (d["lesion_id"], d["model_label_neutral"], d["criterion_id"])
        if key not in index:
            sys.exit(f"ERRO: chave inexistente no CSV principal: {key}. "
                      f"Nenhuma alteracao foi gravada.")
        row_idx = index[key]
        current = main_rows[row_idx]
        if current["status"].strip() != "":
            sys.exit(
                f"ERRO: conflito -- a celula {key} ja possui status preenchido "
                f"('{current['status']}'). Nenhuma alteracao foi gravada. "
                f"Remova essa linha do arquivo de decisoes se o valor atual estiver correto, "
                f"ou resolva o conflito manualmente antes de rodar o script de novo."
            )
        changes.append((key, row_idx, dict(current), d))

    report_lines = []
    report_lines.append(f"Modo: {'APLICACAO' if apply_mode else 'SIMULACAO (dry-run)'}")
    report_lines.append(f"Arquivo de decisoes: {decisions_path}")
    report_lines.append(f"CSV principal: {REVIEW_CSV}")
    report_lines.append(f"Total de celulas no arquivo de decisoes: {len(decisions)}")
    report_lines.append(f"Total de celulas a alterar (todas validadas, sem conflito): {len(changes)}")
    report_lines.append("")
    for key, row_idx, before, d in changes:
        report_lines.append(
            f"- {key[0]} | {key[1]} | {key[2]}: status '' -> '{d['status']}'"
            + (f" | evidencia: {d['evidence_excerpt'][:80]}..." if d["evidence_excerpt"].strip() else "")
        )

    if not apply_mode:
        report_lines.insert(1, "(Nenhuma alteracao foi gravada. Rode novamente com --apply para aplicar.)")
        print("\n".join(report_lines))
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = REVIEW_CSV.with_name(REVIEW_CSV.stem + f".bak_{timestamp}" + REVIEW_CSV.suffix)
    shutil.copy2(REVIEW_CSV, backup_path)
    report_lines.insert(1, f"Copia de seguranca criada em: {backup_path}")

    for key, row_idx, before, d in changes:
        row = main_rows[row_idx]
        row["status"] = d["status"].strip()
        row["evidence_excerpt"] = d["evidence_excerpt"].strip()
        row["reviewer_comment"] = d["reviewer_comment"].strip()
        # reviewer_id / review_date / source_reference / criterion_label propositalmente intocados

    with REVIEW_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(main_rows)

    report_path = decisions_path.with_name(
        decisions_path.stem + f"_report_{timestamp}.txt"
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    report_lines.append("")
    report_lines.append(f"Relatorio salvo em: {report_path}")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
