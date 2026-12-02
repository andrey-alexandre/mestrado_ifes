"""Verificacao estrutural (nao de julgamento) do review_template.csv.

Confere preenchimento/estrutura via leitura de CSV (csv.DictReader), nao via grep:
- chaves (lesion_id, model_label_neutral, criterion_id) unicas, sem duplicatas
- cobertura exata: 300 lesoes (do manifesto) x 4 modelos x 11 criterios = 13200 linhas
- model_label_neutral em {Modelo A, Modelo B, Modelo C, Modelo D}
- criterion_id: exatamente o conjunto esperado de 11, sem faltar/sobrar, por par (lesion_id, model)
- status em {"", "presente", "ausente", "nao_avaliavel"} (vazio = pendente)
- quando status == "presente": evidence_excerpt e source_reference nao podem estar vazios
- quando status == "nao_avaliavel": reviewer_comment nao pode estar vazio (precisa justificar)
- reviewer_id e review_date devem estar vazios (nenhuma linha foi validada por humano ainda)
- lesion_id do CSV deve ser subconjunto exato dos 300 lesion_id do manifesto congelado

Este script verifica PREENCHIMENTO/ESTRUTURA, nao a CORRECAO dos julgamentos clinicos/
metodologicos (isso exige leitura humana das paginas HTML, nao e automatizavel aqui).

Uso:
    python scripts/verify_qualitative_review_structure.py

Nao escreve nada; apenas imprime um relatorio e termina com exit code 0 (sem achados)
ou 1 (ha divergencias estruturais a revisar).
"""

from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REVIEW_CSV = REPO_ROOT / "experiments" / "evaluation" / "qualitative_review" / "review_template.csv"
MANIFEST_CSV = (
    REPO_ROOT
    / "experiments"
    / "multiagent"
    / "local_300_s2_subset"
    / "local_300_s2_subset_manifest.csv"
)

EXPECTED_MODELS = {"Modelo A", "Modelo B", "Modelo C", "Modelo D"}

EXPECTED_CRITERIA = {
    "atribuicao_incorreta",
    "parecer_inventado",
    "distorcao_inversao_criterio",
    "confusao_avaliacao",
    "confusao_ausencia",
    "observacao_propria_sem_origem_clara",
    "hipotese_como_confirmacao",
    "contradicao_interna",
    "falso_consenso_divergencia_omitida",
    "decisao_sem_fundamentacao_rastreavel",
    "observacao_hipotese_propria_identificada",
}

ALLOWED_STATUS = {"", "presente", "ausente", "nao_avaliavel"}

EXPECTED_LESION_COUNT = 300
EXPECTED_CRITERIA_COUNT = len(EXPECTED_CRITERIA)  # 11
EXPECTED_MODEL_COUNT = len(EXPECTED_MODELS)  # 4
EXPECTED_ROW_COUNT = EXPECTED_LESION_COUNT * EXPECTED_MODEL_COUNT * EXPECTED_CRITERIA_COUNT  # 13200


def normalize_status(raw: str) -> str:
    """Normaliza status para comparacao (aceita 'não_avaliável' com acentos ou sem)."""
    s = (raw or "").strip()
    s_simplified = (
        s.lower()
        .replace("ã", "a")
        .replace("á", "a")
        .replace("é", "e")
        .replace("í", "i")
        .replace("ó", "o")
        .replace("ú", "u")
        .replace("ç", "c")
    )
    if s_simplified in {"nao_avaliavel", "não_avaliável", "nao avaliavel"}:
        return "nao_avaliavel"
    return s


def load_manifest_lesion_ids() -> set[str]:
    if not MANIFEST_CSV.exists():
        print(f"AVISO: manifesto nao encontrado em {MANIFEST_CSV} -- pulando checagem de cobertura exata por ID.")
        return set()
    with MANIFEST_CSV.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return {row["lesion_id"].strip() for row in reader}


def main() -> int:
    if not REVIEW_CSV.exists():
        print(f"ERRO: arquivo de revisao nao encontrado em {REVIEW_CSV}")
        return 1

    findings: list[str] = []

    with REVIEW_CSV.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        expected_fields = [
            "lesion_id",
            "model_label_neutral",
            "criterion_id",
            "criterion_label",
            "status",
            "evidence_excerpt",
            "source_reference",
            "reviewer_comment",
            "reviewer_id",
            "review_date",
        ]
        if fieldnames != expected_fields:
            findings.append(
                f"Cabecalho inesperado.\n  esperado: {expected_fields}\n  encontrado: {fieldnames}"
            )

        rows = list(reader)

    # DictReader fills missing trailing fields with None and extra fields under
    # restkey=None; catch malformed (ragged) rows explicitly before anything else.
    ragged_rows = []
    for i, row in enumerate(rows, start=2):
        if None in row.values() or None in row:
            ragged_rows.append((i, row.get("lesion_id"), row.get("model_label_neutral"), row.get("criterion_id")))
        else:
            for key in expected_fields:
                if row.get(key) is None:
                    row[key] = ""

    if ragged_rows:
        print(f"ERRO FATAL: {len(ragged_rows)} linha(s) malformada(s) (numero de campos != {len(expected_fields)}):")
        for item in ragged_rows:
            print(f"  {item}")
        print("Corrija essas linhas manualmente antes de prosseguir -- as demais verificacoes abaixo podem estar incompletas.")
        return 1

    total_rows = len(rows)
    if total_rows != EXPECTED_ROW_COUNT:
        findings.append(
            f"Total de linhas = {total_rows}, esperado {EXPECTED_ROW_COUNT} "
            f"({EXPECTED_LESION_COUNT} lesoes x {EXPECTED_MODEL_COUNT} modelos x {EXPECTED_CRITERIA_COUNT} criterios)."
        )

    # --- chaves unicas ---
    key_counter: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        key = (row["lesion_id"], row["model_label_neutral"], row["criterion_id"])
        key_counter[key] += 1
    duplicate_keys = [k for k, c in key_counter.items() if c > 1]
    if duplicate_keys:
        findings.append(f"{len(duplicate_keys)} chave(s) (lesion_id, modelo, criterio) duplicada(s), ex.: {duplicate_keys[:5]}")

    # --- cobertura por lesao x modelo (11 criterios cada, sem faltar/sobrar) ---
    criteria_by_lesion_model: dict[tuple[str, str], set[str]] = defaultdict(set)
    model_by_lesion: dict[str, set[str]] = defaultdict(set)
    all_lesion_ids: set[str] = set()
    for row in rows:
        lesion_id = row["lesion_id"]
        model = row["model_label_neutral"]
        crit = row["criterion_id"]
        all_lesion_ids.add(lesion_id)
        model_by_lesion[lesion_id].add(model)
        criteria_by_lesion_model[(lesion_id, model)].add(crit)

    incomplete_blocks = []
    extra_criteria_blocks = []
    for key, crits in criteria_by_lesion_model.items():
        missing = EXPECTED_CRITERIA - crits
        extra = crits - EXPECTED_CRITERIA
        if missing:
            incomplete_blocks.append((key, sorted(missing)))
        if extra:
            extra_criteria_blocks.append((key, sorted(extra)))
    if incomplete_blocks:
        findings.append(
            f"{len(incomplete_blocks)} par(es) (lesion_id, modelo) com criterio(s) faltando, ex.: {incomplete_blocks[:5]}"
        )
    if extra_criteria_blocks:
        findings.append(
            f"{len(extra_criteria_blocks)} par(es) (lesion_id, modelo) com criterion_id inesperado, ex.: {extra_criteria_blocks[:5]}"
        )

    lesions_with_missing_models = {
        lesion_id: sorted(EXPECTED_MODELS - models)
        for lesion_id, models in model_by_lesion.items()
        if EXPECTED_MODELS - models
    }
    if lesions_with_missing_models:
        findings.append(
            f"{len(lesions_with_missing_models)} lesao(oes) sem os 4 modelos completos, ex.: "
            f"{dict(list(lesions_with_missing_models.items())[:5])}"
        )

    unexpected_models = set()
    for models in model_by_lesion.values():
        unexpected_models |= models - EXPECTED_MODELS
    if unexpected_models:
        findings.append(f"model_label_neutral inesperado(s) encontrado(s): {sorted(unexpected_models)}")

    # --- cobertura contra o manifesto congelado (300 lesion_id) ---
    manifest_ids = load_manifest_lesion_ids()
    if manifest_ids:
        missing_from_csv = manifest_ids - all_lesion_ids
        extra_in_csv = all_lesion_ids - manifest_ids
        if missing_from_csv:
            findings.append(f"{len(missing_from_csv)} lesion_id do manifesto ausentes do CSV: {sorted(missing_from_csv)[:10]}")
        if extra_in_csv:
            findings.append(f"{len(extra_in_csv)} lesion_id no CSV que NAO estao no manifesto de 300: {sorted(extra_in_csv)[:10]}")
        if len(all_lesion_ids) != EXPECTED_LESION_COUNT:
            findings.append(f"Total de lesion_id distintos no CSV = {len(all_lesion_ids)}, esperado {EXPECTED_LESION_COUNT}.")

    # --- valores de status permitidos + pendencias ---
    status_counter: Counter[str] = Counter()
    invalid_status_rows = []
    pending_rows = []
    for i, row in enumerate(rows, start=2):  # linha 1 = header
        norm = normalize_status(row["status"])
        status_counter[norm] += 1
        if norm not in ALLOWED_STATUS:
            invalid_status_rows.append((i, row["lesion_id"], row["model_label_neutral"], row["criterion_id"], row["status"]))
        if norm == "":
            pending_rows.append((row["lesion_id"], row["model_label_neutral"], row["criterion_id"]))
    if invalid_status_rows:
        findings.append(f"{len(invalid_status_rows)} linha(s) com status fora do permitido, ex.: {invalid_status_rows[:5]}")

    # --- evidencia obrigatoria quando presente; justificativa obrigatoria quando nao_avaliavel ---
    presente_sem_evidencia = []
    nao_avaliavel_sem_comentario = []
    reviewer_fields_preenchidos = []
    for row in rows:
        norm = normalize_status(row["status"])
        if norm == "presente":
            if not row["evidence_excerpt"].strip() or not row["source_reference"].strip():
                presente_sem_evidencia.append((row["lesion_id"], row["model_label_neutral"], row["criterion_id"]))
        if norm == "nao_avaliavel":
            if not row["reviewer_comment"].strip() and not row["evidence_excerpt"].strip():
                nao_avaliavel_sem_comentario.append((row["lesion_id"], row["model_label_neutral"], row["criterion_id"]))
        if row["reviewer_id"].strip() or row["review_date"].strip():
            reviewer_fields_preenchidos.append((row["lesion_id"], row["model_label_neutral"], row["criterion_id"]))

    if presente_sem_evidencia:
        findings.append(
            f"{len(presente_sem_evidencia)} linha(s) com status='presente' mas sem evidence_excerpt/source_reference, "
            f"ex.: {presente_sem_evidencia[:5]}"
        )
    if nao_avaliavel_sem_comentario:
        findings.append(
            f"{len(nao_avaliavel_sem_comentario)} linha(s) com status='nao_avaliavel' mas sem justificativa em "
            f"reviewer_comment NEM evidence_excerpt, ex.: {nao_avaliavel_sem_comentario[:5]}"
        )
    if reviewer_fields_preenchidos:
        findings.append(
            f"{len(reviewer_fields_preenchidos)} linha(s) com reviewer_id/review_date preenchido "
            f"(deveria estar vazio -- nenhuma validacao humana registrada ainda), ex.: {reviewer_fields_preenchidos[:5]}"
        )

    # --- relatorio ---
    print("=" * 70)
    print("Verificacao estrutural -- review_template.csv")
    print("=" * 70)
    print(f"Linhas totais: {total_rows} (esperado {EXPECTED_ROW_COUNT})")
    print(f"Lesoes distintas: {len(all_lesion_ids)} (esperado {EXPECTED_LESION_COUNT})")
    print("Distribuicao de status (normalizado):")
    for status, count in sorted(status_counter.items(), key=lambda kv: kv[0] or "~pendente~"):
        label = status if status else "(pendente/vazio)"
        print(f"  {label}: {count}")
    print()

    if findings:
        print(f"ACHADOS ESTRUTURAIS ({len(findings)}):")
        for i, finding in enumerate(findings, start=1):
            print(f"{i}. {finding}")
        print()
        print("Resultado: HA DIVERGENCIAS ESTRUTURAIS A REVISAR.")
        return 1

    print("Nenhuma divergencia estrutural encontrada.")
    print(
        "Nota: isto NAO confirma que os julgamentos (presente/ausente/nao_avaliavel) estao "
        "corretos -- apenas que a planilha esta estruturalmente consistente e preenchida."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
