"""Carregamento dos artefatos reais (protocolo seção 5) -- fina camada
sobre `src.evaluation.stage6_sources`/`stage6_operational_status`, que
permanecem a ÚNICA fonte de verdade para seleção de tentativa oficial,
reprocessamento do Gemini e classificação operacional de 8 estados.
Nenhuma lógica de seleção/classificação é reimplementada aqui.

Caminhos idênticos aos usados por
`scripts/run_final_quantitative_analysis_v2_wilson.py` -- a mesma fonte
oficial, nunca um extrator histórico substituído.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.evaluation.stage6_operational_status import classify_operational_status
from src.evaluation.stage6_sources import (
    OfficialRecordSelection,
    S2Availability,
    build_lesion_events_for_role_condition,
    lesion_ids_by_category_from_manifest,
    load_call_log_rows,
    load_manifest_rows,
    load_s2_availability,
    merge_gemini_reprocessed_decisao_final,
    real_by_lesion_from_manifest,
    select_official_call_records,
)

REPO_ROOT = Path(__file__).resolve().parents[3]

MANIFEST_3000 = REPO_ROOT / "experiments" / "sampling" / "sample_manifest.csv"
MANIFEST_300 = REPO_ROOT / "experiments" / "multiagent" / "local_300_s2_subset" / "local_300_s2_subset_manifest.csv"
S0_S1_S2_MANIFEST = REPO_ROOT / "experiments" / "multiagent" / "s0_s1_s2_preparation_manifest.csv"
CNN_S0_SCORES = REPO_ROOT / "experiments" / "cnn_baseline" / "s0_ham10000_eval" / "s0_cnn_scores.csv"
CNN_THRESHOLD = 0.08107660710811615  # protocolo seção 3; preservado, não recalculado

GEMINI_MODEL = "gemini-3.1-flash-lite"
GEMINI_CALL_LOG = REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GEMINI_MODEL / "call_log_main.jsonl"
GEMINI_REPROCESSED = (
    REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GEMINI_MODEL / "reprocessing"
    / "call_log_main.decisao_final_reprocessed.jsonl"
)

GPT_MODEL = "gpt-5.4-nano"
GPT_CALL_LOG = REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix" / GPT_MODEL / "call_log_main.jsonl"

ROLE_SUMMARY = "summary"
ROLE_VLM_DIRETO = "vlm_direto"


def load_vlm_official_selection(
    model_name: str, call_log_path: Path, reprocessed_path: Optional[Path] = None,
) -> OfficialRecordSelection:
    rows = load_call_log_rows(call_log_path)
    if reprocessed_path is not None and reprocessed_path.exists():
        rows = merge_gemini_reprocessed_decisao_final(rows, reprocessed_path)
    return select_official_call_records(rows, model_name)


@dataclass
class ConditionEvents:
    label: str
    operational_status_by_lesion: dict[str, str]
    detail_by_lesion: dict[str, Optional[str]]


def classify_condition(
    label: str,
    manifest_rows: list[dict[str, str]],
    selection: OfficialRecordSelection,
    role: str,
    condition: str,
    s2_availability: Optional[S2Availability],
) -> ConditionEvents:
    events = build_lesion_events_for_role_condition(selection, role, condition, manifest_rows)
    op_status: dict[str, str] = {}
    detail: dict[str, Optional[str]] = {}
    for row in manifest_rows:
        lesion_id = row["lesion_id"]
        record = events.get(lesion_id)
        structural_reason = None
        if record is None and condition == "s2" and s2_availability is not None:
            status_s2 = s2_availability.status_by_lesion.get(lesion_id, "")
            if status_s2 != "disponivel":
                structural_reason = s2_availability.reason_by_lesion.get(lesion_id) or status_s2
        classification = classify_operational_status(
            record, condition=condition, structural_unavailability_reason=structural_reason,
        )
        op_status[lesion_id] = classification.operational_status
        detail[lesion_id] = classification.detail
    return ConditionEvents(label=label, operational_status_by_lesion=op_status, detail_by_lesion=detail)


@dataclass
class ManifestData:
    manifest_rows: list[dict[str, str]]
    real_by_lesion: dict[str, str]
    lesion_ids_by_category: dict[str, list[str]]
    s2_availability: S2Availability


def load_manifest_data(manifest_path: Path, s0_s1_s2_manifest_path: Path) -> ManifestData:
    rows = load_manifest_rows(manifest_path)
    return ManifestData(
        manifest_rows=rows,
        real_by_lesion=real_by_lesion_from_manifest(rows),
        lesion_ids_by_category=lesion_ids_by_category_from_manifest(rows),
        s2_availability=load_s2_availability(s0_s1_s2_manifest_path),
    )
