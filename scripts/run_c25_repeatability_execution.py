"""Executor DEDICADO da repetibilidade C25 (protocolo seção 11):
Gemini multiagente S2, 100 lesões (amostra sorteada por
`scripts/run_reanalise_pre_defesa_c25_prep.py`, Hamilton + PCG64 seed
20261118), três execuções novas e independentes.

Este é um script NOVO, separado do executor oficial
`scripts/run_full_scale_vlm_matrix.py` (que fica INTOCADO -- continua
servindo a matriz de 3.000 e o escopo `local_s2_subset`, hard-codado
para exatamente 300 lesões, LOCAL_300_SUBSET_N). Reusa, sem reescrever,
as MESMAS funções de baixo nível já testadas e usadas pela matriz
oficial:

  - `src.multiagent.vlm_direct.build_full_scale_planned_calls` (já
    genérica: aceita qualquer subconjunto de linhas do manifesto
    S0/S1/S2, não hard-codada a 300/3000).
  - `check_reuse`/`is_call_record_reusable` -- mesma regra de
    reaproveitamento, mas aplicada SÓ dentro do `--output-dir` desta
    execução (nunca lendo logs de outra execução ou da matriz
    histórica) -- protocolo exige "não reutilizar pareceres entre
    execuções".
  - `run_multiagent_role_call` (ABCD/Menzies/SPCL) e
    `run_summary_role_call_official_decision_contract` (sumarizador,
    MESMA rota oficial usada pela matriz de 3.000) -- mesmos prompts,
    schemas, temperatura (0,7 diagnósticos / 0 síntese), sem
    modificação.
  - `CallRecord.to_flat_dict` -- mesmo formato de log, analisável pelos
    mesmos módulos `src.evaluation.stage6_sources`/
    `stage6_operational_status` usados no resto desta reanálise.

Cada tentativa é gravada IMEDIATAMENTE (append + flush + fsync) --
interrupção não perde nem repete nada; reinvocar o MESMO comando (mesmo
--output-dir) retoma de onde parou.

Uso (uma invocação por execução, 3 `--output-dir` distintos):
    python scripts/run_c25_repeatability_execution.py --mode plan --output-dir experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/execucao_1
    python scripts/run_c25_repeatability_execution.py --mode execute --output-dir experiments/evaluation/reanalise_pre_defesa_2026_12/c25_repetibilidade/execucao_1
    # repetir para execucao_2 e execucao_3

Requer GOOGLE_API_KEY definido no ambiente. --mode plan não faz
nenhuma chamada e não exige a credencial.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from PIL import Image  # noqa: E402

from src.multiagent import vlm_direct as vd  # noqa: E402

C25_MANIFEST_PATH = (
    REPO_ROOT / "experiments" / "evaluation" / "reanalise_pre_defesa_2026_12" / "c25_repetibilidade"
    / "c25_manifesto_100_lesoes.csv"
)
FULL_S0_S1_S2_MANIFEST_PATH = REPO_ROOT / "experiments" / "multiagent" / "s0_s1_s2_preparation_manifest.csv"
C25_EXPECTED_N = 100
CALL_LOG_FILENAME = "call_log_main.jsonl"

# Diretórios aos quais --output-dir NUNCA pode apontar -- proteção
# contra gravar/retomar acidentalmente num diretório histórico.
FORBIDDEN_OUTPUT_DIR_PREFIXES = (
    REPO_ROOT / "experiments" / "multiagent" / "full_scale_matrix",
    REPO_ROOT / "experiments" / "multiagent" / "local_300_s2_subset_matrix",
)


def _load_c25_subset_rows() -> list[dict[str, str]]:
    if not C25_MANIFEST_PATH.exists():
        raise SystemExit(
            f"ERRO OPERACIONAL: {C25_MANIFEST_PATH} não encontrado -- rode "
            "scripts/run_reanalise_pre_defesa_c25_prep.py primeiro."
        )
    with open(C25_MANIFEST_PATH, encoding="utf-8", newline="") as f:
        c25_rows = list(csv.DictReader(f))
    if len(c25_rows) != C25_EXPECTED_N:
        raise SystemExit(
            f"ERRO OPERACIONAL: {C25_MANIFEST_PATH} tem {len(c25_rows)} linhas, "
            f"esperado exatamente {C25_EXPECTED_N}."
        )

    if not FULL_S0_S1_S2_MANIFEST_PATH.exists():
        raise SystemExit(f"ERRO OPERACIONAL: {FULL_S0_S1_S2_MANIFEST_PATH} não encontrado.")
    with open(FULL_S0_S1_S2_MANIFEST_PATH, encoding="utf-8", newline="") as f:
        full_rows_by_key = {(r["lesion_id"], r["image_id"]): r for r in csv.DictReader(f)}

    restricted_rows: list[dict[str, str]] = []
    missing_keys: list[tuple[str, str]] = []
    for row in c25_rows:
        key = (row["lesion_id"], row["image_id"])
        full_row = full_rows_by_key.get(key)
        if full_row is None:
            missing_keys.append(key)
            continue
        restricted_rows.append(full_row)
    if missing_keys:
        raise SystemExit(
            f"ERRO OPERACIONAL: {len(missing_keys)} lesão(ões) do manifesto C25 não "
            f"encontrada(s) no manifesto S0/S1/S2 completo -- {missing_keys[:5]}..."
        )
    if len(restricted_rows) != C25_EXPECTED_N:
        raise SystemExit(
            f"ERRO OPERACIONAL: {len(restricted_rows)} linhas restantes após restrição, "
            f"esperado exatamente {C25_EXPECTED_N}."
        )
    unavailable_s2 = [r for r in restricted_rows if r.get("status_s2") != "disponivel"]
    if unavailable_s2:
        raise SystemExit(
            f"ERRO OPERACIONAL: {len(unavailable_s2)} lesão(ões) da amostra C25 sem S2 "
            "disponível -- a amostragem deveria ter restringido o universo a status_s2=="
            "'disponivel'; inconsistência entre a amostragem e o manifesto atual."
        )
    return restricted_rows


def _resolve_and_check_output_dir(raw_output_dir: str) -> Path:
    output_dir = Path(raw_output_dir).resolve()
    for forbidden in FORBIDDEN_OUTPUT_DIR_PREFIXES:
        if output_dir == forbidden.resolve() or forbidden.resolve() in output_dir.parents:
            raise SystemExit(
                f"ERRO OPERACIONAL: --output-dir {output_dir} coincide com um diretório "
                "histórico protegido -- a repetibilidade C25 nunca pode gravar/retomar ali."
            )
    return output_dir


def _load_existing_call_log(output_dir: Path) -> list[dict[str, Any]]:
    log_path = output_dir / CALL_LOG_FILENAME
    if not log_path.exists():
        return []
    records = []
    with open(log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _build_plan(model_name: str, output_dir: Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    rows = _load_c25_subset_rows()
    planned_calls = vd.build_full_scale_planned_calls(rows, conditions=("s2",), include_vlm_direto=False)
    # Deliberadamente SEM extra_readonly_log_dirs: cada uma das 3
    # execuções C25 só pode reaproveitar tentativas já feitas DENTRO
    # dela mesma (resiliência a interrupção), nunca de outra execução
    # ou da matriz histórica de 3.000 -- "não reutilizar pareceres
    # entre execuções" (protocolo seção 11).
    existing_records = _load_existing_call_log(output_dir)
    reuse_result = vd.check_reuse(model_name, existing_records, planned_calls)
    plan = {
        "model_name": model_name,
        "n_lesions_in_manifest": len(rows),
        "n_planejado_esperado": len(rows) * 4,  # 3 diagnosticos + 1 sintese, só S2
        "reuse": reuse_result,
    }
    return plan, rows


def _append_record(log_file, record: "vd.CallRecord") -> None:
    log_file.write(json.dumps(record.to_flat_dict(), ensure_ascii=False, default=str) + "\n")
    log_file.flush()
    os.fsync(log_file.fileno())


def _load_condition_image(rows_by_key: dict[tuple[str, str], dict[str, str]], lesion_id: str, image_id: str) -> Image.Image:
    row = rows_by_key[(lesion_id, image_id)]
    path_str = row["path_s2"]
    if not path_str:
        raise FileNotFoundError(
            f"ERRO OPERACIONAL: linha do manifesto S0/S1/S2 para lesion_id={lesion_id}/"
            f"image_id={image_id} não tem path_s2 preenchido, mas a amostra C25 indicou S2 disponível."
        )
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(f"ERRO OPERACIONAL: imagem S2 ausente em disco: {path}")
    return Image.open(path).convert("RGB")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=("plan", "execute"))
    parser.add_argument("--model-tag", default="gemini-3.1-flash-lite")
    parser.add_argument("--output-dir", required=True, help="Diretório NOVO e distinto por execução (execucao_1/2/3).")
    parser.add_argument("--timeout-s", type=float, default=vd.TIMEOUT_S)
    return parser


def _run_plan_mode(args: argparse.Namespace) -> None:
    output_dir = _resolve_and_check_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plan, _rows = _build_plan(args.model_tag, output_dir)
    plan_path = output_dir / "plan_report.json"
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2, default=str)
    print(f"=== Planejamento C25 (sem chamadas) -- modelo: {args.model_tag} -- {output_dir} ===")
    print(f"lesões no manifesto C25: {plan['n_lesions_in_manifest']}")
    print(f"planejado (4 papéis x N lesões, só S2): {plan['reuse']['n_planned']} (esperado {plan['n_planejado_esperado']})")
    print(f"já cobertas nesta pasta: {plan['reuse']['n_already_covered_by_existing_output']}  faltam: {plan['reuse']['n_missing_must_run']}")
    print(f"plano completo gravado em: {plan_path}")


def _run_execute_mode(args: argparse.Namespace) -> None:
    model_name = args.model_tag
    output_dir = _resolve_and_check_output_dir(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Execução C25 -- modelo: {model_name} -- {output_dir} ===")
    model_info = vd.get_model_info(model_name)  # levanta RuntimeError se incompatível/sem credencial
    print(f"  modelo OK: {model_info}")

    plan, rows = _build_plan(model_name, output_dir)
    missing_calls = plan["reuse"]["missing"]
    print(
        f"planejadas: {plan['reuse']['n_planned']}  já cobertas (retomada): "
        f"{plan['reuse']['n_already_covered_by_existing_output']}  a executar agora: {len(missing_calls)}"
    )
    if not missing_calls:
        print("Nada a executar -- todas as chamadas planejadas já estão cobertas nesta pasta.")
        return

    rows_by_key = {(r["lesion_id"], r["image_id"]): r for r in rows}
    existing_records = _load_existing_call_log(output_dir)
    existing_diagnoses: dict[tuple[str, str, str], dict[str, str]] = {}
    diag_key_by_role = {vd.ROLE_ABCD: "diagnosis_abcd", vd.ROLE_MENZIES: "diagnosis_menzies", vd.ROLE_SPCL: "diagnosis_spcl"}
    for rec in existing_records:
        if rec.get("model_name") != model_name or rec.get("call_status") != vd.STATUS_OK:
            continue
        diag_key = diag_key_by_role.get(rec.get("role"))
        if diag_key is None or rec.get("raw_response_text") is None:
            continue
        key = (rec["lesion_id"], rec["image_id"], rec["condition"])
        existing_diagnoses.setdefault(key, {})[diag_key] = rec["raw_response_text"]

    log_path = output_dir / CALL_LOG_FILENAME
    accumulated_state: dict[tuple[str, str], dict[str, Any]] = {}
    image_cache: dict[tuple[str, str], Image.Image] = {}

    def _get_image(lesion_id: str, image_id: str) -> Image.Image:
        key = (lesion_id, image_id)
        if key not in image_cache:
            image_cache[key] = _load_condition_image(rows_by_key, lesion_id, image_id)
        return image_cache[key]

    def _init_state_if_needed(state_key: tuple[str, str], lesion_id: str, image_id: str, condition: str) -> None:
        if state_key in accumulated_state:
            return
        image = _get_image(lesion_id, image_id)
        base = vd.build_graph_state(image, f"{image_id}_{condition}").model_dump()
        base.update(existing_diagnoses.get((lesion_id, image_id, condition), {}))
        accumulated_state[state_key] = base

    n_done = 0
    with open(log_path, "a", encoding="utf-8") as log_file:
        for call in missing_calls:
            role, condition, lesion_id, image_id = call["role"], call["condition"], call["lesion_id"], call["image_id"]
            state_key = (lesion_id, condition)
            _init_state_if_needed(state_key, lesion_id, image_id, condition)
            state = vd.GraphState(**accumulated_state[state_key])

            if role == vd.ROLE_SUMMARY:
                record, state_update = vd.run_summary_role_call_official_decision_contract(
                    model_name, state, lesion_id, image_id, condition, timeout_s=args.timeout_s
                )
            else:
                record, state_update = vd.run_multiagent_role_call(
                    model_name, role, state, lesion_id, image_id, condition, timeout_s=args.timeout_s
                )
            for k, v in state_update.items():
                accumulated_state[state_key][k] = v

            _append_record(log_file, record)
            n_done += 1
            print(f"  [{n_done}/{len(missing_calls)}] {role}/{condition} lesion={lesion_id} status={record.call_status}")

    print(f"\nExecução concluída (ou interrompida) após {n_done}/{len(missing_calls)} chamadas desta invocação.")
    print(f"Log: {log_path}")

    final_plan, _rows = _build_plan(model_name, output_dir)
    final_plan_path = output_dir / "plan_report_after_execution.json"
    with open(final_plan_path, "w", encoding="utf-8") as f:
        json.dump(final_plan, f, ensure_ascii=False, indent=2, default=str)
    print(
        f"cobertura total após esta invocação: {final_plan['reuse']['n_already_covered_by_existing_output']}/"
        f"{final_plan['reuse']['n_planned']} (faltam {final_plan['reuse']['n_missing_must_run']})"
    )
    if final_plan["reuse"]["n_missing_must_run"] > 0:
        print("Ainda falta rodar parte desta execução -- reinvoque o MESMO comando para retomar.")


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.mode == "plan":
        _run_plan_mode(args)
    else:
        _run_execute_mode(args)


if __name__ == "__main__":
    main()
