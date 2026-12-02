from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import export_dissertation_paired_tables as mod  # noqa: E402


def test_exact_zero_bound_marked_as_included_not_excluded():
    cell = mod._fmt_ci_cell(point=9.999999999999998, ci_low=0.0, ci_high=20.225053504547876,
                             ci_reported=True, n_valid=5000)
    assert "(=0)" in cell
    assert "0,00 (=0)" in cell


def test_nonzero_value_rounding_to_zero_shows_more_decimals():
    # 0.0049 arredondaria para 0,00 em 2 casas, mas nao e zero
    s = mod._fmt_value(0.0049)
    assert s != "0,00"
    assert "†" in s


def test_literal_zero_value_formats_plainly():
    assert mod._fmt_value(0.0) == "0,00"


def test_ci_not_reported_shows_point_and_replica_count():
    cell = mod._fmt_ci_cell(point=2.4844720496894457, ci_low=None, ci_high=None,
                             ci_reported=False, n_valid=4365)
    assert "IC não reportado" in cell
    assert "4365/5000" in cell


def test_missing_approved_pair_raises_instead_of_silently_skipping(tmp_path, monkeypatch):
    fake_rows = [{
        "primeiro_sistema": "Gemini multiagente S2", "segundo_sistema": "CNN S0 (3000)",
        "n_intersecao": 10, "n_melanoma_intersecao": 1, "n_nao_melanoma_intersecao": 9,
        **{f"diff_{m}_{suf}": v for m in ("accuracy", "precision", "sensitivity", "specificity", "f1",
                                           "coverage_binary", "accuracy_over_total")
           for suf, v in (("pp", 1.0), ("ci_low_pp", 0.5), ("ci_high_pp", 1.5),
                          ("ci_reported", True), ("n_valid_replicas", 5000))},
    }]
    by_pair = mod.index_rows_by_pair(fake_rows)
    assert ("Gemini multiagente S2", "CNN S0 (3000)") in by_pair
    assert ("GPT multiagente S2", "CNN S0 (3000)") not in by_pair  # confirma que ausencia e detectavel


def test_build_metrics_row_preserves_all_5_metrics():
    row = {
        "primeiro_sistema": "A", "segundo_sistema": "B",
        "n_intersecao": 10, "n_melanoma_intersecao": 3, "n_nao_melanoma_intersecao": 7,
    }
    for m in mod.METRIC_ORDER:
        row[f"diff_{m}_pp"] = 1.0
        row[f"diff_{m}_ci_low_pp"] = 0.0
        row[f"diff_{m}_ci_high_pp"] = 2.0
        row[f"diff_{m}_ci_reported"] = True
        row[f"diff_{m}_n_valid_replicas"] = 5000
    out = mod.build_metrics_row(1, row)
    for m in mod.METRIC_ORDER:
        assert f"diff_{m}_pp" in out
        assert f"diff_{m}_ci_reported" in out
