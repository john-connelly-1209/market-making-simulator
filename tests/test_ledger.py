from __future__ import annotations

from mms.ledger import FIELDS, append_trial, read_trials


def test_append_only(tmp_path, cfg):
    p = tmp_path / "trials.csv"
    for i in range(3):
        append_trial(p, cfg=cfg, product="X", params={"strategy": "S0", "fill_model": "queue", "latency_ms": 100, "a": i},
                     fee_scenario="zero", split="train", dates=["2026-01-01"], summary={"total_pnl": float(i), "n_fills": 5})
    t = read_trials(p)
    assert list(t.columns) == FIELDS
    assert len(t) == 3 and list(t.total_pnl) == [0.0, 1.0, 2.0]
    assert t.config_hash.nunique() == 1 and t.git_commit.notna().all()
