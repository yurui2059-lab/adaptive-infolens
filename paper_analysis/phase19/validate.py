"""Validate Phase 19 outputs and test the causal ordering of history construction."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

OUT = Path(__file__).resolve().parent
script = importlib.util.spec_from_file_location("phase19_analysis",OUT/"run.py")
analysis = importlib.util.module_from_spec(script)
script.loader.exec_module(analysis)


def main():
    splits = json.loads((analysis.ROOT/"models/splits.json").read_text())
    for split in splits.values():
        parts = [set(v) for v in split["ids"].values()]
        assert sum(map(len,parts))==len(set.union(*parts))
    lock = json.loads((OUT/"model_settings_lock.json").read_text())
    assert lock["analysis_spec_sha256"]==hashlib.sha256((OUT/"run.py").read_bytes()+
                                                         (OUT/"design.json").read_bytes()).hexdigest()
    gate = pd.read_csv(OUT/"training_fold_gate_selection.csv")
    assert gate.fold.nunique()==3 and gate.loc[gate.chosen,"threshold"].unique().tolist()==[str(lock["threshold"])]
    assert gate.groupby("fold").readers.first().sum()==252
    ci = pd.read_csv(OUT/"personalization_ranking_ci.csv")
    assert len(ci)==156 and ci.valid_replicates.eq(10000).all()
    assert (ci.ci_high>=ci.ci_low).all() and np.isfinite(ci[["estimate","ci_low","ci_high"]]).all().all()
    overall = pd.read_csv(OUT/"personalization_model_comparison.csv")
    for row in ci.itertuples(index=False):
        block = overall.loc[overall.protocol.eq(row.protocol)].set_index("model")
        key = f"precision_{row.budget_pct}"
        if row.method == "cluster_micro":
            assert np.isclose(row.estimate,block.loc[row.model_b,key]-block.loc[row.model_a,key],atol=1e-14)
    cond = pd.read_csv(OUT/"reading_condition_analysis.csv")
    cold = pd.read_csv(OUT/"cold_start_analysis.csv")
    for tab,n in [(cond,4),(cold,5)]:
        totals = tab.groupby(["protocol","model"]).agg(rows=("rows","sum"),groups=("stratum","nunique"))
        expected = np.where((n==5)&(totals.index.get_level_values("protocol")=="crossed_test"),4,n)
        assert np.array_equal(totals.groups.to_numpy(),expected)
        assert totals.rows.equals(overall.set_index(["protocol","model"]).rows.sort_index())
    frozen = pd.read_csv(OUT/"phase18_reproduction.csv")
    assert len(frozen)==9 and ((frozen.observed-frozen.expected).abs()<frozen.absolute_tolerance).all()
    print("Three fold gate lock, 156 intervals, condition/history denominators and 9 Phase 18 controls verified.")
    for name in ("personalization_ranking_intervals","personalization_history"):
        with Image.open(OUT/(name+".png")) as im:
            assert abs(im.info["dpi"][0]-300)<.1
            print(name,im.size,im.info["dpi"])
        pdf = (OUT/(name+".pdf")).read_bytes()
        assert pdf.startswith(b"%PDF-") and b"/Subtype /Image" not in pdf
    data = analysis.read_data()
    named = splits["reader"]["ids"]
    train = data.loc[data.participant_id.isin(named["train"][:8])]
    reader = named["test"][0]
    source = data.loc[data.participant_id.eq(reader)].copy()
    boundary = sorted(source.trial_index.unique())[2]
    builder = analysis.FeatureBuilder(train)
    original = builder.transform(source)
    current = source.trial_index.eq(boundary)
    source.loc[current,"effort_ms"] += (source.loc[current,"word_length"].to_numpy()*15)
    source.loc[current,"conditional_ms"] *= 2
    perturbed = builder.transform(source)
    earlier_or_current = original.trial_index.le(boundary)
    cols = analysis.HISTORY + analysis.FIX + analysis.DWELL + analysis.SENS
    np.testing.assert_array_equal(original.loc[earlier_or_current,cols],perturbed.loc[earlier_or_current,cols])
    assert not np.array_equal(original.loc[~earlier_or_current,cols],perturbed.loc[~earlier_or_current,cols],equal_nan=True)
    print("Synthetic mutation in memory changed later history, with earlier and current features unchanged.")


if __name__=="__main__":
    main()
