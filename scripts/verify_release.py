#!/usr/bin/env python3
"""Verify archived aggregate tables and browser demo data without training or dependencies."""
from pathlib import Path
import argparse, csv, hashlib, json, math, re
ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"results"
SITE=ROOT/"site"

def records(name):
    with (RESULTS/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))

def one(rows, **keys):
    chosen=[r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
    assert len(chosen)==1, (keys,len(chosen))
    return chosen[0]

def embedded(filename,script_id):
    text=(SITE/filename).read_text(encoding="utf-8")
    match=re.search(r'<script id="'+re.escape(script_id)+r'" type="application/json">(.*?)</script>',text,re.S)
    assert match,script_id
    return json.loads(match.group(1))

def close(actual,expected,name,abs_tol=1e-8):
    assert math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=abs_tol),(name,actual,expected)

def top(rows, field, k):
    return {r["id"] for r in sorted(rows,key=lambda r:(-r[field],r["id"]))[:k]}

def write_csv(path, rows):
    if rows:
        with path.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n");w.writeheader();w.writerows(rows)

def check(out):
    dashboard=json.loads((SITE/"results.json").read_text(encoding="utf-8"))
    assert embedded("index.html","results-data")==dashboard, "HTML embedded metrics differ from results.json"
    reference=records("ranking_reference_levels.csv")
    intervals=records("paired_ranking_intervals.csv")
    history=records("personalization_model_comparison.csv")
    overlap=records("same_text_analysis.csv")
    p_ci=records("personalization_ranking_ci.csv")
    aggregate=[]
    for budget,models in dashboard["budget"].items():
        raw=models[0]
        for model in models:
            name=model["name"]
            row=one(reference,protocol="reader",model=name,budget_pct=budget)
            h=int(row["model_hits"]);n=int(row["highlights"])
            assert h==model["hits"] and n==model["n"] and 0<=h<=n
            precision=100*h/n
            close(precision,model["precision"],f"{budget} {name}")
            delta=0.0 if name=="Raw Surprisal" else precision-raw["precision"]
            if name!="Raw Surprisal":
                ci=one(intervals,protocol="reader",model_a="Raw Surprisal",model_b=name,budget_pct=budget,method="cluster_micro")
                for key,field in [("low","ci_low"),("high","ci_high"),("delta","estimate")]:
                    close(model[key],100*float(ci[field]),f"{budget} {name} {key}")
                close(delta,model["delta"],"paired difference")
            aggregate.append(dict(budget_pct=budget,model=name,hits=h,highlights=n,precision_pct=precision,delta_pp=delta,ci_low_pp=model.get("low",""),ci_high_pp=model.get("high","")))
    hist_rows=[]
    for model in dashboard["history"]:
        name=model["name"];r=one(history,protocol="reader_test",model=name,stratum_type="overall",stratum="all")
        o=one(overlap,protocol="reader_test",model=name)
        for key,field,scale in [("precision","precision_20",100),("mae","effort_mae_ms",1),("auc","roc_auc",1)]:
            close(model[key],float(r[field])*scale,f"{name} {key}")
        close(model["overlap"],float(o["mean_text_equal_top20_overlap"])*100,f"{name} overlap")
        if name in ("M5","M6","M7"):
            ci=one(p_ci,protocol="reader_test",model_a="M4",model_b=name,budget_pct=20,method="cluster_micro")
            for k,f in [("delta","estimate"),("low","ci_low"),("high","ci_high")]:close(model[k],100*float(ci[f]),f"{name} {k}")
        hist_rows.append(dict(model=name,precision_pct=model["precision"],mae_ms=model["mae"],auc=model["auc"],cross_reader_overlap_pct=model["overlap"],delta_pp=model.get("delta",""),ci_low_pp=model.get("low",""),ci_high_pp=model.get("high","")))
    h=next(r for r in dashboard["history"] if r["name"]=="M4")
    c=next(r for r in dashboard["history"] if r["name"]=="M2_context")
    hist=one(records("history_ranking_analysis.csv"),analysis="matched_trials",history_bin="all",model="Two-stage M4")
    close(h["mae"],hist["mae_ms"],"history MAE")
    close(h["precision"],100*float(hist["precision_20"]),"history precision")
    var=one(records("diagnostic_variance.csv"),component="M4_minus_context_ms")
    components=[float(var[k]) for k in ("between_reader","between_trial_within_reader","within_trial")]
    close(sum(components),var["total_variance"],"variance sum",abs_tol=.001)
    cases=embedded("demo.html","case-data")
    assert len(cases)==4 and sum(len(x["readers"]) for x in cases)==10
    demo_rows=[]
    for ci,case in enumerate(cases,1):
        assert set(case)=={"name","readers"}
        word_sequence=None
        for ri,reader in enumerate(case["readers"],1):
            assert set(reader)=={"name","rows"} and re.fullmatch(r"读者 \d+",reader["name"])
            rows=reader["rows"]
            assert rows and len({r["id"] for r in rows})==len(rows)
            words=[(r["id"],r["word"]) for r in rows]
            if word_sequence is None: word_sequence=words
            else: assert words==word_sequence,(ci,ri)
            for r in rows:
                assert set(r)=={"id","word","bits","observed","probability","conditional","predicted"}
                assert isinstance(r["word"],str) and all(math.isfinite(r[k]) for k in ("bits","observed","probability","conditional","predicted"))
                assert 0<=r["probability"]<=1 and r["observed"]>=0 and r["conditional"]>=0 and r["predicted"]>=0
                close(r["predicted"],r["probability"]*r["conditional"],"product",abs_tol=1e-5)
            for b in (10,20,30):
                k=math.ceil(len(rows)*b/100)
                truthful=top(rows,"observed",k)
                baseline=top(rows,"bits",k);candidate=top(rows,"predicted",k)
                demo_rows.append(dict(case=ci,reader=ri,budget_pct=b,word_areas=len(rows),highlights=k,raw_hits=len(truthful&baseline),two_stage_hits=len(truthful&candidate),raw_precision_pct=100*len(truthful&baseline)/k,two_stage_precision_pct=100*len(truthful&candidate)/k))
    assert len(demo_rows)==30
    # Allowlisted archived data. Hash before verifying to detect any unintended modifications.
    manifest=json.loads((ROOT/"docs/FROZEN_ARTIFACTS.json").read_text(encoding="utf-8"))
    for rel,digest in manifest.items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==digest, f"frozen artifact changed: {rel}"
    report={"status":"PASS","aggregate_rows_checked":len(aggregate),"history_models_checked":len(hist_rows),"demo_reader_budget_combinations":len(demo_rows),"frozen_sha256_checked":len(manifest),"history_mae_delta_ms":h["mae"]-c["mae"],"history_precision_delta_pp":h["precision"]-c["precision"],"same_trial_overlap_pct":100*float(hist["mean_top20_overlap_vs_context"]),"between_reader_variance_pct":100*components[0]/float(var["total_variance"]),"within_trial_variance_pct":100*components[2]/float(var["total_variance"]),"scope":"Archived aggregate tables and precomputed demo only; no raw-data fit or new causal validation."}
    if out:
        out.mkdir(parents=True,exist_ok=True)
        write_csv(out/"budget_verification.csv",aggregate)
        write_csv(out/"history_verification.csv",hist_rows)
        write_csv(out/"demo_verification.csv",demo_rows)
        (out/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,help="optional directory for exported verification tables")
    check(p.parse_args().out)
