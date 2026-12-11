"""Read-only evaluation of frozen Phase 18 inputs. No estimator is fitted."""
import json
import platform
import sys
import time
from pathlib import Path
from importlib.metadata import version

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from train_models import DATA, LANG, SEED, features, select
from evaluate_models import predict, precision

BUDGETS = (10, 20, 30)
REPS = 10000
IDS = ["participant_id", "trial_index"]
PAIRS = [
    ("Raw Surprisal", "Direct M2"),
    ("Raw Surprisal", "Two-stage M3"),
    ("Direct M2", "Two-stage M2"),
    ("Direct M3", "Two-stage M3"),
    ("Two-stage M2", "Two-stage M4"),
]
BUCKETS = ["0", "1–4", "5–9", "10–19", "20+"]
HMODELS = ["Two-stage M2", "Two-stage M2_context", "Two-stage M4"]


def model(name):
    return joblib.load(ROOT / "models" / (name + ".joblib"))


def draw_counts(n, seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1 / n), size=REPS)


def interval(a, b):
    return dict(ci_low=np.quantile(a, .025), ci_high=np.quantile(a, .975),
                valid_replicates=len(a), estimate=b, seed=SEED, requested_replicates=REPS)


def clustered(trial, numerator, denominator, protocol, crossed=False):
    vals = trial.assign(num=numerator, den=denominator)
    group = "participant_id" if protocol == "reader" else "article_key"
    sums = vals.groupby(group, observed=True)[["num", "den"]].sum()
    counts = draw_counts(len(sums))
    num, den = sums.num.to_numpy(), sums.den.to_numpy()
    out = [("cluster_micro", counts @ num / (counts @ den), num.sum()/den.sum()),
           ("cluster_macro", counts @ (num / den) / len(sums), (num/den).mean())]
    if crossed:
        cells = vals.groupby(["participant_id", "article_key"], observed=True)[["num","den"]].sum()
        nmat = cells.num.unstack(fill_value=0).to_numpy()
        dmat = cells.den.unstack(fill_value=0).to_numpy()
        rw = draw_counts(nmat.shape[0])
        aw = draw_counts(nmat.shape[1], SEED + 1)
        n = np.einsum("bi,ij,bj->b", rw, nmat, aw, optimize=True)
        d = np.einsum("bi,ij,bj->b", rw, dmat, aw, optimize=True)
        out.append(("crossed_reader_article_micro", n[d>0] / d[d>0], num.sum()/den.sum()))
    return [(method, {**interval(draws, point),
                      "secondary_cluster_unit":"article_key" if method.startswith("crossed") else None,
                      "secondary_cluster_count":nmat.shape[1] if method.startswith("crossed") else None,
                      "secondary_seed":SEED+1 if method.startswith("crossed") else None})
            for method, draws, point in out]


def ranks(scores, group, ia, starts):
    order = np.lexsort((ia, -scores, group))
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(len(order)) - starts[group[order]] + 1
    return rank, order


def ranking_data(frame, predictions):
    trial = frame.drop_duplicates(IDS)[IDS+["article_key", "paragraph_id", "prior_trials"]].reset_index(drop=True)
    codes = frame.groupby(IDS, sort=False, observed=True).ngroup().to_numpy()
    size = np.bincount(codes)
    starts = np.r_[0, np.cumsum(size)[:-1]]
    ia, y = frame.IA_ID.to_numpy(), frame.effort_ms.to_numpy()
    truth, order = ranks(y, codes, ia, starts)
    pred_rank = {name: ranks(p, codes, ia, starts)[0] for name, p in predictions.items()}
    trial["words"] = size
    audit = []
    for budget in BUDGETS:
        k = np.ceil(size * (budget/100)).astype(int)
        relevant = truth <= k[codes]
        boundary = y[order[starts + k - 1]]
        on_boundary = y == boundary[codes]
        tie_n = np.bincount(codes, weights=on_boundary).astype(int)
        slots = np.bincount(codes, weights=on_boundary & relevant).astype(int)
        split_tie = slots < tie_n
        audit.append(pd.DataFrame({"budget_pct":budget,"words":size,"K":k,
            "boundary_ms":boundary,"boundary_tie_words":tie_n,"boundary_slots":slots,
            "crosses_boundary":split_tie,"zero_boundary":boundary==0}))
        trial[f"K{budget}"] = k
        for name, rank in pred_rank.items():
            selected = rank <= k[codes]
            trial[f"{name}:{budget}"] = np.bincount(codes, weights=relevant & selected)
            # Expected hits if the true boundary tie is resolved uniformly.
            fractional = np.where(on_boundary, (slots / tie_n)[codes], relevant)
            trial[f"{name}:fractional:{budget}"] = np.bincount(codes, weights=selected*fractional)
    return trial, codes, pred_rank, pd.concat(audit, ignore_index=True)


def training_cost(protocol, train, artifacts, summary):
    rows = []
    classification, conditional = select(train,"classification"), select(train,"conditional")
    for suffix in ("M2","M3"):
        reg, cls, cond = [artifacts[f"{prefix} {suffix}"] for prefix in ("direct","cls","cond")]
        c = classification if suffix == "M2" else classification.sample(n=cls["train_rows"], random_state=SEED)
        r = conditional if suffix == "M2" else conditional.sample(n=cond["train_rows"], random_state=SEED)
        assert reg["train_rows"] == cls["train_rows"] == len(c) and cond["train_rows"] == len(r)
        if suffix == "M3":
            assert reg["columns"] == cls["columns"] == cond["columns"] == LANG
            for key in ("n_estimators","max_depth","min_samples_leaf","n_jobs","random_state"):
                assert len({m["pipeline"].steps[-1][1].get_params()[key] for m in (reg,cls,cond)}) == 1
        for architecture in ("Direct","Two-stage"):
            name = f"{architecture} {suffix}"
            prior = summary.loc[protocol,name].to_dict()
            two = architecture == "Two-stage"
            actual = dict(all_candidate_train_rows=len(c),fixated_among_candidate_train=int(c.first_pass_fixation.sum()),
                conditional_train_rows=len(r) if two else 0,
                unique_train_rows=len(c.index.union(r.index)) if two else len(c),
                fit_row_exposures=len(c)+len(r) if two else len(c),
                trees=sum(getattr(a["pipeline"].steps[-1][1],"n_estimators",0)
                          for a in ([cls,cond] if two else [reg])))
            assert all(prior[k] == v for k,v in actual.items())
            rows.append(dict(protocol=protocol, model=name, **prior,
                condition_overlap_rows=len(c.index.intersection(r.index)) if two else 0,
                extra_condition_rows=len(r.index.difference(c.index)) if two else 0, seed=SEED,
                timing_source="reports/supplementary_model_comparison.csv"))
    return rows


def history(frame, trial, codes, pred_rank, predictions):
    y = frame.effort_ms.to_numpy()
    details, identities = [], []
    frame = frame.assign(_row=np.arange(len(frame)))
    labels = pd.read_parquet(DATA, columns=IDS+["IA_ID","IA_LABEL","difficulty_level"])
    aligned = frame[IDS+["IA_ID"]].merge(labels,on=IDS+["IA_ID"],how="left",validate="one_to_one",sort=False)
    assert len(aligned) == len(frame) and aligned[IDS+["IA_ID"]].equals(frame[IDS+["IA_ID"]].reset_index(drop=True))
    assert aligned.IA_LABEL.notna().all() and aligned.difficulty_level.notna().all()
    for code, block in frame.groupby(codes, sort=True):
        indices = block.sort_values("IA_ID")._row.to_numpy()
        observed = y[indices]
        truth_rank = rankdata(observed)
        context = predictions[HMODELS[1]][indices]
        context_ranks = rankdata(context)
        identity = tuple(zip(block.sort_values("IA_ID").IA_ID, aligned.IA_LABEL.iloc[indices]))
        identities.append((code, int(trial.loc[code,"article_key"]), int(trial.loc[code,"paragraph_id"]),
                           str(aligned.difficulty_level.iloc[indices[0]]), identity, indices))
        for name in HMODELS:
            p = predictions[name][indices]
            r = rankdata(p)
            rho = np.corrcoef(r,truth_rank)[0,1] if np.ptp(r) and np.ptp(truth_rank) else np.nan
            rho_context = np.corrcoef(r,context_ranks)[0,1] if np.ptp(r) and np.ptp(context_ranks) else np.nan
            delta = p - context
            k = trial.loc[code,"K20"]
            overlap = ((pred_rank[name][indices]<=k)&(pred_rank[HMODELS[1]][indices]<=k)).mean() * len(indices)/k
            details.append(dict(code=code,model=name,absolute_error_sum=np.abs(p-observed).sum(dtype=np.float64),
                spearman=rho, spearman_vs_context=rho_context, top20_overlap_vs_context=overlap,
                mean_prediction_ms=p.mean(), prediction_sd_ms=p.std(), mean_abs_delta_vs_context_ms=np.abs(delta).mean(),
                mean_delta_vs_context_ms=delta.mean(), delta_sd_vs_context_ms=delta.std()))
    detail = pd.DataFrame(details).merge(trial.reset_index(names="code"),on="code",validate="many_to_one")
    detail["history_bin"] = pd.cut(detail.prior_trials,[-1,0,4,9,19,np.inf],labels=BUCKETS)
    output = []
    for bucket in ["all", *BUCKETS]:
        for name,g in detail.loc[detail.history_bin.eq(bucket) if bucket!="all" else np.ones(len(detail),bool)].groupby("model"):
            output.append(dict(analysis="matched_trials",history_bin=bucket,model=name, rows=g.words.sum(),
                trials=len(g),readers=g.participant_id.nunique(),articles=g.article_key.nunique(),
                mae_ms=g.absolute_error_sum.sum()/g.words.sum(),
                mean_trial_spearman=g.spearman.mean(), defined_spearman_trials=g.spearman.count(),
                mean_spearman_vs_context=g.spearman_vs_context.mean(),
                mean_top20_overlap_vs_context=g.top20_overlap_vs_context.mean(),
                mean_prediction_ms=g.mean_prediction_ms.mean(),mean_prediction_sd_ms=g.prediction_sd_ms.mean(),
                mean_abs_delta_vs_context_ms=g.mean_abs_delta_vs_context_ms.mean(),
                mean_abs_trial_mean_delta_vs_context_ms=g.mean_delta_vs_context_ms.abs().mean(),
                mean_within_trial_delta_sd_vs_context_ms=g.delta_sd_vs_context_ms.mean(),
                **{f"precision_{b}":g[f"{name}:{b}"].sum()/g[f"K{b}"].sum() for b in BUDGETS},
                **{f"highlights_{b}":g[f"K{b}"].sum() for b in BUDGETS}))
        t = trial.loc[detail.loc[detail.model.eq(HMODELS[0]) &
                                  (detail.history_bin.eq(bucket) if bucket!="all" else True), "code"]]
        subset = detail.loc[detail.code.isin(t.index)].pivot(index="code",columns="model",
                                                         values=["absolute_error_sum","spearman"])
        for a,b in [(HMODELS[0],HMODELS[1]),(HMODELS[1],HMODELS[2])]:
            for metric,key in [("mae","absolute_error_sum"),("mean_trial_spearman","spearman")]:
                delta = (subset[key][b]-subset[key][a]).dropna()
                paired = t.loc[delta.index]
                denominator = paired.words if metric=="mae" else np.ones(len(paired),dtype=int)
                _, result = clustered(paired,delta,denominator,"reader")[0]
                output.append(dict(analysis="paired_history_secondary",history_bin=bucket,
                    model=b,reference=a,metric=metric,rows=paired.words.sum(),trials=len(paired),
                    readers=paired.participant_id.nunique(),articles=paired.article_key.nunique(),
                    method="cluster_micro",contrast="B_minus_A",**result))
    # One earliest trial per reader within each exactly matching candidate text.
    text_groups = {}
    order = sorted(identities,key=lambda row: trial.loc[row[0],"trial_index"])
    for code, article, paragraph, difficulty, identity, indices in order:
        text_groups.setdefault((article,paragraph,difficulty,identity),{}).setdefault(trial.loc[code,"participant_id"], indices)
    for name in HMODELS:
        groups, total_pairs, defined_pairs, total_trials, total_words = [],0,0,0,0
        readers, articles = set(),set()
        for key, group in text_groups.items():
            if len(group)<2:
                continue
            idx = np.stack(list(group.values()))
            a,b = np.triu_indices(len(idx),1)
            ranked = rankdata(predictions[name][idx],axis=1)
            centered = ranked - ranked.mean(axis=1,keepdims=True)
            norms = np.linalg.norm(centered,axis=1)
            valid = (norms[a]>0)&(norms[b]>0)
            normalized = np.divide(centered,norms[:,None],out=np.zeros_like(centered),where=norms[:,None]>0)
            rho = (normalized[a[valid]]*normalized[b[valid]]).sum(axis=1)
            k = int(np.ceil(idx.shape[1]*.20))
            selected = pred_rank[name][idx]<=k
            overlap = (selected[a]&selected[b]).sum(axis=1)/k
            same_order = (pred_rank[name][idx][a]==pred_rank[name][idx][b]).all(axis=1)
            groups.append((np.mean(rho) if len(rho) else np.nan, overlap.mean(), same_order.mean()))
            total_pairs += len(a)
            defined_pairs += len(rho)
            total_trials += len(idx)
            total_words += idx.size
            readers.update(group)
            articles.add(key[0])
        g = np.asarray(groups)
        output.append(dict(analysis="same_exact_text_cross_reader",history_bin="all",model=name,
            rows=total_words,trials=total_trials,readers=len(readers),articles=len(articles),text_groups=len(groups),
            reader_pairs=total_pairs,defined_pair_spearman=defined_pairs,
            mean_pair_spearman_text_equal=np.nanmean(g[:,0]),mean_pair_top20_overlap_text_equal=g[:,1].mean(),
            identical_order_pair_fraction_text_equal=g[:,2].mean()))
    return output


def plot_outputs(ranking, hist):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "pdf.fonttype":42,"savefig.facecolor":"white"})
    r = ranking.query("budget_pct == 20 and method == 'cluster_micro'").copy()
    fig, ax = plt.subplots(figsize=(8.6,4.1), layout="constrained")
    for j,(protocol,color) in enumerate([("reader","#2369a1"),("article","#a24a27")]):
        d = r.loc[r.protocol.eq(protocol)]
        y = [PAIRS.index((a,b))+(j-.5)*.23 for a,b in zip(d.model_a,d.model_b)]
        ax.hlines(y,d.ci_low*100,d.ci_high*100,color=color)
        ax.scatter(d.estimate*100,y,color=color,label=f"Held-out {protocol}s")
    ax.axvline(0,color="#5a6570",lw=.8,ls="--")
    ax.set(yticks=range(len(PAIRS)),yticklabels=[f"{b} − {a}" for a,b in PAIRS],
           xlabel="Paired Precision@K difference (percentage points)",title="20% highlight budget · 95% cluster bootstrap intervals")
    ax.invert_yaxis()
    ax.legend(frameon=False,loc="lower right")
    save(fig,"ranking_ci_plot")
    fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    data = hist.query("analysis == 'matched_trials' and history_bin != 'all'")
    for name,col in zip(HMODELS,["#738292","#2369a1","#208269"]):
        d = data.loc[data.model.eq(name)].set_index("history_bin").reindex(BUCKETS)
        for ax,key,label in zip(axes,["mae_ms","precision_20","mean_trial_spearman"],
                              ["Overall MAE (ms)","Precision@K (20%)","Mean within-trial Spearman"]):
            ax.plot(BUCKETS,d[key],marker="o",color=col,label=name.removeprefix("Two-stage "))
            ax.set(xlabel="Completed prior trials",ylabel=label)
            ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False)
    fig.suptitle("Matched held-out reader trials by history length")
    save(fig,"history_ranking_plot")


def save(fig, name):
    fig.savefig(OUT/(name+".png"),dpi=300)
    fig.savefig(OUT/(name+".pdf"))
    plt.close(fig)


def main():
    data = features()
    splits = json.loads((ROOT/"models/splits.json").read_text())
    original = pd.read_csv(ROOT/"reports/ranking_metrics.csv").set_index(["protocol","model"])
    supplement = pd.read_csv(ROOT/"reports/supplementary_model_comparison.csv").set_index(["protocol","model"])
    ranking, arch, hrows, checks, refs, ties, costs, article_rows, timing, scope = ([] for _ in range(10))
    aliases = {"Raw Surprisal":"raw_surprisal","Direct M2":"direct_M2",
               **{f"Two-stage M{n}":f"two_stage_M{n}" for n in (1,2,3,4)}}
    for protocol, split in splits.items():
        print(f"Predicting frozen {protocol} split",flush=True)
        group = split["group"]
        assert len(set(sum(split["ids"].values(),[]))) == sum(map(len,split["ids"].values()))
        train = data.loc[data[group].isin(split["ids"]["train"])]
        frame = select(data.loc[data[group].isin(split["ids"]["test"])],"effort")
        assert not frame.duplicated(IDS+["IA_ID"]).any()
        assert frame.groupby(IDS).article_key.nunique().eq(1).all()
        assert (frame.effort_ms.eq(0) == ~frame.first_pass_fixation.astype(bool)).all()
        assert frame.loc[frame.first_pass_fixation.astype(bool),"effort_ms"].equals(
            frame.loc[frame.first_pass_fixation.astype(bool),"conditional_ms"])
        scope.append(dict(protocol=protocol, rows=len(frame), trials=len(frame.drop_duplicates(IDS)),
            readers=frame.participant_id.nunique(), articles=frame.article_key.nunique(), zero_rows=int(frame.effort_ms.eq(0).sum())))
        artifacts, predictions = {}, {"Raw Surprisal":frame.gpt2_surprisal.to_numpy()}
        for suffix in ["M1","M2","M3"] + (["M2_context","M4"] if protocol=="reader" else []):
            c = artifacts["cls "+suffix] = model(f"{protocol}_classification_{suffix}")
            r = artifacts["cond "+suffix] = model(f"{protocol}_conditional_{suffix}")
            start = time.perf_counter()
            predictions["Two-stage "+suffix] = predict(c,frame,True)*predict(r,frame)
            timing.append(dict(protocol=protocol,model="Two-stage "+suffix,predict_seconds=time.perf_counter()-start,rows=len(frame)))
        for suffix,path in [("M2",f"{protocol}_effort_M2"),("M3",f"phase10_{protocol}_direct_M3")]:
            m = artifacts["direct "+suffix] = model(path)
            start = time.perf_counter()
            predictions["Direct "+suffix] = predict(m,frame)
            timing.append(dict(protocol=protocol,model="Direct "+suffix,predict_seconds=time.perf_counter()-start,rows=len(frame)))
        assert all(np.isfinite(p).all() for p in predictions.values())
        costs.extend(training_cost(protocol,train,artifacts,supplement))
        trial,codes,pranks,tie = ranking_data(frame,predictions)
        for budget, g in tie.groupby("budget_pct"):
            ties.append(dict(protocol=protocol,budget_pct=budget,trials=len(g),words=g.words.sum(),
                highlights=g.K.sum(), boundary_ties=int(g.crosses_boundary.sum()),zero_boundaries=int(g.zero_boundary.sum()),
                zero_boundary_ties=int((g.zero_boundary&g.crosses_boundary).sum()),
                boundary_tied_words=g.loc[g.crosses_boundary,"boundary_tie_words"].sum(),
                ambiguously_assigned_slots=g.loc[g.crosses_boundary,"boundary_slots"].sum()))
            k = trial[f"K{budget}"]
            random = k/trial.words
            random_micro = (k*random).sum()/k.sum()
            temp = trial.assign(hit=k*random)
            by = temp.groupby(group)[["hit",f"K{budget}"]].sum()
            random_macro = (by.hit/by[f"K{budget}"]).mean()
            for name in predictions:
                refs.append(dict(protocol=protocol,model=name,budget_pct=budget,highlights=k.sum(),
                    model_hits=int(trial[f"{name}:{budget}"].sum()),
                    random_micro=random_micro,random_cluster_macro=random_macro,
                    fractional_truth_precision=trial[f"{name}:fractional:{budget}"].sum()/k.sum()))
        for name,p in predictions.items():
            legacy = precision(frame,p)
            for b in BUDGETS:
                col = f"precision_at_{b}pct"
                measured = trial[f"{name}:{b}"].sum()/trial[f"K{b}"].sum()
                assert np.isclose(measured,legacy[col],rtol=0,atol=1e-14)
                for src,tab,key in [("ranking_metrics",original,aliases.get(name)),
                                    ("supplementary_model_comparison",supplement,name)]:
                    if (protocol,key) in tab.index:
                        expected = tab.loc[(protocol,key),col]
                        assert np.isclose(measured,expected,rtol=0,atol=1e-14)
                        checks.append(dict(protocol=protocol,model=name,metric=col,source=src,actual=measured,expected=expected))
            if (protocol,name) in supplement.index:
                actual = np.abs(frame.effort_ms.to_numpy()-p).mean()
                expected = supplement.loc[(protocol,name),"mae_ms"]
                assert np.isclose(actual,expected,rtol=0,atol=1e-10)
                checks.append(dict(protocol=protocol,model=name,metric="mae_ms",source="supplementary_model_comparison",actual=actual,expected=expected))
        for a,b in PAIRS:
            if a not in predictions or b not in predictions:
                continue
            meta = dict(**scope[-1],model_a=a,model_b=b,contrast="B_minus_A",
                        cluster_unit=group,cluster_count=trial[group].nunique())
            same_arch_pair = a.startswith("Direct") and a[-2:]==b[-2:]
            for n in BUDGETS:
                k = trial[f"K{n}"]
                delta = trial[f"{b}:{n}"]-trial[f"{a}:{n}"]
                basic = dict(**meta,budget_pct=n,highlights=int(k.sum()),metric="precision_at_k",unit="proportion",
                             analysis_role="primary_budget" if n==20 else "budget_sensitivity")
                for method, results in clustered(trial,delta,k,protocol,crossed=(protocol=="reader" and n==20)):
                    row = dict(**basic,method=method,**results)
                    ranking.append(row)
                    if same_arch_pair:
                        arch.append(row)
                if protocol=="article":
                    for key,indices in trial.groupby("article_key").indices.items():
                        article_rows.append(dict(**basic,article_key=key,rows_article=trial.words.iloc[indices].sum(),
                            trials_article=len(indices), readers_article=trial.participant_id.iloc[indices].nunique(),
                            article_highlights=k.iloc[indices].sum(),estimate=delta.iloc[indices].sum()/k.iloc[indices].sum()))
            if same_arch_pair:
                y = frame.effort_ms.to_numpy()
                delta = np.abs(y-predictions[b])-np.abs(y-predictions[a])
                trial_diff = np.bincount(codes,weights=delta)
                for method, result in clustered(trial,trial_diff,trial.words,protocol,crossed=(protocol=="reader")):
                    arch.append(dict(**meta,metric="mae",unit="ms",method=method,**result))
                if protocol=="article":
                    for key,indices in trial.groupby("article_key").indices.items():
                        rows_article = trial.words.iloc[indices].sum()
                        article_rows.append(dict(**meta,metric="mae",unit="ms",article_key=key,rows_article=rows_article,
                            trials_article=len(indices),readers_article=trial.participant_id.iloc[indices].nunique(),
                            estimate=trial_diff[indices].sum()/rows_article))
        if protocol=="reader":
            hrows.extend(history(frame,trial,codes,pranks,predictions))
            # Isolate the incremental comparison to the context-matched model.
            for bucket, t in [("all",trial), *list(trial.groupby(pd.cut(trial.prior_trials,
                            [-1,0,4,9,19,np.inf],labels=BUCKETS),observed=True))]:
                for a,b in [(HMODELS[0],HMODELS[1]),(HMODELS[1],HMODELS[2])]:
                    for n in BUDGETS:
                        for method,result in clustered(t,t[f"{b}:{n}"]-t[f"{a}:{n}"],t[f"K{n}"],"reader"):
                            if method=="cluster_micro":
                                hrows.append(dict(analysis="paired_history_precision",history_bin=str(bucket),
                                    model=b,reference=a,metric="precision_at_k",budget_pct=n,rows=t.words.sum(),
                                    trials=len(t),readers=t.participant_id.nunique(),articles=t.article_key.nunique(),
                                    highlights=t[f"K{n}"].sum(),method=method,contrast="B_minus_A",**result))
    tables = dict(paired_ranking_intervals=ranking,architecture_comparison_intervals=arch,architecture_training_costs=costs,
                  history_ranking_analysis=hrows,legacy_metric_checks=checks,ranking_reference_levels=refs,
                  topk_boundary_audit=ties,article_level_contrasts=article_rows,new_inference_timings=timing,sample_scope=scope)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(OUT/(name+".csv"),index=False)
    plot_outputs(pd.DataFrame(ranking),pd.DataFrame(hrows))
    environment = dict(python=sys.version,platform=platform.platform(),
        packages={name:version(name) for name in ["numpy","pandas","scipy","scikit-learn","pyarrow","matplotlib","joblib"]})
    (OUT/"environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    print(f"Validated {len(checks)} legacy metric cells.",flush=True)


if __name__ == "__main__":
    main()
