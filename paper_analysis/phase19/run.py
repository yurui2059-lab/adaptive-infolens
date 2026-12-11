"""Phase 19: fold-local features, past-only histories, frozen holdout evaluation."""
import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(OUT.parent/"phase18"))
from train_models import COLUMNS, CONTEXT, DATA, HISTORY, LANG, SEED
from evaluate_models import predict
from run import ranking_data, clustered, IDS, BUDGETS, BUCKETS

DESIGN = json.loads((OUT/"design.json").read_text())
LEX = ["word_length","wordfreq_frequency","gpt2_surprisal"]
BASE = LANG+CONTEXT
M4 = BASE+HISTORY
FIX = ["fix_x_"+x for x in LEX]
DWELL = ["dwell_x_"+x for x in LEX]
SENS = ["sensitivity_x_"+x for x in LEX]
SPECS = {"M2":LANG, "M2_context":BASE, "M4":M4, "M5_fix":M4+FIX, "M5_dwell":M4+DWELL,
         "M5":M4+FIX+DWELL,"M6_without_M5":M4+SENS,"M6":M4+FIX+DWELL+SENS}
TARGET = ["first_pass_fixation","conditional_ms","effort_ms"]
COST = []


def read_data():
    columns = list(dict.fromkeys([*COLUMNS,"IA_LABEL","difficulty_level"]))
    f = pd.read_parquet(DATA,columns=columns)
    f["article_key"] = f.article_batch.astype("int32")*100+f.article_id
    assert f[TARGET[0]].notna().all() and f[TARGET[2]].notna().all()
    assert not f.duplicated(IDS+["IA_ID"]).any()
    assert f.groupby(IDS,observed=True).article_key.nunique().eq(1).all()
    return f


def trial_codes(f):
    return f.groupby(IDS,sort=False,observed=True).ngroup().to_numpy()


def sum_by(code, values):
    return np.bincount(code,weights=values)


def lagged(values, readers):
    # Shift cumulative totals within reader. No subtraction involving current outcomes.
    table = pd.DataFrame(values)
    sums = table.groupby(readers,sort=False).cumsum()
    return sums.groupby(readers,sort=False).shift(fill_value=0).to_numpy()


class FeatureBuilder:
    def __init__(self, train):
        ordered = train.sort_values(IDS)
        code = trial_codes(ordered)
        cols = ordered[LEX].to_numpy(dtype=np.float64)
        self.lex_median = np.nanmedian(cols,axis=0)
        cols = np.where(np.isfinite(cols),cols,self.lex_median)
        self.lex_center = cols.mean(axis=0)
        self.lex_scale = cols.std(axis=0)
        z = (cols-self.lex_center)/self.lex_scale
        y = ordered.effort_ms.to_numpy(dtype=np.float64)
        self.trials, gram, moment, _ = self.sufficient(ordered,code,z,y)
        self.g_total = gram.sum(axis=0)
        self.h_total = moment.sum(axis=0)
        self.pop = self.solve(self.g_total,self.h_total)
        readers = self.trials.participant_id.to_numpy()
        self.pop_loo = {}
        for reader,ix in self.trials.groupby("participant_id",observed=True).indices.items():
            self.pop_loo[reader] = self.solve(self.g_total-gram[ix].sum(axis=0),
                                              self.h_total-moment[ix].sum(axis=0))
        h = self.history(ordered,code,self.trials)
        self.history_center = np.nanmedian(h[code,1:3],axis=0)
        self.history_scale = np.nanstd(h[code,1:3],axis=0)
        assert len(readers) == len(gram) and np.all(self.history_scale > 0)

    @staticmethod
    def solve(g,h):
        return np.linalg.solve(g+DESIGN["M6_prior_penalty"]*np.eye(3), h[...,None])[...,0]

    @staticmethod
    def sufficient(frame,code,z,y):
        trials = frame.drop_duplicates(IDS)[IDS].reset_index(drop=True)
        n = np.bincount(code)
        x = z-np.column_stack([sum_by(code,col)/n for col in z.T])[code]
        centered = y-(sum_by(code,y)/n)[code]
        gram = np.stack([sum_by(code,x[:,j]*x[:,k]) for j in range(3) for k in range(3)],axis=1).reshape(-1,3,3)
        moment = np.column_stack([sum_by(code,x[:,j]*centered) for j in range(3)])
        return trials,gram,moment,n

    @staticmethod
    def history(frame,code,trials):
        readers = trials.participant_id.to_numpy()
        d = frame.conditional_ms.to_numpy(dtype=np.float64)
        count = np.bincount(code)
        fix = sum_by(code,frame.first_pass_fixation)
        total = sum_by(code,np.nan_to_num(d))
        valid = sum_by(code,np.isfinite(d))
        past = lagged(np.column_stack([count,fix,total,valid]),readers)
        prior_n,prior_fix,prior_dwell,prior_valid = past.T
        count_trials = trials.groupby("participant_id",sort=False).cumcount().to_numpy()
        assert np.array_equal(count_trials==0,prior_n==0)
        assert np.all(prior_valid <= prior_n)
        rate = np.divide(prior_fix,prior_n,out=np.full(len(past),np.nan),where=prior_n>0)
        dwell = np.divide(prior_dwell,prior_valid,out=np.full(len(past),np.nan),where=prior_valid>0)
        return np.column_stack([count_trials,rate,dwell,prior_n,prior_valid])

    def transform(self, frame, training=False):
        frame = frame.sort_values(IDS).copy()
        code = trial_codes(frame)
        x = frame[LEX].to_numpy(dtype=np.float64)
        z = (np.where(np.isfinite(x),x,self.lex_median)-self.lex_center)/self.lex_scale
        trials,g,h,n = self.sufficient(frame,code,z,frame.effort_ms.to_numpy(dtype=np.float64))
        readers = trials.participant_id.to_numpy()
        past_g = lagged(g.reshape(-1,9),readers).reshape(-1,3,3)
        past_h = lagged(h,readers)
        pop = np.stack([self.pop_loo[r] for r in readers]) if training else np.broadcast_to(self.pop,past_h.shape)
        deviation = self.solve(past_g,past_h-np.einsum("tij,tj->ti",past_g,pop))
        hist = self.history(frame,code,trials)
        assert np.all(deviation[hist[:,0]==0] == 0)
        assert np.all(past_g[hist[:,0]==0] == 0)
        assert np.all(lagged(n[:,None],readers)[:,0] == hist[:,3])
        scaled_history = np.nan_to_num((hist[:,1:3]-self.history_center)/self.history_scale)
        frame[HISTORY+["prior_words","prior_fixated_words"]] = hist.astype(np.float32)[code]
        frame[FIX] = (scaled_history[code,0,None]*z).astype(np.float32)
        frame[DWELL] = (scaled_history[code,1,None]*z).astype(np.float32)
        frame[SENS] = (deviation[code]*z).astype(np.float32)
        frame[["slope_"+x for x in LEX]] = deviation.astype(np.float32)[code]
        return frame


def fit(name,frame,protocol):
    out = []
    for stage in ["classification","conditional"]:
        start = time.perf_counter()
        cls = stage=="classification"
        block = frame if cls else frame.loc[frame.conditional_ms.notna()]
        cols = SPECS[name]
        estimator = LogisticRegression(max_iter=300,random_state=SEED) if cls else LinearRegression()
        pipe = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),estimator)
        y = block[TARGET[0 if cls else 1]].to_numpy()
        pipe.fit(block[cols].to_numpy(dtype=np.float32),y)
        COST.append(dict(protocol=protocol,model=name,operation="fit",stage=stage,rows=len(block),
                         readers=block.participant_id.nunique(),seconds=time.perf_counter()-start))
        out.append(dict(columns=cols,pipeline=pipe,train_rows=len(block)))
    return out


def frozen(name):
    return [joblib.load(ROOT/"models"/f"reader_{task}_{name}.joblib")
            for task in ("classification","conditional")]


def score(artifacts,frame,name,protocol):
    c,r = artifacts
    start = time.perf_counter()
    p,d = predict(c,frame,True),predict(r,frame)
    output = p,d,p*d
    COST.append(dict(protocol=protocol,model=name,operation="predict",stage="both",rows=len(frame),
                     readers=frame.participant_id.nunique(),seconds=time.perf_counter()-start))
    return output


def gate(frame, predictions, threshold):
    use = frame.prior_trials.ge(threshold).to_numpy()
    return tuple(np.where(use,b,a) for a,b in zip(predictions["M2_context"],predictions["M6"]))


def choose(train):
    rows = []
    thresholds = DESIGN["M7_thresholds_completed_trials"]
    for fold,(a,b) in enumerate(GroupKFold(n_splits=DESIGN["training_reader_folds"]).split(
            train,groups=train.participant_id),1):
        fitset, val = train.iloc[a],train.iloc[b]
        assert set(fitset.participant_id).isdisjoint(val.participant_id)
        builder = FeatureBuilder(fitset)
        fitset,val = builder.transform(fitset,True),builder.transform(val)
        label = f"training_fold_{fold}"
        pred = {name:score(fit(name,fitset,label),val,name,label) for name in ("M2_context","M6")}
        candidates = {str(x):gate(val,pred,np.inf if x=="never" else x)[2] for x in thresholds}
        trial,_,_,_ = ranking_data(val,candidates)
        for t in thresholds:
            rows.append(dict(fold=fold,threshold=str(t),rows=len(val),train_rows=len(fitset),
                             train_readers=fitset.participant_id.nunique(),readers=val.participant_id.nunique(),
                             trials=len(trial),selected_trials=int(trial.prior_trials.ge(np.inf if t=="never" else t).sum()),
                             hits=int(trial[f"{t}:20"].sum()),highlights=int(trial.K20.sum())))
        print("Training-only validation fold",fold,"complete",flush=True)
    df = pd.DataFrame(rows)
    scores = df.groupby("threshold")[["hits","highlights"]].sum()
    rates = scores.hits/scores.highlights
    chosen = max(thresholds,key=lambda t: rates.loc[str(t)])
    df["chosen"] = df.threshold.eq(str(chosen))
    df.to_csv(OUT/"training_fold_gate_selection.csv",index=False)
    return chosen


def diagnostic(frame,pred,trial,codes):
    c, d = frozen("M2_context"),frozen("M4")
    def linear(a):
        return a[0]["pipeline"].decision_function(frame[a[0]["columns"]].to_numpy(dtype=np.float32)), a[1]["pipeline"].predict(
            frame[a[1]["columns"]].to_numpy(dtype=np.float32))
    log_c, dur_c = linear(c)
    log_m, dur_m = linear(d)
    n = trial.words.to_numpy()
    log_shift = (sum_by(codes,log_m-log_c)/n)[codes]
    dur_shift = (sum_by(codes,dur_m-dur_c)/n)[codes]
    vectors = {"M2_context":pred["M2_context"][2],"M4":pred["M4"][2],
        "logit_offset_only":expit(log_c+log_shift)*np.maximum(dur_c,0),
        "duration_offset_only":expit(log_c)*np.maximum(dur_c+dur_shift,0),
        "both_trial_offsets":expit(log_c+log_shift)*np.maximum(dur_c+dur_shift,0),
        "effort_additive_offset":pred["M2_context"][2]+(sum_by(codes,pred["M4"][2]-pred["M2_context"][2])/n)[codes]}
    tr,_,ranks,_ = ranking_data(frame,vectors)
    def variance(values):
        mean = sum_by(codes,values)/n
        tmp = pd.DataFrame(dict(reader=trial.participant_id,total=mean*n,n=n))
        g = tmp.groupby("reader",observed=True).sum()
        reader_mean = tmp.reader.map((g.total/g.n)).to_numpy()
        overall = values.mean()
        return dict(between_reader=np.average((reader_mean-overall)**2,weights=n),
                    between_trial_within_reader=np.average((mean-reader_mean)**2,weights=n),
                    within_trial=np.mean((values-mean[codes])**2),total_variance=np.var(values))
    diff = pred["M4"][2]-pred["M2_context"][2]
    result = [dict(component=name,**variance(v)) for name,v in
              [("M2_context",vectors["M2_context"]),("M4",vectors["M4"]),("M4_minus_context_ms",diff),
               ("M4_minus_context_logit",log_m-log_c),("M4_minus_context_raw_duration_ms",dur_m-dur_c)]]
    entries = []
    for gid,indices in frame.groupby(codes,sort=True).indices.items():
        k = int(tr.loc[gid,"K20"])
        ref = ranks["M2_context"][indices]
        rr = rankdata(vectors["M2_context"][indices])
        m = ranks["M4"][indices]
        for name,v in vectors.items():
            r = rankdata(v[indices])
            rank = ranks[name][indices]
            entries.append(dict(model=name,trial_code=gid,words=len(indices),highlights=k,
               prior_trials=tr.loc[gid,"prior_trials"],hits=tr.loc[gid,f"{name}:20"],
               score_spearman_vs_context=np.corrcoef(r,rr)[0,1] if np.ptp(r) and np.ptp(rr) else np.nan,
               top20_overlap_vs_context=np.sum((ref<=k)&(rank<=k))/k,
               top20_overlap_vs_m4=np.sum((m<=k)&(rank<=k))/k))
    detail=pd.DataFrame(entries)
    detail.to_csv(OUT/"diagnostic_trial_metrics.csv",index=False)
    summary = []
    for name,g in detail.groupby("model"):
        summary.append(dict(model=name,trials=len(g),precision_20=g.hits.sum()/g.highlights.sum(),
          mean_spearman_vs_context=g.score_spearman_vs_context.mean(),
          mean_top20_overlap_vs_context=g.top20_overlap_vs_context.mean(),
          mean_top20_overlap_vs_m4=g.top20_overlap_vs_m4.mean(),
          overlap_q05=g.top20_overlap_vs_context.quantile(.05),overlap_median=g.top20_overlap_vs_context.median(),
          fully_unchanged_trials=int(g.top20_overlap_vs_context.eq(1).sum()),
          mean_abs_residual_logit=float(np.mean(np.abs((log_m-log_c)-log_shift))),
          mean_abs_residual_raw_duration_ms=float(np.mean(np.abs((dur_m-dur_c)-dur_shift)))))
    pd.DataFrame(summary).to_csv(OUT/"diagnostic_counterfactuals.csv",index=False)
    pd.DataFrame(result).to_csv(OUT/"diagnostic_variance.csv",index=False)


def assess(frame,pred,protocol,threshold):
    trial,codes,ranks,_ = ranking_data(frame,{n:p[2] for n,p in pred.items()})
    compare,ci,scope,same = [],[],[],[]
    y = frame.effort_ms.to_numpy()
    f = frame.first_pass_fixation.to_numpy()
    d = frame.conditional_ms.to_numpy()
    trial["bin"] = pd.cut(trial.prior_trials,[-1,0,4,9,19,np.inf],labels=BUCKETS)
    extra = frame.drop_duplicates(IDS)
    trial["condition"] = np.char.add(np.where(extra.question_preview,"search","ordinary"),
                                     np.where(extra.repeated_reading_trial,"_repeat","_first"))
    trial["prior_words"] = extra.prior_words.to_numpy()
    trial["prior_fixated_words"] = extra.prior_fixated_words.to_numpy()
    history_counts = trial.copy()
    history_counts.insert(0,"protocol",protocol)
    history_counts[[ "protocol",*IDS,"words","prior_trials","prior_words","prior_fixated_words","bin","condition"]].to_csv(
        OUT/f"history_support_{protocol}.csv",index=False)
    keys = {}
    grouped = frame.groupby(codes,sort=True).indices
    truth = {}
    ia, words = frame.IA_ID.to_numpy(), frame.IA_LABEL.to_numpy()
    for gid,ix in grouped.items():
        truth[gid] = rankdata(y[ix])
        if protocol=="reader_test":
            i = ix[np.argsort(ia[ix])]
            identity = tuple(zip(ia[i],words[i]))
            key = (trial.article_key.iloc[gid],trial.paragraph_id.iloc[gid],str(frame.difficulty_level.iloc[i[0]]),identity)
            reader=trial.participant_id.iloc[gid]
            existing = keys.setdefault(key,{}).get(reader)
            if existing is None or trial.trial_index.iloc[gid]<existing[0]:
                keys[key][reader]=(trial.trial_index.iloc[gid],i)
    for name,(p,duration,effort) in pred.items():
        rho = np.full(len(trial),np.nan)
        for gid,ix in grouped.items():
            a,b = truth[gid],rankdata(effort[ix])
            if np.ptp(a) and np.ptp(b):
                rho[gid]=np.corrcoef(a,b)[0,1]
        for mode, subsets in [("overall",[("all",trial)]),("history",trial.groupby("bin",observed=True)),
                              ("condition",trial.groupby("condition",observed=True))]:
            for bucket,t in subsets:
                mask = np.isin(codes,t.index)
                cond = mask & np.isfinite(d)
                compare.append(dict(protocol=protocol,model=name,stratum_type=mode,stratum=str(bucket),
                    rows=int(mask.sum()),conditional_rows=int(cond.sum()),trials=len(t),
                    readers=t.participant_id.nunique(),articles=t.article_key.nunique(),
                    median_prior_words=t.prior_words.median(),median_prior_fixated_words=t.prior_fixated_words.median(),
                    effort_mae_ms=np.abs(y[mask]-effort[mask]).mean(dtype=np.float64),
                    conditional_mae_ms=np.abs(d[cond]-duration[cond]).mean(dtype=np.float64),
                    roc_auc=roc_auc_score(f[mask],p[mask]),mean_trial_spearman=np.nanmean(rho[t.index]),
                    defined_trial_spearman=int(np.isfinite(rho[t.index]).sum()),
                    **{f"precision_{n}":t[f"{name}:{n}"].sum()/t[f"K{n}"].sum() for n in BUDGETS},
                    **{f"highlights_{n}":int(t[f"K{n}"].sum()) for n in BUDGETS}))
        if keys:
            group_stats,pairs,trials = [],0,0
            for group in keys.values():
                if len(group)<2:
                    continue
                ix = np.stack([item[1] for item in group.values()])
                k = int(np.ceil(.2*ix.shape[1]))
                a,b = np.triu_indices(len(ix),1)
                top = ranks[name][ix]<=k
                group_stats.append(np.mean(np.sum(top[a]&top[b],axis=1)/k))
                pairs += len(a)
                trials += len(ix)
            same.append(dict(protocol=protocol,model=name,text_groups=len(group_stats),reader_pairs=pairs,
                             trials=trials,mean_text_equal_top20_overlap=np.mean(group_stats)))
    contrasts = [("M2_context","M4"),("M4","M5"),("M4","M6"),("M2_context","M7"),("M4","M7"),("M5","M6"),
                 ("M4","M5_fix"),("M4","M5_dwell"),("M4","M6_without_M5"),("M6_without_M5","M6")]
    for a,b in contrasts:
        if a not in pred or b not in pred:
            continue
        for n in BUDGETS:
            denom=trial[f"K{n}"]
            delta=trial[f"{b}:{n}"]-trial[f"{a}:{n}"]
            for method,outcome in clustered(trial,delta,denom,"reader"):
                ci.append(dict(protocol=protocol,model_a=a,model_b=b,budget_pct=n,method=method,
                    rows=len(frame),trials=len(trial),readers=trial.participant_id.nunique(),
                    articles=trial.article_key.nunique(),highlights=int(denom.sum()),**outcome))
    n_use = int(trial.prior_trials.ge(threshold).sum())
    scope.append(dict(protocol=protocol,rows=len(frame),trials=len(trial),readers=trial.participant_id.nunique(),
                      articles=trial.article_key.nunique(),M7_uses_M6_trials=n_use))
    if protocol=="reader_test":
        diagnostic(frame,pred,trial,codes)
    return compare,ci,scope,same


def train_models(train,protocol,include_ablations=True):
    started=time.perf_counter()
    f = FeatureBuilder(train)
    train = f.transform(train,True)
    COST.append(dict(protocol=protocol,model="shared_features",operation="build",stage="all",
                     rows=len(train),readers=train.participant_id.nunique(),seconds=time.perf_counter()-started))
    names = SPECS if include_ablations else ("M2_context","M4","M5","M6")
    return f,{n: (frozen(n) if protocol=="reader" and n in {"M2","M2_context","M4"}
                   else fit(n,train,protocol)) for n in names}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["select","evaluate"],required=True)
    args=parser.parse_args()
    data = read_data()
    split=json.loads((ROOT/"models/splits.json").read_text())
    members=split["reader"]["ids"]
    article=split["article"]["ids"]
    train = data.loc[data.participant_id.isin(members["train"])]
    lock=OUT/"model_settings_lock.json"
    digest=hashlib.sha256(Path(__file__).read_bytes()+(OUT/"design.json").read_bytes()).hexdigest()
    if args.stage=="select":
        gate_rule=choose(train)
        lock.write_text(json.dumps({"analysis_spec_sha256":digest,"threshold":gate_rule,
                                   "locked_from":"original_training_readers_only","design":DESIGN},indent=2)+"\n")
        return
    settings=json.loads(lock.read_text())
    assert settings["analysis_spec_sha256"] == digest
    gate_rule=settings["threshold"]
    threshold=np.inf if gate_rule=="never" else gate_rule
    builder,models=train_models(train,"reader")
    all_results=[[],[],[],[]]
    protocol_samples=[dict(protocol="reader_train",rows=len(train),readers=train.participant_id.nunique(),
                           articles=train.article_key.nunique(),trials=len(train.drop_duplicates(IDS)))]
    cross_train=train.loc[train.article_key.isin(article["train"])]
    protocol_samples.append(dict(protocol="crossed_train",rows=len(cross_train),readers=cross_train.participant_id.nunique(),
                                 articles=cross_train.article_key.nunique(),trials=len(cross_train.drop_duplicates(IDS))))
    for label,subset in [("reader_test",data.loc[data.participant_id.isin(members["test"])]),
                         ("reader_reserved_validation",data.loc[data.participant_id.isin(members["validation"])]),
                         ("crossed_test",data.loc[data.participant_id.isin(members["test"])&data.article_key.isin(article["test"])])]:
        if label=="crossed_test":
            builder,models=train_models(cross_train,"crossed",False)
        started=time.perf_counter()
        frame=builder.transform(subset)
        COST.append(dict(protocol=label,model="shared_features",operation="build",stage="all",rows=len(frame),
                         readers=frame.participant_id.nunique(),seconds=time.perf_counter()-started))
        predictions={n:score(a,frame,n,label) for n,a in models.items()}
        started=time.perf_counter()
        predictions["M7"]=gate(frame,predictions,threshold)
        COST.append(dict(protocol=label,model="M7",operation="gate_only",stage="both",rows=len(frame),
                        readers=frame.participant_id.nunique(),seconds=time.perf_counter()-started))
        for dest,results in zip(all_results,assess(frame,predictions,label,threshold)):
            dest.extend(results)
        print(label,"complete",flush=True)
    stats,ci,scopes,same=map(pd.DataFrame,all_results)
    primary=stats.query("protocol=='reader_test' and stratum_type=='overall'").set_index("model")
    prior=pd.read_csv(OUT.parent/"phase18/history_ranking_analysis.csv").query(
        "analysis=='matched_trials' and history_bin=='all'").set_index("model")
    checks=[]
    for name in ["M2","M2_context","M4"]:
        for key,source,tol in [("precision_20","precision_20",1e-14),("effort_mae_ms","mae_ms",3e-6),
                               ("mean_trial_spearman","mean_trial_spearman",1e-8)]:
            observed=primary.loc[name,key]
            expected=prior.loc["Two-stage "+name,source]
            assert abs(observed-expected)<tol,(name,key,observed,expected)
            checks.append(dict(model=name,metric=key,observed=observed,expected=expected,absolute_tolerance=tol))
    for name,table in {"personalization_model_comparison":stats.query("stratum_type=='overall'"),
        "personalization_ablation":stats.query("stratum_type=='overall' and model in ['M4','M5_fix','M5_dwell','M5','M6_without_M5','M6']"),
        "cold_start_analysis":stats.query("stratum_type=='history'"),
        "reading_condition_analysis":stats.query("stratum_type=='condition'"),
        "personalization_ranking_ci":ci,"same_text_analysis":same,"compute_costs":pd.DataFrame(COST),
        "sample_scope":pd.concat([pd.DataFrame(protocol_samples),scopes],ignore_index=True),
        "phase18_reproduction":pd.DataFrame(checks)}.items():
        table.to_csv(OUT/(name+".csv"),index=False)
    plot(stats,ci)
    print("Phase 18 baseline checks passed",flush=True)


def plot(stats,ci):
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    main=ci.query("protocol=='reader_test' and budget_pct==20 and method=='cluster_micro'")
    main=main.iloc[:6]
    fig,ax=plt.subplots(figsize=(7.2,3.4),layout="constrained")
    y=np.arange(len(main))
    ax.hlines(y,main.ci_low*100,main.ci_high*100,color="#216b95")
    ax.scatter(main.estimate*100,y,color="#216b95")
    ax.axvline(0,color="#667178",ls="--",lw=.8)
    ax.set(yticks=y,yticklabels=main.model_b+" − "+main.model_a,
           xlabel="Paired Precision@20% difference (percentage points)",title="Held-out readers · 95% paired bootstrap intervals")
    ax.invert_yaxis()
    save(fig,"personalization_ranking_intervals")
    s=stats.query("protocol=='reader_test' and stratum_type=='history'")
    fig,axes=plt.subplots(1,2,figsize=(8.4,3.4),layout="constrained")
    for name,color in zip(["M2_context","M4","M5","M6","M7"],["#737981","#3a81aa","#8b4c91","#208269","#a85b28"]):
        g=s.loc[s.model.eq(name)].set_index("stratum").reindex(BUCKETS)
        for ax,col,label in zip(axes,["effort_mae_ms","precision_20"],["Overall MAE (ms)","Precision@20%"]):
            ax.plot(BUCKETS,g[col],marker="o",ms=3,color=color,label=name)
            ax.set(xlabel="Completed prior trials",ylabel=label)
            ax.grid(axis="y",alpha=.2)
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    save(fig,"personalization_history")


def save(fig,name):
    fig.savefig(OUT/(name+".png"),dpi=300)
    fig.savefig(OUT/(name+".pdf"))
    plt.close(fig)


if __name__=="__main__":
    main()
