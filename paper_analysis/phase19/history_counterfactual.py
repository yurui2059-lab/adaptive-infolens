"""Toggle only frozen M4 history features; leave fitted lexical coefficients intact."""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path[:0] = [str(OUT.parent/"phase18"),str(ROOT/"src")]
from run import ranking_data
from train_models import features, HISTORY

data = features()
ids = json.loads((ROOT/"models/splits.json").read_text())["reader"]["ids"]["test"]
frame = data.loc[data.participant_id.isin(ids)].copy()
models = [joblib.load(ROOT/"models"/f"reader_{stage}_M4.joblib") for stage in ("classification","conditional")]
def scores(neutral):
    out = []
    for i,m in enumerate(models):
        model,columns = m["pipeline"],m["columns"]
        x = frame[columns].to_numpy(dtype=np.float32,copy=True)
        if neutral:
            for h,v in zip(HISTORY,[0,np.nan,np.nan]):
                x[:,columns.index(h)] = v
        out.append(model.decision_function(x) if i==0 else model.predict(x))
    return out

log,dur = scores(False)
log0,dur0 = scores(True)
p,p0 = expit(log),expit(log0)
d,d0 = np.maximum(dur,0),np.maximum(dur0,0)
vectors = {"neutral_history":p0*d0,"real_history":p*d,
           "classification_history_only":p*d0,"duration_history_only":p0*d}
trial,codes,ranks,_=ranking_data(frame,vectors)
groups=frame.groupby(codes).indices
out=[]
for name,pred in vectors.items():
    rows=[]
    for g,ix in groups.items():
        a,b=rankdata(pred[ix]),rankdata(vectors["neutral_history"][ix])
        k=trial.K20.iloc[g]
        rows.append(dict(model=name,words=len(ix),prior_trials=trial.prior_trials.iloc[g],
          highlights=k, hits=trial[f"{name}:20"].iloc[g],
          rank_correlation=np.corrcoef(a,b)[0,1] if np.ptp(a) and np.ptp(b) else np.nan,
          overlap=((ranks[name][ix]<=k)&(ranks["neutral_history"][ix]<=k)).sum()/k,
          max_within_trial_logit_shift_range=np.ptp(log[ix]-log0[ix]),
          max_within_trial_raw_duration_shift_range_ms=np.ptp(dur[ix]-dur0[ix]),
          logit_shift_mean=np.mean(log[ix]-log0[ix]),raw_duration_shift_mean_ms=np.mean(dur[ix]-dur0[ix]),
          mean_effort_delta_ms=np.mean(pred[ix]-vectors["neutral_history"][ix])))
    out.extend(rows)
df=pd.DataFrame(out)
df.to_csv(OUT/"m4_history_toggle_trials.csv",index=False)
summary=df.groupby("model").agg(trials=("words","size"),rows=("words","sum"),
    highlights=("highlights","sum"),hits=("hits","sum"),
    mean_spearman=("rank_correlation","mean"),overlap_mean=("overlap","mean"),
    overlap_q05=("overlap",lambda x:x.quantile(.05)),overlap_median=("overlap","median"),
    identical_highlight_trials=("overlap",lambda x:x.eq(1).sum()),
    max_within_trial_logit_shift_range=("max_within_trial_logit_shift_range","max"),
    max_within_trial_raw_duration_shift_range_ms=("max_within_trial_raw_duration_shift_range_ms","max"),
    mean_abs_trial_logit_shift=("logit_shift_mean",lambda x:x.abs().mean()),
    mean_abs_trial_raw_duration_shift_ms=("raw_duration_shift_mean_ms",lambda x:x.abs().mean()),
    mean_abs_trial_effort_shift_ms=("mean_effort_delta_ms",lambda x:x.abs().mean())).reset_index()
summary["precision_20"]=summary.hits/summary.highlights
summary.to_csv(OUT/"m4_history_toggle_summary.csv",index=False)
