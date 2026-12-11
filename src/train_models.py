"""Train fixed, group-split OneStop models. Test evaluation is a separate command."""
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/onestop_words.parquet"
BASE = ["gpt2_surprisal"]
LANG = BASE + ["word_length", "wordfreq_frequency", "IA_ID", "punctuation_present"]
HISTORY = ["prior_trials", "prior_fix_rate", "prior_dwell_ms"]
CONTEXT = ["question_preview", "repeated_reading_trial"]
SEED = 42
TARGETS = {"classification":"first_pass_fixation", "conditional":"conditional_ms", "effort":"effort_ms",
           "positive_first_run":"IA_FIRST_RUN_DWELL_TIME"}
COLUMNS = list(dict.fromkeys(["participant_id","article_batch","article_id","paragraph_id","trial_index",
                             "IA_FIRST_FIX_PROGRESSIVE",*LANG,*CONTEXT,*TARGETS.values()]))


def features():
    df = pd.read_parquet(DATA, columns=COLUMNS)
    df["article_key"] = df.article_batch.astype("int32") * 100 + df.article_id
    trial = (df.groupby(["participant_id","trial_index"], sort=True, observed=True)
             .agg(fix=("first_pass_fixation","sum"), words=("first_pass_fixation","size"),
                  dwell=("conditional_ms","sum"), durations=("conditional_ms","count"))
             .reset_index())
    grouped = trial.groupby("participant_id", sort=False, observed=True)
    trial["prior_trials"] = grouped.cumcount()
    totals = grouped[["fix","words","dwell","durations"]].cumsum()
    prior = totals - trial[["fix","words","dwell","durations"]]
    trial["prior_fix_rate"] = prior.fix.div(prior.words.where(prior.words.gt(0)))
    trial["prior_dwell_ms"] = prior.dwell.div(prior.durations.where(prior.durations.gt(0)))
    assert trial.loc[trial.prior_trials.eq(0), HISTORY[1:]].isna().all().all()
    assert trial.loc[trial.prior_trials.gt(0)].groupby("participant_id").trial_index.min().gt(
        trial.groupby("participant_id").trial_index.min()).all()
    return df.merge(trial[["participant_id","trial_index",*HISTORY]], on=["participant_id","trial_index"],
                    how="left", validate="many_to_one", sort=False)


def split(df, column):
    groups = np.random.default_rng(SEED).permutation(np.sort(df[column].unique()))
    a, b = int(round(.70*len(groups))), int(round(.85*len(groups)))
    ids = {"train":groups[:a].tolist(), "validation":groups[a:b].tolist(), "test":groups[b:].tolist()}
    assert sum(map(len,ids.values())) == len(set(sum(ids.values(),[])))
    return ids


def select(df, task):
    target = TARGETS[task]
    return df.loc[df[target].notna() & (df[target].gt(0) if task=="positive_first_run" else True)]


def specifications(task, reader):
    is_class = task=="classification"
    linear = (lambda:LogisticRegression(max_iter=300, random_state=SEED)) if is_class else LinearRegression
    dummy = DummyClassifier(strategy="prior") if is_class else DummyRegressor(strategy="mean")
    rf = RandomForestClassifier if is_class else RandomForestRegressor
    models = {
        "M0": (BASE, dummy),
        "M1": (BASE, linear()),
        "M2": (LANG, linear()),
        "M3": (LANG, rf(n_estimators=24,max_depth=10,min_samples_leaf=40,n_jobs=2,random_state=SEED)),
    }
    if reader:
        models["M2_context"] = (LANG+CONTEXT, linear())
        models["M4"] = (LANG+CONTEXT+HISTORY,linear())
    return models


def main():
    df = features()
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    manifest = {}
    for protocol,column in [("reader","participant_id"),("article","article_key")]:
        ids = split(df,column)
        manifest[protocol] = {"group":column,"ids":ids}
        train = df.loc[df[column].isin(ids["train"])]
        for task in TARGETS:
            eligible = select(train,task)
            for name,(columns,estimator) in specifications(task,protocol=="reader").items():
                if task in {"effort","positive_first_run"} and name not in {"M0","M1","M2"}:
                    continue
                block = eligible.sample(n=min(120000,len(eligible)),random_state=SEED) if name=="M3" else eligible
                pipe = make_pipeline(SimpleImputer(strategy="median",add_indicator=True),
                                     StandardScaler(),estimator)
                pipe.fit(block[columns].to_numpy(dtype=np.float32),block[TARGETS[task]].to_numpy())
                joblib.dump({"pipeline":pipe,"columns":columns,"train_rows":len(block)},
                            model_dir / f"{protocol}_{task}_{name}.joblib")
                print(protocol,task,name,len(block),flush=True)
    (model_dir/"splits.json").write_text(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    main()
