"""Evaluate frozen models once on recorded held-out groups."""
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             root_mean_squared_error, roc_auc_score, r2_score)

from train_models import ROOT, SEED, TARGETS, features, select


def predict(model, frame, classification=False):
    x=frame[model["columns"]].to_numpy(dtype=np.float32)
    return (model["pipeline"].predict_proba(x)[:,1] if classification
            else np.maximum(0,model["pipeline"].predict(x)))


def metrics(y,p,cls):
    if cls:
        return {"roc_auc":roc_auc_score(y,p),"pr_auc":average_precision_score(y,p),
                "brier":brier_score_loss(y,p)}
    return {"mae_ms":mean_absolute_error(y,p),"rmse_ms":root_mean_squared_error(y,p),
            "r2":r2_score(y,p),"spearman":np.nan if np.ptp(p)==0 else spearmanr(y,p).statistic}


def precision(frame, scores):
    ranked=frame[["participant_id","trial_index","IA_ID","effort_ms"]].copy()
    ranked["prediction"]=scores
    ids=["participant_id","trial_index"]
    # Skip undefined targets before ranking. One completed paragraph presentation is one ranking unit.
    ranked=ranked.sort_values([*ids,"effort_ms","IA_ID"],ascending=[True,True,False,True])
    by=ranked.groupby(ids,sort=False,observed=True)
    ranked["truth_rank"]=by.cumcount().add(1)
    ranked["size"]=by.effort_ms.transform("size")
    ranked=ranked.sort_values([*ids,"prediction","IA_ID"],ascending=[True,True,False,True])
    ranked["model_rank"]=ranked.groupby(ids,sort=False,observed=True).cumcount().add(1)
    out={}
    for frac in [.10,.20,.30]:
        k=np.ceil(ranked["size"]*frac)
        relevant=ranked.truth_rank.le(k)
        selected=ranked.model_rank.le(k)
        out[f"precision_at_{int(frac*100)}pct"]=float((relevant & selected).sum()/selected.sum())
    return out


def paired_ci(group, left, right):
    d=pd.DataFrame({"g":group,"d":left-right}).groupby("g",observed=True).d.mean().to_numpy()
    rng=np.random.default_rng(SEED)
    return float(d.mean()), np.quantile(rng.choice(d,size=(1500,len(d)),replace=True).mean(axis=1),[.025,.975]).tolist()


def main():
    df=features()
    folder=ROOT/"models"
    reports=ROOT/"reports"
    manifest=json.loads((folder/"splits.json").read_text())
    records, rankings, errors, intervals, sensitivities, importance = [],[],[],[],[],[]
    fig,ax=plt.subplots(figsize=(6,5),layout="constrained")
    for protocol, split in manifest.items():
        test=df.loc[df[split["group"]].isin(split["ids"]["test"])]
        predictions={}
        for task, target in TARGETS.items():
            frame=select(test,task)
            y=frame[target].to_numpy()
            cls=task=="classification"
            for path in sorted(folder.glob(f"{protocol}_{task}_*.joblib")):
                name=path.stem.removeprefix(f"{protocol}_{task}_")
                model=joblib.load(path)
                p=predict(model,frame,cls)
                predictions[(task,name)]=p
                records.append({"protocol":protocol,"task":task,"model":name,"train_rows":model["train_rows"],
                                "test_rows":len(y),**metrics(y,p,cls)})
                if protocol=="reader" and cls and name in {"M0","M1","M2","M3","M4"}:
                    obs,pred=calibration_curve(y,p,n_bins=10,strategy="quantile")
                    ax.plot(pred,obs,marker=".",label=name)
                if task=="conditional" and name in {"M1","M2","M3","M4","M2_context"}:
                    residual=p-y
                    for col in ["participant_id","article_key"]:
                        per=pd.DataFrame({"group":frame[col].to_numpy(),"absolute_error":np.abs(residual),
                                          "signed_error":residual})
                        summary=per.groupby("group").agg(n=("signed_error","size"),
                            mae_ms=("absolute_error","mean"),mean_residual_ms=("signed_error","mean")).reset_index()
                        errors.extend(summary.assign(protocol=protocol,model=name,group_type=col).to_dict("records"))
                    for label,mask in [("progressive",frame.IA_FIRST_FIX_PROGRESSIVE.eq(1)),
                                       ("observed_max_1000",frame.conditional_ms.le(1000)),
                                       ("observed_max_2000",frame.conditional_ms.le(2000))]:
                        if mask.any():
                            sensitivities.append({"protocol":protocol,"model":name,"subset":label,"rows":int(mask.sum()),
                                                  **metrics(y[mask],p[mask],False)})
            compare=[("M2","M1"),("M3","M2"),("M4","M2_context")]
            for a,b in compare:
                if (task,a) not in predictions or (task,b) not in predictions:
                    continue
                pa,pb=predictions[(task,a)],predictions[(task,b)]
                loss=(lambda p:(p-y)**2) if cls else (lambda p:np.abs(p-y))
                mean,ci=paired_ci(frame[split["group"]].to_numpy(),loss(pa),loss(pb))
                intervals.append({"protocol":protocol,"task":task,"comparison":a+"-"+b,"group_mean_loss_delta":mean,
                                  "lower_95":ci[0],"upper_95":ci[1]})
        frame=select(test,"effort")
        y=frame.effort_ms.to_numpy()
        for name in ["M1","M2","M3","M4"]:
            cls_path=folder/f"{protocol}_classification_{name}.joblib"
            if not cls_path.exists():
                continue
            p=predict(joblib.load(cls_path),frame,True)*predict(joblib.load(folder/f"{protocol}_conditional_{name}.joblib"),frame)
            model_name=f"two_stage_{name}"
            records.append({"protocol":protocol,"task":"effort","model":model_name,"test_rows":len(y),**metrics(y,p,False)})
            rankings.append({"protocol":protocol,"model":model_name,**precision(frame,p)})
        for name,p in [("raw_surprisal",frame.gpt2_surprisal.to_numpy()),("direct_M2",predictions[("effort","M2")])]:
            rankings.append({"protocol":protocol,"model":name,**precision(frame,p)})
        sample=select(test,"conditional").sample(n=20000,random_state=SEED)
        ref=joblib.load(folder/f"{protocol}_conditional_M2.joblib")
        y=sample.conditional_ms.to_numpy()
        base=mean_absolute_error(y,predict(ref,sample))
        for col in ref["columns"]:
            changed=sample.copy()
            changed[col]=np.random.default_rng(SEED).permutation(changed[col].to_numpy())
            importance.append({"protocol":protocol,"feature":col,"mae_increase_ms":mean_absolute_error(y,predict(ref,changed))-base})
        if protocol=="reader":
            p=predictions[("conditional","M2")]
            y=select(test,"conditional").conditional_ms.to_numpy()
            rng=np.random.default_rng(SEED)
            idx=rng.choice(len(y),min(len(y),12000),replace=False)
            f,a=plt.subplots(1,2,figsize=(10,4),layout="constrained")
            a[0].scatter(y[idx],p[idx],s=3,alpha=.15)
            a[0].set(xlabel="Observed ms",ylabel="Predicted ms",title="Held-out readers · M2")
            a[1].scatter(p[idx],(p-y)[idx],s=3,alpha=.15)
            a[1].axhline(0,color="black",lw=1)
            a[1].set(xlabel="Predicted ms",ylabel="Prediction minus observation",title="Residuals")
            f.savefig(ROOT/"figures/model_residuals.png",dpi=150)
            plt.close(f)
    ax.plot([0,1],[0,1],ls="--",color="#555")
    ax.set(xlabel="Predicted probability",ylabel="Observed fixation fraction",title="First-pass fixation · held-out readers")
    ax.legend()
    fig.savefig(ROOT/"figures/model_calibration.png",dpi=150)
    plt.close(fig)
    for name,rows in [("model_metrics",records),("ranking_metrics",rankings),("error_analysis",errors),
                      ("bootstrap_intervals",intervals),("sensitivity_results",sensitivities),
                      ("permutation_importance",importance)]:
        pd.DataFrame(rows).to_csv(reports/f"{name}.csv",index=False)
    result=pd.DataFrame(records)
    result[result.model.isin(["M0","M1","M2","M2_context","M4"])].to_csv(reports/"ablation_results.csv",index=False)
    f,a=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    subset=result.loc[result.protocol.eq("reader")]
    subset.loc[subset.task.eq("classification")].set_index("model").roc_auc.plot.bar(ax=a[0],color="#397a94")
    a[0].set(title="First-pass fixation",ylabel="ROC-AUC",ylim=(0,1))
    subset.loc[subset.task.eq("conditional")].set_index("model").mae_ms.plot.bar(ax=a[1],color="#b05230")
    a[1].set(title="Positive first-pass duration",ylabel="MAE (ms)")
    f.savefig(ROOT/"figures/model_comparison.png",dpi=150)
    plt.close(f)
    imp=pd.DataFrame(importance)
    f,a=plt.subplots(figsize=(7,4),layout="constrained")
    imp.loc[imp.protocol.eq("reader")].sort_values("mae_increase_ms").set_index("feature").mae_increase_ms.plot.barh(ax=a,color="#397a94")
    a.set(xlabel="Increase in MAE (ms)",title="M2 held-out reader permutation importance")
    f.savefig(ROOT/"figures/permutation_importance.png",dpi=150)
    plt.close(f)
    print(result.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
