import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, KFold, TimeSeriesSplit
from sklearn.metrics import f1_score, accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from agents.advisor import advise

def run(df, task, target, date=None, horizon=12, exclude=(), use_advisor=False, callback=None):
    logs=[]
    def stage(role, evidence):
        entry={"agent":role,"evidence":evidence,"time":time.strftime("%H:%M:%S")}
        if use_advisor and role in {"business","quality","strategy","governance","documentation"}:
            entry["advisor"]=advise(role,evidence)
        logs.append(entry)
        if callback: callback(entry)
    if task not in {"classification","regression","forecasting"}: raise ValueError("Unsupported task")
    if target not in df or len(df)<40 or not df.columns.is_unique: raise ValueError("Need a unique schema, target and at least 40 rows.")
    stage("orchestrator",{"task":task,"stages":"validate, prepare, train, test, package"})
    stage("business",{"task":task,"target":target})
    stage("ingestion",{"rows":len(df),"columns":len(df.columns)})
    stage("quality",{"missing":int(df.isna().sum().sum()),"duplicates":int(df.duplicated().sum())})
    stage("eda",{"numeric_columns":len(df.select_dtypes(include="number").columns)})
    d=df.dropna(subset=[target]).copy()
    stage("problem",{"task":task,"target_confirmed":True})
    if task!="classification":
        d[target]=pd.to_numeric(d[target],errors="raise")
        if not np.isfinite(d[target]).all(): raise ValueError("Target contains infinity.")
    stage("cleaning",{"removed_missing_targets":len(df)-len(d),"features":"fold-local imputation"})
    if task=="forecasting":
        if date not in d or date==target: raise ValueError("Choose a valid date column.")
        d[date]=pd.to_datetime(d[date],errors="raise")
        d=d.sort_values(date)
        if d[date].duplicated().any(): raise ValueError("Forecasting requires one observation per timestamp.")
        freq=pd.infer_freq(pd.DatetimeIndex(d[date]))
        if not freq: raise ValueError("Forecasting requires regularly spaced timestamps.")
        origin=d[date].iloc[0]
        def calendar(ds):
            return pd.DataFrame({"trend":(ds-origin).dt.total_seconds()/86400,"month":ds.dt.month,"weekday":ds.dt.dayofweek}).reset_index(drop=True)
        X=calendar(d[date]); y=d[target].reset_index(drop=True)
        cut=int(len(X)*.8)
        Xtr,Xte,ytr,yte=X.iloc[:cut],X.iloc[cut:],y.iloc[:cut],y.iloc[cut:]
        cv=TimeSeriesSplit(n_splits=3)
    else:
        # Exclude identifiers and sensitive/leaky fields explicitly in the UI.
        X=d.drop(columns=[target,*[c for c in exclude if c!=target]],errors="ignore")
        y=d[target]
        if task=="classification": y=y.astype(str)
        if X.shape[1]==0: raise ValueError("No input features remain.")
        if task=="classification" and (y.nunique()<2 or y.value_counts().min()<8):
            raise ValueError("Each class needs at least eight examples.")
        Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y if task=="classification" else None)
        cv=StratifiedKFold(3,shuffle=True,random_state=42) if task=="classification" else KFold(3,shuffle=True,random_state=42)
    stage("splitting",{"train":len(Xtr),"untouched_test":len(Xte),"cv":"chronological" if task=="forecasting" else "3 folds"})
    nums=Xtr.select_dtypes(include="number").columns.tolist()
    cats=[c for c in Xtr if c not in nums]
    if any(Xtr[c].nunique()>200 for c in cats): raise ValueError("Exclude high-cardinality text/identifier features.")
    def normalize(frame):
        frame=frame.copy()
        for c in nums: frame[c]=pd.to_numeric(frame[c],errors="coerce").replace([np.inf,-np.inf],np.nan)
        for c in cats: frame[c]=frame[c].map(lambda v: np.nan if pd.isna(v) else str(v))
        return frame
    Xtr,Xte=normalize(Xtr),normalize(Xte)
    pre=ColumnTransformer([("number",Pipeline([("impute",SimpleImputer(strategy="median",keep_empty_features=True)),("scale",StandardScaler())]),nums),
      ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent",keep_empty_features=True)),("encode",OneHotEncoder(handle_unknown="ignore"))]),cats)])
    stage("features",{"numeric":nums,"categorical":cats})
    if task=="classification":
        candidates={"baseline":DummyClassifier(strategy="most_frequent"),"logistic":LogisticRegression(max_iter=1000),"forest_depth_5":RandomForestClassifier(n_estimators=80,max_depth=5,random_state=42,n_jobs=2),"forest_depth_12":RandomForestClassifier(n_estimators=80,max_depth=12,random_state=42,n_jobs=2)}
        scoring="f1_macro"
    else:
        candidates={"baseline":DummyRegressor(strategy="median"),"ridge_1":Ridge(alpha=1),"ridge_10":Ridge(alpha=10),"forest_depth_8":RandomForestRegressor(n_estimators=80,max_depth=8,random_state=42,n_jobs=2)}
        scoring="neg_mean_absolute_error"
    stage("strategy",{"candidates":list(candidates),"selection_metric":scoring})
    models={}; scores={}
    for name,model in candidates.items():
        p=Pipeline([("preprocess",pre),("model",model)])
        scores[name]=float(cross_val_score(p,Xtr,ytr,cv=cv,scoring=scoring,error_score="raise").mean())
        models[name]=p
    stage("training",{"candidates_evaluated":len(scores)})
    stage("tuning",{"method":"bounded parameter variants","scores":scores})
    best=max(scores,key=scores.get); model=models[best]
    stage("evaluation",{"validation_scores_higher_is_better":scores})
    stage("selection",{"champion":best})
    model.fit(Xtr,ytr); pred=model.predict(Xte)
    metrics=({"accuracy":float(accuracy_score(yte,pred)),"macro_f1":float(f1_score(yte,pred,average="macro"))} if task=="classification" else {"mae":float(mean_absolute_error(yte,pred)),"rmse":float(np.sqrt(mean_squared_error(yte,pred))),"r2":float(r2_score(yte,pred))})
    importance=permutation_importance(model,Xte,yte,scoring=scoring,n_repeats=3,random_state=42)
    stage("explainability",{"method":"holdout permutation importance","not_causal":True})
    stage("governance",{"baseline_selected":best=="baseline","manual_review":"Review leakage, privacy, fairness, grouped rows and suitability. Not certified for high-stakes decisions."})
    forecast=None
    if task=="forecasting":
        dates=pd.Series(pd.date_range(d[date].iloc[-1],periods=horizon+1,freq=freq)[1:])
        from sklearn.base import clone
        future_model=clone(model).fit(normalize(X),y)
        forecast=pd.DataFrame({"date":dates,"forecast":future_model.predict(normalize(calendar(dates)))})
    stage("prediction",{"holdout_predictions":len(pred),"future_forecast":horizon if forecast is not None else 0})
    stage("mlops",{"schema":list(Xtr.columns),"model":best})
    stage("api",{"status":"provided local inference template"})
    stage("ui",{"status":"Streamlit result views"})
    stage("qa",{"status":"holdout inference completed; manual deployment approval required"})
    stage("monitoring",{"status":"not running; compare future inputs and labeled outcomes"})
    stage("documentation",{"holdout_metrics":metrics})
    return {"model":model,"features":list(Xtr.columns),"numeric":nums,"categorical":cats,"task":task,"target":target,"best":best,"scores":scores,"metrics":metrics,"importance":dict(zip(Xtr.columns,map(float,importance.importances_mean))),"predictions":pd.DataFrame({"actual":np.asarray(yte),"predicted":pred}),"forecast":forecast,"logs":logs}
