import io
import json
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
from pipeline import run
from inference import predict
from agents.roles import ROLES,prompt

st.set_page_config(page_title="MLTantra AI",page_icon="🧠",layout="wide")
st.title("MLTantra AI")
st.caption("NEURATANTRA AI  /  From raw data to deployed intelligence")
with st.sidebar:
    st.header("Project setup")
    uploaded=st.file_uploader("Dataset (CSV)",type=["csv"])
    objective=st.text_area("Business objective")
    advisor=st.checkbox("Enable configured LLM advisors",False)
    st.caption("Optional advisors receive aggregate evidence and feature names, not full datasets.")
if not uploaded:
    st.info("Upload a CSV to begin. Try the included demo_sales.csv or demo_customers.csv.")
    st.stop()
try:
    df=pd.read_csv(uploaded).replace([float("inf"),float("-inf")],float("nan"))
except Exception as e:
    st.error(str(e)); st.stop()
if df.empty or len(df.columns)<2: st.error("CSV needs data and at least two columns."); st.stop()
import hashlib
dataset_id=hashlib.sha256(uploaded.getvalue()).hexdigest()
with st.sidebar:
    task=st.selectbox("ML task",["classification","regression","forecasting"])
    target=st.selectbox("Target column",df.columns)
    date=st.selectbox("Date column",[c for c in df if c!=target]) if task=="forecasting" else None
    horizon=st.number_input("Future periods",1,365,12) if date else 12
    exclude=st.multiselect("Exclude IDs, sensitive or leaky features",[c for c in df if c!=target]) if not date else []
    confirmed=st.checkbox("I reviewed the target and feature suitability")
    start=st.button("Run agent team",type="primary",disabled=not confirmed or not objective.strip())
signature=(dataset_id,task,target,date,horizon,tuple(exclude),objective,advisor)
if start:
    st.session_state.pop("result",None)
    with st.status("Running agent workflow...",expanded=True) as status:
        try:
            result=run(df,task,target,date,horizon,exclude,advisor,lambda e:st.write("✓ "+e["agent"]))
            st.session_state.result=(signature,result)
            status.update(label="Workflow completed",state="complete")
        except Exception as e:
            status.update(label="Workflow stopped",state="error"); st.error(str(e))
tabs=st.tabs(["Data intelligence","Agent control center","Model leaderboard","Predictions","Deployment"])
with tabs[0]:
    a,b,c=st.columns(3); a.metric("Rows",len(df)); b.metric("Columns",len(df.columns)); c.metric("Missing cells",int(df.isna().sum().sum()))
    st.dataframe(df.head(100)); st.dataframe(df.describe(include="all").T)
    col=st.selectbox("Explore column",df.columns)
    st.plotly_chart(px.histogram(df,x=col),use_container_width=True)
    numeric=df.select_dtypes(include="number")
    if numeric.shape[1]>1: st.plotly_chart(px.imshow(numeric.corr(),color_continuous_scale="RdBu_r",zmin=-1,zmax=1),use_container_width=True)
result=st.session_state.get("result")
r=result[1] if result and result[0]==signature else None
with tabs[1]:
    if r: st.dataframe(pd.DataFrame(r["logs"]),use_container_width=True)
    for role,description in ROLES.items():
        with st.expander(role.title()): st.write(description); st.code(prompt(role),language="text")
with tabs[2]:
    if r:
        st.subheader("Champion: "+r["best"])
        cols=st.columns(len(r["metrics"]))
        for col,(k,v) in zip(cols,r["metrics"].items()): col.metric(k,round(v,4))
        st.caption("Cross-validation scores: higher is better; regression uses negative MAE. Holdout metrics above are separate.")
        st.bar_chart(pd.Series(r["scores"]))
        st.subheader("Holdout permutation importance (not causal)")
        st.bar_chart(pd.Series(r["importance"]))
    else: st.info("Run the workflow to see results.")
with tabs[3]:
    if r:
        st.dataframe(r["predictions"])
        st.download_button("Download holdout predictions",r["predictions"].to_csv(index=False),"holdout.csv")
        if r["forecast"] is not None:
            st.plotly_chart(px.line(r["forecast"],x="date",y="forecast",markers=True))
            st.download_button("Download forecast",r["forecast"].to_csv(index=False),"forecast.csv")
        else:
            batch=st.file_uploader("Upload new unseen feature rows",type="csv",key="batch")
            if batch:
                try:
                    frame=pd.read_csv(batch)
                    frame["prediction"]=predict(r,frame)
                    st.dataframe(frame); st.download_button("Download new predictions",frame.to_csv(index=False),"predictions.csv")
                except Exception as e: st.error(str(e))
with tabs[4]:
    if r:
        st.warning("Review leakage, fairness, holdout performance and intended use before deployment. No production certification.")
        if r["task"]=="forecasting":
            st.info("Forecast export is available in Predictions. Generic inference API packaging is supported only for classification and regression.")
        elif st.checkbox("Approve local model export after review"):
            buf=io.BytesIO(); joblib.dump({k:r[k] for k in ["model","features","numeric","categorical","task","target"]},buf)
            st.download_button("Download model bundle",buf.getvalue(),"model.joblib")
            st.code("python -m uvicorn api:app --host 127.0.0.1 --port 8000")
        st.download_button("Download project audit",json.dumps({"objective":objective,"metrics":r["metrics"],"logs":r["logs"]},indent=2,default=str),"audit.json")
