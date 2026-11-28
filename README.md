# MLTantra AI — Agentic ML Studio
Powered by NeuratantraAI | Python starter project

## 1. Install and run in VS Code
Install Python 3.11 or 3.12, VS Code, and its Python extension. Extract the ZIP, then open the MLTantra folder using File > Open Folder. Open Terminal > New Terminal.

Windows PowerShell:
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
macOS/Linux:
```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```
Open http://localhost:8501. In VS Code use Python: Select Interpreter to select the .venv interpreter. Stop the server with Ctrl+C.

## 2. First project: classification
Upload demo_customers.csv. Objective: predict customer churn. Choose classification and target churn. Confirm feature suitability and select Run agent team. Review the EDA, agent log, validation leaderboard, holdout metrics and permutation importance. Download the audit and holdout predictions. For new predictions, upload a CSV with age, monthly_spend, visits and plan.

## 3. Forecasting
Upload demo_sales.csv. Objective: forecast monthly sales. Choose forecasting, target sales, date column date, horizon 12. Run and download forecast.csv. The starter uses calendar/trend features with chronological backtesting, not a full seasonal ARIMA or lag-based forecasting engine. Only regularly spaced single series are supported. Forecast intervals are not implemented.

## 4. Regression
Upload demo_customers.csv, choose regression, target monthly_spend, exclude churn (derived from spend). Review MAE, RMSE and R².

## 5. Optional local LLM advisors
The core workflow runs without an LLM. Five specialist stages can optionally send limited evidence to a configured OpenAI-compatible endpoint. Example for an already running local LM Studio server (replace model name with the loaded model):
Windows:
```powershell
$env:ML_LLM_URL="http://localhost:1234/v1"
$env:ML_LLM_MODEL="your-loaded-model-id"
.\.venv\Scripts\python.exe -m streamlit run app.py
```
macOS/Linux:
```bash
export ML_LLM_URL=http://localhost:1234/v1
export ML_LLM_MODEL=your-loaded-model-id
.venv/bin/python -m streamlit run app.py
```
For a local Ollama OpenAI-compatible server, set URL to http://localhost:11434/v1 and the model to one actually installed. Set ML_LLM_KEY if your configured service requires it. Enable the advisor checkbox in the UI. Only use an endpoint authorized to receive evidence, including schema names; the objective and raw rows are not sent. These advisors cannot change the execution plan or execute code. All 23 prompt contracts are in agents/roles.py.

## 6. Local API deployment
Run classification or regression. Review results, approve model export, and save model.joblib in the project root. Never load untrusted joblib files. Launch a second terminal:
```powershell
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
```
On macOS/Linux replace the interpreter with .venv/bin/python. Open http://127.0.0.1:8000/docs and try POST /predict with:
```json
{"rows":[{"age":35,"monthly_spend":3500,"visits":7,"plan":"basic"}]}
```
This schema is for the demo churn model; use the actual feature names for your own model. The API is local only and lacks production authentication. Forecasting is exported as CSV, not through this API.

## 7. Container deployment (optional)
With Docker installed:
```bash
docker build -t mltantra .
docker run --rm -p 127.0.0.1:8501:8501 mltantra
```
This deploys the Studio locally, not a public service. Production hosting needs access controls, resource limits, secrets management and an approved deployment target.

## 8. Architecture and task map
- app.py — Streamlit data upload, configuration and results
- pipeline.py — sequential specialist task execution and state; actual Python ML operations
- agents/roles.py — 23 roles and system prompt generator
- agents/advisor.py — optional LLM specialist calls
- inference.py — reusable batch prediction and schema checks
- api.py — local FastAPI service
- tests/test_pipeline.py — classification, regression and forecasting smoke tests

Task order: orchestrator > business > ingestion > quality > EDA > problem > cleaning > splitting > features > strategy > training > tuning > evaluation > selection > explainability > governance > prediction > MLOps > API > UI > QA > monitoring > documentation.

The stages use one Python coordinator rather than 23 independent autonomous LLM workers. Some stages (governance, monitoring, deployment, documentation) report evidence or provide a template and require operator action. Optional LLM specialists advise but never execute generated code. This is a bounded MVP, not a full production AutoML system. Next iterations can use LangGraph for persistent state, routing and controlled retries and add MLflow, Optuna, group-aware splits, rolling seasonal baselines, fairness checks and live monitoring.

## 9. Tests
From the project folder, run the interpreter's `-m pytest -q` command. All demo data is synthetic. Real data may contain leakage, duplicate entities, imbalanced classes, irregular timelines or sensitive information. Exclude inappropriate features, verify split suitability and never rely on the scores alone. Random splits are for independent rows only. For time-dependent or grouped supervised records, use a different validation implementation before training. No universal minimum quality threshold or automatic production approval is implemented. Do not use this starter to make high-stakes individual decisions.
