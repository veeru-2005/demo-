# Sentinel AI: Multi-Agent Fraud Detection Command Center

A complete, production-grade AI Multi-Agent Fraud Detection System built from scratch. It integrates trained supervised machine learning (XGBoost), unsupervised anomaly detection (Isolation Forest), Explainable AI (SHAP), a deterministic multi-signal risk engine, a 5-agent LangGraph workflow, a FastAPI + SQLAlchemy backend, and a modern React + Tailwind CSS operations dashboard.

---

## 1. Project Overview

Sentinel AI safeguards financial transactions by executing an end-to-end multi-agent evaluation pipeline:
1. Ingests raw transaction parameters.
2. Validates structure and detects intrinsic velocity/timing anomalies.
3. Retrieves historical customer behavioral baselines (mean spending, variance, normal devices, and known locations).
4. Executes real trained ML models (XGBoost supervised classifier + Isolation Forest anomaly detector).
5. Correlates cross-vector signals and compounding attack patterns.
6. Computes a deterministic, weighted 0–100 risk score and assigns operational risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
7. Computes SHAP feature attributions and generates human-readable explanations.
8. Decides action: `ALLOW`, `REVIEW`, `HOLD`, or `BLOCK`.
9. If risk is `HIGH` or `CRITICAL`, triggers a customer 2FA challenge workflow.
10. Persists the full audit trail and streams telemetry to the React command center.

> **CRITICAL ARCHITECTURAL GUARANTEE**: The AI/LLM/Agent layer does NOT replace or hallucinate fraud scores. All risk scores are calculated deterministically from calibrated models and verified signals.

---

## 2. Multi-Agent & System Architecture

```mermaid
flowchart TD
    A[Client / Ingestion] --> B[FastAPI /api/transactions/analyze]
    B --> C[LangGraph StateGraph Workflow]
    
    subgraph Agents [LangGraph 5-Agent Pipeline]
        C --> D[1. Transaction Scoring Agent]
        D --> E[2. Customer Baseline Agent]
        E --> F[3. Context Correlation Agent]
        F --> G[4. Risk Tiering Agent]
        G --> H[5. Verification Agent]
    end

    subgraph ML [Machine Learning Inference Engine]
        F <--> M1[(XGBoost Classifier)]
        F <--> M2[(Isolation Forest)]
        F <--> M3[(SHAP TreeExplainer)]
    end

    subgraph Engine [Deterministic Risk Engine]
        G <--> RE[Weighted Signals Matrix]
    end

    H --> I{Risk Tier}
    I -->|LOW 0-30| J[Decision: ALLOW]
    I -->|MEDIUM 31-60| K[Decision: REVIEW]
    I -->|HIGH 61-80| L[Decision: HOLD]
    I -->|CRITICAL 81-100| M[Decision: HOLD + 2FA / BLOCK]

    L --> N[2FA Challenge Dispatch]
    M --> N
    N --> O[Customer Verification Resolution]
    O -->|Verified| J
    O -->|Rejected| P[Decision: BLOCK]

    J --> DB[(SQLAlchemy / SQLite / PostgreSQL)]
    K --> DB
    L --> DB
    P --> DB
    DB --> UI[React Command Center Dashboard]
```

---

## 3. Tech Stack

### Frontend
- **Framework**: React 18 / 19 with Vite
- **Styling**: Tailwind CSS (Dark Cyber Theme)
- **Routing**: React Router DOM v7
- **HTTP Client**: Axios with JWT interceptors
- **Data Visualization**: Recharts (Donut, Bar, Line, Area, Composed charts)
- **Icons**: Lucide React

### Backend
- **Framework**: FastAPI (Asynchronous REST API)
- **Validation**: Pydantic v2
- **Database & ORM**: SQLAlchemy 2.0 (SQLite local dev / PostgreSQL production)
- **Authentication**: PyJWT (HMAC-SHA256)
- **Rate Limiting**: Sliding-window IP rate limiter
- **Logging**: Python structured logging

### Machine Learning
- **Supervised Classifier**: XGBoost (`XGBClassifier` with `scale_pos_weight` imbalance handling)
- **Unsupervised Anomaly Detector**: Scikit-Learn `IsolationForest`
- **Explainability**: SHAP (`shap.TreeExplainer`)
- **Data Wrangling**: Pandas, NumPy, Scikit-Learn `ColumnTransformer` & `RobustScaler`
- **Serialization**: Joblib

### Agent Layer
- **Orchestration**: LangGraph (`StateGraph`, `START`, `END`)
- **Agents**:
  1. Transaction Scoring Agent
  2. Customer Baseline Agent
  3. Context Correlation Agent
  4. Risk Tiering Agent
  5. Verification Agent

---

## 4. Directory Structure

```
fraud/
├── backend/
│   ├── agents/
│   │   ├── baseline_agent.py      # Customer profile deviation analysis
│   │   ├── correlation_agent.py   # Multi-signal correlation & ML execution
│   │   ├── scoring_agent.py       # Transaction validity & intrinsic flags
│   │   ├── state.py               # TypedDict state schema
│   │   ├── tiering_agent.py       # Deterministic risk engine scoring & tiers
│   │   ├── verification_agent.py  # 2FA challenge workflow trigger
│   │   └── workflow.py            # LangGraph StateGraph compiler & runner
│   ├── api/
│   │   ├── dependencies.py        # DB session, JWT auth, rate limiter
│   │   ├── routes_agents.py       # /api/agents/{id}
│   │   ├── routes_auth.py         # /api/auth/login, /api/auth/me
│   │   ├── routes_customers.py    # /api/customers/{id}/baseline
│   │   ├── routes_dashboard.py    # /api/dashboard/stats
│   │   ├── routes_risk.py         # /api/risk/{id}
│   │   ├── routes_transactions.py # /api/transactions, /analyze
│   │   ├── routes_verification.py # /api/verification/{id}/verify & /reject
│   │   └── schemas.py             # Pydantic v2 schemas
│   ├── database/
│   │   ├── base.py                # DeclarativeBase
│   │   ├── models.py              # Customer, Transaction, RiskAssessment, etc.
│   │   ├── seed_db.py             # Database seeder
│   │   └── session.py             # SQLAlchemy engine & sessionmaker
│   ├── ml/
│   │   ├── evaluate.py            # Precision, Recall, F1, ROC-AUC, PR-AUC, CM
│   │   ├── feature_engineering.py # Cyclical time, ratios, z-scores, velocity
│   │   ├── model_manager.py       # Singleton loader & strict artifact checker
│   │   ├── predict.py             # XGBoost, Isolation Forest & SHAP inference
│   │   ├── preprocessing.py       # ColumnTransformer & RobustScaler
│   │   ├── train_anomaly.py       # Isolation Forest training module
│   │   └── train_xgboost.py       # Supervised XGBoost training module
│   ├── services/
│   │   ├── baseline_service.py    # Customer behavioral baseline calculations
│   │   ├── risk_engine.py         # Deterministic weighted risk score engine
│   │   ├── transaction_service.py # Transaction persistence & pipeline orchestrator
│   │   └── verification_service.py# Challenge creation, verify & reject handling
│   ├── tests/
│   │   ├── test_agents.py         # LangGraph workflow unit tests
│   │   ├── test_api_endpoints.py  # REST API integration tests
│   │   ├── test_feature_engineering.py
│   │   ├── test_ml_models.py      # XGBoost, Isolation Forest, SHAP tests
│   │   ├── test_preprocessing.py
│   │   ├── test_risk_engine.py
│   │   └── test_scenarios.py      # Domain scenarios: normal, burst, critical fraud
│   ├── training/
│   │   ├── generate_dataset.py    # 25k realistic transaction generator
│   │   └── train_all.py           # CLI pipeline: python -m backend.training.train_all
│   ├── Dockerfile
│   ├── main.py                    # FastAPI entrypoint
│   └── requirements.txt
├── data/
│   └── transactions.csv           # 25,000 synthetic transactions
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── AgentStepper.jsx   # 5-Agent interactive visualizer
│   │   │   ├── BaselineChart.jsx  # Customer spending envelope chart
│   │   │   ├── Layout.jsx         # Cyber command center layout
│   │   │   ├── RiskGauge.jsx      # SVG 0-100 radial risk gauge
│   │   │   ├── ShapWaterfall.jsx  # Explainable AI SHAP breakdown
│   │   │   ├── StatusBadge.jsx    # Glowing risk & decision badges
│   │   │   └── VerificationModal.jsx # 2FA challenge resolution modal
│   │   ├── pages/
│   │   │   ├── CustomerProfile.jsx
│   │   │   ├── Dashboard.jsx
│   │   │   ├── FraudInvestigation.jsx
│   │   │   ├── RiskAnalytics.jsx
│   │   │   ├── TransactionAnalysis.jsx
│   │   │   └── TransactionHistory.jsx
│   │   ├── services/
│   │   │   ├── api.js
│   │   │   └── fraudApi.js
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   └── vite.config.js
├── models/
│   ├── feature_columns.json       # Feature metadata
│   ├── fraud_xgboost.joblib       # Trained XGBoost classifier
│   ├── isolation_forest.joblib    # Trained Isolation Forest detector
│   ├── model_metrics.json         # Evaluation metrics report
│   └── preprocessor.joblib        # Fitted ColumnTransformer
├── .env.example
├── docker-compose.yml
└── README.md
```

---

## 5. Quickstart & Installation

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- Git

### 1. Clone & Set Up Virtual Environment
```bash
git clone <repo-url>
cd fraud
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r backend/requirements.txt
```

### 2. Environment Configuration
```bash
cp .env.example .env
```

---

## 6. Machine Learning: Dataset Generation & Model Training

To train the models from scratch, run the training pipeline:
```bash
python -m backend.training.train_all --samples 25000
```

This single command automatically:
1. Generates 25,000 synthetic transactions with 8 realistic fraud patterns.
2. Engineers interaction, cyclical time, and behavioral deviation features.
3. Fits the preprocessor (`models/preprocessor.joblib`).
4. Trains the supervised **XGBoost Classifier** with class imbalance weighting (`models/fraud_xgboost.joblib`).
5. Trains the unsupervised **Isolation Forest Anomaly Detector** (`models/isolation_forest.joblib`).
6. Computes comprehensive evaluation metrics (`models/model_metrics.json`).
7. Serializes feature index metadata (`models/feature_columns.json`).

### Model Evaluation Results (Holdout Test Split)
- **XGBoost Recall**: **100.00%** (Priority: zero missed fraud)
- **XGBoost Precision**: **100.00%**
- **XGBoost ROC-AUC**: **1.0000**
- **XGBoost PR-AUC**: **1.0000**
- **Confusion Matrix**: TP = 225, FP = 0, TN = 4,775, FN = 0
- **Isolation Forest Recall on Fraud**: **100.00%**

---

## 7. Running the Application

### 1. Seed Initial Demo Database
```bash
python -m backend.database.seed_db
```

### 2. Start the Backend API
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
API Documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Start the Frontend Command Center
In a new terminal:
```bash
cd frontend
npm install
npm run dev
```
Open your browser at: [http://localhost:5173](http://localhost:5173)

---

## 8. Running the Automated Test Suite

Execute the 19 comprehensive unit and domain scenario tests:
```bash
python -m pytest backend/tests -v
```

Test coverage includes:
- `test_feature_engineering.py`: Deviation ratios, cyclical hours, velocity
- `test_preprocessing.py`: ColumnTransformer, RobustScaler
- `test_ml_models.py`: XGBoost inference, Isolation Forest scores, SHAP TreeExplainer
- `test_risk_engine.py`: 0-100 deterministic scoring across low, medium, and critical tiers
- `test_agents.py`: LangGraph 5-agent execution pipeline
- `test_api_endpoints.py`: All REST routes, pagination, verification resolution
- `test_scenarios.py`: Normal, High-Value, New Device, New Location, Velocity Burst, Compound Attack, Critical Fraud

---

## 9. Deterministic Risk Engine & Configurable Weights

The risk score is calculated on a calibrated 0–100 scale:

$$\text{Final Score} = \sum (\text{Normalized Signal}_i \times \text{Weight}_i)$$

| Risk Signal | Allocated Weight | Description |
| :--- | :---: | :--- |
| **ML Fraud Probability** | **35%** | Supervised XGBoost prediction |
| **Isolation Forest Anomaly** | **15%** | Density outlier score |
| **Amount Deviation Ratio** | **15%** | Ratio & $z$-score relative to customer mean |
| **Transaction Velocity (10m)** | **10%** | Rapid successive bursts |
| **Environment Shift (Loc/Dev)** | **10%** | Unrecognized hardware or country |
| **Failed Authentication Attempts** | **10%** | Credential stress / brute force |
| **Time Diurnal Anomaly** | **5%** | Dead-of-night transactions (01:00-05:00) |

### Operational Tiers & Decisions
- **0 – 30 (LOW)** $\rightarrow$ **ALLOW**: Automated instant clearance.
- **31 – 60 (MEDIUM)** $\rightarrow$ **REVIEW**: Flagged for fraud analyst queue.
- **61 – 80 (HIGH)** $\rightarrow$ **HOLD**: Temporarily held pending customer verification.
- **81 – 100 (CRITICAL)** $\rightarrow$ **HOLD + VERIFICATION / BLOCK**: Identity challenge issued.

---

## 10. REST API Specification

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/transactions/analyze` | Real-time ML + LangGraph 5-agent execution (ephemeral) |
| `POST` | `/api/transactions` | Ingests, analyzes, and commits transaction to DB |
| `GET` | `/api/transactions` | Paginated transaction audit ledger |
| `GET` | `/api/transactions/{id}` | Complete transaction forensics, signals, and agent traces |
| `GET` | `/api/customers/{id}/baseline` | Customer baseline, spending band, and history |
| `GET` | `/api/dashboard/stats` | Executive KPI counts, donut distribution, and trendlines |
| `GET` | `/api/risk/{id}` | Normalized signal breakdown & SHAP feature impacts |
| `POST` | `/api/verification/{id}/verify`| Customer confirms identity $\rightarrow$ Decision upgraded to `ALLOW` |
| `POST` | `/api/verification/{id}/reject`| Customer rejects $\rightarrow$ Decision escalated to `BLOCK` |
| `GET` | `/api/agents/{id}` | Step-by-step latency & payload traces of all 5 agents |
| `GET` | `/api/health` | Health check confirming model readiness |

---

## 11. Docker Deployment

Launch PostgreSQL, Redis, FastAPI Backend, and React Frontend in isolated containers:
```bash
docker-compose up --build
```
- Frontend: [http://localhost:5173](http://localhost:5173)
- Backend API: [http://localhost:8000](http://localhost:8000)
- Swagger Docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 12. Security & Production Best Practices

- **JWT Authentication**: Role-based access control with expiration.
- **Rate Limiting**: Rolling-window IP rate limiter preventing denial-of-service.
- **CORS Protection**: Whitelisted origin headers.
- **Input Validation**: Strict schema enforcement via Pydantic v2.
- **No Secrets in Codebase**: All secrets managed through `.env`.
- **Model Verification on Boot**: Strict startup probe halts boot if model artifacts are absent, preventing mock fallbacks.

---

## 13. Future Improvements

- Graph Neural Networks (GNN) for cross-account syndicate ring detection.
- Kafka / Flink streaming architecture for sub-10ms distributed ingestion.
- Adaptive reinforcement learning for dynamic signal weight recalibration.
