# Data Quality Remediation in Tabular Machine Learning: A Systematic Experimental Study

## Project Overview

This platform is a comprehensive, research-oriented web application designed to systematically study how different data quality problems affect machine learning performance, and how effective various remediation strategies are at recovering that performance. 

It provides an end-to-end pipeline allowing researchers to:
1. **Profile Data**: Upload tabular datasets and automatically detect schemas and statistical profiles.
2. **Inject Controlled Corruption**: Synthetically corrupt data using predefined algorithms (e.g., injecting missing values, creating outliers, dropping minority classes) at a configurable severity rate.
3. **Apply Remediation**: Utilize mathematical and algorithmic strategies (e.g., KNN imputation, IQR clipping, SMOTE) to attempt to fix the corrupted data.
4. **Evaluate Performance**: Automatically train chosen Machine Learning models (Logistic Regression, Random Forest, Decision Trees, etc.) on three distinct streams:
   - **Baseline** (Clean, original data)
   - **Corrupted** (Data injected with quality issues)
   - **Remediated** (Corrupted data that underwent automated remediation)
5. **Analyze Results**: View detailed statistical comparisons (McNemar's test) and interpret model predictions using SHAP (SHapley Additive exPlanations) values to understand how data quality affects feature importance.

## System Architecture & Workflow

```mermaid
graph TD
    %% User Inputs
    User([Researcher]) -->|Uploads CSV| UI[React Frontend]
    UI -->|API Request| Profiler[Data Profiler]
    
    %% Setup
    Profiler -->|Returns Schema| Config[Experiment Configuration]
    Config -->|Selects DQ Problem, Severity, Remediation, Model| Orchestrator[Research Orchestrator]
    
    %% Core Research Loop
    subgraph Core ML Pipeline
        Orchestrator --> Baseline[1. Baseline Pipeline<br/>Train/Test on Original Data]
        
        Orchestrator --> Corrupter[Data Corrupter]
        Corrupter -->|Injects Errors| Corrupted[2. Corrupted Pipeline<br/>Train/Test on Broken Data]
        
        Corrupter --> Remediator[Data Remediator]
        Remediator -->|Applies Fix| Remediated[3. Remediated Pipeline<br/>Train/Test on Fixed Data]
    end
    
    %% Evaluation
    Baseline --> Evaluator[ML Evaluator]
    Corrupted --> Evaluator
    Remediated --> Evaluator
    
    %% Analysis
    Evaluator --> Stats[Statistical Analysis<br/>McNemar's Test]
    Evaluator --> Shap[SHAP Explainability]
    
    %% Output
    Stats --> Output[Grouped Results Payload]
    Shap --> Output
    Output --> Database[(SQLite History DB)]
    Output --> UI
```

## Technology Stack

- **Frontend:** React, TypeScript, Vite, Tailwind CSS, Recharts
- **Backend:** Python, FastAPI, Scikit-Learn, Pandas, SHAP, Statsmodels
- **Storage:** SQLite (For experiment history tracking)

## Running the Platform

**1. Start the Backend:**
```bash
cd platform_core
uvicorn api:app --reload --port 8000
```

**2. Start the Frontend:**
```bash
cd frontend
npm install
npm run dev
```

Navigate to `http://localhost:5173/` in your browser.
