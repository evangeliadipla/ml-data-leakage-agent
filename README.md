# 🤖 Autonomous Data Leakage Agent for ML & NLP Pipelines

An automated agent system designed to inspect, detect, correct, and verify data leakage vulnerabilities in Machine Learning and Natural Language Processing pipelines.

## 📌 Problem & Overview
Data leakage is one of the most critical issues in production ML systems, causing overly optimistic validation metrics that fail in real-world deployment. This project implements an autonomous agent workflow that scans code execution pipelines to identify premature data transformations, target leakage, and feature overlap prior to data splitting.

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **ML & NLP Frameworks:** Scikit-Learn, PyTorch, NLTK / Transformers
* **Analysis & Verification:** AST Parsing, Dynamic Pipeline Inspection
* **Documentation:** LaTeX (`/docs/main.tex`)

## 💡 Core Architecture & Features
1. **Pipeline Inspection:** AST and execution-flow parsing to map data preprocessing steps against train/test split points.
2. **Leakage Detection Engine:** Identifies critical flaws (e.g., fitting scalers/vectorizers on full datasets prior to splitting).
3. **Automated Remediation:** Generates corrected pipeline flows to guarantee independent feature transformation.
4. **Experimental Verification:** Evaluated across both Tabular (Breast Cancer dataset) and NLP (SMS Spam classification) pipelines.

## 📁 Repository Structure
* `/src/`: Core Python experiments and pipeline parsing logic.
* `/docs/`: Thesis document written in LaTeX.