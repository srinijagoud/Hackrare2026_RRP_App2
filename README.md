# RRP Predictive Decision Support Engine (2026)

# The Problem
Recurrent Respiratory Papillomatosis (RRP) is a rare disease where benign tumors grow in the airway. Patients often undergo hundreds of surgeries in their lifetime. Currently, there is no standardized way for surgeons to predict which systemic therapies (like Papzimeos or INO-3107) will work best for a specific patient's phenotype.

# The Solution
This AI-powered dashboard helps surgeons transition from "Reactive Surgery" to "Predictive Medicine." It uses a Hybrid Intelligence approach:
Phenotype Matching: Uses the PyHPO library to match a patient's symptoms (standardized via NIH HPO API) against a historical clinical dataset.
Clinical Risk Stratification: Calculates a Criticality Index based on the patient's ISI (Inter-Surgical Interval) and age.
LLM Reasoning: Leverages Gemini 3.1 Flash to rank the most effective therapies for 2026 based on the "Plausible Mechanism" framework.

# Technical Architecture
Frontend: Streamlit (Python)
Ontology Engine: PyHPO (Human Phenotype Ontology)
Symptom Standardization: NIH Clinical Tables API (Real-time HPO lookup)
Reasoning Engine: Google Gemini 3.1 Flash
Data Layer: Localized RRP Patient Historical Dataset (.csv)
