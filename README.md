# Wrist ICU

## AI-Based Early Warning and Non-Invasive Glucose Trend Prediction System Using Apple Watch Ultra 2

> **Research Disclaimer:** Wrist ICU is a biomedical AI research project. It does NOT claim certified medical glucose measurement or guaranteed cardiac arrest prediction. It functions as an AI-powered health risk estimation and early warning system based on wearable biosignal analysis.

---

## Overview

**Wrist ICU** is a biomedical AI research project designed for **Apple Watch Ultra 2**. The system aims to create an intelligent early warning wearable platform capable of analyzing physiological biosignals to estimate health deterioration risks and predict glucose trends using Artificial Intelligence and Machine Learning techniques.

The system analyzes:
- Heart Rate (HR)
- Heart Rate Variability (HRV)
- ECG patterns
- Blood Oxygen (SpO₂)
- Motion & Activity
- Sleep behavior
- Skin-related signals

---

## Main Features

| Feature | Description |
|---------|-------------|
| Heart Rate Monitoring | Continuous HR tracking and anomaly detection |
| HRV Analysis | RMSSD-based autonomic nervous system assessment |
| ECG Pattern Analysis | Arrhythmia and irregular rhythm detection |
| SpO₂ Monitoring | Blood oxygen saturation with threshold alerts |
| Motion & Fall Detection | Accelerometer-based activity and fall detection |
| Sleep Monitoring | Sleep stage analysis and apnea pattern detection |
| AI-Based Risk Score | Real-time 0–100 risk score from multi-signal fusion |
| Glucose Trend Prediction | Non-invasive glucose trend estimation via biosignals |
| Emergency Alerts | Multi-level smart alert system with emergency contacts |
| HealthKit Integration | Full Apple HealthKit read/write integration |

---

## Risk Score System

```
Risk Score (0–100)
│
├── 0–29   ██ Safe          → Normal monitoring
├── 30–59  ██ Watch         → Soft alert + review
├── 60–79  ██ Warning       → Strong alert + guidance
└── 80–100 ██ Critical      → Emergency alert + SOS
```

### Score Computation

```
Risk Score = Σ (Wᵢ × Nᵢ) + AI_Bonus

Signal Weights:
  HRV (RMSSD)        → 25%
  ECG Pattern        → 20%
  SpO₂               → 20%
  HR Delta (change)  → 15%
  Glucose Trend      → 12%
  Respiratory Rate   → 8%
```

---

## Non-Invasive Glucose Trend Prediction

The system estimates glucose **trends** (rising / stable / falling) — not absolute values — using:

- **PPG signal** from optical heart rate sensor
- **Skin temperature** variations
- **HRV patterns** correlated with hypoglycemia
- **Motion context** (post-exercise glucose dip)
- **LSTM model** trained on paired biosignal + CGM datasets

> Output: Trend direction + confidence score. Validated against CGM devices (Dexcom G7 / Libre 3) via HealthKit.

---

## AI Architecture

```
Input: 60 time-steps × 7 biosignal features (last 5 minutes)
       ↓
LSTM Layer 1: 128 units (return_sequences=True)
       ↓
Dropout: 0.3
       ↓
LSTM Layer 2: 64 units
       ↓
Dense: 32 units (ReLU activation)
       ↓
Output: Risk Probability (0.0–1.0) + Glucose Trend
```

Deployed on-device using **Core ML** — no internet required, full privacy.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   WRIST ICU SYSTEM                       │
├──────────────┬──────────────────┬───────────────────────┤
│  DATA LAYER  │   AI ENGINE      │   ALERT LAYER         │
├──────────────┼──────────────────┼───────────────────────┤
│ Watch Sensors│ LSTM Model       │ Haptic Feedback        │
│ HealthKit    │ Risk Score Calc  │ Sound Alert            │
│ CGM (Libre/  │ Glucose Trend    │ Push Notification      │
│  Dexcom)     │ Pattern Detect   │ Emergency SMS + SOS    │
└──────────────┴──────────────────┴───────────────────────┘
```

---

## Technologies

| Layer | Technology |
|-------|-----------|
| Wearable | Apple Watch Ultra 2 |
| iOS/watchOS | Swift, SwiftUI, WatchConnectivity |
| Health Data | Apple HealthKit |
| On-Device AI | Core ML |
| Model Training | Python, TensorFlow, PyTorch |
| Signal Processing | NumPy, SciPy, BioSPPy |
| Data Sources | MIMIC-IV, PTB-XL, PhysioNet |

---

## Project Structure

```
WristICU/
├── README.md
├── SYSTEM_DESIGN.md
├── ios-app/                    # Swift iOS Application
│   ├── WristICU/
│   │   ├── Views/
│   │   ├── Models/
│   │   ├── Services/
│   │   │   ├── HealthKitService.swift
│   │   │   ├── RiskScoreEngine.swift
│   │   │   └── AlertService.swift
│   │   └── ML/
│   │       └── WristICU.mlmodel
│   └── WristICU Watch App/
│       ├── ComplicationView.swift
│       ├── DashboardView.swift
│       └── SensorEngine.swift
├── ml-model/                   # Python AI Model
│   ├── data/
│   ├── notebooks/
│   ├── src/
│   │   ├── risk_score.py
│   │   ├── lstm_model.py
│   │   ├── glucose_predictor.py
│   │   └── signal_processor.py
│   ├── train.py
│   ├── evaluate.py
│   └── export_coreml.py
└── docs/
    ├── research_paper_draft.md
    └── validation_results/
```

---

## Research Datasets

| Dataset | Source | Usage |
|---------|--------|-------|
| MIMIC-IV | PhysioNet | ICU vital signs for LSTM training |
| PTB-XL | PhysioNet | 21,000 ECG recordings |
| Apple Heart Study | Stanford | Afib detection patterns |
| D1NAMO | Public | Wearable + CGM paired data |

---

## Project Roadmap

- [x] System design & architecture
- [ ] **Phase 1** — watchOS sensor data collection app
- [ ] **Phase 2** — LSTM model training (MIMIC-IV)
- [ ] **Phase 3** — Core ML integration + Risk Score engine
- [ ] **Phase 4** — Glucose trend predictor
- [ ] **Phase 5** — Alert system + Emergency SOS
- [ ] **Phase 6** — Validation against medical-grade devices
- [ ] **Phase 7** — Research paper submission

---

## Ethical Considerations

- All biosignal data processed **on-device** — no cloud transmission
- User consent required before any monitoring
- Classified as **Wellness/Research Tool**, not a certified medical device
- Does not replace professional medical advice or diagnosis

---

*Wrist ICU — Biomedical Engineering Research Project | 2026*
*Powered by Apple Watch Ultra 2 + AI*
