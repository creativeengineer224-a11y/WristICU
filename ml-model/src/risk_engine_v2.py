"""
Wrist ICU — Clinical-Grade Risk Engine v2
==========================================
AI-powered health deterioration risk estimation from wearable biosignals.

Pipeline:
  1. Signal Validation     — physiological range checks
  2. Signal Confidence     — motion & staleness penalties
  3. Clinical Risk         — per-signal 0-100 risk curves
  4. Baseline Adjustment   — personalized deviation scoring
  5. Trend Analysis        — temporal deterioration detection
  6. Multimodal Fusion     — agreement-weighted score
  7. Emergency Override    — hard floors for life-threatening patterns

RESEARCH USE ONLY. Not a diagnostic tool. Not a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Enums
# ══════════════════════════════════════════════════════════════════════════════

class RiskLevel(Enum):
    SAFE     = "SAFE"
    WATCH    = "WATCH"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


class GlucoseTrend(Enum):
    RISING  = "rising"
    STABLE  = "stable"
    FALLING = "falling"


# ══════════════════════════════════════════════════════════════════════════════
# Data Models
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class HealthSnapshot:
    """One point-in-time reading from Apple Watch Ultra 2 + optional CGM."""
    heart_rate_bpm:    float
    hrv_rmssd_ms:      float
    spo2_percent:      float
    glucose_mg_dl:     float
    respiratory_rate:  float
    skin_temperature_c:float
    motion_level:      float          # 0.0 = still → 1.0 = vigorous motion
    timestamp:         datetime = field(default_factory=datetime.now)


@dataclass
class PersonalBaseline:
    """User's known-normal values for personalized risk adjustment."""
    resting_hr:     Optional[float] = None   # BPM
    normal_hrv:     Optional[float] = None   # ms
    normal_spo2:    Optional[float] = None   # %
    normal_glucose: Optional[float] = None   # mg/dL


@dataclass
class ValidationResult:
    is_valid: bool
    reason:   str = ""


@dataclass
class SignalConfidence:
    score:   float                            # 0.0–1.0
    reasons: list[str] = field(default_factory=list)


@dataclass
class TrendAnalysis:
    rising_hr:             bool         = False
    falling_hrv:           bool         = False
    falling_spo2:          bool         = False
    glucose_trend:         GlucoseTrend = GlucoseTrend.STABLE
    worsening_multimodal:  bool         = False
    trend_risk_bonus:      float        = 0.0
    details:               list[str]    = field(default_factory=list)


@dataclass
class OverrideResult:
    applied:       bool
    min_score:     float
    forced_level:  Optional[RiskLevel]
    reason:        str


@dataclass
class ClinicalExplanation:
    """Structured, doctor-readable explanation of the risk score."""
    summary:            str          # One-sentence risk summary
    clinical_reasoning: str          # Full narrative explaining the finding
    recommended_action: str          # What the user should do next
    limitations:        list[str]    # Confidence caveats and research disclaimers


@dataclass
class RiskEngineResult:
    risk_score:          float           # 0–100
    risk_level:          RiskLevel
    confidence_score:    float           # 0–1 mean across valid signals
    invalid_signals:     list[str]
    active_risk_factors: list[str]
    clinical_explanation: ClinicalExplanation
    signal_risks:        dict[str, float]
    trend:               TrendAnalysis
    override:            OverrideResult


# ══════════════════════════════════════════════════════════════════════════════
# Layer 1 — Signal Validation
# ══════════════════════════════════════════════════════════════════════════════

# Physiologically impossible values → sensor error / artifact
_VALID_RANGES: dict[str, tuple[float, float]] = {
    "heart_rate_bpm":     (25.0,  230.0),
    "hrv_rmssd_ms":       (0.001, 500.0),  # must be strictly positive
    "spo2_percent":       (50.0,  100.0),
    "glucose_mg_dl":      (20.0,  600.0),
    "respiratory_rate":   (4.0,   60.0),
    "skin_temperature_c": (20.0,  45.0),
}


def validate_signals(snap: HealthSnapshot) -> dict[str, ValidationResult]:
    results: dict[str, ValidationResult] = {}
    for signal, (lo, hi) in _VALID_RANGES.items():
        val = getattr(snap, signal)
        if lo <= val <= hi:
            results[signal] = ValidationResult(is_valid=True)
        else:
            results[signal] = ValidationResult(
                is_valid=False,
                reason=f"{val} outside physiological range [{lo}, {hi}]",
            )
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Layer 2 — Signal Confidence
# ══════════════════════════════════════════════════════════════════════════════

# Optical sensors (HR, HRV, SpO2) degrade under motion
_MOTION_SENSITIVE = {"heart_rate_bpm", "hrv_rmssd_ms", "spo2_percent"}

_STALE_WARN_SEC = 120    # confidence starts dropping
_STALE_MAX_SEC  = 300    # confidence hits minimum


def compute_signal_confidence(
    signal: str,
    snap:   HealthSnapshot,
    now:    datetime,
) -> SignalConfidence:
    """
    Returns 0.0–1.0 confidence for a single signal.
    Penalties:
      - Staleness: reading is > 2 min old → gradual decay to 0.3 at 5 min
      - Motion:    high motion degrades optical sensor accuracy
    """
    score   = 1.0
    reasons : list[str] = []

    age = (now - snap.timestamp).total_seconds()
    if age > _STALE_MAX_SEC:
        score *= 0.30
        reasons.append(f"stale {age:.0f}s")
    elif age > _STALE_WARN_SEC:
        decay  = (age - _STALE_WARN_SEC) / (_STALE_MAX_SEC - _STALE_WARN_SEC)
        score *= 1.0 - 0.70 * decay
        reasons.append(f"aging {age:.0f}s")

    if signal in _MOTION_SENSITIVE:
        m = snap.motion_level
        if m >= 0.70:
            score *= 0.40
            reasons.append("very high motion")
        elif m >= 0.40:
            score *= 0.70
            reasons.append("high motion")

    return SignalConfidence(score=round(max(score, 0.05), 3), reasons=reasons)


# ══════════════════════════════════════════════════════════════════════════════
# Layer 3 — Clinical Risk Curves  (0 = safe → 100 = critical)
# ══════════════════════════════════════════════════════════════════════════════

def _interp(val: float, x0: float, x1: float, y0: float, y1: float) -> float:
    """Linear interpolation, output clamped to [min(y0,y1), max(y0,y1)]."""
    t = (val - x0) / (x1 - x0) if x1 != x0 else 1.0
    t = max(0.0, min(1.0, t))
    return y0 + t * (y1 - y0)


def _risk_heart_rate(bpm: float) -> float:
    """
    Both bradycardia and tachycardia carry risk.
    Normal zone 60–100 BPM = 0 risk.
    """
    if 60.0 <= bpm <= 100.0:
        return 0.0
    if bpm < 60.0:
        if bpm <= 40.0: return 100.0
        if bpm <= 50.0: return _interp(bpm, 40.0, 50.0, 100.0, 65.0)
        return              _interp(bpm, 50.0, 60.0,  65.0,  0.0)
    # tachycardia
    if bpm >= 160.0: return 100.0
    if bpm >= 140.0: return _interp(bpm, 140.0, 160.0, 75.0, 100.0)
    if bpm >= 120.0: return _interp(bpm, 120.0, 140.0, 40.0,  75.0)
    return                  _interp(bpm, 100.0, 120.0,  0.0,  40.0)


def _risk_hrv(rmssd_ms: float) -> float:
    """
    Lower RMSSD = higher autonomic stress.
    < 20 ms = clinically significant suppression.
    """
    if rmssd_ms >= 60.0: return 0.0
    if rmssd_ms <= 10.0: return 100.0
    if rmssd_ms <= 20.0: return _interp(rmssd_ms, 10.0, 20.0, 100.0, 72.0)
    return                      _interp(rmssd_ms, 20.0, 60.0,  72.0,  0.0)


def _risk_spo2(pct: float) -> float:
    """
    Normal ≥ 95 %. Below 88 % = hypoxia. Below 82 % = severe hypoxia.
    """
    if pct >= 95.0: return 0.0
    if pct <= 80.0: return 100.0
    if pct <= 88.0: return _interp(pct, 80.0, 88.0, 100.0, 72.0)
    return                 _interp(pct, 88.0, 95.0,  72.0,  0.0)


def _risk_glucose(mg_dl: float) -> float:
    """
    Hypoglycemia (< 70) and hyperglycemia (> 180) both pose risk.
    Severe hypo (< 54) and extreme hyper (> 300) are critical.
    """
    if 70.0 <= mg_dl <= 180.0:
        return 0.0
    # Hypoglycemia
    if mg_dl < 70.0:
        if mg_dl <= 40.0: return 100.0
        if mg_dl <= 54.0: return _interp(mg_dl, 40.0, 54.0, 100.0, 80.0)
        return                   _interp(mg_dl, 54.0, 70.0,  80.0,  0.0)
    # Hyperglycemia
    if mg_dl >= 400.0: return 100.0
    if mg_dl >= 300.0: return _interp(mg_dl, 300.0, 400.0, 72.0, 100.0)
    return                    _interp(mg_dl, 180.0, 300.0,  0.0,  72.0)


def _risk_respiratory(rate: float) -> float:
    """Normal adult: 12–20 breaths/min."""
    if 12.0 <= rate <= 20.0: return 0.0
    if rate >= 35.0 or rate <= 5.0: return 100.0
    if rate > 20.0: return _interp(rate, 20.0, 35.0,  0.0, 100.0)
    return                 _interp(rate,  5.0, 12.0, 100.0,   0.0)


def _risk_skin_temp(temp_c: float) -> float:
    """
    Normal skin temperature 33–37 °C.
    Fever indicator > 38 °C. Hypothermia risk < 32 °C.
    """
    if 33.0 <= temp_c <= 37.0: return 0.0
    if temp_c >= 40.0 or temp_c <= 29.0: return 100.0
    if temp_c > 37.0: return _interp(temp_c, 37.0, 40.0,  0.0, 100.0)
    return                   _interp(temp_c, 29.0, 33.0, 100.0,   0.0)


_RISK_FN = {
    "heart_rate_bpm":     _risk_heart_rate,
    "hrv_rmssd_ms":       _risk_hrv,
    "spo2_percent":       _risk_spo2,
    "glucose_mg_dl":      _risk_glucose,
    "respiratory_rate":   _risk_respiratory,
    "skin_temperature_c": _risk_skin_temp,
}


def compute_signal_risks(snap: HealthSnapshot) -> dict[str, float]:
    return {sig: fn(getattr(snap, sig)) for sig, fn in _RISK_FN.items()}


# ══════════════════════════════════════════════════════════════════════════════
# Layer 4 — Personalized Baseline Adjustment
# ══════════════════════════════════════════════════════════════════════════════

def apply_baseline_adjustment(
    risks:    dict[str, float],
    snap:     HealthSnapshot,
    baseline: PersonalBaseline,
) -> dict[str, float]:
    """
    Increase per-signal risk when the current value deviates significantly
    from the user's personal normal. Cap bonus at +20 per signal.
    Only penalizes deviation in the risky direction.
    """
    adjusted = dict(risks)

    def _bonus(current: float, normal: float, scale: float) -> float:
        return min(abs(current - normal) / scale * 20.0, 20.0)

    if baseline.resting_hr is not None:
        adjusted["heart_rate_bpm"] = min(
            adjusted["heart_rate_bpm"] + _bonus(snap.heart_rate_bpm, baseline.resting_hr, 20.0),
            100.0,
        )
    if baseline.normal_hrv is not None and snap.hrv_rmssd_ms < baseline.normal_hrv:
        adjusted["hrv_rmssd_ms"] = min(
            adjusted["hrv_rmssd_ms"] + _bonus(snap.hrv_rmssd_ms, baseline.normal_hrv, 15.0),
            100.0,
        )
    if baseline.normal_spo2 is not None and snap.spo2_percent < baseline.normal_spo2:
        adjusted["spo2_percent"] = min(
            adjusted["spo2_percent"] + _bonus(snap.spo2_percent, baseline.normal_spo2, 3.0),
            100.0,
        )
    if baseline.normal_glucose is not None:
        adjusted["glucose_mg_dl"] = min(
            adjusted["glucose_mg_dl"] + _bonus(snap.glucose_mg_dl, baseline.normal_glucose, 30.0),
            100.0,
        )

    return adjusted


# ══════════════════════════════════════════════════════════════════════════════
# Layer 5 — Trend Analysis
# ══════════════════════════════════════════════════════════════════════════════

def _monotone_rising(values: list[float], min_total: float = 0.0) -> bool:
    return (
        len(values) >= 3
        and all(values[i] < values[i + 1] for i in range(len(values) - 1))
        and (values[-1] - values[0]) >= min_total
    )


def _monotone_falling(values: list[float], min_total: float = 0.0) -> bool:
    return (
        len(values) >= 3
        and all(values[i] > values[i + 1] for i in range(len(values) - 1))
        and (values[0] - values[-1]) >= min_total
    )


def analyze_trends(history: list[HealthSnapshot]) -> TrendAnalysis:
    """
    Detect worsening trends across the last 5 snapshots.
    Requires ≥ 3 snapshots; returns no-trend result if history is short.
    Trend bonus capped at 20 points to prevent history from dominating.
    """
    result = TrendAnalysis()
    if len(history) < 3:
        return result

    recent = history[-5:]
    hrs    = [s.heart_rate_bpm  for s in recent]
    hrvs   = [s.hrv_rmssd_ms    for s in recent]
    spo2s  = [s.spo2_percent     for s in recent]
    glcs   = [s.glucose_mg_dl    for s in recent]

    bonus = 0.0

    if _monotone_rising(hrs, min_total=10.0):
        result.rising_hr = True
        result.details.append(f"HR rising {hrs[0]:.0f} to {hrs[-1]:.0f} BPM")
        bonus += 5.0

    if _monotone_falling(hrvs, min_total=5.0):
        result.falling_hrv = True
        result.details.append(f"HRV falling {hrvs[0]:.0f} to {hrvs[-1]:.0f} ms")
        bonus += 5.0

    if _monotone_falling(spo2s, min_total=1.5):
        result.falling_spo2 = True
        result.details.append(f"SpO2 falling {spo2s[0]:.1f} to {spo2s[-1]:.1f}%")
        bonus += 8.0

    if _monotone_rising(glcs, min_total=20.0):
        result.glucose_trend = GlucoseTrend.RISING
        result.details.append(f"Glucose rising {glcs[0]:.0f} to {glcs[-1]:.0f} mg/dL")
        bonus += 4.0
    elif _monotone_falling(glcs, min_total=20.0):
        result.glucose_trend = GlucoseTrend.FALLING
        result.details.append(f"Glucose falling {glcs[0]:.0f} to {glcs[-1]:.0f} mg/dL")
        bonus += 4.0

    worsening = sum([
        result.rising_hr,
        result.falling_hrv,
        result.falling_spo2,
        result.glucose_trend != GlucoseTrend.STABLE,
    ])
    if worsening >= 2:
        result.worsening_multimodal = True
        result.details.append(f"Multimodal deterioration ({worsening} signals)")
        bonus += 8.0

    result.trend_risk_bonus = min(bonus, 20.0)
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Layer 6 — Multimodal Fusion
# ══════════════════════════════════════════════════════════════════════════════

# Glucose weighted 0.18 — project focus on glucose + cardiac monitoring.
# Must sum exactly to 1.0.
_WEIGHTS: dict[str, float] = {
    "hrv_rmssd_ms":       0.20,
    "spo2_percent":       0.20,
    "glucose_mg_dl":      0.18,
    "heart_rate_bpm":     0.17,
    "respiratory_rate":   0.13,
    "skin_temperature_c": 0.12,
}
assert abs(sum(_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

_ABNORMAL_THRESHOLD = 35.0   # signal risk above this → counts as "abnormal"


def fuse_signals(
    signal_risks:  dict[str, float],
    confidences:   dict[str, SignalConfidence],
    validation:    dict[str, ValidationResult],
) -> tuple[float, list[str]]:
    """
    Confidence-weighted fusion of per-signal risks.

    Steps:
      1. Exclude invalid signals; redistribute their weight proportionally.
      2. Scale each signal's contribution by its confidence score.
      3. Add multimodal agreement bonus when multiple signals are abnormal:
           2 abnormal → +5   (agreement starts mattering)
           3 abnormal → +12  (clear multi-system involvement)
           4+ abnormal → +22 (system-wide deterioration)
      Single-signal spikes are dampened; broad agreement amplifies risk.
    """
    effective: dict[str, float] = {}   # signal → effective weight
    active_factors: list[str]  = []

    # Step 1 & 2: compute effective weights (w × confidence) for valid signals
    for sig, w in _WEIGHTS.items():
        if not validation.get(sig, ValidationResult(True)).is_valid:
            continue
        conf = confidences.get(sig, SignalConfidence(1.0)).score
        effective[sig] = w * conf

    if not effective:
        return 0.0, []

    total_weight = sum(effective.values())
    weighted_sum = sum(effective[s] * signal_risks[s] for s in effective)
    base_score   = weighted_sum / total_weight   # normalized to [0, 100]

    # Step 3: multimodal agreement bonus
    abnormal_count = sum(
        1 for s in effective
        if signal_risks.get(s, 0.0) >= _ABNORMAL_THRESHOLD
    )
    if abnormal_count >= 4:
        fusion_bonus = 22.0
    elif abnormal_count >= 3:
        fusion_bonus = 12.0
    elif abnormal_count >= 2:
        fusion_bonus = 5.0
    else:
        fusion_bonus = 0.0

    fused = min(base_score + fusion_bonus, 100.0)

    # Collect active risk factors for the result explanation
    for sig in effective:
        r = signal_risks.get(sig, 0.0)
        if r >= _ABNORMAL_THRESHOLD:
            active_factors.append(f"{sig}: {r:.0f}/100")

    return round(fused, 1), active_factors


# ══════════════════════════════════════════════════════════════════════════════
# Layer 7 — Emergency Override
# ══════════════════════════════════════════════════════════════════════════════

def check_emergency_override(
    snap:         HealthSnapshot,
    signal_risks: dict[str, float],
    validation:   dict[str, ValidationResult],
) -> OverrideResult:
    """
    Impose a minimum score floor for life-threatening physiological patterns.

    Priority (highest first):
      1. Severe hypoxia            SpO2 < 82 %           → CRITICAL  floor 85
      2. Severe hypoglycemia       Glucose < 40 mg/dL    → CRITICAL  floor 85
      3. 3+ signals critical (≥75) multimodal             → CRITICAL  floor 82
      4. Moderate hypoxia          SpO2 < 88 %            → WARNING   floor 68
      5. Moderate hypoglycemia     Glucose < 54 mg/dL    → WARNING   floor 68
      6. Dangerous HR + HRV supp.  HR>150 & HRV<15       → WARNING   floor 65

    Single isolated spikes (glucose alone, HR alone) cannot reach CRITICAL
    unless the value itself is extreme (rules 1 or 2 above).
    """
    def _valid(sig: str) -> bool:
        return validation.get(sig, ValidationResult(True)).is_valid

    # Rule 1 — severe hypoxia
    if _valid("spo2_percent") and snap.spo2_percent < 82.0:
        return OverrideResult(True, 85.0, RiskLevel.CRITICAL,
            f"Severe hypoxia: SpO2 = {snap.spo2_percent:.1f}%")

    # Rule 2 — severe hypoglycemia
    if _valid("glucose_mg_dl") and snap.glucose_mg_dl < 40.0:
        return OverrideResult(True, 85.0, RiskLevel.CRITICAL,
            f"Severe hypoglycemia: glucose = {snap.glucose_mg_dl:.0f} mg/dL")

    # Rule 3 — three or more critical signals
    critical_signals = [
        s for s, r in signal_risks.items()
        if r >= 75.0 and _valid(s)
    ]
    if len(critical_signals) >= 3:
        return OverrideResult(True, 82.0, RiskLevel.CRITICAL,
            f"Multimodal critical: {', '.join(critical_signals)}")

    # Rule 4 — moderate hypoxia
    if _valid("spo2_percent") and snap.spo2_percent < 88.0:
        return OverrideResult(True, 68.0, RiskLevel.WARNING,
            f"Hypoxia: SpO2 = {snap.spo2_percent:.1f}%")

    # Rule 5 — moderate hypoglycemia
    if _valid("glucose_mg_dl") and snap.glucose_mg_dl < 54.0:
        return OverrideResult(True, 68.0, RiskLevel.WARNING,
            f"Hypoglycemia: glucose = {snap.glucose_mg_dl:.0f} mg/dL")

    # Rule 6 — dangerous HR + autonomic collapse
    hr_dangerous  = _valid("heart_rate_bpm") and (snap.heart_rate_bpm > 150.0 or snap.heart_rate_bpm < 40.0)
    hrv_suppressed = _valid("hrv_rmssd_ms") and 0.0 < snap.hrv_rmssd_ms < 15.0
    if hr_dangerous and hrv_suppressed:
        return OverrideResult(True, 65.0, RiskLevel.WARNING,
            f"Dangerous HR ({snap.heart_rate_bpm:.0f} BPM) + HRV suppression ({snap.hrv_rmssd_ms:.1f} ms)")

    return OverrideResult(False, 0.0, None, "")


# ══════════════════════════════════════════════════════════════════════════════
# Clinical Explanation Engine
# ══════════════════════════════════════════════════════════════════════════════

_RECOMMENDED_ACTIONS: dict[RiskLevel, str] = {
    RiskLevel.SAFE:     "Continue monitoring.",
    RiskLevel.WATCH:    "Recheck readings and monitor trends.",
    RiskLevel.WARNING:  "Seek medical attention if symptoms are present or readings persist.",
    RiskLevel.CRITICAL: "Immediate emergency evaluation is recommended.",
}


def _describe_signal(signal: str, value: float) -> str:
    """Translate a signal name + value into a concise clinical phrase."""
    if signal == "heart_rate_bpm":
        if value >= 160: return f"severe tachycardia ({value:.0f} BPM)"
        if value >= 140: return f"significant tachycardia ({value:.0f} BPM)"
        if value > 100:  return f"tachycardia ({value:.0f} BPM)"
        if value <= 40:  return f"severe bradycardia ({value:.0f} BPM)"
        if value <= 50:  return f"bradycardia ({value:.0f} BPM)"
        return f"normal heart rate ({value:.0f} BPM)"

    if signal == "hrv_rmssd_ms":
        if value < 10: return f"severely suppressed HRV ({value:.0f} ms)"
        if value < 20: return f"markedly suppressed HRV ({value:.0f} ms)"
        if value < 40: return f"reduced HRV ({value:.0f} ms)"
        return f"acceptable HRV ({value:.0f} ms)"

    if signal == "spo2_percent":
        if value < 82: return f"severe hypoxia (SpO2 {value:.1f}%)"
        if value < 88: return f"significant hypoxia (SpO2 {value:.1f}%)"
        if value < 95: return f"borderline oxygen saturation (SpO2 {value:.1f}%)"
        return f"normal oxygen saturation (SpO2 {value:.1f}%)"

    if signal == "glucose_mg_dl":
        if value <= 40: return f"severe hypoglycemia ({value:.0f} mg/dL)"
        if value <= 54: return f"significant hypoglycemia ({value:.0f} mg/dL)"
        if value < 70:  return f"mild hypoglycemia ({value:.0f} mg/dL)"
        if value >= 400: return f"severe hyperglycemia ({value:.0f} mg/dL)"
        if value > 180:  return f"hyperglycemia ({value:.0f} mg/dL)"
        return f"normal glucose ({value:.0f} mg/dL)"

    if signal == "respiratory_rate":
        if value > 25: return f"significant tachypnea ({value:.0f} breaths/min)"
        if value > 20: return f"mild tachypnea ({value:.0f} breaths/min)"
        if value < 8:  return f"significant bradypnea ({value:.0f} breaths/min)"
        if value < 12: return f"mild bradypnea ({value:.0f} breaths/min)"
        return f"normal respiratory rate ({value:.0f} breaths/min)"

    if signal == "skin_temperature_c":
        if value > 39.0: return f"possible fever indicator (skin {value:.1f}C)"
        if value > 38.0: return f"mildly elevated skin temperature ({value:.1f}C)"
        if value < 31.0: return f"possible hypothermia indicator (skin {value:.1f}C)"
        if value < 33.0: return f"low skin temperature ({value:.1f}C)"
        return f"normal skin temperature ({value:.1f}C)"

    return f"{signal}: {value:.1f}"


def _identify_pattern(abnormal_signals: list[str], snap: HealthSnapshot) -> str:
    """
    Recognize a named clinical pattern from the set of abnormal signals.
    Returns an empty string if no clear pattern is identified.
    """
    has_hr   = "heart_rate_bpm"   in abnormal_signals
    has_hrv  = "hrv_rmssd_ms"     in abnormal_signals
    has_spo2 = "spo2_percent"     in abnormal_signals
    has_glc  = "glucose_mg_dl"    in abnormal_signals
    has_rr   = "respiratory_rate" in abnormal_signals

    if has_hr and has_hrv and has_spo2 and has_glc:
        return "multi-system physiological compromise"
    if has_hr and has_hrv and has_spo2:
        return "acute cardiopulmonary stress"
    if has_hr and has_hrv:
        return "autonomic cardiovascular stress"
    if has_spo2 and has_rr:
        return "respiratory compromise"
    if has_glc and snap.glucose_mg_dl < 70 and has_hr:
        return "hypoglycemic sympathetic activation"
    if has_glc and snap.glucose_mg_dl < 70:
        return "isolated hypoglycemia"
    if has_hrv and not has_hr and not has_spo2:
        return "isolated autonomic suppression"
    if len(abnormal_signals) >= 4:
        return "multi-system physiological compromise"
    return ""


def build_clinical_explanation(
    snapshot:          HealthSnapshot,
    signal_risks:      dict[str, float],
    risk_level:        RiskLevel,
    override:          OverrideResult,
    trend:             TrendAnalysis,
    confidences:       dict[str, SignalConfidence],
    invalid_signals:   list[str],
    has_trend_history: bool,
) -> ClinicalExplanation:
    """
    Produce a structured, doctor-readable clinical explanation.
    Language is clinical-style but explicitly non-diagnostic.
    """
    # Abnormal signals sorted highest-risk first
    abnormal = sorted(
        [(s, r) for s, r in signal_risks.items() if r >= _ABNORMAL_THRESHOLD],
        key=lambda x: -x[1],
    )
    abnormal_signals = [s for s, _ in abnormal]

    # ── Summary ──────────────────────────────────────────────────────────────
    if risk_level == RiskLevel.SAFE:
        summary = (
            "All available signals are within expected ranges with acceptable confidence."
        )
    elif risk_level == RiskLevel.WATCH:
        primary = (
            _describe_signal(abnormal[0][0], getattr(snapshot, abnormal[0][0]))
            if abnormal else "mild signal deviation"
        )
        no_multimodal = "No multimodal deterioration detected." if len(abnormal) < 2 else ""
        summary = f"Mild risk elevation detected due to {primary}. {no_multimodal}".strip()
    elif risk_level == RiskLevel.WARNING:
        if len(abnormal) >= 2:
            p1 = _describe_signal(abnormal[0][0], getattr(snapshot, abnormal[0][0]))
            p2 = _describe_signal(abnormal[1][0], getattr(snapshot, abnormal[1][0]))
            summary = (
                f"Risk increased due to {p1} combined with {p2}. "
                "This pattern may indicate physiological stress and requires monitoring."
            )
        elif abnormal:
            p1 = _describe_signal(abnormal[0][0], getattr(snapshot, abnormal[0][0]))
            summary = f"Risk increased due to {p1}. Monitoring is advised."
        else:
            summary = "Risk threshold triggered by emergency override. Monitoring is advised."
    else:  # CRITICAL
        described = [_describe_signal(s, getattr(snapshot, s)) for s, _ in abnormal[:3]]
        extra = f" and {len(abnormal) - 3} additional signal(s)" if len(abnormal) > 3 else ""
        summary = (
            f"Critical risk detected due to simultaneous "
            f"{', '.join(described)}{extra}."
        )

    # ── Clinical Reasoning ────────────────────────────────────────────────────
    parts: list[str] = []

    if not abnormal:
        parts.append(
            "All monitored physiological signals fall within expected ranges. "
            "No concerning patterns identified in the current snapshot."
        )
    else:
        phrases = [_describe_signal(s, getattr(snapshot, s)) for s, _ in abnormal]
        parts.append(f"Abnormal signals detected: {', '.join(phrases)}.")

        pattern = _identify_pattern(abnormal_signals, snapshot)
        if pattern:
            parts.append(
                f"The combination of findings is consistent with a {pattern} pattern."
            )

        n = len(abnormal)
        if n >= 3:
            parts.append(
                f"Multimodal agreement across {n} signals increases the reliability "
                "of this risk estimation and indicates system-wide physiological involvement."
            )
        elif n == 2:
            parts.append(
                "Two signals are simultaneously abnormal, which carries higher risk "
                "than an isolated single-signal deviation."
            )
        else:
            parts.append(
                "This is an isolated single-signal abnormality. "
                "Risk is lower than a multimodal presentation would indicate."
            )

    if trend.worsening_multimodal:
        parts.append(
            f"Trend analysis reveals progressive worsening across multiple signals: "
            f"{'; '.join(trend.details)}. This deteriorating trajectory increases concern."
        )
    elif trend.details:
        parts.append(f"Trend observation: {'; '.join(trend.details)}.")
    elif not has_trend_history:
        parts.append(
            "Trend analysis is unavailable: insufficient historical snapshots were provided."
        )

    if override.applied:
        parts.append(
            f"An emergency physiological threshold was triggered: {override.reason}. "
            "The minimum risk floor was elevated accordingly."
        )

    clinical_reasoning = " ".join(parts)

    # ── Recommended Action ────────────────────────────────────────────────────
    recommended_action = _RECOMMENDED_ACTIONS[risk_level]

    # ── Limitations ───────────────────────────────────────────────────────────
    limitations: list[str] = []

    if invalid_signals:
        limitations.append(
            f"Signal(s) excluded due to readings outside the physiological validity range: "
            f"{', '.join(invalid_signals)}. Risk may be underestimated if sensor malfunction "
            "is masking a real abnormality."
        )

    low_conf = [
        f"{s} ({', '.join(confidences[s].reasons)})"
        for s in confidences
        if confidences[s].score < 0.70 and confidences[s].reasons
    ]
    if low_conf:
        limitations.append(
            f"Reduced confidence for: {'; '.join(low_conf)}. "
            "These readings may contain motion artifact or are based on stale data."
        )

    if snapshot.motion_level >= 0.40:
        limitations.append(
            f"Elevated motion level ({snapshot.motion_level:.2f}) detected. "
            "Optical biosignals (HR, HRV, SpO2) may be affected by movement artifact."
        )

    if not has_trend_history:
        limitations.append(
            "No prior snapshots provided. Trend layer is inactive; "
            "deterioration patterns requiring temporal context cannot be detected."
        )

    limitations.append(
        "Wrist ICU is a research and educational tool. Outputs do not constitute "
        "a clinical diagnosis and must not replace professional medical evaluation."
    )

    return ClinicalExplanation(
        summary=summary,
        clinical_reasoning=clinical_reasoning,
        recommended_action=recommended_action,
        limitations=limitations,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Main Engine
# ══════════════════════════════════════════════════════════════════════════════

def compute_risk(
    snapshot: HealthSnapshot,
    history:  Optional[list[HealthSnapshot]] = None,
    baseline: Optional[PersonalBaseline]     = None,
    now:      Optional[datetime]             = None,
) -> RiskEngineResult:
    """
    Full risk computation pipeline. Returns a structured RiskEngineResult.

    Args:
        snapshot: Current biosignal reading.
        history:  Previous snapshots for trend analysis (optional).
        baseline: User's personal normal values (optional).
        now:      Reference time for staleness checks (defaults to datetime.now()).
    """
    if now is None:
        now = datetime.now()

    # ── 1. Validate ──────────────────────────────────────────────────────────
    validation   = validate_signals(snapshot)
    invalid_sigs = [s for s, v in validation.items() if not v.is_valid]

    # ── 2. Confidence ────────────────────────────────────────────────────────
    confidences  = {s: compute_signal_confidence(s, snapshot, now) for s in _WEIGHTS}
    valid_confs  = [confidences[s].score for s in _WEIGHTS
                    if validation.get(s, ValidationResult(True)).is_valid]
    mean_conf    = round(sum(valid_confs) / len(valid_confs), 3) if valid_confs else 0.0

    # ── 3. Per-signal clinical risk ──────────────────────────────────────────
    signal_risks = compute_signal_risks(snapshot)
    # Zero out invalid signals so they don't influence the fusion
    signal_risks = {
        s: (r if validation.get(s, ValidationResult(True)).is_valid else 0.0)
        for s, r in signal_risks.items()
    }

    # ── 4. Baseline adjustment ───────────────────────────────────────────────
    if baseline is not None:
        signal_risks = apply_baseline_adjustment(signal_risks, snapshot, baseline)

    # ── 5. Trend analysis ────────────────────────────────────────────────────
    has_trend_history = len(history or []) >= 3
    trend = analyze_trends(history or [])

    # ── 6. Multimodal fusion ─────────────────────────────────────────────────
    fused_score, active_factors = fuse_signals(signal_risks, confidences, validation)
    score_after_trend = min(fused_score + trend.trend_risk_bonus, 100.0)

    # ── 7. Emergency override ────────────────────────────────────────────────
    override    = check_emergency_override(snapshot, signal_risks, validation)
    final_score = round(max(score_after_trend, override.min_score), 1)

    # ── Classify ─────────────────────────────────────────────────────────────
    if override.forced_level is not None:
        level = override.forced_level
    elif final_score < 30.0:
        level = RiskLevel.SAFE
    elif final_score < 60.0:
        level = RiskLevel.WATCH
    elif final_score < 80.0:
        level = RiskLevel.WARNING
    else:
        level = RiskLevel.CRITICAL

    # ── Clinical Explanation Engine ───────────────────────────────────────────
    clinical_explanation = build_clinical_explanation(
        snapshot          = snapshot,
        signal_risks      = signal_risks,
        risk_level        = level,
        override          = override,
        trend             = trend,
        confidences       = confidences,
        invalid_signals   = invalid_sigs,
        has_trend_history = has_trend_history,
    )

    return RiskEngineResult(
        risk_score           = final_score,
        risk_level           = level,
        confidence_score     = mean_conf,
        invalid_signals      = invalid_sigs,
        active_risk_factors  = active_factors,
        clinical_explanation = clinical_explanation,
        signal_risks         = signal_risks,
        trend                = trend,
        override             = override,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Test Scenarios
# ══════════════════════════════════════════════════════════════════════════════

def _print_result(label: str, result: RiskEngineResult) -> None:
    ex  = result.clinical_explanation
    bar = "=" * 62
    sep = "-" * 62

    print(f"\n{bar}")
    print(f"  {label}")
    print(bar)

    # Core metrics
    print(f"  Score      : {result.risk_score:>6.1f} / 100")
    print(f"  Level      : {result.risk_level.value}")
    print(f"  Confidence : {result.confidence_score:.2f}")

    # Clinical explanation block
    print(sep)
    print(f"  SUMMARY")
    print(f"  {ex.summary}")

    print(sep)
    print(f"  CLINICAL REASONING")
    # Wrap long reasoning text at 58 chars
    words = ex.clinical_reasoning.split()
    line, lines = "", []
    for w in words:
        if len(line) + len(w) + 1 > 58:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        lines.append(line)
    for ln in lines:
        print(f"  {ln}")

    print(sep)
    print(f"  RECOMMENDED ACTION")
    print(f"  {ex.recommended_action}")

    print(sep)
    print(f"  LIMITATIONS")
    for lim in ex.limitations:
        # Wrap each limitation at 58 chars
        words = lim.split()
        line = ""
        for w in words:
            if len(line) + len(w) + 1 > 58:
                print(f"  * {line}")
                line = w
            else:
                line = f"{line} {w}".strip()
        if line:
            print(f"  * {line}")

    # Signal debug info
    if result.active_risk_factors:
        print(sep)
        top3 = sorted(result.signal_risks.items(), key=lambda x: -x[1])[:3]
        print(f"  Top signals: {[(s, round(r,1)) for s,r in top3]}")
    print(bar)


if __name__ == "__main__":

    now = datetime.now()

    # ── Scenario 1: Safe case ─────────────────────────────────────────────────
    safe = HealthSnapshot(
        heart_rate_bpm    = 72.0,
        hrv_rmssd_ms      = 58.0,
        spo2_percent      = 98.0,
        glucose_mg_dl     = 90.0,
        respiratory_rate  = 14.0,
        skin_temperature_c= 36.2,
        motion_level      = 0.05,
        timestamp         = now,
    )
    _print_result("Scenario 1 — Safe Case", compute_risk(safe, now=now))

    # ── Scenario 2: Cardiac risk ──────────────────────────────────────────────
    # HR dangerously elevated + HRV severely suppressed → emergency override
    cardiac_history = [
        HealthSnapshot(118, 28, 97.0, 88, 17, 36.8, 0.1, now),
        HealthSnapshot(128, 21, 97.0, 88, 18, 36.9, 0.1, now),
        HealthSnapshot(140, 14, 97.0, 88, 19, 37.0, 0.1, now),
    ]
    cardiac = HealthSnapshot(
        heart_rate_bpm    = 154.0,
        hrv_rmssd_ms      = 9.0,
        spo2_percent      = 97.0,
        glucose_mg_dl     = 88.0,
        respiratory_rate  = 22.0,
        skin_temperature_c= 37.0,
        motion_level      = 0.10,
        timestamp         = now,
    )
    _print_result(
        "Scenario 2 — Cardiac Risk (high HR + HRV suppression, normal SpO2 & glucose)",
        compute_risk(cardiac, history=cardiac_history, now=now),
    )

    # ── Scenario 3: Glucose risk ──────────────────────────────────────────────
    # Significant hypoglycemia; cardiac signals normal → WARNING, not CRITICAL
    glucose_history = [
        HealthSnapshot(76, 50, 97.5, 82, 14, 36.4, 0.1, now),
        HealthSnapshot(78, 48, 97.5, 68, 14, 36.5, 0.1, now),
        HealthSnapshot(80, 46, 97.5, 57, 15, 36.5, 0.1, now),
    ]
    glucose_risk = HealthSnapshot(
        heart_rate_bpm    = 82.0,
        hrv_rmssd_ms      = 44.0,
        spo2_percent      = 97.5,
        glucose_mg_dl     = 48.0,
        respiratory_rate  = 15.0,
        skin_temperature_c= 36.5,
        motion_level      = 0.10,
        timestamp         = now,
    )
    _print_result(
        "Scenario 3 — Glucose Risk (hypoglycemia, cardiac signals normal)",
        compute_risk(glucose_risk, history=glucose_history, now=now),
    )

    # ── Scenario 4: Critical multimodal risk ──────────────────────────────────
    # All major signals critical simultaneously
    multi_history = [
        HealthSnapshot(118, 22, 93.0, 68, 20, 37.2, 0.2, now),
        HealthSnapshot(132, 15, 91.0, 58, 23, 37.6, 0.2, now),
        HealthSnapshot(146, 10, 88.0, 50, 26, 38.0, 0.2, now),
    ]
    critical = HealthSnapshot(
        heart_rate_bpm    = 158.0,
        hrv_rmssd_ms      = 7.0,
        spo2_percent      = 84.0,
        glucose_mg_dl     = 38.0,
        respiratory_rate  = 29.0,
        skin_temperature_c= 38.6,
        motion_level      = 0.20,
        timestamp         = now,
    )
    _print_result(
        "Scenario 4 — Critical Multimodal (HR + HRV + SpO2 + Glucose all critical)",
        compute_risk(critical, history=multi_history, now=now),
    )
