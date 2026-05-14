"""
Wrist ICU — Risk Score Engine
Clinical-inspired health deterioration risk estimation (0–100).
NOT a diagnostic tool. Research use only.
"""

import numpy as np
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SystemConfig:
    """Adjustable clinical thresholds."""
    spo2_normal_min: float = 95.0       # Below this = borderline
    spo2_warning_threshold: float = 94.0 # Below this = warning zone
    spo2_critical_threshold: float = 90.0
    hr_low_critical: float = 40.0
    hr_low_warning: float = 50.0
    hr_high_warning: float = 120.0
    hr_high_critical: float = 150.0
    skin_temp_enabled: bool = True
    skin_temp_max_bonus: float = 8.0    # Max points skin temp can add


DEFAULT_CONFIG = SystemConfig()


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class BiosignalSnapshot:
    hr_bpm: float                       # Heart rate (BPM)
    hrv_rmssd: float                    # HRV RMSSD (ms), <= 0 = invalid
    spo2_pct: float                     # Blood oxygen (%)
    respiratory_rate: float             # Breaths per minute
    hr_delta: float                     # HR change over last 2 minutes (BPM)
    ecg_afib: bool                      # ECG-detected Afib
    ecg_irregular: bool                 # ECG-detected irregular rhythm
    motion_g: float                     # Accelerometer magnitude (g)
    glucose_trend: float = 0.0          # mg/dL/min (from CGM or AI estimate)
    skin_temp_c: Optional[float] = None # Skin temp — optional


@dataclass
class RiskResult:
    score: float
    level: "RiskLevel"
    factors: dict                       # Per-signal normalized scores (0–100)
    weights_used: dict                  # Effective weights after optional signals
    skin_temp_bonus: float
    ai_bonus: float
    alert_message: str
    invalid_signals: list = field(default_factory=list)
    override: Optional["OverrideResult"] = None


class RiskLevel(Enum):
    SAFE     = "safe"
    WATCH    = "watch"
    WARNING  = "warning"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Base weights (must sum to 1.0 without optional factors)
# Glucose raised to 0.17 — project focuses on glucose + cardiac monitoring.
# ---------------------------------------------------------------------------

BASE_WEIGHTS = {
    "hrv":         0.18,
    "ecg":         0.16,
    "spo2":        0.16,
    "hr":          0.13,
    "hr_delta":    0.12,
    "glucose":     0.17,
    "respiratory": 0.08,
}

assert abs(sum(BASE_WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


# ---------------------------------------------------------------------------
# Emergency override thresholds
# Individual signals must cross these to count as "critically bad"
# ---------------------------------------------------------------------------

@dataclass
class OverrideThresholds:
    hr_critical_low: float  = 45.0    # BPM
    hr_critical_high: float = 145.0   # BPM
    hrv_critical: float     = 15.0    # ms — below this = autonomic collapse zone
    spo2_critical: float    = 92.0    # % — below this = hypoxia zone
    glucose_warn_trend: float  = 3.0  # mg/dL/min — fast enough for WATCH floor
    glucose_alert_trend: float = 4.5  # mg/dL/min — fast enough for WARNING floor


DEFAULT_OVERRIDE = OverrideThresholds()


@dataclass
class OverrideResult:
    applied: bool
    min_score: float        # Floor imposed on final score
    reason: str             # Human-readable explanation
    signals_flagged: list   # Which signals triggered the override


def check_emergency_override(
    snap: BiosignalSnapshot,
    cfg: SystemConfig,
    ov: OverrideThresholds = DEFAULT_OVERRIDE,
) -> OverrideResult:
    """
    Multimodal agreement check — imposes a minimum score floor when multiple
    signals are simultaneously in critical territory.

    Rules (highest floor wins):
      3-signal cardiac convergence  → floor 82  (CRITICAL)
      2-signal cardiac convergence  → floor 62  (WARNING)
      Glucose trend very fast alone → floor 45  (WATCH) — never forces CRITICAL alone
      Glucose trend extreme alone   → floor 62  (WARNING)

    Single-signal spikes never escalate to CRITICAL by themselves.
    """
    flagged = []

    hr_bad   = snap.hr_bpm < ov.hr_critical_low or snap.hr_bpm > ov.hr_critical_high
    hrv_bad  = 0 < snap.hrv_rmssd < ov.hrv_critical   # 0 = invalid, skip
    spo2_bad = snap.spo2_pct < ov.spo2_critical

    if hr_bad:   flagged.append("hr")
    if hrv_bad:  flagged.append("hrv")
    if spo2_bad: flagged.append("spo2")

    cardiac_count = len(flagged)

    # --- Cardiac multimodal rules ---
    if cardiac_count >= 3:
        return OverrideResult(
            applied=True, min_score=82.0,
            reason="Cardiac multimodal convergence: HR + HRV + SpO2 all critical",
            signals_flagged=flagged,
        )
    if cardiac_count == 2:
        return OverrideResult(
            applied=True, min_score=62.0,
            reason=f"Two cardiac signals critical: {flagged}",
            signals_flagged=flagged,
        )

    # --- Glucose-only rules (never reaches CRITICAL alone) ---
    glucose_abs = abs(snap.glucose_trend)
    if glucose_abs >= ov.glucose_alert_trend:
        return OverrideResult(
            applied=True, min_score=62.0,
            reason=f"Glucose trend extreme ({snap.glucose_trend:+.1f} mg/dL/min) — WARNING floor",
            signals_flagged=["glucose"],
        )
    if glucose_abs >= ov.glucose_warn_trend:
        return OverrideResult(
            applied=True, min_score=45.0,
            reason=f"Glucose trend fast ({snap.glucose_trend:+.1f} mg/dL/min) — WATCH floor",
            signals_flagged=["glucose"],
        )

    return OverrideResult(applied=False, min_score=0.0, reason="", signals_flagged=[])


# ---------------------------------------------------------------------------
# Signal normalizers — all return 0 (safe) to 100 (critical)
# ---------------------------------------------------------------------------

def normalize_hrv(rmssd_ms: float) -> tuple[float, bool]:
    """
    Lower HRV = higher autonomic stress = higher risk.
    Clinical reference: RMSSD < 20ms associated with increased cardiac risk.
    Returns (normalized_score, is_valid).
    """
    if rmssd_ms <= 0:
        return 0.0, False           # Invalid reading — exclude from score
    if rmssd_ms <= 10:
        return 100.0, True
    if rmssd_ms >= 80:
        return 0.0, True
    return float(np.interp(rmssd_ms, [10, 80], [100, 0])), True


def normalize_spo2(spo2: float, cfg: SystemConfig) -> float:
    """
    SpO₂ risk zones (configurable thresholds).
    Normal >= cfg.spo2_normal_min, critical <= cfg.spo2_critical_threshold.
    """
    if spo2 >= cfg.spo2_normal_min:
        return 0.0
    if spo2 <= cfg.spo2_critical_threshold:
        return 100.0
    return float(np.interp(
        spo2,
        [cfg.spo2_critical_threshold, cfg.spo2_normal_min],
        [100, 0]
    ))


def normalize_hr(bpm: float, cfg: SystemConfig) -> float:
    """
    Resting HR risk zones.
    Normal: 60–100 BPM. Both extremes (brady/tachy) increase risk.
    """
    if 60 <= bpm <= 100:
        return 0.0
    if bpm <= cfg.hr_low_critical or bpm >= cfg.hr_high_critical:
        return 100.0
    if bpm < 60:
        return float(np.interp(bpm, [cfg.hr_low_critical, 60], [100, 0]))
    # bpm > 100
    return float(np.interp(bpm, [100, cfg.hr_high_critical], [0, 100]))


def normalize_hr_delta(delta_bpm: float) -> float:
    """Sudden HR change > 30 BPM in 2 min = significant autonomic event."""
    return min(abs(delta_bpm) / 40.0 * 100, 100.0)


def normalize_spo2_delta(trend: float) -> float:
    """
    Not used directly — glucose trend.
    Rising > +2 or falling < -2 mg/dL/min = risk in both directions.
    """
    return min(abs(trend) / 3.0 * 100, 100.0)


def normalize_glucose_trend(trend: float) -> float:
    """Rapid glucose change in either direction signals metabolic stress."""
    return min(abs(trend) / 3.0 * 100, 100.0)


def normalize_respiratory(rate: float) -> float:
    """
    Normal adult: 12–20 breaths/min.
    Tachypnea (>20) or bradypnea (<12) increase risk score.
    """
    if 12 <= rate <= 20:
        return 0.0
    if rate >= 30 or rate <= 6:
        return 100.0
    if rate > 20:
        return float(np.interp(rate, [20, 30], [0, 100]))
    return float(np.interp(rate, [6, 12], [100, 0]))


def compute_ecg_score(afib: bool, irregular: bool) -> float:
    """
    Afib = high immediate risk.
    Other irregular rhythm = moderate risk.
    """
    if afib:
        return 90.0
    if irregular:
        return 55.0
    return 0.0


def compute_skin_temp_bonus(temp_c: float, max_bonus: float) -> float:
    """
    Optional factor — adds up to max_bonus points.
    Skin temp normal range: 33–37°C.
    Fever (>38°C) or hypothermia risk (<32°C) raise score.
    """
    if 33.0 <= temp_c <= 37.0:
        return 0.0
    if temp_c > 38.5 or temp_c < 31.0:
        return max_bonus
    if temp_c > 37.0:
        return float(np.interp(temp_c, [37.0, 38.5], [0, max_bonus]))
    return float(np.interp(temp_c, [31.0, 33.0], [max_bonus, 0]))


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

def compute_risk_score(
    snap: BiosignalSnapshot,
    ai_bonus: float = 0.0,
    config: SystemConfig = DEFAULT_CONFIG,
    override_thresholds: OverrideThresholds = DEFAULT_OVERRIDE,
) -> RiskResult:
    """
    Compute a 0–100 health risk score from a biosignal snapshot.

    Score pipeline:
      1. Normalize each signal to 0–100
      2. Weighted sum (glucose = 17%)
      3. Add optional skin_temp bonus + ai_bonus
      4. Apply emergency_override floor (multimodal agreement only)

    Key design decisions:
      - HRV <= 0 → invalid, weight redistributed proportionally
      - Single-signal spike never forces CRITICAL alone (except ECG Afib)
      - Glucose alone caps at WARNING floor (62), not CRITICAL
      - 2+ cardiac signals critical → WARNING floor
      - 3  cardiac signals critical → CRITICAL floor
    """
    invalid_signals = []

    # --- 1. Per-signal normalization ---
    hrv_score, hrv_valid = normalize_hrv(snap.hrv_rmssd)
    if not hrv_valid:
        invalid_signals.append("hrv")

    factors = {
        "hrv":         hrv_score,
        "ecg":         compute_ecg_score(snap.ecg_afib, snap.ecg_irregular),
        "spo2":        normalize_spo2(snap.spo2_pct, config),
        "hr":          normalize_hr(snap.hr_bpm, config),
        "hr_delta":    normalize_hr_delta(snap.hr_delta),
        "glucose":     normalize_glucose_trend(snap.glucose_trend),
        "respiratory": normalize_respiratory(snap.respiratory_rate),
    }

    # --- 2. Redistribute HRV weight if invalid ---
    weights = dict(BASE_WEIGHTS)
    if not hrv_valid:
        freed = weights.pop("hrv")
        remaining_total = sum(weights.values())
        weights = {k: v + freed * (v / remaining_total) for k, v in weights.items()}

    # --- 3. Weighted sum + optional bonuses ---
    weighted_sum = sum(weights[k] * factors[k] for k in weights)

    skin_bonus = 0.0
    if config.skin_temp_enabled and snap.skin_temp_c is not None:
        skin_bonus = compute_skin_temp_bonus(snap.skin_temp_c, config.skin_temp_max_bonus)

    raw_score = min(weighted_sum + skin_bonus + ai_bonus, 100.0)

    # --- 4. Emergency override — multimodal agreement floor ---
    override = check_emergency_override(snap, config, override_thresholds)
    final_score = round(max(raw_score, override.min_score), 1)

    # --- 5. Level classification ---
    if final_score < 30:
        level = RiskLevel.SAFE
        message = "Vitals within normal range. No immediate concern."
    elif final_score < 60:
        level = RiskLevel.WATCH
        message = "Some signals outside normal range. Monitor closely."
    elif final_score < 80:
        level = RiskLevel.WARNING
        message = "Abnormal physiological patterns detected. Consider medical review."
    else:
        level = RiskLevel.CRITICAL
        message = (
            f"HIGH RISK ({final_score}/100): Significant physiological deviation detected. "
            "Seek medical attention. This is not a diagnosis."
        )

    return RiskResult(
        score=final_score,
        level=level,
        factors=factors,
        weights_used=weights,
        skin_temp_bonus=skin_bonus,
        ai_bonus=ai_bonus,
        alert_message=message,
        invalid_signals=invalid_signals,
        override=override,
    )


# ---------------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    scenarios = [
        ("Safe case", BiosignalSnapshot(
            hr_bpm=72,   hrv_rmssd=55.0, spo2_pct=98.0,
            respiratory_rate=15, hr_delta=2.0,
            ecg_afib=False, ecg_irregular=False, motion_g=0.05,
            glucose_trend=0.1, skin_temp_c=36.2,
        )),
        ("Cardiac risk", BiosignalSnapshot(
            hr_bpm=138,  hrv_rmssd=12.0, spo2_pct=97.0,
            respiratory_rate=20, hr_delta=38.0,
            ecg_afib=False, ecg_irregular=True, motion_g=0.1,
            glucose_trend=0.1, skin_temp_c=37.0,
        )),
        ("Glucose risk", BiosignalSnapshot(
            hr_bpm=76,   hrv_rmssd=50.0, spo2_pct=97.5,
            respiratory_rate=14, hr_delta=7.0,
            ecg_afib=False, ecg_irregular=False, motion_g=0.1,
            glucose_trend=-3.5, skin_temp_c=36.5,
        )),
        ("Critical multimodal risk", BiosignalSnapshot(
            hr_bpm=148,  hrv_rmssd=7.0,  spo2_pct=88.0,
            respiratory_rate=28, hr_delta=48.0,
            ecg_afib=True, ecg_irregular=True, motion_g=0.2,
            glucose_trend=-3.2, skin_temp_c=38.4,
        )),
    ]

    for name, snap in scenarios:
        result = compute_risk_score(snap)
        print(f"\n{'-' * 50}")
        print(f"Scenario : {name}")
        print(f"Score    : {result.score}/100  [{result.level.value.upper()}]")
        print(f"Message  : {result.alert_message}")
        if result.invalid_signals:
            print(f"Invalid  : {result.invalid_signals} (weight redistributed)")
        if result.skin_temp_bonus > 0:
            print(f"Temp bonus: +{result.skin_temp_bonus:.1f}")
        if result.override and result.override.applied:
            print(f"Override : FLOOR {result.override.min_score} — {result.override.reason}")
        top = sorted(result.factors.items(), key=lambda x: -x[1])[:3]
        print(f"Top factors: {[(k, round(v,1)) for k, v in top]}")
