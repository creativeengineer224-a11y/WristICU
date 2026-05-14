// Wrist ICU — Risk Score Engine (Swift/iOS)
// Computes real-time 0-100 risk score from biosignal inputs.

import Foundation
import CoreML

enum RiskLevel: String, CaseIterable {
    case safe     = "Safe"
    case watch    = "Watch"
    case warning  = "Warning"
    case critical = "Critical"

    var color: String {
        switch self {
        case .safe:     return "green"
        case .watch:    return "yellow"
        case .warning:  return "orange"
        case .critical: return "red"
        }
    }

    var systemImage: String {
        switch self {
        case .safe:     return "checkmark.circle.fill"
        case .watch:    return "eye.fill"
        case .warning:  return "exclamationmark.triangle.fill"
        case .critical: return "heart.slash.fill"
        }
    }
}

struct BiosignalSnapshot {
    var hr: Double          = 0
    var hrv: Double         = 0
    var spo2: Double        = 100
    var respiratoryRate: Double = 16
    var skinTemp: Double    = 36.5
    var glucoseTrend: Double = 0      // mg/dL/min
    var hrDelta: Double     = 0       // change over 2 min
    var afibDetected: Bool  = false
    var irregularRhythm: Bool = false
    var motionG: Double     = 0
}

struct RiskResult {
    let score: Double
    let level: RiskLevel
    let factors: [String: Double]
    let aiBonus: Double
    let message: String
    let timestamp: Date
}

final class RiskScoreEngine: ObservableObject {

    @Published var latestResult: RiskResult?

    private var mlModel: MLModel?

    init() {
        loadMLModel()
    }

    private func loadMLModel() {
        // Load WristICU.mlmodel (exported from Python training)
        guard let url = Bundle.main.url(forResource: "WristICU", withExtension: "mlmodelc") else {
            return
        }
        mlModel = try? MLModel(contentsOf: url)
    }

    func compute(snapshot: BiosignalSnapshot) -> RiskResult {
        let factors = computeFactors(snapshot)
        let weights: [String: Double] = [
            "hrv": 0.25, "ecg": 0.20, "spo2": 0.20,
            "hrDelta": 0.15, "glucose": 0.12, "respiratory": 0.08,
        ]

        let weightedSum = weights.reduce(0.0) { acc, pair in
            acc + pair.value * (factors[pair.key] ?? 0)
        }

        let aiBonus = runMLInference(snapshot)
        let score = min(weightedSum + aiBonus, 100.0)

        let level: RiskLevel = {
            switch score {
            case ..<30: return .safe
            case ..<60: return .watch
            case ..<80: return .warning
            default:    return .critical
            }
        }()

        let message = alertMessage(for: level, score: score)
        let result = RiskResult(
            score: score,
            level: level,
            factors: factors,
            aiBonus: aiBonus,
            message: message,
            timestamp: Date()
        )

        DispatchQueue.main.async { self.latestResult = result }
        return result
    }

    private func computeFactors(_ s: BiosignalSnapshot) -> [String: Double] {
        return [
            "hrv":         normalizeHRV(s.hrv),
            "ecg":         normalizeECG(afib: s.afibDetected, irregular: s.irregularRhythm),
            "spo2":        normalizeSpO2(s.spo2),
            "hrDelta":     normalizeHRDelta(s.hrDelta),
            "glucose":     normalizeGlucoseTrend(s.glucoseTrend),
            "respiratory": normalizeRespiratory(s.respiratoryRate),
        ]
    }

    private func normalizeHRV(_ rmssd: Double) -> Double {
        guard rmssd > 0 else { return 100 }
        if rmssd <= 10 { return 100 }
        if rmssd >= 80 { return 0 }
        return (80 - rmssd) / 70 * 100
    }

    private func normalizeSpO2(_ pct: Double) -> Double {
        if pct >= 97 { return 0 }
        if pct <= 85 { return 100 }
        return (97 - pct) / 12 * 100
    }

    private func normalizeHRDelta(_ delta: Double) -> Double {
        return min(abs(delta) / 40.0 * 100, 100)
    }

    private func normalizeGlucoseTrend(_ trend: Double) -> Double {
        return min(abs(trend) / 3.0 * 100, 100)
    }

    private func normalizeRespiratory(_ rate: Double) -> Double {
        if (12...20).contains(rate) { return 0 }
        if rate > 30 || rate < 6 { return 100 }
        if rate > 20 { return (rate - 20) / 10 * 100 }
        return (12 - rate) / 6 * 100
    }

    private func normalizeECG(afib: Bool, irregular: Bool) -> Double {
        if afib { return 90 }
        if irregular { return 60 }
        return 0
    }

    private func runMLInference(_ snapshot: BiosignalSnapshot) -> Double {
        // Returns AI bonus (0–15 points) from LSTM model
        // Placeholder until CoreML model is integrated
        return 0.0
    }

    private func alertMessage(for level: RiskLevel, score: Double) -> String {
        switch level {
        case .safe:
            return "All vitals within normal range."
        case .watch:
            return "Some signals need attention. Monitor closely."
        case .warning:
            return "Abnormal patterns detected. Consider medical review."
        case .critical:
            return "CRITICAL (\(Int(score))/100): High deterioration risk. Seek immediate care."
        }
    }
}
