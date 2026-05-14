// Wrist ICU — DashboardView.swift
// Clinical health monitoring dashboard — SwiftUI
// Research prototype only. Not a medical device. Not a diagnostic tool.

import SwiftUI


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Enums
// ══════════════════════════════════════════════════════════════════════════════

enum RiskLevel: String, CaseIterable {
    case safe     = "SAFE"
    case watch    = "WATCH"
    case warning  = "WARNING"
    case critical = "CRITICAL"

    var color: Color {
        switch self {
        case .safe:     return Color(red: 0.20, green: 0.82, blue: 0.50)
        case .watch:    return Color(red: 1.00, green: 0.80, blue: 0.10)
        case .warning:  return Color(red: 1.00, green: 0.52, blue: 0.15)
        case .critical: return Color(red: 0.95, green: 0.22, blue: 0.22)
        }
    }

    var icon: String {
        switch self {
        case .safe:     return "checkmark.circle.fill"
        case .watch:    return "eye.fill"
        case .warning:  return "exclamationmark.triangle.fill"
        case .critical: return "heart.slash.fill"
        }
    }

    var bannerTitle: String { rawValue }

    var bannerMessage: String {
        switch self {
        case .safe:     return "All signals within normal range. Normal monitoring."
        case .watch:    return "Mild deviation detected. Monitor closely."
        case .warning:  return "Physiological stress detected. Seek attention if symptoms persist."
        case .critical: return "Multiple critical signals. Immediate evaluation recommended."
        }
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Data Models
// ══════════════════════════════════════════════════════════════════════════════

struct VitalMetric: Identifiable {
    let id          = UUID()
    let label       : String
    let value       : String
    let unit        : String
    let icon        : String
    let risk        : Double      // 0.0–1.0  (drives status bar + color)
    let isAlert     : Bool

    var statusColor: Color {
        switch risk {
        case ..<0.30: return Color(red: 0.20, green: 0.82, blue: 0.50)
        case ..<0.60: return Color(red: 1.00, green: 0.80, blue: 0.10)
        case ..<0.80: return Color(red: 1.00, green: 0.52, blue: 0.15)
        default:      return Color(red: 0.95, green: 0.22, blue: 0.22)
        }
    }
}

struct ClinicalExplanation {
    let summary           : String
    let clinicalReasoning : String
    let recommendedAction : String
    let limitations       : [String]
}

struct RiskSnapshot {
    let score       : Double         // 0–100
    let riskLevel   : RiskLevel
    let confidence  : Double         // 0–1
    let metrics     : [VitalMetric]
    let explanation : ClinicalExplanation
    let timestamp   : Date
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Design Constants
// ══════════════════════════════════════════════════════════════════════════════

private enum ICUColor {
    static let background  = Color(red: 0.055, green: 0.060, blue: 0.100)
    static let card        = Color(red: 0.100, green: 0.108, blue: 0.160)
    static let cardBorder  = Color.white.opacity(0.07)
    static let divider     = Color.white.opacity(0.09)
    static let textPrimary = Color.white
    static let textSub     = Color(white: 0.50)
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Sample Data
// ══════════════════════════════════════════════════════════════════════════════

extension RiskSnapshot {

    static let safe = RiskSnapshot(
        score: 4.2, riskLevel: .safe, confidence: 0.97,
        metrics: [
            VitalMetric(label: "Heart Rate",  value: "72",   unit: "BPM",   icon: "heart.fill",              risk: 0.05, isAlert: false),
            VitalMetric(label: "HRV",         value: "58",   unit: "ms",    icon: "waveform.path.ecg",        risk: 0.07, isAlert: false),
            VitalMetric(label: "SpO\u{2082}", value: "98",   unit: "%",     icon: "lungs.fill",               risk: 0.02, isAlert: false),
            VitalMetric(label: "Glucose",     value: "90",   unit: "mg/dL", icon: "drop.fill",                risk: 0.00, isAlert: false),
            VitalMetric(label: "Respiration", value: "14",   unit: "/min",  icon: "wind",                     risk: 0.03, isAlert: false),
            VitalMetric(label: "Skin Temp",   value: "36.2", unit: "\u{00B0}C", icon: "thermometer.medium",   risk: 0.00, isAlert: false),
            VitalMetric(label: "Motion",      value: "0.05", unit: "g",     icon: "figure.walk",              risk: 0.05, isAlert: false),
            VitalMetric(label: "Confidence",  value: "97",   unit: "%",     icon: "checkmark.shield.fill",    risk: 0.03, isAlert: false),
        ],
        explanation: ClinicalExplanation(
            summary: "All available signals are within expected ranges with acceptable confidence.",
            clinicalReasoning: "All monitored physiological signals fall within expected ranges. No concerning patterns identified in the current snapshot. No trend deterioration detected.",
            recommendedAction: "Continue monitoring.",
            limitations: [
                "No prior snapshots provided. Trend analysis is inactive.",
                "Wrist ICU is a research and educational tool. Outputs do not constitute a clinical diagnosis.",
            ]
        ),
        timestamp: Date()
    )

    static let cardiac = RiskSnapshot(
        score: 65.0, riskLevel: .warning, confidence: 0.94,
        metrics: [
            VitalMetric(label: "Heart Rate",  value: "154",  unit: "BPM",   icon: "heart.fill",              risk: 0.92, isAlert: true),
            VitalMetric(label: "HRV",         value: "9",    unit: "ms",    icon: "waveform.path.ecg",        risk: 1.00, isAlert: true),
            VitalMetric(label: "SpO\u{2082}", value: "97",   unit: "%",     icon: "lungs.fill",               risk: 0.05, isAlert: false),
            VitalMetric(label: "Glucose",     value: "88",   unit: "mg/dL", icon: "drop.fill",                risk: 0.00, isAlert: false),
            VitalMetric(label: "Respiration", value: "22",   unit: "/min",  icon: "wind",                     risk: 0.27, isAlert: false),
            VitalMetric(label: "Skin Temp",   value: "37.0", unit: "\u{00B0}C", icon: "thermometer.medium",   risk: 0.00, isAlert: false),
            VitalMetric(label: "Motion",      value: "0.10", unit: "g",     icon: "figure.walk",              risk: 0.10, isAlert: false),
            VitalMetric(label: "Confidence",  value: "94",   unit: "%",     icon: "checkmark.shield.fill",    risk: 0.06, isAlert: false),
        ],
        explanation: ClinicalExplanation(
            summary: "Risk increased due to severely suppressed HRV (9 ms) combined with significant tachycardia (154 BPM). This pattern may indicate physiological stress and requires monitoring.",
            clinicalReasoning: "Abnormal signals detected: severely suppressed HRV (9 ms), significant tachycardia (154 BPM). The combination is consistent with an autonomic cardiovascular stress pattern. Two signals are simultaneously abnormal. Trend shows HR rising from 118 to 140 BPM and HRV falling from 28 to 14 ms. Emergency threshold triggered: Dangerous HR + HRV suppression.",
            recommendedAction: "Seek medical attention if symptoms are present or readings persist.",
            limitations: [
                "Wrist ICU is a research and educational tool.",
                "Outputs do not constitute a clinical diagnosis and must not replace professional medical evaluation.",
            ]
        ),
        timestamp: Date()
    )

    static let critical = RiskSnapshot(
        score: 100.0, riskLevel: .critical, confidence: 0.91,
        metrics: [
            VitalMetric(label: "Heart Rate",  value: "158",  unit: "BPM",   icon: "heart.fill",              risk: 1.00, isAlert: true),
            VitalMetric(label: "HRV",         value: "7",    unit: "ms",    icon: "waveform.path.ecg",        risk: 1.00, isAlert: true),
            VitalMetric(label: "SpO\u{2082}", value: "84",   unit: "%",     icon: "lungs.fill",               risk: 0.86, isAlert: true),
            VitalMetric(label: "Glucose",     value: "38",   unit: "mg/dL", icon: "drop.fill",                risk: 1.00, isAlert: true),
            VitalMetric(label: "Respiration", value: "29",   unit: "/min",  icon: "wind",                     risk: 0.60, isAlert: true),
            VitalMetric(label: "Skin Temp",   value: "38.6", unit: "\u{00B0}C", icon: "thermometer.medium",   risk: 0.53, isAlert: true),
            VitalMetric(label: "Motion",      value: "0.20", unit: "g",     icon: "figure.walk",              risk: 0.20, isAlert: false),
            VitalMetric(label: "Confidence",  value: "91",   unit: "%",     icon: "checkmark.shield.fill",    risk: 0.09, isAlert: false),
        ],
        explanation: ClinicalExplanation(
            summary: "Critical risk detected due to simultaneous severely suppressed HRV (7 ms), severe hypoglycemia (38 mg/dL), significant tachycardia (158 BPM) and 3 additional signals.",
            clinicalReasoning: "Abnormal signals: severely suppressed HRV (7 ms), severe hypoglycemia (38 mg/dL), significant tachycardia (158 BPM), significant hypoxia (SpO2 84%), significant tachypnea (29 breaths/min), mildly elevated skin temperature (38.6\u{00B0}C). Consistent with multi-system physiological compromise. Multimodal agreement across 6 signals. Trend analysis shows progressive worsening. Emergency override triggered: severe hypoglycemia (38 mg/dL).",
            recommendedAction: "Immediate emergency evaluation is recommended.",
            limitations: [
                "Wrist ICU is a research and educational tool.",
                "Outputs do not constitute a clinical diagnosis and must not replace professional medical evaluation.",
            ]
        ),
        timestamp: Date()
    )
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Alert Banner
// ══════════════════════════════════════════════════════════════════════════════

struct AlertBannerView: View {
    let snapshot  : RiskSnapshot
    let isPulsing : Bool

    var body: some View {
        HStack(spacing: 12) {
            Image(systemName: snapshot.riskLevel.icon)
                .font(.title3)
                .scaleEffect(isPulsing ? 1.18 : 1.0)
                .animation(
                    snapshot.riskLevel == .critical
                        ? .easeInOut(duration: 0.75).repeatForever(autoreverses: true)
                        : .default,
                    value: isPulsing
                )

            VStack(alignment: .leading, spacing: 2) {
                Text(snapshot.riskLevel.bannerTitle)
                    .font(.subheadline).fontWeight(.bold)
                Text(snapshot.riskLevel.bannerMessage)
                    .font(.caption).opacity(0.88)
            }

            Spacer()

            if snapshot.riskLevel == .critical {
                Label("SOS", systemImage: "phone.fill")
                    .font(.caption).fontWeight(.bold)
                    .padding(.horizontal, 10).padding(.vertical, 6)
                    .background(Color.white.opacity(0.18), in: Capsule())
            }
        }
        .foregroundStyle(.white)
        .padding(.horizontal, 16).padding(.vertical, 14)
        .background(
            snapshot.riskLevel.color
                .opacity(snapshot.riskLevel == .critical ? (isPulsing ? 0.95 : 0.80) : 0.88),
            in: RoundedRectangle(cornerRadius: 16)
        )
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Risk Gauge
// ══════════════════════════════════════════════════════════════════════════════

struct RiskGaugeView: View {
    let snapshot    : RiskSnapshot
    let appeared    : Bool

    private let arcSpan : Double = 0.75     // 270 ° of circle used
    private var fill    : Double { appeared ? snapshot.score / 100.0 : 0.0 }

    var body: some View {
        VStack(spacing: 20) {

            ZStack {
                // ── Track (full arc, dim) ──────────────────────────────────
                Circle()
                    .trim(from: 0, to: arcSpan)
                    .stroke(Color.white.opacity(0.07), lineWidth: 20)
                    .rotationEffect(.degrees(135))

                // ── Gradient arc (visual reference) ───────────────────────
                Circle()
                    .trim(from: 0, to: arcSpan)
                    .stroke(
                        AngularGradient(
                            colors: [.green, .yellow, .orange, .red],
                            center: .center,
                            startAngle: .degrees(0),
                            endAngle: .degrees(270)
                        ),
                        style: StrokeStyle(lineWidth: 20, lineCap: .round)
                    )
                    .opacity(0.15)
                    .rotationEffect(.degrees(135))

                // ── Filled arc (current score) ────────────────────────────
                Circle()
                    .trim(from: 0, to: arcSpan * fill)
                    .stroke(
                        snapshot.riskLevel.color,
                        style: StrokeStyle(lineWidth: 20, lineCap: .round)
                    )
                    .rotationEffect(.degrees(135))
                    .shadow(color: snapshot.riskLevel.color.opacity(0.5), radius: 8)
                    .animation(.spring(duration: 1.2, bounce: 0.15), value: fill)

                // ── Tick marks ────────────────────────────────────────────
                ForEach(0..<5) { i in
                    let angle = 135.0 + Double(i) * (270.0 / 4.0)
                    Rectangle()
                        .fill(Color.white.opacity(0.20))
                        .frame(width: 1.5, height: 10)
                        .offset(y: -92)
                        .rotationEffect(.degrees(angle))
                }

                // ── Center content ────────────────────────────────────────
                VStack(spacing: 5) {
                    Text("\(Int(snapshot.score))")
                        .font(.system(size: 62, weight: .bold, design: .rounded))
                        .foregroundStyle(ICUColor.textPrimary)
                        .contentTransition(.numericText())
                        .animation(.spring(duration: 0.8), value: snapshot.score)

                    Text("RISK SCORE")
                        .font(.system(size: 9, weight: .semibold))
                        .foregroundStyle(ICUColor.textSub)
                        .kerning(2.5)

                    // Level badge
                    HStack(spacing: 4) {
                        Image(systemName: snapshot.riskLevel.icon)
                        Text(snapshot.riskLevel.rawValue)
                            .fontWeight(.semibold)
                    }
                    .font(.subheadline)
                    .foregroundStyle(snapshot.riskLevel.color)
                    .padding(.horizontal, 14).padding(.vertical, 5)
                    .background(snapshot.riskLevel.color.opacity(0.14), in: Capsule())
                }
            }
            .frame(width: 218, height: 218)

            // ── Scale labels ───────────────────────────────────────────────
            HStack {
                Text("0").font(.caption2).foregroundStyle(ICUColor.textSub)
                Spacer()
                Text("50").font(.caption2).foregroundStyle(ICUColor.textSub)
                Spacer()
                Text("100").font(.caption2).foregroundStyle(ICUColor.textSub)
            }
            .frame(width: 185)

            // ── Confidence row ─────────────────────────────────────────────
            HStack(spacing: 6) {
                Image(systemName: "shield.lefthalf.filled")
                    .font(.caption).foregroundStyle(ICUColor.textSub)
                Text("Signal confidence: \(Int(snapshot.confidence * 100))%")
                    .font(.caption).foregroundStyle(ICUColor.textSub)
                Spacer()
                Text(snapshot.timestamp, style: .time)
                    .font(.caption2).foregroundStyle(ICUColor.textSub.opacity(0.55))
            }
        }
        .padding(22)
        .background(ICUColor.card, in: RoundedRectangle(cornerRadius: 22))
        .overlay(
            RoundedRectangle(cornerRadius: 22)
                .stroke(ICUColor.cardBorder, lineWidth: 1)
        )
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Metric Card
// ══════════════════════════════════════════════════════════════════════════════

struct MetricCardView: View {
    let metric: VitalMetric

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {

            // Header row
            HStack(spacing: 6) {
                Image(systemName: metric.icon)
                    .font(.caption)
                    .foregroundStyle(metric.statusColor)
                Text(metric.label)
                    .font(.caption2)
                    .foregroundStyle(ICUColor.textSub)
                Spacer()
                Circle()
                    .fill(metric.statusColor)
                    .frame(width: 6, height: 6)
                    .shadow(color: metric.statusColor.opacity(0.7), radius: metric.isAlert ? 4 : 0)
            }

            // Value + unit
            HStack(alignment: .lastTextBaseline, spacing: 2) {
                Text(metric.value)
                    .font(.system(size: 26, weight: .semibold, design: .rounded))
                    .foregroundStyle(metric.isAlert ? metric.statusColor : ICUColor.textPrimary)
                    .minimumScaleFactor(0.7)
                    .lineLimit(1)
                Text(metric.unit)
                    .font(.system(size: 10))
                    .foregroundStyle(ICUColor.textSub)
                    .padding(.bottom, 1)
            }

            // Risk bar
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(Color.white.opacity(0.07))
                    Capsule()
                        .fill(metric.statusColor)
                        .frame(width: geo.size.width * CGFloat(min(metric.risk, 1.0)))
                        .animation(.spring(duration: 0.9), value: metric.risk)
                }
            }
            .frame(height: 3)
        }
        .padding(14)
        .background(
            metric.isAlert
                ? metric.statusColor.opacity(0.07)
                : ICUColor.card,
            in: RoundedRectangle(cornerRadius: 14)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .stroke(
                    metric.isAlert ? metric.statusColor.opacity(0.25) : ICUColor.cardBorder,
                    lineWidth: 1
                )
        )
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Metrics Grid
// ══════════════════════════════════════════════════════════════════════════════

struct MetricsGridView: View {
    let metrics: [VitalMetric]

    private let columns = [
        GridItem(.flexible(), spacing: 12),
        GridItem(.flexible(), spacing: 12),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            SectionHeaderView(title: "VITALS", icon: "chart.bar.xaxis")

            LazyVGrid(columns: columns, spacing: 12) {
                ForEach(metrics) { MetricCardView(metric: $0) }
            }
        }
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Clinical Explanation Panel
// ══════════════════════════════════════════════════════════════════════════════

struct ExplanationRowView: View {
    let icon  : String
    let label : String
    let text  : String
    let color : Color

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(label, systemImage: icon)
                .font(.caption)
                .fontWeight(.semibold)
                .foregroundStyle(color)

            Text(text)
                .font(.subheadline)
                .foregroundStyle(ICUColor.textPrimary.opacity(0.88))
                .fixedSize(horizontal: false, vertical: true)
                .lineSpacing(3)
        }
    }
}

struct ExplanationPanelView: View {
    let riskLevel   : RiskLevel
    let explanation : ClinicalExplanation

    @State private var isExpanded = true

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {

            // ── Panel header ───────────────────────────────────────────────
            Button {
                withAnimation(.spring(duration: 0.35)) { isExpanded.toggle() }
            } label: {
                HStack(spacing: 10) {
                    Image(systemName: "stethoscope")
                        .foregroundStyle(riskLevel.color)
                    Text("Clinical Explanation")
                        .font(.headline)
                        .foregroundStyle(ICUColor.textPrimary)
                    Spacer()
                    Image(systemName: isExpanded ? "chevron.up" : "chevron.down")
                        .font(.caption)
                        .foregroundStyle(ICUColor.textSub)
                }
                .padding(18)
            }

            if isExpanded {
                Rectangle()
                    .fill(ICUColor.divider)
                    .frame(height: 1)
                    .padding(.horizontal, 18)

                VStack(alignment: .leading, spacing: 18) {
                    ExplanationRowView(
                        icon: "doc.plaintext",
                        label: "Summary",
                        text: explanation.summary,
                        color: Color(red: 0.40, green: 0.60, blue: 1.00)
                    )

                    Rectangle().fill(ICUColor.divider).frame(height: 1)

                    ExplanationRowView(
                        icon: "brain",
                        label: "Clinical Reasoning",
                        text: explanation.clinicalReasoning,
                        color: Color(red: 0.72, green: 0.45, blue: 1.00)
                    )

                    Rectangle().fill(ICUColor.divider).frame(height: 1)

                    ExplanationRowView(
                        icon: "arrow.right.circle.fill",
                        label: "Recommended Action",
                        text: explanation.recommendedAction,
                        color: Color(red: 0.20, green: 0.82, blue: 0.50)
                    )

                    Rectangle().fill(ICUColor.divider).frame(height: 1)

                    // Limitations
                    VStack(alignment: .leading, spacing: 8) {
                        Label("Limitations", systemImage: "info.circle")
                            .font(.caption)
                            .fontWeight(.semibold)
                            .foregroundStyle(ICUColor.textSub)

                        ForEach(explanation.limitations, id: \.self) { lim in
                            HStack(alignment: .top, spacing: 8) {
                                Text("•").foregroundStyle(ICUColor.textSub).font(.caption)
                                Text(lim)
                                    .font(.caption)
                                    .foregroundStyle(ICUColor.textSub)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }
                .padding(18)
                .transition(.opacity.combined(with: .move(edge: .top)))
            }
        }
        .background(ICUColor.card, in: RoundedRectangle(cornerRadius: 20))
        .overlay(
            RoundedRectangle(cornerRadius: 20)
                .stroke(ICUColor.cardBorder, lineWidth: 1)
        )
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Supporting Components
// ══════════════════════════════════════════════════════════════════════════════

struct SectionHeaderView: View {
    let title: String
    let icon : String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: icon)
                .font(.caption)
                .foregroundStyle(ICUColor.textSub)
            Text(title)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(ICUColor.textSub)
                .kerning(2.0)
        }
        .padding(.leading, 4)
    }
}

struct DisclaimerView: View {
    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "exclamationmark.circle")
                .font(.caption2)
            Text("Research prototype only — not a medical diagnosis.")
                .font(.caption2)
        }
        .foregroundStyle(ICUColor.textSub.opacity(0.50))
        .padding(.vertical, 10)
    }
}

struct ScenarioPickerView: View {
    @Binding var selected: Int
    let labels: [String]

    var body: some View {
        HStack(spacing: 0) {
            ForEach(labels.indices, id: \.self) { i in
                Button {
                    withAnimation(.spring(duration: 0.3)) { selected = i }
                } label: {
                    Text(labels[i])
                        .font(.caption)
                        .fontWeight(selected == i ? .semibold : .regular)
                        .padding(.horizontal, 14)
                        .padding(.vertical, 7)
                        .background(
                            selected == i
                                ? Color.white.opacity(0.13)
                                : Color.clear,
                            in: Capsule()
                        )
                        .foregroundStyle(selected == i ? .white : ICUColor.textSub)
                }
            }
        }
        .padding(4)
        .background(ICUColor.card, in: Capsule())
        .overlay(Capsule().stroke(ICUColor.cardBorder, lineWidth: 1))
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Main Dashboard View
// ══════════════════════════════════════════════════════════════════════════════

struct DashboardView: View {

    // Demo scenario picker (portfolio use — swap in real HealthKit data)
    @State private var selectedScenario = 2
    private let scenarios: [RiskSnapshot] = [.safe, .cardiac, .critical]
    private let scenarioLabels = ["Safe", "Warning", "Critical"]

    @State private var isPulsing   = false
    @State private var gaugeOnScreen = false

    private var snapshot: RiskSnapshot { scenarios[selectedScenario] }

    var body: some View {
        ZStack {
            ICUColor.background.ignoresSafeArea()

            ScrollView(showsIndicators: false) {
                VStack(spacing: 14) {

                    // ── Scenario picker (demo only) ────────────────────────
                    ScenarioPickerView(
                        selected: $selectedScenario,
                        labels: scenarioLabels
                    )
                    .padding(.top, 6)
                    .onChange(of: selectedScenario) { _, _ in
                        gaugeOnScreen = false
                        isPulsing     = false
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.05) {
                            withAnimation { gaugeOnScreen = true }
                            if snapshot.riskLevel == .critical {
                                isPulsing = true
                            }
                        }
                    }

                    // ── Alert banner ───────────────────────────────────────
                    AlertBannerView(snapshot: snapshot, isPulsing: isPulsing)

                    // ── Risk gauge ─────────────────────────────────────────
                    VStack(spacing: 6) {
                        SectionHeaderView(title: "RISK ASSESSMENT", icon: "waveform.path.ecg.rectangle")
                        RiskGaugeView(snapshot: snapshot, appeared: gaugeOnScreen)
                    }

                    // ── Vitals grid ────────────────────────────────────────
                    MetricsGridView(metrics: snapshot.metrics)

                    // ── Clinical explanation ───────────────────────────────
                    VStack(alignment: .leading, spacing: 12) {
                        SectionHeaderView(title: "CLINICAL EXPLANATION", icon: "stethoscope")
                        ExplanationPanelView(
                            riskLevel: snapshot.riskLevel,
                            explanation: snapshot.explanation
                        )
                    }

                    // ── Disclaimer ─────────────────────────────────────────
                    DisclaimerView()
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 24)
            }
        }
        .navigationTitle("Wrist ICU")
        .navigationBarTitleDisplayMode(.inline)
        .toolbarBackground(ICUColor.background, for: .navigationBar)
        .toolbarBackground(.visible, for: .navigationBar)
        .toolbarColorScheme(.dark, for: .navigationBar)
        .preferredColorScheme(.dark)
        .onAppear {
            withAnimation(.spring(duration: 1.0)) { gaugeOnScreen = true }
            if snapshot.riskLevel == .critical { isPulsing = true }
        }
    }
}


// ══════════════════════════════════════════════════════════════════════════════
// MARK: - Previews
// ══════════════════════════════════════════════════════════════════════════════

#Preview("Dashboard — Critical") {
    NavigationStack {
        DashboardView()
    }
}

#Preview("Safe Snapshot") {
    NavigationStack {
        ZStack {
            ICUColor.background.ignoresSafeArea()
            ScrollView {
                VStack(spacing: 14) {
                    AlertBannerView(snapshot: .safe, isPulsing: false)
                    RiskGaugeView(snapshot: .safe, appeared: true)
                    MetricsGridView(metrics: RiskSnapshot.safe.metrics)
                    ExplanationPanelView(
                        riskLevel: .safe,
                        explanation: RiskSnapshot.safe.explanation
                    )
                    DisclaimerView()
                }
                .padding(.horizontal, 16)
            }
        }
        .preferredColorScheme(.dark)
    }
}

#Preview("Warning — Cardiac") {
    NavigationStack {
        ZStack {
            ICUColor.background.ignoresSafeArea()
            ScrollView {
                VStack(spacing: 14) {
                    AlertBannerView(snapshot: .cardiac, isPulsing: false)
                    RiskGaugeView(snapshot: .cardiac, appeared: true)
                    MetricsGridView(metrics: RiskSnapshot.cardiac.metrics)
                    ExplanationPanelView(
                        riskLevel: .warning,
                        explanation: RiskSnapshot.cardiac.explanation
                    )
                    DisclaimerView()
                }
                .padding(.horizontal, 16)
            }
        }
        .preferredColorScheme(.dark)
    }
}

#Preview("Metric Card") {
    ZStack {
        ICUColor.background.ignoresSafeArea()
        VStack(spacing: 12) {
            MetricCardView(metric: VitalMetric(
                label: "Heart Rate", value: "154", unit: "BPM",
                icon: "heart.fill", risk: 0.92, isAlert: true
            ))
            MetricCardView(metric: VitalMetric(
                label: "SpO\u{2082}", value: "98", unit: "%",
                icon: "lungs.fill", risk: 0.02, isAlert: false
            ))
        }
        .padding()
    }
    .preferredColorScheme(.dark)
}
