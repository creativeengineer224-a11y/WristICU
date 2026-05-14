// Wrist ICU — watchOS Sensor Engine
// Collects biosignals from Apple Watch Ultra 2 and streams to iPhone.

import HealthKit
import WatchConnectivity
import CoreMotion

final class SensorEngine: NSObject, ObservableObject {

    private let healthStore = HKHealthStore()
    private let motionManager = CMMotionManager()
    private let session = WCSession.default

    @Published var currentHR: Double = 0
    @Published var currentSpO2: Double = 0
    @Published var currentHRV: Double = 0
    @Published var motionMagnitude: Double = 0

    private var hrQuery: HKAnchoredObjectQuery?
    private var spo2Query: HKAnchoredObjectQuery?

    override init() {
        super.init()
        session.delegate = self
        session.activate()
    }

    func requestPermissions() async throws {
        let typesToRead: Set<HKObjectType> = [
            HKObjectType.quantityType(forIdentifier: .heartRate)!,
            HKObjectType.quantityType(forIdentifier: .oxygenSaturation)!,
            HKObjectType.quantityType(forIdentifier: .heartRateVariabilitySDNN)!,
            HKObjectType.quantityType(forIdentifier: .respiratoryRate)!,
            HKObjectType.quantityType(forIdentifier: .bodyTemperature)!,
            HKObjectType.categoryType(forIdentifier: .sleepAnalysis)!,
            HKObjectType.electrocardiogramType(),
        ]
        try await healthStore.requestAuthorization(toShare: [], read: typesToRead)
    }

    func startMonitoring() {
        startHeartRateStream()
        startSpO2Stream()
        startMotionTracking()
    }

    func stopMonitoring() {
        if let q = hrQuery { healthStore.stop(q) }
        if let q = spo2Query { healthStore.stop(q) }
        motionManager.stopDeviceMotionUpdates()
    }

    // MARK: - Heart Rate

    private func startHeartRateStream() {
        guard let hrType = HKObjectType.quantityType(forIdentifier: .heartRate) else { return }

        let predicate = HKQuery.predicateForSamples(
            withStart: Date(),
            end: nil,
            options: .strictStartDate
        )

        hrQuery = HKAnchoredObjectQuery(
            type: hrType,
            predicate: predicate,
            anchor: nil,
            limit: HKObjectQueryNoLimit
        ) { [weak self] _, samples, _, _, _ in
            self?.processHRSamples(samples)
        }

        hrQuery?.updateHandler = { [weak self] _, samples, _, _, _ in
            self?.processHRSamples(samples)
        }

        if let q = hrQuery { healthStore.execute(q) }
    }

    private func processHRSamples(_ samples: [HKSample]?) {
        guard let quantities = samples as? [HKQuantitySample] else { return }
        guard let latest = quantities.last else { return }

        let bpm = latest.quantity.doubleValue(for: .init(from: "count/min"))
        DispatchQueue.main.async { self.currentHR = bpm }
        transmitToPhone(["hr": bpm, "timestamp": latest.endDate.timeIntervalSince1970])
    }

    // MARK: - SpO2

    private func startSpO2Stream() {
        guard let spo2Type = HKObjectType.quantityType(forIdentifier: .oxygenSaturation) else { return }

        spo2Query = HKAnchoredObjectQuery(
            type: spo2Type,
            predicate: nil,
            anchor: nil,
            limit: HKObjectQueryNoLimit
        ) { [weak self] _, samples, _, _, _ in
            self?.processSpO2Samples(samples)
        }

        spo2Query?.updateHandler = { [weak self] _, samples, _, _, _ in
            self?.processSpO2Samples(samples)
        }

        if let q = spo2Query { healthStore.execute(q) }
    }

    private func processSpO2Samples(_ samples: [HKSample]?) {
        guard let quantities = samples as? [HKQuantitySample],
              let latest = quantities.last else { return }

        let pct = latest.quantity.doubleValue(for: .percent()) * 100
        DispatchQueue.main.async { self.currentSpO2 = pct }
        transmitToPhone(["spo2": pct])
    }

    // MARK: - Motion

    private func startMotionTracking() {
        guard motionManager.isDeviceMotionAvailable else { return }
        motionManager.deviceMotionUpdateInterval = 1.0
        motionManager.startDeviceMotionUpdates(to: .main) { [weak self] motion, _ in
            guard let m = motion else { return }
            let magnitude = sqrt(
                pow(m.userAcceleration.x, 2) +
                pow(m.userAcceleration.y, 2) +
                pow(m.userAcceleration.z, 2)
            )
            self?.motionMagnitude = magnitude
            self?.transmitToPhone(["motion": magnitude])
        }
    }

    // MARK: - WatchConnectivity

    private func transmitToPhone(_ data: [String: Any]) {
        guard session.isReachable else { return }
        session.sendMessage(data, replyHandler: nil)
    }
}

extension SensorEngine: WCSessionDelegate {
    func session(_ session: WCSession, activationDidCompleteWith state: WCSessionActivationState, error: Error?) {}
}
