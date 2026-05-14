# Wrist ICU — نظام الإنذار المبكر الطبي الذكي
**نظام بحثي لطالب هندسة طب | Apple Watch Ultra 2 + iPhone**
> ⚠️ هذا النظام فكرة بحثية أكاديمية ولا يُعدّ بديلاً عن التشخيص الطبي المؤكد.

---

## 1. نظرة عامة

**Wrist ICU** نظام مراقبة طبية مستمرة يحوّل Apple Watch Ultra 2 إلى وحدة إنذار مبكر تشبه غرفة ICU على المعصم. يحلّل النظام إشارات حيوية متعددة بشكل متزامن ويحسب **Risk Score** لحظي من 0 إلى 100 للكشف عن التدهور الصحي قبل وقوعه بـ 10 دقائق.

---

## 2. المعمارية الكاملة للنظام

```
┌─────────────────────────────────────────────────────────────┐
│                    WRIST ICU ARCHITECTURE                    │
└─────────────────────────────────────────────────────────────┘

┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  LAYER 1: DATA   │     │  LAYER 2: AI     │     │  LAYER 3: ALERT  │
│  COLLECTION      │────▶│  ENGINE          │────▶│  & RESPONSE      │
└──────────────────┘     └──────────────────┘     └──────────────────┘
        │                        │                        │
   Apple Watch              Risk Score               Haptic Alert
   HealthKit API           LSTM Model               Siren Sound
   CGM Device             Threshold Logic           Emergency Call
   iPhone Sensors         Pattern Detection         Family Notify
```

---

## 3. مصادر البيانات والاستشعار

### 3.1 Apple Watch Ultra 2 — المستشعرات المدمجة

| المستشعر | المقياس | معدل الأخذ | الأهمية السريرية |
|----------|---------|------------|-----------------|
| ECG (كهربائية القلب) | موجات P، QRS، T | عند الطلب | كشف Afib، إيقاع غير طبيعي |
| Optical Heart Rate | BPM | كل ثانية | تسارع/تباطؤ مفاجئ |
| HRV (تقلب معدل القلب) | RMSSD (ms) | كل 5 دقائق | أقوى مؤشر للتدهور القادم |
| SpO2 (الأكسجين) | % تشبع | كل دقيقة | كشف نقص الأكسجين |
| Accelerometer | G-force، اتجاه | مستمر | كشف السقوط، عدم الحركة |
| Skin Temperature | °C | كل ساعة | الحمى، الصدمة |
| Respiratory Rate | نفس/دقيقة | كل 10 دقائق | الضائقة التنفسية |

### 3.2 أجهزة CGM الخارجية (عبر HealthKit)

| الجهاز | الاتصال | دقة القراءة |
|--------|---------|------------|
| Dexcom G7 | Bluetooth + HealthKit | كل 5 دقائق |
| Abbott FreeStyle Libre 3 | NFC + HealthKit | كل دقيقة |
| Medtronic Guardian | Bluetooth + HealthKit | كل 5 دقائق |

### 3.3 بيانات إضافية

- **بيانات النوم**: مراحل النوم، انقطاع التنفس (Sleep Apnea detection)
- **النشاط البدني**: خطوات، سعرات، تاريخ التمرين
- **الاتجاه الزمني**: مقارنة القيم الحالية بـ Baseline شخصي للمستخدم

---

## 4. خوارزمية Risk Score

### 4.1 الصيغة الرياضية

```
Risk Score = Σ (Wᵢ × Nᵢ) + AI_Bonus
```

حيث:
- `Wᵢ` = وزن كل مؤشر
- `Nᵢ` = قيمة المؤشر بعد التطبيع (0-100)
- `AI_Bonus` = نقاط إضافية من نموذج LSTM عند اكتشاف أنماط خطرة

### 4.2 أوزان المؤشرات

| المؤشر | الوزن (W) | منطق التطبيع |
|--------|----------|--------------|
| HRV (RMSSD) | 0.25 | انخفاض < 20ms = خطر شديد |
| ECG Pattern | 0.20 | كشف Afib/VT = 100 فوراً |
| SpO2 | 0.20 | < 94% = خطر / < 90% = حرج |
| HR Delta | 0.15 | تغير > 30 BPM في 2 دقيقة |
| Glucose | 0.12 | < 70 أو > 250 mg/dL |
| Respiratory Rate | 0.08 | > 25 أو < 8 نفس/دقيقة |

### 4.3 مستويات الخطر

```
0  ──────── 30 ──────── 60 ──────── 80 ──── 100
│   آمن    │  مراقبة  │  تحذير   │  خطر  │
│  (أخضر)  │ (أصفر)   │ (برتقالي)│ (أحمر)│
```

| النطاق | اللون | الإجراء |
|--------|-------|---------|
| 0 – 29 | أخضر | مراقبة عادية |
| 30 – 59 | أصفر | تنبيه خفيف + مراجعة |
| 60 – 79 | برتقالي | تنبيه قوي + إرشادات |
| 80 – 100 | أحمر | تنبيه طارئ + اتصال تلقائي |

---

## 5. نموذج الذكاء الاصطناعي

### 5.1 نوع النموذج

```
LSTM (Long Short-Term Memory) Neural Network
     ↑
مناسب لأنه يحلل تسلسل زمني للإشارات الحيوية
```

### 5.2 معمارية النموذج

```python
# بنية النموذج المقترحة
Input:  [60 samples × 7 features]  # آخر 5 دقائق
         ↓
LSTM Layer 1: 128 units, return_sequences=True
         ↓
Dropout: 0.3
         ↓
LSTM Layer 2: 64 units
         ↓
Dense: 32 units (ReLU)
         ↓
Output: Risk Probability (0.0 - 1.0)
```

### 5.3 بيانات التدريب

- **MIMIC-IV Database**: بيانات ICU حقيقية (PhysioNet)
- **PTB-XL ECG Database**: 21,000 تسجيل ECG
- **Apple Heart Study**: بيانات Afib من Apple Watch

### 5.4 الأنماط الخطرة التي يكتشفها النموذج

| النمط | الوصف | التحذير المبكر |
|-------|-------|----------------|
| Cardiac Cascade | انهيار تدريجي في HRV + SpO2 | 8-12 دقيقة |
| Hypoglycemic Event | هبوط سكر سريع + تعرق (temp) | 5-10 دقائق |
| Arrhythmia Onset | بداية إيقاع غير منتظم في ECG | فوري |
| Vasovagal Syncope | انخفاض HR + ضغط مفاجئ | 3-5 دقائق |

---

## 6. هيكل التطبيق

### 6.1 watchOS App (على الساعة)

```
WristICU Watch App
├── ComplicationView     ← Risk Score دائماً على الشاشة الرئيسية
├── MainDashboardView    ← عرض جميع المؤشرات لحظياً
├── AlertView            ← تنبيه بملء الشاشة عند الخطر
├── ECGView              ← عرض تخطيط القلب
└── SensorEngine         ← جمع البيانات في الخلفية
```

### 6.2 iOS App (على الجوال)

```
WristICU iPhone App
├── DashboardView        ← لوحة تحكم رئيسية
│   ├── RiskGauge        ← عداد Risk Score
│   ├── VitalSigns       ← جميع المؤشرات
│   └── CGMGraph         ← منحنى السكر
├── HistoryView          ← سجل الأحداث والتنبيهات
├── ProfileView          ← بيانات المريض والـ Baseline
├── EmergencyView        ← إعداد جهات الاتصال الطارئة
└── AIEngine             ← نموذج LSTM محلي (CoreML)
```

### 6.3 تدفق البيانات

```
Apple Watch Sensors
        │
        ▼
SensorEngine (watchOS)
        │ WatchConnectivity
        ▼
DataProcessor (iPhone)
        │
        ├──▶ HealthKit Storage
        │
        ├──▶ LSTM Model (CoreML)
        │           │
        │           ▼
        │    Risk Score (0-100)
        │           │
        └──▶ AlertEngine
                    │
                    ├── Haptic (Watch)
                    ├── Sound Alert (iPhone)
                    ├── Push Notification
                    └── Emergency SOS
```

---

## 7. نظام التنبيه

### 7.1 مستويات التنبيه

```
Risk 30-59:  نبضة خفيفة على الساعة + إشعار هادئ
Risk 60-79:  نبضات متكررة + صوت تحذيري + رسالة نصية
Risk 80+:    تنبيه كامل + سيارة إسعاف + إرسال بيانات للطارئ
```

### 7.2 الاتصال الطارئ التلقائي

عند Risk Score > 85 لمدة > 90 ثانية:
1. تشغيل صفارة طارئة على iPhone
2. إرسال SMS لأفراد العائلة مع الموقع
3. عرض رسالة: "هل أنت بخير؟" — إذا لم يُجب في 30 ثانية
4. الاتصال بالطوارئ (911/998) تلقائياً

---

## 8. المكدس التقني

```
التقنية              الاستخدام
──────────────────────────────────────────
Swift / SwiftUI      واجهة المستخدم (iOS + watchOS)
HealthKit            جمع البيانات الصحية
Core ML              تشغيل نموذج LSTM محلياً على الجهاز
Create ML            تدريب النموذج
WatchConnectivity    التواصل بين الساعة والجوال
CoreData             تخزين البيانات التاريخية
CloudKit             مزامنة سحابية اختيارية
Python + TensorFlow  تدريب النموذج وتحويله لـ CoreML
```

---

## 9. خطة التطوير البحثي

### المرحلة 1 — Prototype (شهر 1-2)
- [ ] تطبيق watchOS يجمع HR, HRV, SpO2
- [ ] عرض Risk Score بسيط
- [ ] تكامل HealthKit

### المرحلة 2 — AI Integration (شهر 3-4)
- [ ] تدريب LSTM على MIMIC-IV
- [ ] تحويل النموذج لـ CoreML
- [ ] اختبار دقة التنبؤ

### المرحلة 3 — CGM + Alerts (شهر 5-6)
- [ ] ربط Dexcom/Libre عبر HealthKit
- [ ] نظام التنبيه الطارئ
- [ ] واجهة المستخدم الكاملة

### المرحلة 4 — Validation (شهر 7-8)
- [ ] اختبار على متطوعين أصحاء
- [ ] مقارنة مع أجهزة طبية معتمدة
- [ ] كتابة ورقة بحثية

---

## 10. الاعتبارات الأخلاقية والقانونية

1. **ليس جهاز طبي معتمد** — لا يحل محل التشخيص الطبي
2. **موافقة المستخدم** — يجب الإفصاح الكامل عن طبيعة النظام
3. **خصوصية البيانات** — جميع البيانات تُعالج محلياً على الجهاز
4. **HIPAA Compliance** — اتباع معايير حماية البيانات الصحية
5. **FDA Disclaimer** — تصنيف كـ "Wellness Device" لا "Medical Device"

---

## 11. المراجع البحثية

- Hannun et al. (2019) — "Cardiologist-level arrhythmia detection with CNN" — Nature Medicine
- Attia et al. (2019) — "ECG-based AI to detect LVSD" — Nature Medicine
- MIMIC-IV Clinical Database — PhysioNet
- Apple Heart Study (2019) — Stanford Medicine
- PTB-XL ECG Dataset — PhysioNet

---

*Wrist ICU v1.0 — Research Concept | Biomedical Engineering Project*
*تصميم: طالب هندسة طب | 2026*
