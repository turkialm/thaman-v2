# Data request — REGA Real Estate Indicators (Riyadh district × asset type)

**Why a request:** the REI platform terms (§8 Intellectual Property, checked 2026-12-13, page last modified
2026-11-11) forbid copying, downloading or creating derivative works from platform content without the
Authority's written approval. Manual pulls from the dashboard are therefore not used. Send this request;
use the data only after written approval, under its stated terms.

Send via: REGA "Open Data" / data-request channel on rega.gov.sa (or the REI "Support and Assistance" page).
Signed as Turki Almurahhem; add a mobile number or an Arabic spelling of the name if wanted.

---

## العربية

السادة / الهيئة العامة للعقار — منصة المؤشرات العقارية      المحترمين

السلام عليكم ورحمة الله وبركاته،

أنا Turki Almurahhem، باحث مستقل، أطوّر «ثمن»: نموذج تقييم عقاري آلي لمدينة الرياض يعتمد على البيانات المفتوحة. يعتمد النموذج بشكل رئيسي على متوسط سعر المتر المربع للربع السابق لكل حي ونوع عقار.

بعد انتقال صفقات عدد من أحياء الرياض إلى السجل العقاري، لم تعد بيانات وزارة العدل المفتوحة تغطيها، وأصبحت أسعار نحو 87 حياً في النموذج متوقفة عند الربع الثالث من 2025.

أطلب التكرم بالموافقة الكتابية على استخدام البيانات التالية لأغراض بحثية غير تجارية:

- **النطاق:** مدينة الرياض.
- **المستوى:** حي × نوع العقار (أرض سكنية، شقة، فيلا، دور، دبلكس، عمارة) × ربع سنة.
- **الفترة:** من الربع الأول 2024 إلى أحدث ربع متاح.
- **الحقول:** متوسط سعر المتر المربع، ووسيط سعر المتر المربع إن توفر، وعدد الصفقات، وإجمالي المساحة.
- **الصيغة:** CSV أو Excel.

**لا أطلب أي بيانات شخصية أو بيانات ملاك أو أرقام صكوك.** ستُستخدم البيانات في تقدير الأسعار والتحقق من دقة النموذج فقط، مع الإشارة إلى الهيئة كمصدر. ولن تُعاد إتاحتها خاماً، ونلتزم بأي شروط تحددها الهيئة.

وتفضلوا بقبول فائق الاحترام،
Turki Almurahhem — turkialmurahhem@gmail.com — https://www.linkedin.com/in/turki-almurahhem

## English

To: Real Estate General Authority (REGA) — Real Estate Indicators Platform

I am Turki Almurahhem, an independent researcher. I develop THAMAN, an automated valuation model for Riyadh built on open data. Its main input is the previous quarter's average price per m² by district and property type.

Since deeds moved to the Real Estate Registry, MOJ open data no longer covers part of Riyadh city. About 87 districts in the model are now priced from data frozen at 2025 Q3.

I request written approval to use the following data for non-commercial research purposes:

- **Scope:** Riyadh city.
- **Granularity:** district × asset type (residential land, apartment, villa, floor, duplex, building) × quarter.
- **Period:** 2024 Q1 to the latest available quarter.
- **Fields:** average SAR/m², median SAR/m² if available, number of transactions, and total area.
- **Format:** CSV or Excel.

**No personal data, owner fields or deed numbers are requested.** The data would be used only to estimate prices and check the model's accuracy, with REGA credited as the source. It would not be redistributed in raw form, and any conditions REGA sets would be followed.

Turki Almurahhem — turkialmurahhem@gmail.com — https://www.linkedin.com/in/turki-almurahhem

---

## When approved (for Claude)

The data is a typed, district-level source for the stale cells (L-30).

1. **Check it** against Suhail where both exist: same district × type × quarter, ratio and correlation.
2. **Apply it as serving only.** Add it to `riyadh_district_type_quarter_medians_serving.csv` for districts with no Suhail deals, scaled by the REGA/Suhail ratio. Make one change.
3. **Validate point in time** on the same deals:
   - stale-proxy test as in L-30: frozen 32.9% vs fresh 28.6%;
   - beat the frozen prices before adopting.
4. **Clear the warning** for refreshed cells; it clears automatically once a cell's quarter is current.
