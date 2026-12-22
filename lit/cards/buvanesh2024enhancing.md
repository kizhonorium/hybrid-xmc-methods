# buvanesh2024enhancing — LEVER: дисперсія розмітки (label variance) як причина слабкого хвоста в OvA-екстремальних класифікаторах; дистиляція від хвостостійкого Siamese-вчителя в OvA-шар

**Бібл.:** Buvanesh A., Chand R., Prakash J., Paliwal B., Dhawan M., Madan N., Hada D., Jain V., Mehta S., Prabhu Y., Gupta M., Ramjee R., Varma M. Enhancing Tail Performance in Extreme Classifiers by Label Variance Reduction. ICLR 2024 (poster); proceedings.iclr.cc vol. 2024, pp. 28878–28910, publication date 2024-05-31; OpenReview 6ARlSgun7J; DOI відсутній; на arXiv немає · статус: verified (publisher page; facts:r2-normative-metrics)
**Повний текст:** недоступний (lit/text/buvanesh2024enhancing.txt відсутній; OpenReview forum/API/PDF — 403 challenge; PDF на proceedings.iclr.cc існує, 655 392 байт, але не завантажено — facts:r2-normative-metrics). Картка — ЛИШЕ з індексу (анотація частково, ~500 симв.; description_uk; notes) і фактів. Кодування — inferred; числа — з анотації, без адрес таблиць.

## 1. Проблема, яку розв'язує
Слабкість OvA-екстремальних класифікаторів (типу Renée) на хвостових мітках. Нова, «previously unexamined» причина — дисперсія розмітки (label variance): «noise in which of several plausible labels get annotated» (анотація, індекс) — для рідкісної мітки з кількома правдоподібними альтернативами анотатор довільно обирає одну, і OvA-класифікатор бачить суперечливий сигнал. Це доповнює традиційні пояснення (перенавчання на малих вибірках, пропущені мітки).

## 2. Метод (за анотацією)
LEVER — каркас дистиляції знань: хвостостійкий вчитель «Siamese-style model» (двоенкодер, чиї подання міток згладжують дисперсію розмітки) передає знання в OvA-шар учня (м'які цілі замість шумних жорстких), «with generalisation guarantees». Сумісний із провідними XC-архітектурами: «new state of the art on top of Renée». Заявлені прирости «around 5% and 6% points in PSP and coverage» (анотація; notes індексу). Також випущено «two new, harder XC datasets» (назви в доступних джерелах не наведені). Гібридизація: Siamese-двоенкодер (вчитель) + OvA-класифікатор на нейронному енкодері (учень) — гібрид на етапі НАВЧАННЯ, без індексу/дерева.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | transfer | text | inferred (анотація) |
- **P=none** — OvA-шар над усіма мітками; розбиття простору міток не згадується (підказка longtail: «none (OvA classifier layer)»).
- **G=none** — жодної таксономії чи навченої ієрархії; хвіст визначається частотою.
- **R=0** — структура міток у навчанні не фігурує; дистиляція — на рівні виходів/подань.
- **W=transfer** — перенесення знання від хвостостійкого вчителя (Siamese) в OvA-учня через дистиляцію; це не перезважування втрат і не propensity (PSP — метрика оцінки). Обидві підказки індексу (longtail, xmc-dense-llm) дають transfer — taxonomy_conflict=true в індексі стосується лише формулювання.
- **M=text** — XC-текстові бенчмарки (за анотацією «multiple XC datasets»; конкретні назви недоступні).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| «multiple XC datasets» + 2 нові, складніші XC-колекції (назви не наведено) | не вказано | не вказано | анотація (індекс) |
**max_L:** null (не надруковано в доступних джерелах). Глибина ієрархії — не застосовна; частка рідкісних — недоступна.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Приріст PSP (п.п.) | ≈ +5 | не вказано | анотація (індекс notes: «around 5% and 6% points in PSP and coverage») |
| Приріст coverage (п.п.) | ≈ +6 | не вказано | анотація (індекс) |
| SOTA поверх Renée | так (без чисел) | — | анотація (індекс) |
Для T13: «5–6 points» — з анотації; чи це PSP@1/@5 і яка саме coverage@k — невідомо.

## 6. Що бере огляд
- §9 (хвіст): сучасний (2024) представник механізму transfer — хвіст лікують на рівні OvA-шару дистиляцією від подання, стійкого до дисперсії розмітки; частота/структура не використовуються → підтримує тезу §9 «long-tail-література не використовує структурну відстань». Нова причина хвостової слабкості (label variance) — окремий пункт §3.3 поряд із missing labels (Jain 2016) і перенавчанням.
- §7.1 (OvA) / §7.6 (двоенкодери): «Siamese як вчитель, OvA як учень» — інверсія типового конвеєра (DECAF/NGAME: енкодер → OvA); спільні автори з yadav2024emmett (Buvanesh, Paliwal, Prabhu, Varma).
- §11 / T10: два нові «harder» XC-датасети — потенційно для T10, але без назв/L/N (потрібен текст).
- T6: ⟨none, none, 0, transfer, text⟩; hybrid=true (Siamese-вчитель + OvA-учень; без індексу — за строгою рубрикою може бути false); partition_pipeline=false; max L=null.
- §12 / T12: PSP + coverage як хвостові метрики.

## 7. Цитати ≤15 слів
- «noise in which of several plausible labels get annotated» (анотація, індекс)
- «around 5% and 6% points in PSP and coverage» (анотація, індекс notes)
- «new state of the art on top of Renée» (анотація, індекс)

## 8. Розбіжності, застереження, зв'язки
- Повний текст не читано; анотацію в індексі бачено лише частково (~500 симв., notes xmc-dense-llm). Усі числа — без адрес.
- ПАСТКА тезки: agarwal2025lever (ICERECT 2025, arXiv 2511.07459, один автор) повторює назву «LEVER» і майже дослівно формулювання анотації — індекс його виключає; не використовувати як підтвердження чисел цієї роботи.
- Бібліографія: DOI відсутній; сторінки 28878–28910 — нумерація proceedings.iclr.cc, не OpenReview (facts:r2-normative-metrics); OpenReview (forum/api v1/v2/pdf) 2026-09-07 — 403 challenge; arXiv-версії немає.
- Індекс taxonomy_conflict=true — лише різні формулювання W («transfer (distillation from tail-robust teacher)» vs «transfer»); фактичного конфлікту немає.
- hybrid: індекс axes включає hybrid; за строгою рубрикою (потрібен явний індекс/дерево) — сумнівно; коду як true з застереженням.
- Зв'язки: Renée (базовий OvA), NGAME/DEXA/EMMETT (той самий колектив), Jain 2016 (missing labels — інша причина хвостової слабкості), prakash2025skim (world knowledge для missing labels; Buvanesh співавтор).
