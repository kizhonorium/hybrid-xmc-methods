# zhang2025gkiicd — GKI-ICD: загальний каркас ін'єкції знань про коди ICD (опис + синоніми + ієрархія) через синтез «настанови» та багатозадачне навчання

**Бібл.:** Zhang X., Zhang K., Ma W., Wang R., Wu C., Li Y., Zhou S. K. A General Knowledge Injection Framework for ICD Coding. Findings of ACL 2025, pp. 7180–7189. DOI: 10.18653/v1/2025.findings-acl.374 · arXiv: 2505.18708 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–5, Табл. 1–4, Limitations; адреси нижче — за секціями/таблицями arXiv-версії, бо у pdftotext немає нумерації сторінок)

## 1. Проблема, яку розв'язує
ICD-кодування — призначення підмножини з ~10^4 медичних кодів довгому (~1500 слів, Fig. 1) клінічному документу. Дві названі перешкоди: «extremely long-tailed» розподіл кодів, більшість яких не має достатньо прикладів, і відсутність анотацій доказових фрагментів для кожного коду (§1). Попередні роботи вводять лише один тип знань про код спеціалізованим модулем (multi-synonym attention для синонімів; GNN із матрицею суміжності для ієрархії — MSATT-KG), модулі несумісні між собою й погано масштабуються на сучасні енкодери (§1).

## 2. Метод
Три типи знань про код (§3.2.1): **Description** — офіційний опис коду в ICD-9; **Synonym** — синоніми з UMLS через CUI, з яких випадково вибирається один (eq. 6–7); **Hierarchy** — описи всіх груп, до яких належить код (приклад: 038.9 «unspecified septicemia» → 030–041 «other bacterial diseases» → 001–139 «infectious and parasitic diseases»), Hierarchy(c_i) → H_p = {Hierarchy(c_i) | c_i ∈ C_p} (eq. 8). Для кожної навчальної пари (x, y) синтезується «настанова» x̂: позитивні коди C_p замінюються описами (або синонімами), додаються ієрархічні описи, порядок перемішується, усе конкатенується в один рядок. Багатозадачна мета L = L_raw(x, y) + L_guide(x̂, y) + λ·L_sim(E, Ê) (eq. 15): BCE на сирому документі (eq. 9), BCE на настанові (eq. 11) і косинусна узгодженість код-специфічних представлень, обчислених з документа й з настанови лише для позитивних кодів (eq. 12–14). Архітектура незмінна — PLM-CA (енкодер PLM + label attention + лінійний класифікатор на кожен код, §3.3); «without requiring any additional specially-designed networks or prompts» (§1). Не гібрид у сенсі рубрики: один нейронний енкодер без індексу/дерева/ANN/LLM.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | augmentation | text | inferred |
- **P=none** — плоский BCE по всіх C кодах (eq. 10, §3.2.2); кандидатів не звужують, індексу немає.
- **G=given-taxonomy** — задана ієрархія ICD-9 (коди → групи → розділи) як джерело Hierarchy(c_i) (§3.2.1).
- **R=3** — структура входить у навчальну мету як додатковий доданок (L_guide + λ·L_sim, eq. 15) над синтетичним входом, зібраним із описів ієрархії; це не факторизація (R=2) і не звуження кандидатів/негативів (R=1 з підказки індексу — не підходить, бо ієрархія не фільтрує мітки). На виводі ієрархія не використовується взагалі.
- **W=augmentation** — механізм проти хвоста — синтетичні навчальні зразки (настанови) з описів/синонімів/ієрархії; вторинно label-features (текст опису коду як представлення мітки в настанові).
- **M=text** — виписки MIMIC-III (§4.1).

## 4. Датасети й масштаб
| Колекція | L | N (train / dev / test) | Джерело |
|---|---|---|---|
| MIMIC-III-Full | 8 929 | 47 723 / 1 631 / 3 372 | Table 1, §4.1 |
| MIMIC-III-Top-50 | 50 | 8 066 / 1 573 / 1 729 | Table 1, §4.1 |
**max_L:** 8 929 (Table 1, §4.1; L_unit: унікальні коди ICD-9 у наборі; повна ICD-9 ≈ 14 000 кодів, ICD-10-CM > 70 000 — Limitations). Глибина ієрархії: 3 рівні за прикладом §3.2.1 (код → група → розділ). Частка кодів із <5 прикладами не надрукована: Table 4 групує коди за частотою (>500 … 1–10), але кількість кодів у групах не наведена.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro AUC / Micro AUC (GKI-ICD; PLM-CA 0.916 / 0.989) | 0.962 / 0.993 | MIMIC-III-Full | Table 2, §4.2 |
| Macro F1 / Micro F1 (GKI-ICD; PLM-CA 0.103 / 0.599) | 0.123 / 0.612 | MIMIC-III-Full | Table 2, §4.2 |
| P@8 / P@15 (GKI-ICD; PLM-CA 0.772 / 0.616) | 0.777 / 0.624 | MIMIC-III-Full | Table 2, §4.2 |
| Macro AUC / Micro AUC / Macro F1 / Micro F1 / P@5 | 0.933 / 0.952 / 0.692 / 0.735 / 0.681 | MIMIC-III-Top-50 | Table 2, §4.2 |
| Абляція, Macro F1: w/o knowledge → +desc → +desc+syn → +desc+hie → all | 0.109 → 0.118 → 0.123 → 0.123 → 0.123 | MIMIC-III-Full | Table 3, §4.3 |
| Абляція, Micro F1: w/o → +desc → +desc+syn → +desc+hie → all | 0.606 → 0.609 → 0.611 → 0.611 → 0.612 | MIMIC-III-Full | Table 3, §4.3 |
| Абляція, MAP: w/o → +desc → +desc+syn → +desc+hie → all | 0.653 → 0.658 → 0.660 → 0.661 → 0.661 | MIMIC-III-Full | Table 3, §4.3 |
| F1 за частотою коду, PLM-CA → GKI-ICD: >500 | 0.684 → 0.687 | MIMIC-III-Full | Table 4, §4.4 |
| F1: 101–500 / 51–100 / 11–50 | 0.508→0.509 / 0.413→0.420 / 0.293→0.322 | MIMIC-III-Full | Table 4, §4.4 |
| F1: 1–10 прикладів (рідкісні коди) | 0.029 → 0.132 (+0.103) | MIMIC-III-Full | Table 4, §4.4 |
| Відносний приріст над PLM-CA: Macro AUC / Micro AUC | +4.6 % / +2.0 % (Full); +1.7 % / +2.6 % (Top-50) | — | §4.2 |

## 6. Що бере огляд
- **§8.4 / T8:** не ієрархічно-обізнана втрата в сенсі d_T — джерело «штрафу» = текст описів предків у синтетичному вході + BCE/косинусна узгодженість; d_T не використано; n_l не враховано; multi-label; max L = 8 929; не в partition-конвеєрі; модальність text; метрика приросту — Table 3 (hie над desc: +0.005 Macro F1, +0.002 Micro F1, +0.003 MAP; hie над desc+syn: 0 / +0.001 / +0.001).
- **§9 (хвіст):** Table 4 — на кодах з 1–10 прикладами F1 0.029 → 0.132; це сумарний ефект усіх трьох типів знань — абляції за типом знань на рідкісних кодах немає, тож приписати приріст саме ієрархії не можна.
- **§8 / §11 / T10:** MIMIC-III-Full (8 929 кодів) — найбільший у нашому корпусі випадок «задана таксономія як механізм проти хвоста» в масштабі 10^4 (facts:r2-longtail-hierarchy: на ≥10^5 таких робіт не знайдено; більший — singh2026graphconstrained, 15 761 листок ICD-10-CM).
- **§12 / T12:** Macro/Micro AUC, Macro/Micro F1, P@8/P@15 (Full), P@5 (Top-50), MAP; F1 за частотними кошиками кодів — приклад «хвостової» метрики без propensity.
- **§7.7:** «LLMs under zero-shot prompting perform worse than fine-tuned PLMs» (§4.2, з посиланням на Boyle et al. 2023); fine-tuned LLM для ICD не відомі авторам.
- **§6 / T6:** ⟨none, given-taxonomy, 3, augmentation, text⟩; hybrid=false.

## 7. Цитати ≤15 слів
- «integrates three key types of knowledge, namely ICD Description, ICD Synonym, and ICD Hierarchy» (Abstract)
- «particularly grouping rare codes with more common ones» (§1, про ICD Hierarchy)
- «without requiring any additional specially-designed networks or prompts» (§1, contributions)
- «an improvement of 0.103 micro-F1 score over PLM-CA» (§4.4)
- «easy to be applied to other multi-label classification problems» (§5 Conclusion)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу R=1 → перекодовано в R=3: ієрархія не звужує кандидатів/негативів, а входить у додаткові доданки втрати через синтетичний вхід. Підказка W «description+synonym+hierarchy knowledge injection» → найближче augmentation (+ label-features як вторинне).
- max_L індексу null (бенчмарки названі лише узагальнено в анотації) → 8 929 із Table 1.
- **Table 3:** додавання hie до desc+syn дає 0.000 Macro F1 / +0.001 Micro F1 / +0.001 MAP — маргінальний внесок ієрархії за наявності синонімів ≈ 0; головний виграш дає опис (+0.009 Macro F1). Для §8.4 це аргумент обережності: «ієрархія допомагає» тут не відокремлена від «опис допомагає».
- Table 4 підписана як «F1-scores», §4.4 називає той самий приріст «micro-F1» — одиниця не зовсім однозначна.
- Базова лінія «w/o knowledge» у Table 3 (Macro F1 0.109) ≠ PLM-CA у Table 2 (0.103): за підписом Table 3 усі абляційні моделі використовують R-drop і 8192 токени замість 6144.
- Limitations: лише ICD-9; не інтегровано Alphabetic Index; MRR/AKIL (Table 2) використовують додаткові людські анотації (DRG/CPT), тому порівняння з ними «unfair».
- Код: https://github.com/xuzhang0112/GKI-ICD (Abstract) → code_available=true.
- Сусіди в корпусі: singh2026graphconstrained (ICD-10-CM), vo2025synthetic (таксономія в промптах), kim2024hierarchyaware (HTC-масштаб).
