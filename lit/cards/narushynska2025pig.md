# narushynska2025pig — Ієрархічна класифікація товарів у GS1 GPC: глобальна деревна модель із критерієм Penalized Information Gain і динамічними ваговими коефіцієнтами рівнів

**Бібл.:** Narushynska O., Arzubov M., Teslyuk V. Construction of hierarchical classification model for product management: Penalized Information Gain considering dynamic weight coefficients. Eastern-European Journal of Enterprise Technologies, 1(3(133)), 2025, pp. 17–27. DOI: 10.15587/1729-4061.2025.321273 · статус: verified (Crossref; PDF header received 04.12.2024 / accepted 10.02.2025 — index notes)
**Повний текст:** недоступний у lit/text (файлу narushynska2025pig.txt немає); картка складена з індексу (index:narushynska2025pig — abstract, description_uk, notes, max_L_source, які були отримані індексатором із PDF через pdftotext) і фактів facts:r2-ukrainian-deep (запис «GS1 GPC … 3 segments, 17 families, 44 classes and 89 bricks», source_ref doi:10.15587/1729-4061.2025.321273, evidence «Sect. 5.1 and Table 2 of the EEJET PDF»)

## 1. Проблема, яку розв'язує
Класифікація текстових описів товарів у ЗАДАНІЙ чотирирівневій таксономії GS1 Global Product Classification (segment → family → class → brick). Локальні схеми (per-level, per-node, per-parent) накопичують каскадні помилки згори вниз; плоскі класифікатори ігнорують структуру й дають неузгоджені шляхи (index:abstract). Повна GPC має 21 сегмент, > 200 родин, > 5 000 бриків (index:max_L_source, Sect. 5.1; facts:r2-ukrainian-deep).

## 2. Метод (за індексом)
Глобальна модель на деревах/ансамблях (Random Forest, XGBoost), у якій критерій розщеплення — Penalized Information Gain (PIG): інформаційний приріст обчислюється за кількома рівнями таксономії й зважується динамічними коефіцієнтами, що більше цінують верхні рівні, щоб штрафувати каскадні помилки та зберігати узгодженість прогнозів по рівнях (index:abstract, description_uk). Векторизація — BPE + BERT (index:abstract). Порівняння з плоскими, per-level, per-node і per-parent RF/XGBoost базовими лініями (index:abstract, notes). Відтворює дихотомію Silla–Freitas «локальні vs глобальні» на товарній номенклатурі (index:description_uk). Не гібрид у сенсі рубрики: дерева рішень над ознаками (не дерево міток як індекс) + BERT-ознаки як вхід.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | inferred (з індексу; текст не читано) |
- **P=none** — простір міток не розбивається; одна глобальна модель на всю таксономію (index:abstract).
- **G=given-taxonomy** — GS1 GPC, зовнішня 4-рівнева номенклатура (index:abstract; facts).
- **R=3** — структура входить у КРИТЕРІЙ НАВЧАННЯ як явно зважений (по рівнях) доданок інформаційного приросту, понад будь-яку факторизацію; локальні базові лінії (per-parent/per-node) — R=2 (top-down), як і зазначає index:notes («R=3 for the global PIG model; the local baselines are R=1» — за КОДЕКСОМ 2026-09-07 top-down локальні схеми — це R=2, не R=1; див. §8).
- **W=none** — динамічні ваги залежать від РІВНЯ вузла, а не від частоти мітки; окремого механізму для рідкісних бриків не описано (index:abstract).
- **M=text** — текстові описи товарів (index:abstract).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Синтезований набір описів товарів у GS1 GPC (список продуктів ресторанного постачальника, розмічений експертами + описи з directionsforme.com; сегменти Food/Beverages/Tobacco, Cleaning/Hygiene, Tableware, Cutlery) | 89 бриків (3 сегменти / 17 родин / 44 класи) | 28 677 train / 7 201 test | index:max_L_source («Table 2 of the PDF»); index:notes; facts:r2-ukrainian-deep (Sect. 5.1, Table 2) |
**max_L:** 89 (index:max_L_source: Table 2 PDF; L_unit: leaves (bricks); усі вузли: 3 + 17 + 44 + 89 = 153, підрахунок мій). Глибина: 4 рівні. Частка міток із <5 прикладами — не відома (індекс/факти не містять).

## 5. Метрики та ключові числа (за індексом)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| F1 на рівні brick: глобальна PIG-модель / найкраща локальна / плоский XGBoost | 0,72 / 0,66 / 0,44 | GPC-вибірка | index:abstract (PDF, таблиця результатів — номер не зафіксовано) |
| F1 по рівнях, PIG-модель: segment / family / class / brick | 0,97 / 0,87 / 0,78 / 0,72 | GPC-вибірка | index:notes |

## 6. Що бере огляд
- **§1.1:** найближчий український аналог задачі CPV/ДК 021:2015 — товарна номенклатура з 4-рівневою логікою (GPC: segment/family/class/brick ≈ ДК 021: розділ/група/клас/категорія), Львівська політехніка; facts:r2-ukrainian-deep фіксують, що жодної української публікації саме про автоматичне призначення кодів ДК 021 не знайдено — отже, ця робота є найближчою вітчизняною точкою.
- **§8.1 / §8.4 / T8:** структура в критерії розщеплення дерев (рівнево-зважений інформаційний приріст) — джерело штрафу = рівень вузла; d_T не використано (лише рівні); n_l не враховано; single-label шлях; max L = 89; не в partition-конвеєрі; text; приріст: brick-F1 0,72 vs 0,66 (локальні) vs 0,44 (плоскі).
- **§7.3 / §6 / T6:** ⟨none, given-taxonomy, 3, none, text⟩; hybrid=false; демонструє, що глобальна модель з таксономічним критерієм б'є локальні top-down на глибокому рівні.
- **§11 / T10:** GPC-вибірка 28 677 / 7 201, 89 листків, глибина 4 — HTC-масштаб, не XMC; T10 як «прикладна номенклатурна» колекція.
- **§13:** відсутність нейронного класифікатора та масштабу (89 із > 5 000 бриків GPC) — аргумент, чому для CPV-масштабу потрібні енкодери + розбиття простору міток.

## 7. Цитати ≤15 слів
- Немає (повний текст не читано; цитувати з індексу не можна).

## 8. Розбіжності, застереження, зв'язки
- **Повний текст недоступний**: усі числа — з index:abstract / index:notes / index:max_L_source і facts:r2-ukrainian-deep; індексатор читав PDF (pdftotext), але текст у lit/text не збережено. Номер таблиці з F1 у PDF не зафіксовано — перевірити при появі тексту.
- index:notes: «R=3 for the global PIG model; the local baselines are R=1» — за КОДЕКСОМ (R=2 = top-down/факторизація) локальні per-parent/per-node лінії слід кодувати R=2, а не R=1; підказка індексу R=3 для головної моделі прийнята.
- «Synthesized product dataset» (index:abstract) vs index:notes «restaurant-supplier product list labelled by experts + directionsforme.com descriptions» — набір зібраний із двох реальних джерел і відображений у GPC; слово «synthesized» стосується компонування, не генерації.
- Sister-роботи тієї ж групи: narushynska2025entropy (BDCC 9(3):65 — той самий PIG на двох реальних GPC-наборах, ~30 000 описів) і 10.3390/bdcc8040041 (упорядковане ручне маркування в GPC: 760 хв/1 000 зразків, точність 99/95/92/90 % по рівнях — facts:r2-ukrainian-deep).
- code_available — невідомо (null).
