# cui2019classbalanced — Class-Balanced Loss Based on Effective Number of Samples (CB-loss: вага 1/E_n, E_n = (1−β^n)/(1−β); single-label зір)

**Бібл.:** Cui Y., Jia M., Lin T.-Y., Song Y., Belongie S. Class-Balanced Loss Based on Effective Number of Samples. CVPR 2019, pp. 9260–9269. DOI: 10.1109/CVPR.2019.00949; arXiv: 1901.05555 (v1) · статус: verified (Crossref)
**Повний текст:** прочитано повністю (arXiv v1, 12 с.: анотація, §1–6, Табл. 1–3, Fig. 5–6; додаток — не читано; адреси — сторінки arXiv-версії)

## 1. Проблема, яку розв'язує
Довгий хвіст у розпізнаванні зображень (single-label, C класів): «a few classes account for most of the data, while most classes are under-represented» (Abstract, p. 1). Стандартні відповіді — ресемплінг або перезважування за оберненою частотою — на великих довгохвостих колекціях працюють погано; емпірично краще «smoothed version of inverse square root of class frequency» (§1, p. 2). Питання: як принципово вибрати вагу класу між «без перезважування» та «обернена частота»?

## 2. Метод
**Ефективна кількість прикладів**: кожен приклад — не точка, а мала область простору ознак; при N унікальних «прототипах» класу ймовірність, що новий приклад перекривається з уже побаченими, зростає; звідси E_n = (1−β^n)/(1−β), β = (N−1)/N (Definition 1, Proposition 1, §3.2, p. 3); E_n = Σ_{j=1}^n β^{j−1}: j-й приклад вносить β^{j−1} (eq. 3, p. 3); E_n = 1 при β=0, E_n → n при β→1 (Implication 1, p. 3). **CB-loss**: множник (1−β)/(1−β^{n_y}) ∝ 1/E_{n_y} перед будь-якою втратою L(z, y) (eq. 5?, §4, p. 4), нормований так, щоб Σα_i = C (p. 4); β — єдиний гіперпараметр, спільний для всіх класів (N_i = N, p. 4), що «smoothly adjust[s] … between no re-weighting and re-weighing by inverse class frequency» (§4, p. 4). Втрата-агностик: CB softmax (§4.1), CB sigmoid (eq. 11, §4.2, p. 5), CB focal (§4.3, p. 5); сигмоїда обґрунтована тим, що «doesn't assume the mutual exclusiveness among classes» і «unifies single-label classification with multi-label prediction» (§4.2, p. 5). Тренувальна деталь для сигмоїдних втрат: ініціалізація зсуву останнього шару b = −log((1−π)/π), π = 1/C (§5.2, p. 6). Мережі: ResNet-32 (CIFAR), ResNet-50/101/152 (iNaturalist, ILSVRC), TPU (§5.2, p. 6). Структура класів не використовується (жодної таксономії, хоча iNaturalist має біологічну ієрархію видів).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | image | stated (W, M) / inferred (P, G, R) |
- **P=none** — плоский softmax/sigmoid над C ≤ 8 142 класами; розбиття простору міток відсутнє.
- **G=none** — таксономія не використовується; **структура міток не використовується** (iNaturalist має ієрархію таксонів, у роботі — ні слова).
- **R=0** — жодної структурної ролі.
- **W=reweighting** — «re-weighting scheme that uses the effective number of samples for each class to re-balance the loss» (Abstract, p. 1); per-class множник 1/E_{n_i}, інтерполяція між частотно-сліпою втратою та оберненою частотою.
- **M=image** — CIFAR-10/100 (штучно довгохвості), iNaturalist 2017/2018, ILSVRC 2012 (Table 1, p. 5).
- **multilabel=false** — single-label класифікація (top-1/top-5 error); сигмоїдний варіант лише «сумісний» з мультиміткою, не тестований на ній.

## 4. Датасети й масштаб
| Колекція | C (класів) | N train | Imbalance factor (max/min) | Джерело |
|---|---|---|---|---|
| Long-Tailed CIFAR-10 (5 версій) | 10 | ≤50 000 (з CIFAR-10) | 10 / 20 / 50 / 100 / 200 | Table 1, p. 5; §5.1, p. 5–6 |
| Long-Tailed CIFAR-100 (5 версій) | 100 | ≤50 000 | 10–200 | Table 1, p. 5 |
| iNaturalist 2017 | 5 089 | 579 184 | 435.44 | Table 1, p. 5; §5.1, p. 6 |
| iNaturalist 2018 | 8 142 | 437 513 | 500.00 | Table 1, p. 5; §5.1, p. 6 |
| ILSVRC 2012 | 1 000 | 1 281 167 (val 50 000) | 1.78 | Table 1, p. 5; §5.1, p. 6 |
**max_L:** 8 142 класи (Table 1, p. 5, iNaturalist 2018; L_unit: single-label класи, не мітки). Хвіст задано через imbalance factor, а не частку класів з ≤k прикладів.

## 5. Метрики та ключові числа (error rate, %)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top-1 err, IF=100: Softmax / Sigmoid / Focal(γ=1) / CB (SM, β=0.9999) | 29.64 / 29.55 / 29.62 / 25.43 | LT-CIFAR-10 | Table 2, p. 6 |
| Top-1 err, IF=200: Softmax / CB (Focal, β=0.9999, γ=1) | 34.32 / 31.11 | LT-CIFAR-10 | Table 2, p. 6 |
| Top-1 err, IF=100: Softmax / Sigmoid / CB (Focal, β=0.9, γ=1) | 61.68 / 61.22 / 60.40 | LT-CIFAR-100 | Table 2, p. 6 |
| Top-1 err, IF=200: Softmax / CB (Focal, β=0.9) | 65.16 / 63.77 | LT-CIFAR-100 | Table 2, p. 6 |
| Top-1 / Top-5 err ResNet-50 224px: Softmax vs CB Focal (β=0.999, γ=0.5) | 42.86 / 21.31 vs 38.88 / 18.97 | iNaturalist 2018 | Table 3, p. 8 |
| Top-1 err ResNet-152 224px: Softmax vs CB Focal; ResNet-152 320px CB Focal | 38.61 vs 35.21; 30.95 | iNaturalist 2018 | Table 3, p. 8 |
| Top-1 err ResNet-50 224px: Softmax vs CB Focal | 45.38 vs 41.92 | iNaturalist 2017 | Table 3, p. 8 |
| Top-1 err ResNet-50 224px: Softmax vs CB Focal | 23.92 vs 22.71 | ILSVRC 2012 | Table 3, p. 8 |
| Оптимальний β: CIFAR-10 — 0.9999 (≈обернена частота); CIFAR-100 — 0.9–0.999, β=0.9999 шкодить | — | LT-CIFAR | §5.3, Fig. 5, pp. 6–7 |

## 6. Що бере огляд
- §9 (базовий механізм W=reweighting за частотою): формула E_n і її інтерпретація «частотне перезважування з насиченням» — канонічне джерело; ключове спостереження для переносу в XMC: оптимальний β залежить від «кількості унікальних прототипів» класу — для дрібнозернистих (CIFAR-100) сильне перезважування шкодить (§5.3, p. 7), тобто **обернена частота — не універсальний оптимум**, а в XMC із n_l ∈ {1..5} E_n ≈ n_l і CB вироджується у майже обернену частоту.
- §3.4 (втрати): CB як множник, сумісний з BCE/focal/softmax — те, що потім у мультимітці стало r_CB (huang2021balancing, eq. 3) і бейзлайном для DB (wu2020distribution).
- §10 (модальність): зоровий single-label — механізм переноситься на текст без змін (huang2021), але мультимітковий контекст додає спів-входження, яке CB не бачить.
- §12 (не-XMC протокол): top-1/top-5 error, imbalance factor як характеристика хвоста.
- T6: ⟨none, none, 0, reweighting, image⟩, multilabel=false, hybrid=false; is_method=true, але для нашої таксономії — «донор механізму», не XMC-метод.

## 7. Цитати ≤15 слів
- «number of samples increases, the additional benefit of a newly added data point will diminish» (Abstract, p. 1)
- «(1−β^n)/(1−β), where n is the number of samples and β ∈ [0, 1) is a hyperparameter» (Abstract, p. 1)
- «smoothly adjust the class-balanced term between no re-weighting and re-weighing by inverse class frequency» (§4, p. 4)
- «Sigmoid doesn't assume the mutual exclusiveness among classes» (§4.2, p. 5)
- «on CIFAR-100, only small values of β improve the performance, whereas larger values degrade» (§5.3, p. 7)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, none, 0, loss-reweighting by inverse effective number, image⟩ — без конфлікту.
- Single-label (softmax/сигмоїда, top-k error); мультимітковість не тестована — у XMC CB переноситься лише як per-label множник у BCE (huang2021), де його ефект на хвості майже нульовий (PubMed tail 9.92 vs FL 8.58).
- Table 2 — найкращі результати CB за крос-валідацією над {SM, SGM, Focal} × β × γ, тобто CB має ширший пошук гіперпараметрів, ніж бейзлайни (пор. dodge2019show про бюджет пошуку).
- N для LT-CIFAR у тексті не надруковано (лише imbalance factor; μ ∈ (0,1) експоненційне проріджування, §5.1, p. 5).
- Структура міток не використовується (ієрархія iNaturalist проігнорована); uses_tree_distance=false.
- Код: https://github.com/richardaecn/class-balanced-loss (§5.2, p. 6) → code_available=true.
- Зв'язки: Lin 2017 (focal), wu2020distribution (DB — критика CB у мультимітці через спів-входження), huang2021balancing (перенос у текст), kang2020decoupling (альтернатива: перебалансування лише класифікатора замість втрати), qaraei2021convex (propensity-ваги як інша частотна функція).
