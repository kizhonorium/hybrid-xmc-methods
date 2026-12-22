# babbar2019data — Data scarcity, robustness and extreme multi-label classification (PRoXML: робастна оптимізація ⇒ ℓ1-регуляризований OvA для хвоста)

**Бібл.:** Babbar R., Schölkopf B. Data scarcity, robustness and extreme multi-label classification. Machine Learning, 108(8–9), pp. 1329–1351, 2019. DOI: 10.1007/s10994-019-05791-5 · статус: verified (Crossref; arXiv-препринт 1803.01570 «Adversarial Extreme Multi-label Classification» не злінкований API)
**Повний текст:** прочитано повністю (анотація, §1–4, §6, Табл. 3–4, Fig. 3; §5 Related work у pdftotext порожній; додаток — Табл. 5–6 vanilla P@k/nDCG@k, переглянуто заголовки)

## 1. Проблема, яку розв'язує
Хвостові мітки становлять «a large fraction (upto 80%) of all the labels» (Abstract, p. 1329); для Amazon-670K «only 100,000 out of 670,000 labels have more than 5 training instances» (§1.1, p. 1330). Автори пояснюють складність хвоста не лише малою кількістю прикладів, а **зсувом розподілу ознак** між train і test: у розріджених текстах (≤0.1 % ненульових ознак) об'єднання ознак 2–5 навчальних прикладів «does not necessarily form a good representation of that label» (§2, p. 1333); для голови підпростір «much more densely spanned» (p. 1333). Спростовують «popular belief that Hamming loss is unsuitable for tail-labels detection» (Abstract), що йшло від Jain et al. 2016 / Prabhu & Varma 2014 (§1.1, p. 1331).

## 2. Метод
Задачу хвоста поставлено як робастне навчання за найгіршого збурення входу: для кожної мітки ℓ (незалежно, Hamming-розклад) мінімізується max по збуреннях x̃_i hinge-втрати (eq. 2, p. 1334); за результатом Xu et al. 2009 при Σ‖x̃_i‖ < λ це еквівалентно регуляризації дуальною нормою без збурень (eq. 3, p. 1334). Вибір ‖·‖∞-обмежених збурень (найгірший випадок по кожній ознаці, §2.3, p. 1335) дає дуальну ℓ1-норму ⇒ **ℓ1-регуляризований SVM**: «equivalence between sparsity and robustness» (p. 1335). Теорема 1 показує статистичну еквівалентність hinge-ℓ1 і варіанта зі зміненим λ (eq. 4–5, p. 1335–1336). Виявлено субоптимальність координатного спуску LibLinear для ℓ1 (Table 4 колонка CCD-L1) і запропоновано forward–backward (proximal) розв'язувач (Algorithm 1, §2.4, p. 1336–1337), паралельний по мітках — метод названо **PRoXML** (Parallel Robust XML, p. 1337). Жодного дерева, кластеризації чи вбудовування: чистий OvA з L незалежними бінарними задачами. Структура міток (граф спів-входжень) використовується лише як **діагностика** в §4 — алгебраїчна зв'язність λ₂(G) пояснює, чому вбудовування виграє на малих колекціях (λ₂ = 0.46 MediaMill), а OvA — в екстремальному режимі (λ₂ = 0.0001 Amazon-670K; Table 3, p. 1338; §4.1–4.2, pp. 1343–1344).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=none** — one-vs-rest, «exploiting the label-wise independence of Hamming loss» (§1, p. 1331); простір міток не розбивається.
- **G=none** — жодної таксономії (ні заданої, ні навченої); граф міток у §4 — лише пояснювальний інструмент, не компонент навчання.
- **R=0** — структура не бере участі ні в навчанні, ні у виводі; **структура міток не використовується** (ієрархічна класифікація згадана лише як застосування, §1.1, p. 1331).
- **W=none** (найближче) — механізм хвоста — робастно-мотивована **ℓ1-регуляризація** (eq. 2→3), не перезважування і не схильності; PSP-метрики автори вважають «may not right metrics to optimize over during training» (§4, p. 1344). Альтернативне прочитання «augmentation» (worst-case perturbation ≡ adversarial augmentation) — лише формальне: збурені приклади ніколи не генеруються, розв'язується еквівалентна регуляризована задача (див. §8).
- **M=text** — колекції XMC-репозиторію (Wikipedia, Amazon, EUR-Lex) + MediaMill (відео-ознаки, 101 мітка, без хвоста; Table 3, p. 1338).

## 4. Датасети й масштаб
| Колекція | L | N (train) | D | APpL / ALpP | λ₂(G) | Джерело |
|---|---|---|---|---|---|---|
| MediaMill | 101 | 30 993 | 120 | 1902.1 / 4.4 | 0.46 | Table 3, p. 1338 |
| Bibtex | 159 | 4 880 | 1 836 | 111.7 / 2.4 | 0.30 | Table 3, p. 1338 |
| EUR-Lex | 3 993 | 15 539 | 5 000 | 25.7 / 5.3 | 0.22 | Table 3, p. 1338 |
| WikiLSHTC-325K | 325 056 | 1 778 351 | 1 617 899 | 17.4 / 3.2 | 0.002 | Table 3, p. 1338 |
| Wiki-500K | 501 070 | 1 813 391 | 2 381 304 | 24.7 / 4.7 | 0.001 | Table 3, p. 1338 |
| Amazon-670K | 670 091 | 490 499 | 135 909 | 3.9 / 5.4 | 0.0001 | Table 3, p. 1338 |
**max_L:** 670 091 (Table 3, p. 1338; L_unit: leaves/плоскі мітки). Частка хвоста: Amazon-670K — лише 100 000 із 670 000 міток мають >5 прикладів, тобто ≈85 % міток мають ≤5 прикладів (§1.1, p. 1330) — пряме число для T10. N для Amazon-670K у Table 3 — 490 499 (у Parabel-статті 490 449) — розбіжність джерел, див. §8.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| PSP@5 PRoXML / Parabel / DiSMEC / PFastreXML / SLEEC | 41.0 / 38.6 / 39.4 / 33.0 / 25.2 | WikiLSHTC-325K | Table 4, p. 1341 |
| PSnDCG@5 PRoXML / Parabel / DiSMEC / PFastreXML | 41.5 / 38.1 / 39.4 / 32.0 | WikiLSHTC-325K | Table 4, p. 1341 |
| PSP@1 PRoXML / DiSMEC / PFastreXML / LEML | 34.8 / 29.1 / 30.8 / 3.4 | WikiLSHTC-325K | Table 4, p. 1341 |
| PSP@5 PRoXML / Parabel / DiSMEC / PFastreXML | 39.4 / 34.6 / 37.0 / 27.7 | Wiki-500K | Table 4, p. 1341 |
| PSP@5 PRoXML / Parabel / DiSMEC / PFastreXML / SLEEC | 35.1 / 34.1 / 34.2 / 30.1 / 26.0 | Amazon-670K | Table 4, p. 1341 |
| PSP@1 PRoXML / DiSMEC / PFastreXML | 30.8 / 27.8 / 28.0 | Amazon-670K | Table 4, p. 1341 |
| PSP@5 PRoXML / Parabel / DiSMEC / PFastreXML | 51.0 / 48.8 / 49.3 / 47.3 | EURLex-4K | Table 4, p. 1340 |
| PSP@5 PRoXML / SLEEC / PFastreXML (малі, без хвоста: вбудовування виграє) | 60.8 / 74.0 / 64.7 | MediaMill | Table 4, p. 1340 |
| Відносний приріст PSP@5 / PSnDCG@5 над SLEEC і PFastreXML | ≈60 % і ≈25 % | WikiLSHTC-325K | §3.2(A), p. 1339 |
| Розмір моделі PRoXML vs PFastreXML | 3 GB vs 30 GB | WikiLSHTC-325K | §3.3, p. 1342 |
| Час виводу на приклад | 2 ms (3× швидше SLEEC, на рівні дерев) | WikiLSHTC-325K | §3.3, p. 1343 |
| Coverage C@k — PRoXML найкраще серед SLEEC/PFastXML/PFastreXML/Rocchio | графік без чисел | WikiLSHTC-325K, Amazon-670K | Fig. 3, p. 1342 |
| Vanilla P@k/nDCG@k: PRoXML «slightly worse than DiSMEC» | — | усі | §3.2(D), p. 1342; Tables 5–6 (Appendix) |

## 6. Що бере огляд
- §3.3 (природа хвоста): формулювання «дефіцит даних ⇒ зсув розподілу ознак train→test» (§2, p. 1333; кейси Tables 1–2, pp. 1333–1334) — аргумент, що хвіст є проблемою **репрезентації мітки**, а не лише дисбалансу; число «≈85 % міток Amazon-670K ≤5 прикладів» (p. 1330) для T10.
- §9 (механізми хвоста): регуляризація як механізм W, що не є ані перезважуванням, ані схильностями; емпіричне спростування тези Jain et al. 2016 про непридатність Hamming-втрат для хвоста; вибір норми збурення ⇒ вибір регуляризатора (ℓ∞→ℓ1).
- §7.1 / T6: ⟨none, none, 0, none, text⟩, hybrid=false; сильна OvA-лінія (DiSMEC→PRoXML), проти якої калібруються дерева/гібриди на PSP.
- §12 / T12: PSP@k і PSnDCG@k — «appropriate for performance evaluation» але не для оптимізації (§4, p. 1344); label coverage C@k як додаткова метрика хвоста (Fig. 3); vanilla-метрики винесені в додаток як «biased towards head-labels» (p. 1342).
- §8.6 / §13 (імпліцитна структура): λ₂(G) графа спів-входжень як предиктор, коли вбудовування (низькоранговість) працює, а коли ні (Table 3, §4) — умова застосовності методів за структурою даних, а не за таксономією.
- §14 (обмеження): результат «OvA на PSP ≥ дерева» стосується лінійних моделей 2019 р.; PRoXML на vanilla-метриках програє DiSMEC.

## 7. Цитати ≤15 слів
- «account for a large fraction (upto 80%) of all the labels» (Abstract, p. 1329)
- «only 100,000 out of 670,000 labels have more than 5 training instances» (§1.1, p. 1330)
- «pose the tail-label detection task in XMC as robust learning» (Abstract, p. 1329)
- «an equivalence between sparsity and robustness» (§2.3, p. 1335)
- «these may not right metrics to optimize over during training» (про PSP@k; §4, p. 1344)
- «conclusions drawn on this scale of problems … may not necessarily apply to datasets in XMC» (§4, p. 1344)

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт підказок індексу**: longtail → W=none (robustness-motivated ℓ1), xmc-classic → W=augmentation (worst-case perturbation). Розв'язано текстом: eq. (2) з max по збуреннях ніколи не розв'язується напряму — «Eq. (1) can be solved exactly without resorting to Taylor series approximation» (p. 1334) через еквівалентну регуляризовану задачу (3); збурені приклади не генеруються. Отже механізм — регуляризація ⇒ W=none (найближче), з приміткою «regularisation» у notes; «augmentation» — лише теоретична інтерпретація.
- Заява у внесках «20% relative improvement over PFastreXML and Parabel» на Wiki-325K (§1, p. 1331) **не збігається** з Table 4: над Parabel приріст PSP@5 41.0 vs 38.6 (≈6 %), PSnDCG@5 41.5 vs 38.1 (≈9 %); над PFastreXML — 24–30 %. У §3.2 автори наводять інше число («approx. 60% and 25%» над SLEEC і PFastreXML, p. 1339), яке з таблицею збігається.
- N(Amazon-670K) = 490 499 (Table 3, p. 1338) vs 490 449 у Prabhu et al. 2018 (Parabel, Table 1) — розбіжність між джерелами, не згладжую; для T10 брати значення з репозиторію/T13.
- Table 4 має заголовок «Comparison of N@k», але містить і P@k-рядки; за текстом обидві — propensity-scored (§3.1, p. 1338: «denoted by N@k and P@k»). Для Wiki-500K/Amazon-670K PDSparse відсутній («did not scale»).
- Структура міток не використовується у навчанні; граф спів-входжень — лише post-hoc діагностика (§4). uses_given_taxonomy=false, uses_tree_distance=false.
- Зв'язки: DiSMEC (той самий автор, ℓ2) — прямий попередник; Jain et al. 2016 — джерело PSP і тези, яку спростовано; Schultheis/Qaraei 2021 (qaraei2021convex) продовжують лінію «втрата для хвоста в OvA»; Wei & Li (wei2019does) — контрапункт про малий внесок хвоста в PSP.
- Код: у тексті посилання лише на XMC-репозиторій (виноска 1, p. 1330; ref. p. 1350); власний код PRoXML у статті не анонсовано → code_available=null.
