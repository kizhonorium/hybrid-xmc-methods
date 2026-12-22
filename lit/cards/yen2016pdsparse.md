# yen2016pdsparse — PD-Sparse: прямо-двоїсто розріджений OvA без структурних припущень (FC-BCFW)

**Бібл.:** Yen I. E.-H., Huang X., Zhong K., Ravikumar P., Dhillon I. S. PD-Sparse: A Primal and Dual Sparse Approach to Extreme Multiclass and Multilabel Classification. ICML 2016 (PMLR 48), pp. 3069–3077. URL: https://proceedings.mlr.press/v48/yenb16.html · статус: verified (DBLP conf/icml/YenHRZD16; порядок авторів у PDF: Yen, Huang, Zhong, Ravikumar, Dhillon — DBLP ставить Ravikumar перед Zhong)
**Повний текст:** прочитано повністю (анотація, §1–5, Corollary 1, Theorem 1, Алг. 1–2, Табл. 1–3; додатки A–C — лише за посиланнями; pdftotext -layout, 9 стор.; адреси — сторінки PDF 1–9)

## 1. Проблема, яку розв'язує
Екстремальна мультикласова й мультиміткова класифікація, де стандартні OvA/OvO мають вартість, лінійну від K, і стають нездійсненними (§1, p. 1). Методи-конкуренти знижують складність через СТРУКТУРНІ припущення про мітки — низький ранг (CPLST, LEML, BCS) або збалансоване дерево (FastXML, LOMTree) — але «as the diversity of labels increases in the feature space, structural assumption can be easily violated» (Abstract, p. 1): дані не низькорангові, низькоранговий проєктор перетворює розріджені ознаки на щільні й дорожчий за лінійний класифікатор (§1, p. 1), а «finding balanced tree structure that partitions labels effectively … is a problem difficult by itself» і на практиці потрібен ансамбль дерев (§1, pp. 1–2). Мета — зберегти виразність OvA-лінійного класифікатора, але зробити навчання/вивід/модель сублінійними від K (§1, p. 2).

## 2. Метод
Припущення не про мітки, а про ДАНІ: у кожного прикладу мало правильних міток і мало ненульових ознак (§1, p. 2). Втрата — separation ranking loss (Crammer & Singer): максимальний відгук серед негативних міток мінус мінімальний серед позитивних (eq. 2, p. 2), яка двоїсто розріджена (активні лише «плутані» мітки). Додається l1-штраф (+l2 для elastic-net, eq. 13): Corollary 1 (p. 3) — при будь-якому λ>0 і неперервному розподілі X оптимум задовольняє nnz(W*) ≤ nnz(A*), тобто «not only non-zero dual variables but also primal variables are sparse at optimal» (§2, p. 3) — розрідженість без втрати виразності. Розв'язувач — Fully-Corrective Block-Coordinate Frank-Wolfe (FC-BCFW, §3.1, pp. 4–5): по блоках-прикладах i, пошук напряму Frank-Wolfe серед K міток, повна корекція на активній множині A_i (проєкція на симплекс O(|A_i| log |A_i|)), підтримка примальних ваг через активні множини; Theorem 1 — збіжність (p. 6). Пошук найбільшого відгуку серед K міток прискорено бі-стохастичним наближеним жадібним пошуком: семплінг d̃_i ненульових ознак і партиція міток (§3.2, pp. 6–7; eq. 30, p. 7), що дає ймовірнісну гарантію знайти k*. Практичні деталі: хешування для обмеженої пам'яті (§4.2, p. 6), пост-обробка — перерозв'язання l2-задачі на відібраних активних примальних/двоїстих змінних (§4.3, p. 7). Не гібрид: одна компонента (розріджений лінійний OvA), явно без дерева/вбудовування/індексу.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | stated |
- **P=none** — простір міток не розбивається; один лінійний класифікатор на мітку (W ∈ ℝ^{D×K}), сублінійність — через розрідженість W і A, не через індекс.
- **G=none** — «instead of making structural assumption on the relation between label» (§1, p. 2); жодної таксономії (LSHTC/Dmoz беруться як плоскі K класів, Table 1–2).
- **R=0** — структура відсутня в навчанні; сублінійність досягається активними множинами двоїстих/примальних змінних (§3.1, p. 5).
- **W=none** — жодного зважування за частотою/схильностями; l1 відбирає ознаки, не мітки.
- **M=text** — LSHTC1/Dmoz/LSHTC-wiki, EUR-Lex, RCV1-regions, bibtex, sector (BoW/TF-IDF); imgNet — BoW-ознаки з ImageNet, aloi.bin — random-binning ознаки (§5, p. 8): колекції зображень з готовими ознаками, метод модально-агностичний.

## 4. Датасети й масштаб
| Колекція | Тип | K | N (train) | D | Джерело |
|---|---|---|---|---|---|
| sector | multiclass | 105 | 8 658 | 55 197 | Table 1, p. 7 |
| aloi.bin | multiclass | 1 000 | 100 000 | 636 911 | Table 1, p. 7 |
| imgNet (ImageNet BoW) | multiclass | 1 000 | 1 261 404 | 1 000 | Table 1, p. 7 |
| Dmoz (LSHTC2) | multiclass | 11 947 | 345 068 | 833 484 | Table 1, p. 7 |
| LSHTC1 | multiclass | 12 294 | 83 805 | 347 255 | Table 1, p. 7 |
| bibtex | multilabel | 159 | 5 991 | 1 837 | Table 2, p. 8 |
| RCV1-regions | multilabel | 225 | 20 835 | 47 237 | Table 2, p. 8 |
| EUR-Lex | multilabel | 3 956 | 15 643 | 5 000 | Table 2, p. 8 |
| LSHTC-wiki (LSHTC2) | multilabel | 320 338 | 2 355 436 | 2 085 167 | Table 2, p. 8 |
**max_L:** 320 338 (Table 2, p. 8, LSHTC-wiki; L_unit: плоскі класи «K = number of classes»). Це LSHTC2-версія (Partalas et al., 2015), НЕ WikiLSHTC-325K репозиторію (325 056 / 1 778 351) — інший спліт, у T10 позначити окремо.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| test acc (%): PD-Sparse / FastXML / LEML / SLEEC | 89.3 / 78.28 / 28.46 / 73.44 | LSHTC-wiki | Table 2, p. 8 |
| Train time (s): PD-Sparse / FastXML / LEML / SLEEC; 1vsA-Logi | 124 867 / 104 442 / 217 190 / 2 224 000; «>10y» (оцінка) | LSHTC-wiki | Table 2, p. 8 |
| Model size: PD-Sparse / FastXML / LEML / 1vsA-Logi | 685 M / 8.9 G / 10.4 G / ≈426 G (оцінка) | LSHTC-wiki | Table 2, p. 8 |
| Predict time (s): PD-Sparse / FastXML / LEML / SLEEC | 15.56 / 164.8 / 2 896 / 8 906 | LSHTC-wiki | Table 2, p. 8 |
| test acc (%): PD-Sparse / 1vsA-Logi / 1vsA-L1-Logi / FastXML / SLEEC | 76.3 / 77.3 / 73.8 / 67.3 / 74.2 | EUR-Lex | Table 2, p. 8 |
| Model size / train time: PD-Sparse vs 1vsA-Logi | 8.0 M / 434.9 s vs 257 M / 22 551 s | EUR-Lex | Table 2, p. 8 |
| test acc (%): PD-Sparse / 1vsA-SVM / FastXML / SLEEC | 22.66 / 23.22 / 21.66 / 12.8 | LSHTC1 | Table 1, p. 7 |
| Train time / model size: PD-Sparse vs 1vsA-SVM vs FastXML | 952 s / 92 M vs 23 744 s / 11 G vs 2 131 s / 308 M | LSHTC1 | Table 1, p. 7 |
| test acc (%): PD-Sparse / FastXML / 1vsA-SVM / LEML | 39.58 / 38.4 / 36.8 / 31.28 | Dmoz | Table 1, p. 7 |
| Train time / model size / predict: PD-Sparse vs FastXML | 2 068 s / 40 M / 6.74 s vs 6 900 s / 1.5 G / 57.1 s | Dmoz | Table 1, p. 7 |
| test acc (%): PD-Sparse / 1vsA-SVM (найкращий) | 12.7 / 15.25 | imgNet | Table 1, p. 7 |
| Середнє активних двоїстих / примальних змінних k_A / k_W | 18.24 / 20.95 | LSHTC-wiki (K=320 338) | Table 3, p. 8 |
| k_A / k_W | 20.73 / 45.24; 5.87 / 0.116 | EUR-Lex; Dmoz | Table 3, p. 8 |
| Складність ітерації FC-BCFW | O(nnz(x_i)·nnz(w_j̄) + nnz(x_i)·|A_i|) | — | §3.1, p. 5 |
| Прохід по всіх змінних (щільна X) | O(N·nnz(W) + D·nnz(A)) = O(N D k_W + N D k_A) | — | §3.1, p. 5 |
| Пам'ять | ≤ t × nnz(X) за t ітерацій (примальні змінні O(nnz(X)·max_i|A_i|)) | — | §3.1, p. 5 |
| Стандартний OvA (для порівняння) | O(nnz(X)·K) | — | §1, p. 2 |

## 6. Що бере огляд
- §5 (еволюція) / §7.1: 2016 — «структурно-нейтральна» відповідь на дерева й вбудовування: DiSMEC (Babbar & Schölkopf 2017) і PPDSparse (2017) продовжать цю лінію; Parabel (2018) назве OvA «prohibitively expensive» і візьме PD-Sparse/DiSMEC за верхню межу точності.
- §7.1 / T6: ⟨none, none, 0, none, text⟩, hybrid=false, partition_pipeline=false; референс «плоский OvA без структури» для оцінки ціни розбиття.
- §7.8 / T7: train — O(N D k_W + N D k_A) на прохід, де k_W, k_A — середні активні мітки на ознаку/приклад (Table 3: 0.1–45); inference — не подано окремої формули; емпірично 15.56 s на 2.35 M… (test set LSHTC-wiki; Table 2) при 685 M моделі; memory — t·nnz(X) під час навчання, модель = nnz(W) ≤ nnz(A) (Corollary 1). Порівняльна таблиця Table 1–2 — рідкісне джерело ОДНОЧАСНИХ train/predict/model-size чисел для FastXML, LEML, SLEEC, OvA на однакових колекціях → T13 звіряння.
- §3.6 (складність постановки): аргумент, що сублінійність від K досяжна БЕЗ структурних припущень, лише з розрідженості даних (Abstract; §5, p. 8).
- §11 / T10: LSHTC-wiki-320K (LSHTC2, N=2 355 436) — відмінний від WikiLSHTC-325K спліт; EUR-Lex 3 956 (vs 3 993 у LEML/Parabel — інша версія); глибина/частка рідкісних — не друкуються.
- §12 / T12: єдина метрика — «test acc (%)»; для мультиміткових колекцій визначення в основному тексті не дано (ймовірно top-1 / P@1, НЕ підтверджено текстом) — застереження для T13; Hamming/nDCG/PSP відсутні.

## 7. Цитати ≤15 слів
- «structural assumption can be easily violated, which leads to degrade in the testing performance» (Abstract, p. 1)
- «extremely sparse solution both in primal and in dual without sacrificing the expressive power» (Abstract, p. 1)
- «instead of making structural assumption on the relation between label» (§1, p. 2)
- «not only non-zero dual variables but also primal variables are sparse at optimal» (§2, p. 3)
- «training time, prediction time and model size growing sub-linearly with K» (§5, p. 8)
- «one needs to ensemble several trees to achieve similar performance» (§1, p. 2)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу (xmc-classic) ⟨none, none, 0, none, text⟩ — збігається; конфлікту немає.
- max_L: індекс — null; текст — 320 338 (Table 2, p. 8).
- Часи для OvA-бейзлайнів на LSHTC-wiki/Dmoz («>10y», «≈565d», «≈426G») — ЕКСТРАПОЛЯЦІЇ: «use training time and models of at least 100 classes to estimate the expected total» (§5, p. 8), не виміри.
- SLEEC запущено з параметрами за замовчуванням (підпис Table 2, p. 8: «An optimized parameter set may give better result»); LEML — з найменшим рангом із {50…1000}, що не гірший за найкращий на 1 % (p. 8).
- Мультикласові колекції: методи зі структурними припущеннями (FastXML, VW-tree, LEML, SLEEC) «significantly worse than standard one-vs-all» (§5, p. 8) — емпіричний аргумент проти структурних методів, але на K ≤ 12 294.
- Обладнання в основному тексті не вказано (можливо в додатку) — часи не нормовані.
- Код: у прочитаних секціях явної заяви про публічний код немає → code_available=null (пізніші роботи посилаються на публічний PD-Sparse/PPDSparse-код, але це не з цього тексту).
