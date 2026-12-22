# mohan2024oak — OAK: Online Auxiliary Knowledge (двоенкодер NGAME + лінкер документ→допоміжні об'єкти + навчуваний банк знань + крос-увага; збагачення представлення ДОКУМЕНТА, не мітки)

**Бібл.:** Mohan S., Saini D., Mittal A., Ray Chowdhury S., Paliwal B., Jiao J., Gupta M., Varma M. OAK: Enriching Document Representations using Auxiliary Knowledge for Extreme Classification. ICML 2024, PMLR 235, pp. 36012–36028 · статус: verified (publisher page)
**Повний текст:** прочитано повністю (PMLR-версія: анотація, §1–6, Табл. 1–12, Fig. 1–4; додатки B–C частково)

## 1. Проблема, яку розв'язує
Короткотекстові XC-задачі (запит, назва товару, заголовок сторінки — 3–5 слів) страждають від розрідженого представлення документа, тоді як «Most XC application scenarios have rich auxiliary data associated with the input documents» — клікнуті сторінки для запиту, категорії/гіперпосилання статті Вікіпедії (Abstract, p. 1); «most of the existing XC methods do not use any auxiliary data» (p. 1). Графові методи (GraphFormers, GraphSAGE) потребують істинних зв'язків документ–допоміжний об'єкт і на тесті, і дорогі (§2, p. 3).

## 2. Метод
Чотири компоненти (§4, p. 4): (1) енкодер E (DistilBERT-base) для документів і міток; (2) **лінкер** R: X → P(A) — «Treating the AKPs as labels … modeled as an XC task» — навчений NGAME, що передбачає K релевантних допоміжних об'єктів знань (AKP) для документа (p. 5); (3) **банк знань** K ∈ R^{M×D} — M навчуваних вбудовувань AKP (не текстових!), «helps increase the model capacity via additional learnable parameters» (p. 4); (4) **комбайнер** C — крос-увага документа над K обраними AKP-векторами → збагачене представлення ψ(d) (eq. 2, p. 4). Навчання у 3 стадії (p. 5): лінкер; блок доповнення ψ = {E, K, C} з втратою L_OAK = L_Trip,ψ + L_Trip,E + λ L_MI-Calib (eq. 7, p. 5) — дві тріплетні втрати (максимізація I(X_A;Y) + I(X;Y), in-batch негативи, Theorem 1) плюс **калібрувальна** втрата [CD_ij + γ]_+, CD_ij = δ_ij(E(d)·E(l) − ψ(d)·E(l)) — штраф, якщо збагачене представлення менш упевнене на релевантній парі (натхнено DPO; Theorem 2, p. 5); стадія 3 — вектори уточнення міток як у NGAME M2. Вивід (§4.2, p. 5): E(d) ∥ лінкер → K AKP → C → x̂ → ANNS над OvA-класифікаторами w_j; фінальна оцінка = подібність × ANNS-оцінка; +<2 мс на документ, ~7 мс середньо / 11 мс p99 наскрізь. Структури над мітками немає; гібрид: трансформерний двоенкодер + XC-лінкер (ретривер) + ANNS-індекс.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | augmentation | text | stated (P, M) / inferred (G, R, W) |
- **P=none** — простір міток не розбивається; кандидати — ANNS над класифікаторами w_j (§4.2, p. 5).
- **G=none** — над МІТКАМИ структури немає. Застереження: допоміжні об'єкти для Вікіпедії — «category» (656K AKP для WikiSeeAlso) і «hyper-link» (2.1M для WikiTitles), Table 2, p. 6, — тобто задана таксономія категорій Вікіпедії використовується як ОЗНАКА ДОКУМЕНТА, а не як структура над мітками; для CPV-інстанції це «метадані тендера» (замовник, регіон, попередні коди), не ієрархія ДК 021.
- **R=0** — у навчанні жодна структура над мітками не бере участі: втрати — тріплетні з in-batch негативами + калібрування (eq. 3–7, p. 5); лінкер і банк знань — механізми ОЗНАК. Стадія 3 успадковує NGAME M2 (можливий ANNS-семплінг негативів → R=1 у спадок), OAK цього не додає.
- **W=augmentation** — представлення документа доповнюється витягнутими вбудовуваннями допоміжних знань («auxiliary data-augmented variant of LF-ORCAS-800K», Abstract); ефект — «disproportionately larger gains for tail user queries» (Fig. 4, p. 9) і перевага у всіх квантилях рідкісних документів/міток (Fig. 3, p. 8). Вторинно label-features (текст міток у двоенкодері NGAME). Індекс дає вільний текст «auxiliary-knowledge enrichment of document embeddings» — узгоджено.
- **M=text** — документи, мітки й AKP текстові (заголовки, категорії, запити, назви сторінок); різні ДЖЕРЕЛА, одна модальність (Table 2, p. 6).

## 4. Датасети й масштаб
| Колекція | L | N (train) | AK-тип / #AKP (M) | Джерело |
|---|---|---|---|---|
| LF-WikiSeeAlsoTitles-320K / LF-WikiSeeAlso-320K | 312K | 693K | category / 656K; 4.89 AKP/док | Table 2, p. 6 |
| LF-WikiTitles-500K / LF-Wikipedia-500K | 501K | 1.8M | hyper-link / 2.1M; 15.95 AKP/док | Table 2, p. 6 |
| LF-ORCAS-800K (запит → URL) | 797K | 7.4M | related-query / 4.9M; 15.76 AKP/док | Table 2, p. 6 |
| SponsoredSearch-150M (приватний, Bing) | ≈150M ключових слів | ≈500M запитів | клікнуті сторінки / ≈30M | §5.1, p. 6 |
**max_L:** ≈150 000 000 (SponsoredSearch-150M: «around 500M, 30M, and 150M queries, webpages, and advertiser keywords respectively», §5.1, p. 6; приватний, точне L не надруковано); публічний максимум — 797K (LF-ORCAS-800K, Table 2, p. 6; у DEXA та сама колекція має 799 953 — округлення/версія). Індекс — null → заповнено. Хвіст: 2.11 / 4.74 / 1.75 документів на мітку (Table 2).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 / PSP@5, OAK (DEXA 32.91 / 24.63 / 29.55; NGAME 32.64 / 24.41 / 29.87; GraphFormers 21.94 / 19.24 / 22.70) | 33.71 / 25.83 / 30.83 | LF-WikiSeeAlsoTitles-320K | Table 3, p. 7 |
| P@1 / PSP@1 / PSP@5, OAK (DEXA 47.41 / 25.27 / 24.03 — DEXA вищий P@1; NGAME 39.04 / 23.12 / 23.03) | 44.82 / 25.79 / 24.90 | LF-WikiTitles-500K | Table 3, p. 7 |
| P@1 / PSP@1 / PSP@5, OAK (DEXA 47.11 / 31.81 / 38.78; NGAME 46.40 / 28.18 / 33.33; PINA 44.54 / – / –) | 48.57 / 33.92 / 40.44 | LF-WikiSeeAlso-320K | Table 3, p. 7 |
| P@1 / PSP@1 / PSP@5, OAK (DEXA 84.92 / 42.59 / 58.33; NGAME 84.01 / 41.25 / 57.04; ANCE 77.92 / 50.99 / 57.33) | 85.23 / 45.28 / 60.80 | LF-Wikipedia-500K | Table 3, p. 7 |
| P@1 / PSP@1, OAK (ANCE 72.47 / 58.70) | 75.25 / 59.12 | LF-ORCAS-800K | Table 4, p. 7 |
| Без банку знань (AKP через енкодер): P@1 32.75 → 31.88; 43.80 → 42.64; ~10× пам'яті GPU, ~4× часу | −0.9 / −1.2 п. | 320K / 500K | Table 5, p. 7 |
| Абляція втрат: повна / без калібрування / лише L_Trip,ψ → P@1 | 32.75 / 31.91 / 30.51; 43.80 / 42.16 / 40.57 | 320K / 500K | Table 6, p. 7 |
| Крос-увага vs середнє: P@1 | 32.75 vs 27.09; 43.80 vs 34.91 | 320K / 500K | Table 7, p. 7 |
| Рання конкатенація тексту AKP (REALM-стиль) vs OAK: P@1 | 28.49 vs 33.71 | LF-WikiSeeAlsoTitles-320K | Table 8, p. 8 |
| OAK+DPR vs DPR: P@1 | 28.91 vs 26.62 | LF-WikiSeeAlsoTitles-320K | Table 9, p. 8 |
| Oracle-лінкер (істинні AKP): P@1 | 38.92 (vs 33.71); 52.53 (vs 44.82); 47.73 (vs 48.57!); 83.96 (vs 85.23!) | 320K-titles / 500K-titles / 320K-full / 500K-full | Table 10, p. 8 |
| Офлайн, 1M хвостових запитів: P@1 / R@100, OAK (M1 34.26 / 60.98) | 36.27 / 68.80 | SponsoredSearch-150M | Table 11, p. 9 |
| Онлайн A/B (p < 0.001): CTR / Keyword Density | +0.84 % / +2.7 % | Bing (live) | §5.5, p. 9 |
| Затримка: доповнення / наскрізь середньо / p99 | <2 мс / ~7 мс / ~11 мс | продакшн | §4.2, p. 5 |
| Час навчання vs NGAME | ~1.5× (2×A100) | — | §5.5, p. 8 |

## 6. Що бере огляд
- §7.5 / §7.6: «ознаки» з боку ДОКУМЕНТА (на противагу DECAF/ECLARE — з боку мітки): зовнішні допоміжні об'єкти витягуються XC-лінкером і зливаються крос-увагою; банк навчуваних вбудовувань AKP замість їхнього тексту (Table 5) — ретривер-доповнений XC без графової згортки.
- §7.6 / T6: ⟨none, none, 0, augmentation, text⟩; hybrid=true (двоенкодер + XC-ретривер + ANNS); partition_pipeline=false; max L ≈ 150M (приватний) — найбільший номінальний L у пакеті разом із GalaXC (50M).
- §8.6 / §10: задана таксономія (категорії Вікіпедії) як ознака документа, не як структура міток — окремий рядок для обговорення «де ще може жити ієрархія»; для CPV — метадані Prozorro як AKP.
- §9: виграш на хвості — рідкісні документи (Fig. 3, p. 8) і хвостові запити (Fig. 4, p. 9: більші прирости IY/CY у нижніх децилях частоти); проте на LF-WikiTitles-500K DEXA має вищий P@1 (47.41 vs 44.82), а ANCE — вищий PSP@1 на Wikipedia-500K (50.99 vs 45.28) — Table 3.
- §11 / T10: LF-ORCAS-800K (797K) з допоміжними запитами; §12 / T12: P@k, N@k, PSP@k, R@k, онлайн CTR/IY/CY/KD.
- §13: oracle-лінкер ГІРШИЙ за передбачений на повнотекстових колекціях (Table 10) через пропущені істинні AKP — відкрита проблема неповноти допоміжних даних.

## 7. Цитати ≤15 слів
- «Most XC application scenarios have rich auxiliary data associated with the input documents» (Abstract, p. 1)
- «predicting relevant AKPs for documents at test time can be modeled as an XC task» (§4.1, p. 5)
- «helps increase the model capacity via additional learnable parameters for AKP representations» (§4, p. 4)
- «disproportionately larger gains for tail user queries» (Fig. 4 caption, p. 9)
- «because of missing AKPs in the ground truth that the linker is able to retrieve» (§5.5, p. 8)

## 8. Розбіжності, застереження, зв'язки
- Індекс: P=learned-index (за фразою «candidate label selection» в анотації, з приміткою «підтвердити») → текст: ANNS над OvA-класифікаторами, індекс не навчається спільно з моделлю → P=none. G=none, R=0, M=text — узгоджено; W уточнено як augmentation.
- max_L: індекс null → ≈150M за описом §5.1 (p. 6), без табульованого L; для T6 позначити «≈150M (приватний, оцінка)».
- Table 3: значення P@5 NGAME на LF-Wikipedia-500K (64.69) суперечить його P@1 (84.01) і сусіднім методам — ймовірна одруківка; не використовувати.
- Table 10 (p. 8): істинні AKP гірші за передбачені на повнотекстових колекціях — автори пояснюють неповнотою розмітки AKP; це підриває просте прочитання «більше знань — краще».
- ORCAS-800K: тут 797K міток (Table 2), у DEXA — 799 953 (Table 1) — фіксую для T13.
- Код: «will be released publicly upon acceptance» (§1, p. 3) — не перевірено → code_available=null.
