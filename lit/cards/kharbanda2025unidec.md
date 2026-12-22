# kharbanda2025unidec — UniDEC: Unified Dual Encoder and Classifier Training for Extreme Multi-Label Classification

**Бібл.:** Kharbanda S., Gupta D., K G., Malhotra P., Singh A., Hsieh C.-J., Babbar R. UniDEC: Unified Dual Encoder and Classifier Training for Extreme Multi-Label Classification. WWW 2025 (Proceedings of the ACM Web Conference 2025), Sydney. DOI 10.1145/3696410.3714704; arXiv 2405.03714v2 (3 Mar 2025) · статус: verified (Crossref; текст картки — arXiv v2, двоколонковий ACM-макет)
**Повний текст:** прочитано повністю (lit/text/kharbanda2025unidec.txt, 96 712 байт)

## 1. Проблема, яку розв'язує
Конвеєр «DE для шортлисту + OvA-класифікатор для переранжування» точний, але дорогий: втрата рахується над усім простором міток — до 16 GPU на найбільшому публічному датасеті (Abstract), Renée «requires 640GB VRAM to train on LF-AmazonTitles-1.3M» (§1). Деревні шортлисти існують для класифікаторів (O(L) → O(log L)), але не для DE; двоетапність DE→OvA не є наскрізною.

## 2. Метод (механізм)
- **Pick-some-labels (PSL) reduction.** Релаксація pick-all-labels (PAL) мультикласової редукції: мультикласова втрата (InfoNCE тощо — фреймворк «loss-independent», Table 3) обчислюється лише над підмножиною міток у батчі L_B — «compute the loss on only a subset of positive and negative labels» (Abstract). |L_B| ≈ 3000–4000 замість L (Table 2).
- **Формування батчів.** k-means над вбудовуваннями ЗАПИТІВ (NGAME-стиль, §2–§3.2): семантично близькі запити в одному батчі ⇒ їхні позитиви — важкі негативи один для одного (instance-partition, не label-partition). Плюс **динамічний ANNS-видобуток важких негативів**: ANNS над вбудовуваннями міток {Φ(z_l)} перебудовується кожні τ епох, |H| = η × τ (§3.1). Симетрична втрата q2l + l2q (λ_D = 0.5).
- **Уніфіковане навчання класифікатора.** OvA-класифікатори Ψ_l навчаються ТИМ САМИМ PSL-лосом на тому самому батчевому пулі L_B — DE відіграє роль «of a meta classifier for a dynamic in-batch shortlist» (§3); наскрізно, один прохід, один 48 GB GPU навіть для 1.3M міток (§1).
- **Вивід (§3.4).** Один ANNS-граф над конкатенованими нормованими вбудовуваннями міток [N(Ψ_l); Φ(z_l)] (UniDEC (Φ⊕Ψ)), запит — конкатенація Φ(x) і N(Φ_C(x)); без окремого етапу переранжування. DePSL — чисто-DE варіант (d = 384–512).
- **Гібридизація:** DE (DistilBERT 6 шарів) + OvA-класифікатор + ANNS; сублінійність — через батчевий вибір міток і ANNS, без дерева.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 (вторинна 1) | label-features | text | inferred |
- **P = none:** простір міток не розбивається і індекс над мітками не навчається; «шортлист» класифікатора — батчевий пул L_B, похідний від кластеризації ЗАПИТІВ (instance-partition) + ANNS-негативи; вивід = DE+ANN (§3.4) ⇒ none.
- **G = none:** кластери — над запитами; структури міток немає; таксономія не використовується.
- **R = 0:** структура міток у навчанні відсутня; вторинно R=1 — DE/ANNS діє як індекс швидкості (мета-класифікатор), що скорочує кандидатів для втрати класифікатора.
- **W = label-features:** текст міток через DE — єдиний механізм для рідкісних міток; явного tail-механізму немає; PSP@K до +10 % проти NGAME (§5) приписано DE-навченому класифікатору.
- **M = text:** короткі та довгі тексти (Table 7) + пошукові запити ↔ bid-фрази (Query2Bid-450M).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131,073 | 294,805 | Table 7 |
| LF-Amazon-131K | 131,073 | 294,805 | Table 7 |
| LF-AmazonTitles-1.3M | 1,305,265 | 2,248,619 | Table 7 |
| LF-WikiSeeAlso-320K | 312,330 | 693,082 | Table 7 |
| LF-WikiTitles-500K; LF-WikiSeeAlsoTitles-320K | — (рядків у Table 7 не виявлено) | — | результати у Table 1 |
| Query2Bid-450M (пропрієтарний, sponsored search) | 454,608,650 | 52,029,024 | Table 7; результати Table 6 |
| MS-MARCO (DR, лише для порівняння характеристик) | 8,841,823 | 502,931 | Table 7; §5 «Comparison with MS-MARCO» |
**max_L:** 454,608,650 (Query2Bid-450M, Table 7; експеримент — Table 6, 8×V100, < 48 год).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 (UniDEC Φ⊕Ψ) | 57.41 / 30.10 (NGAME(Ψ) 54.69/28.23; DePSL(Φ) 54.20/30.17, d=384) | LF-AmazonTitles-1.3M | Table 1 |
| P@1 / PSP@1 (UniDEC) | 47.80 / 40.28 (NGAME(Ψ) 46.95/38.67) | LF-Amazon-131K | Table 1 |
| P@1 / PSP@1 (UniDEC) | 47.69 / 35.45 (NGAME(Ψ) 45.74/30.38) | LF-WikiSeeAlso-320K | Table 1 |
| P@1 / PSP@1 (UniDEC) | 50.22 / 25.90 (CascadeXML 47.29/19.19) | LF-WikiTitles-500K | Table 1 |
| P@1 / PSP@1 (UniDEC) | 36.28 / 26.31 | LF-WikiSeeAlsoTitles-320K | Table 1 |
| P@1 / PSP@1 (UniDEC) | 44.35 / 39.23 (NGAME(Ψ) 44.95/38.25) | LF-AmazonTitles-131K | Table 1 |
| VRAM (GB) / TT (год) / |Q_B| / |L_B| | UniDEC 48 / 78 / 1098 / 3000; DePSL 48 / 53; Renée 256 / 105 / 1024 / 1.3M; DEXML-Full 640 / 66 / 8192 / 1.3M | LF-AmazonTitles-1.3M | Table 2 |
| P@1 / VRAM / TT | DePSL 85.20 / 48 / 55 vs DEXML-Full 85.78 / 320 / 39 | LF-Wikipedia-500K | Table 2 |
| VRAM / TT | UniDEC 48 / 24 vs Renée 128 / 58 | LF-Amazon-131K | Table 2 |
| P@1 / P@10 (DePSL) | 87.33 / 54.13 (NGAME 86.16/51.94; SimCSE 86.08/53.51) | Query2Bid-450M | Table 6 |
| A/B (DePSL в ансамблі) | IY +0.87 %, CY +0.66 %, CTR +0.21 %, QC +1.11 % | пошукова система | §6 |
| Зниження обчислювальної вартості | 4–16× | — | Abstract |

## 6. Що бере огляд
- §5: наскрізне об'єднання DE+OvA (проти двоетапних NGAME/DEXA) — «DE як мета-класифікатор» замість дерева/меткової кластеризації.
- §7.3: instance-partition (кластеризація запитів) як альтернатива label-partition для сублінійності; §7.6: PSL як мультиміткова релаксація мультикласової втрати; loss-independence.
- §7.8 / T7: Table 2 — VRAM/TT проти Renée та DEXML (з застереженням авторів: «these comparisons are not fair owing to the significant gap in used resources»).
- §9: PSP@K приріст до 10 % (§5) без явного tail-механізму; T10: Query2Bid-450M — найбільший L у цій секції.
- T6, T7, T10, T13 (звіряння «4–16×», «48 GB», «640 GB»).

## 7. Цитати ≤15 слів
- «reducing the computational cost by 4 − 16×» — Abstract.
- «compute the loss on only a subset of positive and negative labels» — Abstract.
- «cost down to a single 48GB GPU, even for the largest dataset with 1.3M labels» — §1.
- «requires 640GB VRAM to train on LF-AmazonTitles-1.3M» — §1 (про Renée).
- «of a meta classifier for a dynamic in-batch shortlist» — §3.
- «these comparisons are not fair owing to the significant gap in used resources» — Table 2, підпис.

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок: xmc-dense-llm (none/none/0/none) vs xmc-tree-hybrid (learned-index/none/1/label-features). Текст: індекс над мітками не навчається і не є партицією; шортлист класифікатора — батчевий пул з кластеризації ЗАПИТІВ + ANNS-негативи (той самий апарат, що в NGAME/ANCE/DEXML); вивід — один ANNS ⇒ P=none, R=0 (вторинно 1), W=label-features (inferred).
- Table 2 порівняння за ресурсами нерівні (сказано авторами); DEXML-рядки з обмеженим пулом (8192 / 90112) — не офіційна конфігурація DEXML.
- LF-WikiTitles-500K і LF-WikiSeeAlsoTitles-320K: результати є (Table 1), рядків статистики у Table 7 не виявлено — L не цитовано.
- MS-MARCO у Table 7 — для порівняння характеристик DR vs XMC, не як експеримент UniDEC.
- Двоколонковий макет: рядки тексту перемішані; числа звірено по таблицях.
- Код: https://github.com/the-catalyst/UniDEC (Abstract).
- Зв'язки: NGAME (батчування), DEXML (верхня межа), Renée (брутфорс OvA), CascadeXML (партиційний бейзлайн), DEXA/OAK.
