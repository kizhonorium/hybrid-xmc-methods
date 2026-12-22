# jasinskakobus2020plt — Probabilistic Label Trees: повна теорія PLT (складність O(log m), консистентність, OPLT) + napkinXC

**Бібл.:** Jasinska-Kobus K., Wydmuch M., Dembczyński K., Kuznetsov M., Busa-Fekete R. Probabilistic Label Trees for Extreme Multi-label Classification. arXiv:2009.11218 (v1, 23 Sep 2020), 72 стор. · статус: verified (arXiv-api; журнальної версії не знайдено)
**Повний текст:** прочитано вибірково-повно (анотація, §1–1.1, §3 модель, §3.3 складність, §4 огляд результатів, §4.5 HSM, §6.5–6.6 побудова дерев/ансамблі, §7 експерименти: Табл. 3–5, 8, 15, §8; додатки A–H — лише за посиланнями). Адреси — за надрукованою пагінацією arXiv v1 (1–71).

## 1. Проблема, яку розв'язує
Екстремальна мультиміткова класифікація: 1-vs-All має час і пам'ять, лінійні від числа міток m (§1, p. 1–2); потрібні методи із сублінійною складністю. Дерева міток — hierarchical softmax (HSM) для мультикласу — потребують узагальнення на мультиміткову задачу; існуючі PLT-реалізації (XMLC-PLT, Parabel, Bonsai, extremeText, AttentionXML) не мали єдиного формального опису, гарантій консистентності та аналізу складності (§1.1, p. 2–4). Окремо: евристика «pick-one-label» (fastText, Learned Tree), що зводить мультимітку до мультикласу для HSM, — неконсистентна (§1.1.2, p. 3–4).

## 2. Метод
PLT — «a generalization of hierarchical softmax for multi-label problems» (Abstract, p. 1). Дерево T з m листками-мітками; для кожного y вектор z над вузлами, z_v = ⟦∃ j ∈ L_v: y_j = 1⟧; умовна ймовірність факторизується по шляху: η_j(x) = Π_{v∈Path(l_j)} P(z_v=1 | z_pa(v)=1, x) (§3, pp. 6–7; Prop. 1). Навчання (AssignToNodes) — у вузлі v використовуються лише приклади з z_pa(v)=1; вартість c(T, y) = 1 + Σ z_pa(v) (eq. 11, p. 11), Prop. 2: c(T,y) ≤ 1 + ‖y‖₁·depth_T·deg_T (p. 11); Remark 1: для збалансованого дерева степеня λ і глибини log_λ m — O(k log m) при k-розріджених мітках (p. 12); оптимальне за вартістю дерево — NP-hard (Busa-Fekete 2019), збалансовані дають логарифмічне наближення (p. 12). Вивід: Alg. 3 (поріг τ) — Theorem 1: c_τ(T,x) ≤ 1 + ⌊P̂/τ⌋·depth_T·deg_T (eq. 12, p. 12) → Remark 2: O(log m) (p. 12); Alg. 4 (top-k) — uniform-cost search з пріоритетною чергою (O(log m) на операцію, p. 12) vs beam search (Parabel; Table 7). Пам'ять: ≤ 2m−1 моделей вузлів → O(m) (p. 12). Теорія (§4): L1-похибка оцінювання η_j обмежена зваженими сурогатними регретами вузлів для сильно-власних композитних втрат (Theorems 2–3, pp. 14–17); регрет-межі для узагальнених лінійно-дробових метрик (Hamming, micro/macro-F; Theorems 4–5, pp. 19–20) і precision@k (Theorems 6–7, pp. 22–23); §4.5: PLT зводиться до HSM при мультикласовому розподілі; pick-one-label — неконсистентний для L1 і P@k, але консистентний для recall@k (Menon 2019) (pp. 22–24). §5: OPLT — повністю онлайн (і структура дерева, і класифікатори), Theorem 8 (proper & efficient). §6.5 (p. 33): побудова дерева — повне дерево за частотами (XMLC-PLT 2016), Huffman (HSM), top-down збалансований k-means на профільних векторах міток (Parabel; pre-leaves степеня ~100; extremeText, Bonsai, AttentionXML — варіанти з більшою арністю). §6.6: ансамбль із 3–5 дерев від різних ініціалізацій k-means. napkinXC — модульна CPU-реалізація (batch/incremental, sparse/dense, будь-яка арність, Table 3, p. 30). Не гібрид: дерево + лінійні вузлові класифікатори (LIBLINEAR/AdaGrad).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=disjoint** — у кожному дереві мітка — рівно один листок (§3, p. 6); перекриття — лише між T=3 деревами ансамблю з різними ініціалізаціями k-means (§6.6, p. 33; §7.5, p. 46).
- **G=learned** — головна конфігурація napkinXC: «Trees are built with hierarchical k-means clustering» (§7.1, p. 35; §6.5, p. 33) на профільних векторах міток; альтернативи (випадкове, за частотами, Huffman) розглянуто, Table 8 показує перевагу k-means; зовнішньої таксономії не використовується.
- **R=2** — дерево задає факторизацію η_j(x) (Prop. 1) і навчальні цілі z_v кожного вузла (AssignToNodes); регрет PLT обмежується регретами вузлових класифікаторів, зваженими P(z_pa(v)=1) (Theorems 2–7) — жорстке структурне обмеження класу PLT/HSM (рубрика R=2). Вторинне R=1: вивід O(log m) через відсікання/чергу (Theorem 1). Підказка індексу R=1 — див. §8.
- **W=none** — жодного зважування/схильностей; propensity згадана лише при описі PfastreXML (§7.5, p. 46); PSP-метрики не звітуються.
- **M=text** — 8 TF-IDF колекцій XMC-репозиторію (Table 4, p. 35); AttentionXML виключено, бо «runs over raw textual data» (p. 35).

## 4. Датасети й масштаб
| Колекція | L (m) | N (train) | dim X | N (test) | avg |L_x| | Джерело |
|---|---|---|---|---|---|---|
| EurLex-4K | 3 993 | 15 539 | 5 000 | 3 809 | 5.31 | Table 4, p. 35 |
| AmazonCat-13K | 13 330 | 1 186 239 | 203 882 | 306 782 | 5.04 | Table 4, p. 35 |
| Wiki10-30K | 30 938 | 14 146 | 101 938 | 6 616 | 18.64 | Table 4, p. 35 |
| DeliciousLarge-200K | 205 443 | 196 606 | 782 585 | 100 095 | 75.54 | Table 4, p. 35 |
| WikiLSHTC-325K | 325 056 | 1 778 351 | 1 617 899 | 587 084 | 3.19 | Table 4, p. 35 |
| WikipediaLarge-500K | 501 070 | 1 813 391 | 2 381 304 | 783 743 | 4.77 | Table 4, p. 35 |
| Amazon-670K | 670 091 | 490 449 | 135 909 | 153 025 | 5.45 | Table 4, p. 35 |
| Amazon-3M | 2 812 281 | 1 717 899 | 337 067 | 742 507 | 36.17 | Table 4, p. 35 |
**max_L:** 2 812 281 (Table 4, p. 35, Amazon-3M; L_unit: листки = мітки).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, nXC-T=3 (Parabel-T=3: 47.52 / 44.69 / 42.57; DiSMEC: 47.77 / 44.96 / 42.80) | 47.83 / 45.08 / 42.98 | Amazon-3M | Table 15, p. 48 |
| T_train (h) / T/N_test (ms) / M_size (GB), nXC-T=3 vs Parabel-T=3 vs DiSMEC | 25.43 / 4.93 / 28.08 vs 5.20 / 1.53 / 31.43 vs ≈18 800 / ≈2 050 / 39.70 | Amazon-3M | Table 15, p. 48 |
| P@1, nXC-T=3 / Parabel / DiSMEC / PPDSparse / FastXML / PfastreXML | 45.10 / 44.70 / 45.37 / 45.32 / 36.90 / 36.97 | Amazon-670K | Table 15, p. 48 |
| T_train (h), nXC / Parabel / DiSMEC / FastXML | 2.17 / 0.39 / ≈1 830 / 2.80 | Amazon-670K | Table 15, p. 48 |
| P@1, nXC-T=3 / Parabel / DiSMEC / PPDSparse / FastXML / PfastreXML | 65.57 / 64.95 / 64.94 / 64.13 / 49.85 / 58.50 | WikiLSHTC-325K | Table 15, p. 48 |
| T_train (h), nXC / Parabel / DiSMEC | 7.10 / 0.81 / ≈2 320 | WikiLSHTC-325K | Table 15, p. 48 |
| P@1, nXC-T=3 / Parabel / DiSMEC / PPDSparse | 69.24 / 68.66 / 70.20 / 70.16 | WikipediaLarge-500K | Table 15, p. 48 |
| P@1, nXC-T=3 / Parabel / DiSMEC / FastXML / PfastreXML | 49.65 / 46.62 / 45.50 / 43.17 / 17.44 | DeliciousLarge-200K | Table 15, p. 47 |
| P@1, nXC-T=3 / DiSMEC / Parabel / FastXML | 85.90 / 85.20 / 84.49 / 82.97 | Wiki10-30K | Table 15, p. 47 |
| P@1, PPDSparse / DiSMEC / nXC-T=3 / Parabel | 83.83 / 83.67 / 81.94 / 81.80 | EurLex-4K | Table 15, p. 47 |
| P@1, випадкове vs k-means дерево (napkinXC) | 44.04 → 61.96; 33.76 → 43.54; 37.77 → 46.09; 48.40 → 66.20 | WikiLSHTC / Amazon-670K / Amazon-3M / Wiki-500K | Table 8, p. 40 |
| T_train (h), випадкове vs k-means | 48.09 → 7.07 | Amazon-3M | Table 8, p. 40 |
| P@1, nXC-B log / nXC-I log (batch vs incremental) | 80.51 / 80.43 | EurLex-4K | Table 5, p. 36 |
| Складність навчання | c(T,y) ≤ 1 + ‖y‖₁·depth_T·deg_T → O(k log m) | — | Prop. 2, p. 11; Remark 1, p. 12 |
| Складність виводу | c_τ(T,x) ≤ 1 + ⌊P̂/τ⌋·depth_T·deg_T → O(log m) | — | Theorem 1, Remark 2, p. 12 |
| Пам'ять | ≤ 2m − 1 моделей, O(m) | — | §3.3, p. 12 |

## 6. Що бере огляд
- §3 (постановка): базова нотація дерева міток (T, L_T, Path, deg, depth, z-вектор, Prop. 1) — джерело нотації для власної постановки; §3.6: формальне визначення вартості навчання/виводу через число викликів вузлових класифікаторів; NP-hard оптимального дерева (p. 12).
- §5 / §7.3 / T6: ⟨disjoint, learned, 2, none, text⟩, hybrid=false, partition_pipeline=true. Уніфікує Parabel/Bonsai/extremeText/AttentionXML/napkinXC як інстанси однієї моделі (Table 3, p. 30) — аргумент для таксономії: «PLT» — сім'я, а не метод.
- §7.8 / T7: train O(k log m) на приклад (Prop. 2 + Remark 1); inference O(log m) (Theorem 1 + Remark 2), пріоритетна черга O(log m)/оп.; memory O(m); емпірично Table 15 — «a thousand times faster in training and prediction than 1-vs-All» (§7.5, p. 47).
- §8.3 / §8.5 / T9: диз'юнктність — так (у дереві); джерело подібності — профільні вектори міток + top-down збалансований k-means (§6.5, p. 33), альтернативи: частота/Huffman/випадкове; задана таксономія — ні; баланс — збалансований k-means, pre-leaves ~100; m=1 (T=3 ансамбль); арність 16 у napkinXC-T=3 (p. 47); вартість побудови — не подано формули; вплив на хвіст — не вимірюваний (нема PSP), але Table 8: k-means vs random до +18 п.п. P@1 на WikiLSHTC.
- §8.4 / T8: не ієрархічна втрата — вузлові сурогатні втрати (logistic, squared hinge) з регрет-межами, зваженими P(z_pa(v)=1); d_T не використовується.
- §12 / T12: консистентність PLT для Hamming, micro/macro-F (порогування), P@k (Bayes-оптимальний — top-k за η_j) — теоретичне обґрунтування, які метрики «сумісні» з деревами; pick-one-label неконсистентний для P@k (Prop., p. 23–24) — застереження для fastText-подібних бейзлайнів.
- §11 / T10: 8 колекцій до Amazon-3M (2 812 281); глибина ієрархії — н/д; частка рідкісних — не друкується.
- T13 (звіряння): Table 15 — DiSMEC/PPDSparse P@k «best results found in the literature» (Babbar & Schölkopf 2017; Yen 2017; Prabhu 2018; Bhatia 2016), часи — апроксимовані на власному обладнанні (§7.5, p. 47); Parabel-T=3 на Amazon-3M 47.52 тут = 47.51 у Parabel Table 2 (розбіжність 0.01 — округлення/повтори).

## 7. Цитати ≤15 слів
- «a generalization of hierarchical softmax for multi-label problems» (Abstract, p. 1)
- «the training cost is c(T, y) = O(k log m)» (Remark 1, p. 12)
- «finding the optimal tree structure in terms of the training cost is NP-hard» (§3.3, p. 12)
- «Trees are built with hierarchical k-means clustering» (§7.1, p. 35)
- «achieving the best precision@1 on 5 from 8 data sets» (§7.5, p. 47)
- «can be even a thousand times faster in training and prediction than 1-vs-All» (§7.5, p. 47)
- «is not consistent in terms of L1 estimation error and precision@k» (про pick-one-label; §1.1.2, p. 3)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу (xmc-tree-hybrid): P=disjoint, G=learned, R=1. Кодую R=2 з тих самих причин, що для Parabel: дерево визначає факторизацію та цілі вузлів; регрет-межі — по структурі; R=1 — вторинна роль (індекс O(log m)). На розсуд кодувального проходу.
- max_L: індекс — null; текст — 2 812 281 (Table 4, p. 35).
- РОЗБІЖНІСТЬ між джерелами: тут «The original PLT paper [Jasinska et al., 2016] uses simple complete trees with labels assigned to leaves according to their frequencies» (§6.5, p. 33), тоді як jasinska2016plt §6 (p. 7) каже «random complete b-ary trees». Не згладжую: у картці 2016 — G=none(random) за її власним текстом; тут — авторська ретроспектива.
- Індексна примітка про «napkinXC from memory» — підтверджено текстом: Abstract, §6, Table 3, footnote 12 (github.com/mwydmuch/napkinXC).
- DiSMEC/PPDSparse у Table 15 — числа з літератури, часи апроксимовані; PPDSparse на Amazon-3M відсутній; DiSMEC ≈24 000 h на DeliciousLarge-200K — оцінка.
- napkinXC-T=3 (арність 16) точніший за Parabel-T=3, але повільніший у навчанні (Amazon-3M 25.43 h vs 5.20 h) — «sacrificing the computational performance» (p. 47); Wiki-500K 41.11 h vs 7.33 h.
- Глибокі методи (AttentionXML, XML-CNN) виключено; автори визнають, що AttentionXML «achieves the best results among PLT-based approaches» (p. 35).
- Ланцюг генеалогії: jasinska2016 (випадкове дерево) → Parabel 2018 (k-means, PLT-like) → ця робота (теорія + napkinXC) → XR-Transformer/PECOS (той самий індексатор).
- Код: napkinXC — https://github.com/mwydmuch/napkinXC (p. 30, footnote 12 p. 34) → code_available=true.
