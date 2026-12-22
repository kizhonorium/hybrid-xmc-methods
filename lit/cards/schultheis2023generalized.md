# schultheis2023generalized — Generalized test utilities for long-tail performance in extreme multi-label classification

**Бібл.:** Schultheis E., Wydmuch M., Kotłowski W., Babbar R., Dembczyński K. Generalized test utilities for long-tail performance in extreme multi-label classification. NeurIPS 2023 (NeurIPS 36). arXiv 2311.05081 (v2, 17 Jan 2024) · DOI (proceedings) 10.52202/075280-0978 · статус: verified (publisher page)
**Повний текст:** прочитано повністю (lit/text/schultheis2023generalized.txt, 2609 рядків, разом із додатками A–F)

## 1. Проблема, яку розв'язує
Стандартні бюджетовані метрики XMLC (precision@k, nDCG@k) дозволяють класифікатору повністю ігнорувати хвіст і зберігати високі бали, а propensity-зважені метрики (PSP@k) «плутають» хвіст із пропущеними мітками. Стаття аналізує узагальнені корисності «at k» — макро-усереднені precision/recall/F1 і coverage при рівно k передбаченнях на приклад — і розв'язує задачу їх ОПТИМІЗАЦІЇ на виводі: у рамках очікуваної тестової корисності (expected test utility, ETU) виводить оптимальні правила рішення, будує ефективні наближення з гарантіями жалю (regret) та алгоритм блочно-координатного підйому (block coordinate ascent, BCA), що масштабується до XMLC.

## 2. Метод
- **Мотивація (Table 1, p. 1).** PLT, навчений на AmazonCat-13K лише на 1 000 головних мітках, втрачає на P@5 лише 8.67 % і на PS-Precision@5 18.40 %, тоді як macro-F1@5 падає на 88.51 %, coverage@5 — на 87.65 %: макро-міри й coverage «вимагають» хвоста в компактному наборі з k міток.
- **Клас корисностей (§2–3).** Утиліти, що лінійно розкладаються по мітках через бінарні матриці сплутування C(y_{:j}, ŷ_{:j}) (eq. 4): (i) instance-wise weighted utilities (eq. 5–6) — Hamming@k, P@k, PSP@k із вагами w_j^{11} = k^{−1}(1 + (log n′ − 1)(b+1)^a (n′π̂_j + b)^{−a}) (eq. 7), степеневі w ∝ π̂_j^{−β} і логарифмічні w ∝ −log π̂_j (eq. 8); (ii) макро-усереднені нерозкладні міри (§3.2): macro-P ψ_pr = c11/(c11+c01), macro-R ψ_rec = c11/(c11+c10), macro-F_β; (iii) coverage ψ_cov(C) = 1[c11 > 0] — для скількох міток є хоч одне правильне передбачення.
- **Оптимальні передбачення (§4).** ETU: максимізувати E[Ψ(Y, Ŷ)] на фіксованому тестовому наборі за оцінками η̂_j(x) = P(y_j = 1 | x) від будь-якої базової моделі (label probability estimator, LPE). Для лінійних мір — вибір k міток з найбільшим g_j(x) (§4.2); для загальних макро-мір — семі-емпіричне наближення (§4.1) та BCA (Algorithm 1, §4.3), що стартує з k випадкових міток і покращує рішення по одному прикладу; чотири класи корисностей за складністю (Table 3, p. 9).
- **Гарантії (§5)** — межі жалю (Theorem 5.2) та стійкість до неправильної специфікації моделі.
- **Ефективний вивід (§6).** Шортлист top-k′ міток (k ≪ k′ ≪ m) дає час O(n(k′ + k log k)) і пам'ять O(n(k′ + k)); альтернатива — A*-пошук у PLT з коефіцієнтами вигоди g_j (Appendix F).
- **Експерименти (§7).** LightXML як LPE на 5 колекціях XMLC-репозиторію; стратегії Top-K, PS-K, Pow-K, Log-K, Macro-P/R/F1-BCA, Cov-BCA; k ∈ {3, 5, 10}, k′ = 100 або 1000; інтерполяція Ψ = (1−α)Ψ_P + αΨ_macro-F1 дає увігнуту криву компромісу (Table 7, Appendix E.5). Механізм хвоста живе ЛИШЕ в правилі рішення на виводі — базова модель не перевчається.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting (пост-хок правило виводу) | text | inferred |
- **P = none:** метод не розбиває простір міток; працює поверх будь-якого LPE (LightXML), шортлист top-k′ — не розбиття; варіант із PLT (Appendix F) використовує чуже дерево як індекс пошуку.
- **G = none:** жодної структури над мітками не будує і не бере.
- **R = 0:** у цільовій функції структури немає; в Appendix F дерево PLT — лише індекс швидкості (там R = 1, але не в основному методі).
- **W = reweighting:** хвіст обслуговується перерозподілом бюджету k між мітками через макро-усереднення (рівна вага кожної мітки в Ψ) або явні ваги w_j (PSP, power-law, log) — це зважування міток на виводі, а не в навчанні; найближча категорія рубрики — reweighting; propensity — лише один із бейзлайнів (PS-K).
- **M = text:** усі колекції текстові (Table 5, Appendix E.1).
- hybrid = false (правило рішення, не архітектура); multilabel = true; partition_pipeline = false; uses_tree_distance = false.

## 4. Датасети й масштаб
| Колекція | L | N (train / test) | Джерело |
|---|---|---|---|
| Eurlex-4K | 3 993 | 15 539 / 3 809 | Table 5, Appendix E.1 |
| Wiki-31K (Wiki10-31K) | 30 938 | 14 146 / 6 616 | Table 5 |
| AmazonCat-13K | 13 330 | 1 186 239 / 306 782 | Table 5 |
| WikipediaLarge-500K | 501 070 | 1 813 391 / 783 743 | Table 5 |
| Amazon-670K | 670 091 | 490 449 / 153 025 | Table 5 |
**max_L:** 670 091 — Amazon-670K (Table 5, Appendix E.1; результати Table 2, p. 8).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@5 / PSP@5 / macro-F1@5 / Cov@5, повна модель | 63.74 / 70.35 / 32.84 / 60.88 | AmazonCat-13K | Table 1, p. 1 |
| те саме, модель на 1k head-міток (зміна) | 58.21 (−8.67 %) / 57.41 (−18.40 %) / 3.77 (−88.51 %) / 7.52 (−87.65 %) | AmazonCat-13K | Table 1, p. 1 |
| macro-F1@3: Top-K → Macro-F1-BCA | 13.83 → 47.93 (instance-P@3 83.35 → 70.61) | AmazonCat-13K | Table 2, p. 8 |
| Cov@3: Top-K → Cov-BCA | 33.05 → 82.67 | AmazonCat-13K | Table 2, p. 8 |
| macro-F1@3: Top-K → Macro-F1-BCA | 18.63 → 27.59 (instance-P@3 74.20 → 61.96) | Eurlex-4K | Table 2, p. 8 |
| macro-F1@5: Top-K → Macro-F1-BCA | 13.76 → 16.37 (instance-P@5 37.71 → 31.97) | Amazon-670K | Table 2, p. 8 |
| macro-F1@5: Top-K → Macro-F1-BCA | 19.84 → 27.64 | WikipediaLarge-500K | Table 2, p. 8 |
| Cov@10: Top-K → Cov-BCA | 50.15 → 61.15 | WikipediaLarge-500K | Table 2, p. 8 |
Що бачать метрики (T12): macro-P/R/F1@k — рідкісність (рівна вага міток), відстані в дереві — ні; coverage@k — індикатор c11 > 0 на мітку, рідкісність опосередковано (ігнорований хвіст обвалює міру), дерево — ні; PSP@k — рідкісність через p_j, з двома додатковими гіперпараметрами a, b («not less heuristical» за степеневі/логарифмічні ваги, §3.1); instance-P@k, nDCG@k — ні те, ні інше.

## 6. Що бере огляд
- **§12.2:** формальний клас «бюджетованих at-k» корисностей як єдина рамка для P@k, PSP@k, macro-F@k, coverage@k; емпіричний аргумент Table 1 (head-only модель), що PSP не є метрикою хвоста; компроміс instance-vs-macro (увігнута крива, Table 7).
- **§3.3 / §9:** механізм хвоста, ортогональний до архітектури: пост-хок правило рішення (ETU/BCA) замість перенавчання; отже структура міток і механізм хвоста можуть жити в різних шарах конвеєра.
- **§7.8 (складність):** O(n(k′ + k log k)) часу з шортлистом; PLT-A* як індекс (Appendix F) — приклад R = 1 у чужому дереві.
- **T6:** рядок ⟨none, none, 0, reweighting, text⟩, max L 670 091. **T12:** macro-@k і coverage@k. **T10:** Table 5 (L, N, APpL, ALpP). **T7:** O(nm) для BCA без шортлиста (§4.3) vs O(n(k′ + k log k)) з ним (§6).

## 7. Цитати ≤15 слів
- «a classifier can ignore tail labels and still report good performance» — Abstract.
- «confounding the problems of long-tail and missing labels» — Abstract.
- «the budget of k labels "requires" the presence of long-tail labels» — §1.
- «This form of weighting has been derived from a missing-labels perspective» — §3.1 (про PSP-ваги, eq. 7).
- «optimization of macro-measures comes with the cost of a significant drop» — §7.

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт підказок індексу (W):** «longtail» → none (бо в навчанні нічого не змінюється), «metrics-eval» → «metric-driven inference». Рубрика велить кодувати те, що метод робить на НАВЧАННІ/ВИВОДІ: на виводі метод перерозподіляє бюджет k через макро-ваги/явні ваги w_j ⇒ W = reweighting (inferred), із приміткою «пост-хок правило рішення».
- Робота не має окремої секції «Limitations»; обмеження (залежність від якості η̂, невизначеність для окремих прикладів, шортлист) розкидані по §7–8 і Appendix E.
- Код: https://github.com/mwydmuch/xCOLUMNs (виноска 3, §7).
- Продовжує schultheis2022missing; протиставляється jain2016extreme (PSP) і використовує PLT (jasinska2016/wydmuch2018) лише як індекс.

---
## Сайдкар: `lit/cards/schultheis2023generalized.json`
