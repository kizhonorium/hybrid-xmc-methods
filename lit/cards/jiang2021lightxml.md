# jiang2021lightxml — LightXML: наскрізний трансформер з дворівневим PLT (кластери міток) і динамічним семплінгом негативів

**Бібл.:** Jiang T., Wang D., Sun L., Yang H., Zhao Z., Zhuang F. LightXML: Transformer with Dynamic Negative Sampling for High-Performance Extreme Multi-label Text Classification. AAAI 2021, 35(9), pp. 7987–7994. DOI: 10.1609/aaai.v35i9.16974 · arXiv: 2101.03305 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v1, 9 Jan 2021: анотація, Introduction–Conclusion, Табл. 1–6, Fig. 1–2, Algorithm 1)

## 1. Проблема, яку розв'язує
AttentionXML і X-Transformer (a) складаються з кількох моделей/етапів (AttentionXML — «four seperate models» для Amazon-670K; X-Transformer — великий трансформер-matcher + лінійні ranker-и), кожен етап навчається окремо і коштує багато ресурсів; (b) семплюють негативи СТАТИЧНО з уже донавченої recall-моделі, тому ranker переучується на фіксованій підмножині «дуже схожих» негативів і погано збігається (Introduction, p. 1; §Negative sampling, p. 4). Мета — одна легка модель (BERT-base, 12 шарів), навчена наскрізно на одному V100 (<16 GB), з меншим розміром і швидшим виводом (p. 5).

## 2. Метод
(1) **Кластеризація міток** за розрідженими ознаками міток (з датасету) збалансованим k-means: рекурсивне розбиття, поки кожен кластер не міститиме між s/2 і s міток — K кластерів; «each label belongs to one label cluster» (Framework, p. 3); автори прямо називають це «two layers of Probabilistic Label Tree (PLT)» і відмовляються від глибших дерев: «the deep PLT will harm performance» (Label clustering, p. 3). C = 60 міток/кластер для Wiki-500K, 80 для Amazon-670K (Table 1, p. 5). (2) **Спільний енкодер** T (BERT/XLNet/RoBERTa-base; вбудовування — конкатенація кількох останніх шарів, Fig. 2, p. 7). (3) **Генератор G** (label recalling) — лінійний шар над K кластерами з BCE до мульти-hot цілі кластерів y_g ∈ {0,1}^K (eq. 1, p. 4). (4) **Дискримінатор D** (label ranking) — скорить лише мітки з top-b кластерів генератора (S_g = {l_i : g_c(l_i) ∈ G(e)}, eq. 2, p. 4) плюс усі позитивні (у навчанні) через вивчену матрицю вбудовувань міток E ∈ R^{L×b} з hidden bottleneck як у XML-CNN: розмір O((L+5k)×b) замість O(L×5k) (p. 4); BCE (eq. 5). (5) **Наскрізна ціль** L = L_g + L_d (eq. 6, p. 5): негативи для D пересемплюються поточним генератором на кожному кроці, «from easy to difficult» (p. 4; Algorithm 1, p. 4). Вивід: recall-скор кластерів × ranking-скор міток → top-K (p. 5). Ансамбль: 3 трансформери (малі колекції) або 3 різні кластеризації з BERT (Wiki-500K, Amazon-670K) (p. 5). **Гібрид:** навчене розбиття міток (2-рівневий PLT) + нейронний енкодер, наскрізно.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=disjoint** — «each label belongs to one label cluster» (Framework, p. 3); перекриття лише між 3 кластеризаціями ансамблю на великих колекціях (p. 5).
- **G=learned** — збалансований k-means над розрідженими ознаками міток (Label clustering, p. 3); заданої таксономії немає.
- **R=2** — розбиття вбудоване у ФАКТОРИЗАЦІЮ цілі: рівень 1 — BCE над K кластерами з цілями, породженими розбиттям (eq. 1), рівень 2 — BCE над мітками лише в сгенерованих кластерах (eq. 2, 5), сума L = L_g + L_d (eq. 6); автори самі кодують це як дворівневий PLT (p. 3) — клас PLT/top-down, який рубрика відносить до R=2. Вторинно R=1: кластери одночасно є динамічним індексом негативів/кандидатів для D. Індексна підказка R=1 — див. §8.
- **W=none** — жодного зважування, пропенсіті чи ознак міток у скорингу (матриця E ініціалізується випадково, p. 4); хвіст не обговорюється, PSP не звітується.
- **M=text** — сирий текст Eurlex, Wiki10, AmazonCat, Wiki-500K, Amazon-670K (p. 5).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Eurlex-4K | 3 956 | 15 449 | Table 2, p. 6 |
| Wiki10-31K | 30 938 | 14 146 | Table 2, p. 6 |
| AmazonCat-13K | 13 330 | 1 186 239 | Table 2, p. 6 |
| Amazon-670K | 670 091 | 490 449 | Table 2, p. 6 |
| Wiki-500K | 501 008 | 1 779 881 | Table 2, p. 6 |
**max_L:** 670 091 (Table 2, p. 6; Amazon-670K). L_unit: плоскі мітки; кластери (≈L/C, C=60–80) не рахуються. Увага: Wiki-500K тут 501 008 міток проти 501 070 у X-Transformer/Parabel — див. §8.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, LightXML (X-Transformer 87.22 / 75.12 / 62.90) | 87.63 / 75.89 / 63.36 | Eurlex-4K | Table 3, p. 6 |
| P@1 / P@3 / P@5, LightXML (X-Transformer 96.70 / 83.85 / 68.58) | 96.77 / 84.02 / 68.70 | AmazonCat-13K | Table 3, p. 6 |
| P@1 / P@3 / P@5, LightXML (X-Transformer 88.51 / 78.71 / 69.62) | 89.45 / 78.96 / 69.85 | Wiki10-31K | Table 3, p. 6 |
| P@1 / P@3 / P@5, LightXML (AttentionXML 76.95 / 58.42 / 46.14; X-Transformer 77.28 / 57.47 / 45.31) | 77.78 / 58.85 / 45.57 | Wiki-500K | Table 3, p. 6 |
| P@1 / P@3 / P@5, LightXML (AttentionXML 47.58 / 42.61 / 38.92; Bonsai 45.58 / 40.39 / 36.60; XML-CNN 33.41 / 30.00 / 27.42; X-Transformer — не відтворено) | 49.10 / 43.83 / 39.85 | Amazon-670K | Table 3, p. 6 |
| P@3, одна модель LightXML-1 vs AttentionXML-1 | 57.22 vs 56.49; 42.02 vs 40.67 | Wiki-500K; Amazon-670K | Table 4, p. 6 |
| P@3 / P@5: динамічний (D) vs статичний семплінг (BS / S за порядком підпису) | 42.02 / 38.23 vs 41.40 / 37.69 vs 38.55 / 34.96 | Amazon-670K | Table 5, p. 6 |
| P@3: D vs статичний | 57.22 vs 56.64 vs 54.60 | Wiki-500K | Table 5, p. 6 |
| T_train (h) / S_test (ms/зразок) / M (GB), LightXML-1 (AttentionXML-1: 37.28 / 4.20 / 3.11), 1× V100 | 34.33 / 3.75 / 1.47 | Wiki-500K | Table 6, p. 7 |
| T_train (h) / S_test (ms) / M (GB), LightXML-1 (AttentionXML-1: 26.10 / 8.59 / 5.52) | 28.75 / 4.09 / 1.53 | Amazon-670K | Table 6, p. 7 |
| Зменшення розміру моделі vs AttentionXML | 72 % (Amazon-670K); 52 % (Wiki-500K) | — | p. 7 |
| X-Transformer: навчання на Wiki-500K | >35 h на 8× V100 (LightXML/AttentionXML: 1× V100, <16 GB) | Wiki-500K | p. 7; p. 5 |
| Гіперпараметри: епохи / batch / b / C / L_t | 10 / 32 / 500 / 60 / 128 (Wiki-500K); 15 / 16 / 400 / 80 / 128 (Amazon-670K) | — | Table 1, p. 5 |
| Розмір вихідного шару без / з bottleneck | O(L × 5k) / O((L + 5k) × b) | — | p. 4 |

## 6. Що бере огляд
- §5 (еволюція): 2021 — злиття «matcher + ranker» X-Transformer в одну наскрізну модель зі спільним енкодером; заміна статичного семплінгу AttentionXML/X-Transformer динамічним; згортання дерева до 2 рівнів — точка відліку компромісу «глибина дерева ↔ розмір моделі» для §8.3/§7.8.
- §7.3 / §7.4 / T6: ⟨disjoint, learned, 2, none, text⟩, hybrid=true {tree, neural-encoder}, partition_pipeline=true (кластеризація передує навчанню, але обидва рівні навчаються спільно).
- §7.8 / T7: Table 6 — прямі числа T_train/S_test/M для одного V100 проти AttentionXML-1; свідчення про вартість X-Transformer (>35 h × 8 V100) — використати як T7-рядок і як приклад невідтворюваності (X-Transformer на Amazon-670K «never been reported», Table 3 caption, p. 6).
- §8.3 / T9: диз'юнктне розбиття збалансованим k-means; s/2 < |кластер| ≤ s; глибина 2 (дерево свідомо не заглиблюється: «deep PLT will harm performance», p. 3); m=1 (3 у ансамблі); вплив на хвіст не вимірюється.
- §11 / T10: 5 стандартних колекцій; L(Wiki-500K)=501 008 — розбіжність для T13.
- §12 / T12: лише P@1/3/5; PSP/nDCG відсутні.

## 7. Цитати ≤15 слів
- «negative labels are sampled dynamically during label ranking part training» (Abstract, p. 1)
- «Label clustering is equivalent to two layers of Probabilistic Label Tree (PLT)» (Label clustering, p. 3)
- «the deep PLT will harm performance and label clustering is enough» (Label clustering, p. 3)
- «each label belongs to one label cluster» (Framework, p. 3)
- «LightXML can reduce 72% model size in Amazon-670K, and 52% on Wiki-500K» (Computation Time and Model Size, p. 7)

## 8. Розбіжності, застереження, зв'язки
- **R: індексна підказка (xmc-tree-hybrid) — R=1.** Перекодовано на R=2: кластерна BCE-втрата L_g (eq. 1) є рівнем 1 факторизованої цілі L = L_g + L_d (eq. 6), а автори явно ототожнюють схему з дворівневим PLT (p. 3). R=1 — вторинна роль (динамічний індекс негативів). Прапорець для кодувального проходу.
- **L(Wiki-500K) = 501 008** (Table 2, p. 6) проти 501 070 у Parabel/X-Transformer — для T13 «звіряння чисел»; числа базових методів у Table 3 збігаються з Table 3 X-Transformer (тобто теж запозичені з AttentionXML), тому різниця L не змінює порівняння.
- X-Transformer не відтворено на Amazon-670K (Table 3 caption, p. 6); порівняння часу з X-Transformer — за чужими цифрами (8 V100, >35 h).
- «Dynamic negative sampling» — рівень кластерів, а не міток: семплюються top-b кластерів і беруться ВСІ їхні мітки (p. 4) — важливо для порівняння з семплінгом ANN-негативів (NGAME, Slice).
- Table 5: порядок колонок D / BS / S відновлено за підписом; текст таблиці не містить заголовка колонок.
- Метрики лише P@k; жодних хвостових метрик — застереження до T12.
- Код: http://github.com/kongds/LightXML (Abstract, p. 1) → code_available=true.
- Зв'язки: you2019attentionxml (baseline, статичні негативи, 4 моделі), chang2020xtransformer (попередник), liu2017xmlcnn (hidden bottleneck), prabhu2018parabel / jasinska2016plt (PLT), zhang2021xrtransformer / kharbanda2022cascadexml (глибші порівневі розбиття як відповідь).
