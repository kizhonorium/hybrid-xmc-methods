# chang2020xtransformer — X-Transformer: семантичне індексування міток (SLI) → нейронний matcher (трансформер) → лінійний ranker (прототип PECOS)

**Бібл.:** Chang W.-C., Yu H.-F., Zhong K., Yang Y., Dhillon I. S. Taming Pretrained Transformers for Extreme Multi-label Text Classification. KDD 2020 (Applied Data Track), pp. 3163–3171. DOI: 10.1145/3394486.3403368 · arXiv: 1905.02331 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v4, 23 Jun 2020: анотація, §1–4, Табл. 1–6, Fig. 1–3)

## 1. Проблема, яку розв'язує
Наївне дообучення BERT/XLNet/RoBERTa з вихідним шаром на 10^5–10^6 міток нездійсненне: вихідний шар домінує в розмірі моделі (Table 1, p. 2, XLNet-large: MNLI vs XMC з 1 M міток), а «label sparsity» робить навчання нестабільним — у Wiki-500K «Only 2.1% of the labels have more than 100 training instances» (Fig. 1, p. 2). Заморожений енкодер + лінійна голова (ELMo-стиль) дешевий, але значно гірший (φ_pre-xlnet + Parabel: 31.83 P@1 на Wiki-500K, Table 3, p. 7).

## 2. Метод
Три компоненти (Fig. 3, §3, pp. 4–5). (1) **Semantic Label Indexing (SLI):** мітки представляються або PIFA-tfidf (нормована сума TF-IDF позитивних прикладів), або PIFA-neural (сума XLNet-вбудовувань прикладів), або вбудовуванням тексту мітки через XLNet (§3.2, p. 4), і «cluster the L labels hierarchically to form a hierarchical label tree with K leaf nodes» — за замовчуванням збалансоване бінарне дерево [Malinen–Fränti, Parabel]; результат — матриця призначення C ∈ {0,1}^{L×K}, кожна мітка рівно в одному кластері (§3.2, p. 4). K ≪ L: 64 / 512 / 256 / 8192 для Eurlex / Wiki10 / AmazonCat / Wiki-500K (Table 2, p. 7). (2) **Deep Neural Matcher:** 24-шаровий BERT/RoBERTa/XLNet дообучається на задачі «приклад → кластери» з цілями M = binarize(YC) і squared-hinge втратою по K кластерах (eq. 3, §3.3, p. 5); довжина входу 128 (§3.3, p. 5). (3) **Ensemble Ranker:** лінійний OvA h(x,l)=w_lᵀφ(x) на конкатенації TF-IDF ⊕ нейронного вбудовування, навчений лише на «важких» негативах: Teacher-Forcing Negatives (приклади з позитивами у тому ж кластері, тобто негативи ЛИШЕ в межах кластера) + Matcher-aware Negatives (top-b кластерів, передбачених matcher-ом), M′ = YC + M̂ (§3.4, p. 5). Скор факторизується: f(x,l) = g(x,c_l)·h(x,l) (eq. 2, §3.1, p. 4); на виводі ранжуються лише мітки з top-b кластерів. Фінальна модель — ансамбль 9 моделей (3 представлення міток × 3 трансформери; Config 7–9, Table 5, p. 8). **Гібрид:** навчене дерево/розбиття міток + нейронний енкодер + лінійний OvA-ranker — прямий прототип PECOS/XR-Transformer.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=disjoint** — C ∈ {0,1}^{L×K}, «c_lk = 1 means label l belongs to cluster k», кожна мітка має один індекс кластера c_l (§3.2, p. 4); перекриття лише між моделями ансамблю з різних представлень міток (Table 5, p. 8).
- **G=learned** — ієрархічна кластеризація за PIFA-tfidf / PIFA-neural / text-emb (§3.2, p. 4); жодної зовнішньої таксономії, хоча LSHTC/Wikipedia-таксономія згадана як мотивація (§1, p. 1).
- **R=2** — структура вбудована у ФАКТОРИЗАЦІЮ цілі: f(x,l)=g(x,c_l)·h(x,l) (eq. 2), matcher навчається на цілях M=YC, породжених розбиттям (eq. 3), а ranker бачить лише негативи всередині кластера (TFN) — це та сама двоетапна факторизація, яку рубрика відносить до R=2 (PECOS/XR-Linear). Вторинно R=1: top-b кластерів звужують кандидатів на виводі та MAN-негативи (§3.4, p. 5). Індексна підказка R=1 — див. §8.
- **W=none** — жодного зважування/пропенсіті; текст міток використовується лише для побудови індексу (text-emb, §3.2, p. 4), а не в скорингу, тому не «label-features» у сенсі механізму хвоста; хвіст адресується лише опосередковано — «99.4% of the clusters» мають >100 прикладів після SLI (Fig. 1, p. 2).
- **M=text** — Eurlex, Wiki10, AmazonCat, Wiki-500K (сирий текст), Prod2Query (назви товарів → запити) (§4.1, p. 6).

## 4. Датасети й масштаб
| Колекція | L | N (train) | K кластерів | Джерело |
|---|---|---|---|---|
| Eurlex-4K | 3 956 | 15 449 | 64 | Table 2, p. 7 |
| Wiki10-31K | 30 938 | 14 146 | 512 | Table 2, p. 7 |
| AmazonCat-13K | 13 330 | 1 186 239 | 256 | Table 2, p. 7 |
| Wiki-500K | 501 070 | 1 779 881 | 8 192 | Table 2, p. 7 |
| Prod2Query-1M (приватний, Amazon) | 1 000 000 | 12 500 000 (з 14 M) | — | §4.1, p. 6 |
**max_L:** 1 000 000 (Prod2Query-1M, §4.1, p. 6: «1 million labels (queries)»); публічний максимум 501 070 (Table 2, p. 7). L_unit: листкові мітки; дерево SLI має K листків-кластерів (не рахуються як мітки).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, X-Transformer (AttentionXML 87.12 / 73.99 / 61.92) | 87.22 / 75.12 / 62.90 | Eurlex-4K | Table 3, p. 7 |
| P@1 / P@3 / P@5, X-Transformer (AttentionXML 87.47 / 78.48 / 69.37) | 88.51 / 78.71 / 69.62 | Wiki10-31K | Table 3, p. 7 |
| P@1 / P@3 / P@5, X-Transformer (AttentionXML 95.92 / 82.41 / 67.31) | 96.70 / 83.85 / 68.58 | AmazonCat-13K | Table 3, p. 7 |
| P@1 / P@3 / P@5, X-Transformer (AttentionXML 76.95 / 58.42 / 46.14; Parabel 68.70 / 49.57 / 38.64) | 77.28 / 57.47 / 45.31 | Wiki-500K | Table 3, p. 7 |
| P@1, XML-CNN (не масштабується на Wiki-500K) | 75.32 / 81.41 / 93.26 | Eurlex / Wiki10 / AmazonCat | Table 3, p. 7 |
| P@1, φ_pre-xlnet + Parabel (заморожений енкодер) | 31.83 | Wiki-500K | Table 3, p. 7 |
| Відносний приріст над Parabel: P@1 / P@5 / P@10, R@1 | +10.7 % / +7.4 % / +6.6 %, +12.0 % | Prod2Query-1M | Table 4, p. 7 |
| Абляція P@1: TFN → TFN+MAN (BERT, pifa-tfidf) | 85.02 → 85.51 | Eurlex-4K | Table 5, p. 8 |
| Відносний приріст P@1 над Parabel (Table 3): X-Transformer vs SLICE | +6.27 % vs +4.27 % (Eurlex); +12.49 % vs +5.53 % (Wiki-500K) | Eurlex-4K / Wiki-500K | Table 6, p. 9 |
| Вартість дообучення: 24-шарові моделі, seq 128, batch 256, 4 GPU/модель, 50k кроків | — | Wiki-500K | §4.2, p. 6 |
| Частка міток з >100 прикладами | 2.1 % | Wiki-500K | Fig. 1, p. 2 |

## 6. Що бере огляд
- §5 (еволюція): 2019/2020 — перший масштабований гібрид «розбиття міток + трансформер»; спадкоємець Parabel (індексатор) і AttentionXML (MAN-негативи «also used in AttentionXML», §4.5, p. 8); прямий попередник PECOS/XR-Linear, XR-Transformer, LightXML.
- §7.3 / §7.4 / T6: ⟨disjoint, learned, 2, none, text⟩, hybrid=true {tree, neural-encoder}, partition_pipeline=true.
- §7.8 / T7: тришарова вартість — кластеризація (PIFA, дерево K листків), дообучення 24-шарового трансформера (квадратична в довжині входу, §3.3, p. 5; 4 GPU × 50k кроків на Wiki-500K, §4.2, p. 6), OvA-ranker на TFN/MAN-негативах (O(N) на мітку без семплінгу «too expensive», §3.4, p. 5); ансамбль з 9 моделей множить вартість виводу.
- §8.3 / T9: диз'юнктне збалансоване бінарне дерево з K листками; джерело подібності — PIFA-tfidf / PIFA-neural / текст мітки (XLNet); заданої таксономії немає; баланс — balanced k-means [14]; m=1 (3 у ансамблі за представленнями); вартість побудови не наведена; вплив на хвіст — SLI переводить 98 % «хвостових» міток у кластери, 99.4 % яких мають >100 прикладів (Fig. 1, p. 2), але PSP не звітується.
- §9 (хвіст): лише argument-by-clustering; жодної хвостової метрики — застереження для T12.
- §11 / T10: 4 публічні колекції з сирим текстом + Prod2Query-1M (приватний).
- §12 / §13 / T13: явна фіксація розбіжності чисел між статтями: P@1 Parabel на Wiki-500K = 59.34 [SLICE, Table 2] vs 68.52 [Parabel, Table 2] vs 68.70 (Table 3 тут) (§4.5, p. 8) — готовий приклад для T13 «звіряння чисел»; Table 6 (p. 9) пропонує «відносний приріст над Parabel» як засіб порівняння через різні протоколи.

## 7. Цитати ≤15 слів
- «the first scalable approach to fine-tuning deep transformer models for the XMC problem» (Abstract, p. 1)
- «Only 2.1% of the labels have more than 100 training instances» (Fig. 1, p. 2)
- «cluster the L labels hierarchically to form a hierarchical label tree with K leaf nodes» (§3.2, p. 4)
- «the indexing system for XMC may be noisy» (§3.2, p. 4)
- «only labels within a cluster are used to construct negative instances for training the ranker» (§3.2, p. 4)

## 8. Розбіжності, застереження, зв'язки
- **R: індекс (xmc-tree-hybrid) і description_uk дають R=1 («індекс швидкості»).** Перекодовано на R=2: розбиття задає факторизацію скору f=g(x,c_l)·h(x,l) (eq. 2) і навчальні цілі matcher-а (eq. 3), а ranker обмежений негативами кластера — це структурне обмеження класу PECOS/XR-Linear, яке рубрика відносить до R=2; R=1 лишається вторинним (top-b кластерів на виводі, MAN). Прапорець для кодувального проходу.
- max_L: індекс — 500 000 (анотація); текст — 1 000 000 у Prod2Query-1M (§4.1, p. 6) і 501 070 у публічних (Table 2, p. 7). Беру 1 000 000 з поміткою «приватний».
- Метрики лише P@k (і R@k для Prod2Query); nDCG/PSP відсутні — числа непорівнянні з хвостовими таблицями.
- Табличні числа базових методів запозичені з AttentionXML [32, Table 3], а не відтворені (p. 6) — фіксувати у T13.
- Дерево SLI ієрархічне, але matcher використовує лише K листків; внутрішні рівні дерева в навчанні не задіяні (на відміну від XR-Transformer/CascadeXML з порівневими матрицями).
- Код і моделі: https://github.com/OctoberChang/X-Transformer (p. 6) → code_available=true.
- Зв'язки: prabhu2018parabel (індексатор, baseline), you2019attentionxml (найсильніший конкурент, MAN), jain2019slice (Table 6), yu2022pecos / zhang2021xrtransformer (наступники), jiang2021lightxml (усуває ансамбль і статичний семплінг).
