# franca2025rankfusion — Ranking-based Fusion Algorithms for XMTC: 6 нормалізацій × 10 алгоритмів злиття рангів sparse (BM25) + dense (BERT) з окремою оцінкою голови/хвоста

**Бібл.:** França C., Rabbi G., Salles T., Cunha W., Rocha L., Gonçalves M. A. Ranking-based Fusion Algorithms for Extreme Multi-label Text Classification (XMTC). arXiv: 2507.03761 (v1, 4 Jul 2025) · статус: verified (arXiv API); індекс приписує venue SIGIR 2025 — див. §8: прочитаний текст є технічним звітом-препринтом (шаблон ACM із заповнювачами «Conference acronym 'XX … Woodstock, NY», «Received 20 February 2007»), а не camera-ready SIGIR-статтею (та — franca2025xcoretriev).
**Повний текст:** прочитано повністю (7 с.: §1–6, Table 1–5). Нумерація сторінок — за pdftotext препринту.

## 1. Проблема, яку розв'язує
Довгий хвіст у XMTC: «labels can be broadly categorized into frequent, high-coverage head labels and infrequent, low-coverage tail labels», що ускладнює «balancing effectiveness across all labels» (Abstract, p. 1). Sparse-ретривери (BM25, bag-of-words) дають точний лексичний збіг, dense (донавчений BERT + ANN у спільному просторі вбудовувань) — семантику; злиття рангів «leverage these differences … improves the effectiveness across both head and tail labels» (Abstract, p. 1). Робота — систематична емпірична оцінка комбінацій нормалізація × алгоритм злиття, а не новий метод класифікації.

## 2. Метод
Два ретривери над простором міток: (a) BM25 (b=0.75, k=1.5) (§4, p. 3); (b) dense — BERT, донавчений подавати тексти й мітки у спільний векторний простір за Normalized Temperature-Scaled Cross-Entropy (NT-Xent) до ~3 епох із циклічним LR 5e-3…5e-5 (§4, p. 3). Кожен ретривер повертає 64 хвостові + 64 головні мітки-кандидати, разом 128 кандидатів на етап злиття (§4, p. 3). Голова/хвіст — за принципом Парето: «the 80% least frequent labels as tail and the remaining 20% as head» (§4, p. 3). Шість нормалізацій балів (Min-Max, Max, Sum, ZMUV, Rank, Borda; §2, p. 1–2) × десять алгоритмів злиття у трьох групах: score-based CombMIN/MAX/MED/SUM/ANZ/MNZ, rank-based ISR/Log-ISR, voting-based BordaFuse/Condorcet (§3, p. 2). Протокол: 5-fold CV, P@k і nDCG@k при k∈{1,5,10} окремо для хвостових і головних міток, парний t-тест 95 % (§4, p. 3). Висновок: «CombMNZ … in conjunction with the ZMUV normalization … yielded the highest effectiveness across all datasets» (§6, p. 3). Гібридизація: sparse-лексичний ретривер + dense-ембединговий ретривер (ANN) + шар злиття рангів; жодного дерева, кластерів чи ієрархії.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | text | stated (M) / inferred (P, G, R, W) |
- **P=none** — простір міток не розбивається; кожен ретривер ранжує всі мітки, а кандидати відбираються за рангом (§4, p. 3). Поділ голова/хвіст — за частотою, не за структурою.
- **G=none** — ні задана таксономія (EUR-Lex/Amazon/Wiki використано як плоскі мітки), ні навчена ієрархія не згадуються.
- **R=0** — структура міток у навчанні (NT-Xent для BERT) і в злитті не фігурує.
- **W=reweighting** (найближче) — єдиний механізм хвоста: частотно-стратифікована квота кандидатів «64 tail labels and 64 head labels for both retrievers» (§4, p. 3), тобто гарантоване представництво хвоста у списку на злиття; втрата/бали не перезважуються, propensity не використовується (метрики — P@k/nDCG@k, не PSP). Альтернативне прочитання — W=none для власне алгоритмів злиття; зафіксовано в conflict_resolution.
- **M=text** — чотири текстові колекції (Table 1, p. 3).

## 4. Датасети й масштаб
| Колекція | L | N (усі приклади, 5-fold) | t̄ / h̄ (сер. рел. хвост./голов. міток на приклад) | n̄ (сер. прикладів на мітку) | Джерело |
|---|---|---|---|---|---|
| Eurlex-4k | 3 956 | 19 314 | 1.07 / 4.25 | 20.79 | Table 1, p. 3 |
| Wiki10-31k | 30 938 | 20 762 | 3.66 / 15.1 | 8.52 | Table 1, p. 3 |
| Amazon-670k | 670 091 | 643 474 | 2.56 / 2.83 | 3.99 | Table 1, p. 3 |
| AmazonCat-13k | 13 330 | 1 493 021 | 0.3 / 4.75 | 448.57 | Table 1, p. 3 |
**max_L:** 670 091 (Amazon-670k, Table 1, p. 3; L_unit: плоскі мітки). Частка хвоста — за означенням 80 % найрідкісніших міток (§4, p. 3); частка міток <5 прикладів не подана.

## 5. Метрики та ключові числа
Усі значення — ZMUV Norm + CombMNZ (найкраща комбінація за §6), ×100, у дужках σ по 5 фолдах.
| Метрика | Хвіст @1 / @5 / @10 | Голова @1 / @5 / @10 | Колекція | Адреса |
|---|---|---|---|---|
| nDCG | 51.5 / 28.5 / 28.0 | 81.8 / 64.6 / 67.1 | Eurlex-4k | Table 2, p. 4 |
| P | 51.5 / 21.0 / 12.1 | 81.8 / 55.2 / 34.5 | Eurlex-4k | Table 2, p. 4 |
| nDCG | 49.1 / 27.4 / 27.0 | 81.2 / 64.2 / 66.9 | Wiki10-31k | Table 3, p. 5 |
| P | 49.1 / 20.3 / 11.7 | 81.2 / 54.9 / 34.4 | Wiki10-31k | Table 3, p. 5 |
| nDCG | 47.3 / 36.0 / 35.1 | 46.4 / 37.0 / 37.4 | Amazon-670k | Table 4, p. 6 |
| P | 47.3 / 29.6 / 17.7 | 46.4 / 32.7 / 21.2 | Amazon-670k | Table 4, p. 6 |
| nDCG | 71.2 / 34.1 / 31.2 | 95.7 / 87.4 / 87.2 | AmazonCat-13k | Table 5, p. 7 |
| P | 71.2 / 22.8 / 12.0 | 95.7 / 64.5 / 38.9 | AmazonCat-13k | Table 5, p. 7 |
Додатково: ZMUV+CombSUM дає трохи вищий хвостовий nDCG@1 на Eurlex (51.8), Wiki10 (49.5) і Amazon-670k (48.0), але програє на @5/@10 (Tables 2–4). Rank-based (ISR, Log-ISR) і voting (BordaFuse, Condorcet) не залежать від нормалізації (однакові рядки в усіх блоках), а в парі з Borda Norm вироджуються до 1–6 % (напр., Table 2, p. 4: 1.3 / 1.4 / 2.0). CombMIN найгірший серед score-based (Eurlex хвіст nDCG@1 16.3–32.8). Рядки для окремих BM25 чи dense-ретривера в таблицях ВІДСУТНІ — приріст від злиття з цього тексту не обчислюється.

## 6. Що бере огляд
- §9 (хвіст): підтверджує тезу «long-tail-література оперує ЧАСТОТОЮ, не структурною відстанню»: голова/хвіст = Парето 80/20 за частотою; механізм — квота кандидатів + злиття рангів; d_T, ієрархія, кластери відсутні. Приклад «горизонтального» гібриду (sparse + dense) як альтернативи перезважуванню втрат.
- §7.6 (двоенкодери) / §7.5: dense-ретривер над мітками з NT-Xent; sparse BM25 як комплементарний канал — паралель до zhang2023longtailed (там sparse-модель генерує описи, тут — окремий ранжувальник).
- §7.1 / T6: ⟨none, none, 0, reweighting, text⟩; hybrid=true (sparse + embedding/ANN + fusion); partition_pipeline=false; max L = 670 091.
- §11 / T10: чотири колекції з t̄/h̄/n̄ (Table 1, p. 3) — рідкісна статистика «середня кількість хвостових міток на приклад».
- §12 / T12: P@k і nDCG@k окремо для хвоста й голови при k∈{1,5,10} (обґрунтування k — середня кількість релевантних міток ≈10, §4, p. 3); без PSP — приклад «тонкої» оцінки хвоста без propensity; T13: Table 1 N для Eurlex-4k = 19 314 ≠ 15 539+3 809 = 19 348 у стандартному спліті (zhang2023longtailed, Table 1).
- §13: методологічний недолік — немає окремих рядків BM25 / dense, тож ефект злиття не ізольовано; шаблонні заповнювачі свідчать про статус робочого звіту.

## 7. Цитати ≤15 слів
- «combining the precise matching capabilities of sparse retrievers with the semantic richness of dense retrievers» (Abstract, p. 1)
- «the 80% least frequent labels as tail and the remaining 20% as head» (§4, p. 3)
- «64 tail labels and 64 head labels for both retrievers, producing 128 candidates» (§4, p. 3)
- «CombMNZ … with the ZMUV normalization strategy … yielded the highest effectiveness across all datasets» (§6, p. 3)

## 8. Розбіжності, застереження, зв'язки
- Індекс (notes, facts:r2-sweep-2024-2026) приписує цьому препринту venue SIGIR 2025 через збіг авторів зі статтею «Optimizing Tail-Head Trade-off … RAG-Labels …». Прочитаний текст цього не підтверджує: це ACM-шаблон із незаповненими полями (Woodstock, 2018, «Received 20 February 2007»), без RAG-labels і без динамічного нарізання простору міток; SIGIR-статтею є franca2025xcoretriev (DOI 10.1145/3726302.3730052). Коректніше трактувати rankfusion як супровідний технічний звіт про компонент злиття xCoRetriev; venue у бібліографії варто подавати як arXiv-препринт.
- Підказка індексу W=«rank-based fusion … for head+tail coverage» не є категорією рубрики; кодую reweighting за квотою кандидатів 64/64, з альтернативою none — на розсуд кодувального проходу.
- Код: «we make our source code, developed models, and data publicly available» (§4, p. 3) — без URL → code_available=true (заявлено, не перевірено).
- Складність не подана; час/пам'ять не вимірювались.
- На Amazon-670k хвіст ≈ голова (P@1 47.3 vs 46.4, Table 4, p. 6) — наслідок квоти 64/64 і того, що h̄≈t̄ (2.83 vs 2.56); на AmazonCat-13k t̄=0.3 (більшість прикладів без хвостових міток), що робить хвостові @5/@10 (22.8/12.0) важко інтерпретованими.
- Зв'язки: xCoRetriev (той самий колектив; повний конвеєр), zhang2023longtailed (sparse+dense для хвоста), MatchXML [18] і Renée [10] цитуються лише як джерела датасетів.
