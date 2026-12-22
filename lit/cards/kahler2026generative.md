# kahler2026generative — Does generative AI supersede supervised XMLC? A Benchmark Study on Automated Subject Indexing with German Scientific Literature

**Бібл.:** Kähler M., Konermann K., Kluge L., Schumacher M. Does generative AI supersede supervised XMLC? A Benchmark Study on Automated Subject Indexing with German Scientific Literature. arXiv: 2607.14882 (v2, 17 Aug 2026), Deutsche Nationalbibliothek. Статус майданчика: arXiv-коментар в індексі — «Submitted to KONVENS 2026»; у самому тексті KONVENS не згадано, прийняття не підтверджено · статус: verified (arXiv API)
**Повний текст:** прочитано повністю (arXiv v2, 17 с.: анотація, §1–7, Табл. 1–6; Додатки A–D: Табл. 7–9, Fig. 3–4, C.2). Сторінки — за arXiv-PDF (form-feed розмітка).

## 1. Проблема, яку розв'язує
Не метод, а **бенчмарк**: чи витісняє генеративний ШІ супервізований XMLC у предметному індексуванні німецької наукової літератури Німецької національної бібліотеки (DNB)? Мітки — контрольований словник GND (1.4 млн концептів у повному обсязі, §1, p. 1), у роботі — підмножина GND-204K (204,056 сутностей, що траплялися хоча б раз; Table 1, p. 2) з екстремально розрідженим довгохвостим розподілом (Fig. 1, p. 1). «A challenge for all methods is to reliably make suggestions from the long tail» (Abstract, p. 1). Прикладна інстанція номенклатурної задачі — аналог CPV.

## 2. Що зроблено (дизайн бенчмарку)
Два завдання (Table 2, p. 3): **Book-Titles** (короткий текст; train 951,104 док., 193,921 міток, 2.76 міток/запис, 13.5 записів/мітку) і **Fulltext-30k** (перші 30,000 символів повного тексту; train 167,281 док., 67,757 міток, 3.37/8.32); спільний тест 4,651 док., 8,978 міток, 4.04 міток/запис; dev-train/dev-test — Table 7 (p. 12). Мітки в тесті, відсутні в train, — «zero shot labels» (§2.1, p. 2). Методи (Table 3, p. 4): супервізовані — DiSMEC++ (sparse), Omikuji (PLT: Parabel/Bonsai-реалізація, sparse), ZestXML (sparse, zero-shot, ознаки міток; може вбудувати ієрархію міток у ознаки, §3.1.3, p. 4), AttentionXML (dense), XR-Transformer (sparse+dense), NGAME (dense, ознаки міток); несупервізовані — Lexical Matching MLLM (Annif), EBM — embedding-based matching (jina-embeddings-v3/BGE-m3 + векторний пошук по словнику + реранкер на евристиках Maui; ebm4subjects, §3.2.2, p. 5), LLM-Ensemble (кілька LLM × фіксовані few-shot промпти → згенеровані терміни зіставляються зі словником гібридним пошуком → ансамблеве голосування; 7 LLM від Llama-3.2-3B до Llama-3.1-70B, ранжувальник Llama-3.1-8B; §3.3.1, p. 5), KI-FSPrompt (RAG-подібний добір few-shot прикладів із train за ембединг-подібністю; Mistral-7B-Instruct-v0.3 + Llama-3.2-3B; ранжувальник Llama-3.1-8B; частково супервізований, §3.3.2, p. 5–6). Метрики (§4, p. 6): doc-avg precision/recall над (k, t) → PR-крива → **AUCpr** (головна) і оптимальний F1* (з корекцією in-sample bias, App. D.2); **cps-*** — «conditionally propensity scored»: tp і fn зважено оберненою схильністю (Jain et al. 2016) → cps-Prec/Rec/F1/AUCpr для хвоста; **градуйована релевантність**: предметні бібліотекарі оцінюють top-5 пропозицій за шкалою 0 false / 1 slightly useful / 2 useful / 3 very useful → узагальнені g-Prec/g-Rec/g-F1 при k=5 з 95% ДІ (Kekäläinen & Järvelin 2002); ~520–590 док. на метод (Table 5, p. 8). Пакет метрик CASIMiR (R).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (бенчмарк) |
Не метод: P..M = null. Для T4/T5: порівнювані сімейства охоплюють P∈{none (DiSMEC++, ZestXML, NGAME, матчинг, LLM), disjoint (Omikuji/PLT, XR-Transformer), instance-tree (AttentionXML)}; G — словник GND заданий, але жоден метод, крім опційно ZestXML, не використовує його ієрархію (мітки трактуються як плоский набір; §3.1.3, p. 4; §6, p. 8); W — cps-метрики (propensity) на боці оцінювання, а не методів; M — текст (німецька).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| GND-204K (словник міток; сутності GND, вжиті ≥1 раз) | 204,056 (24,359 геогр. + 22,806 корпор. + 44,998 персон + 94,362 предметних + 1,249 конф. + 16,282 творів) | — | Table 1, p. 2; §2.1, p. 2 |
| Book-Titles (train) | 193,921 розрізн. | 951,104 | Table 2, p. 3 |
| Fulltext-30k (train) | 67,757 розрізн. | 167,281 | Table 2, p. 3 |
| Спільний тест | 8,978 розрізн. | 4,651 | Table 2, p. 3 |
| Dev-train / dev-test (Book-Titles; Fulltext-30k) | 97,894 / 11,387; 40,703 / 11,387 | 73,320 / 8,415; 24,315 / 8,415 | Table 7, p. 12 |
BoW-розмірність: 650,692 (Book-Titles), 1,612,482 (Fulltext-30k) (Table 2, p. 3). Дані DNB — не як публічний бенчмарк (у тексті посилання на реліз даних не знайдено); код метрик — CASIMiR (github.com/deutsche-nationalbibliothek/casimir, §4, p. 6).
**max_L:** 204,056 (GND-204K, Table 1, p. 2; сума типів сутностей); в індексі було null — оновлено.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| F1* / AUCpr / cps-F1* / cps-AUCpr — XR-Transformer | 0.467 / 0.427 / 0.421 / 0.389 | Book-Titles | Table 4, p. 7 |
| — DiSMEC++ | 0.426 / 0.402 / 0.386 / 0.368 | Book-Titles | Table 4, p. 7 |
| — Omikuji | 0.417 / 0.395 / 0.370 / 0.354 | Book-Titles | Table 4, p. 7 |
| — KI-FSPrompt | 0.453 / 0.340 / **0.436** / 0.339 | Book-Titles | Table 4, p. 7 |
| — LLM-Ensemble | 0.382 / 0.308 / 0.379 / 0.316 | Book-Titles | Table 4, p. 7 |
| — NGAME / ZestXML / AttentionXML | 0.391/0.366/0.383/0.369 · 0.379/0.369/0.359/0.356 · 0.367/0.342/0.298/0.282 | Book-Titles | Table 4, p. 7 |
| — EBM / MLLM | 0.285/0.212/0.274/0.214 · 0.274/0.148/0.266/0.146 | Book-Titles | Table 4, p. 7 |
| F1* / AUCpr / cps-F1* / cps-AUCpr — XR-Transformer | 0.398 / 0.359 / 0.339 / 0.307 | Fulltext-30k | Table 4, p. 7 |
| — DiSMEC++ / Omikuji | 0.361/0.354/0.305/0.306 · 0.343/0.329/0.277/0.273 | Fulltext-30k | Table 4, p. 7 |
| — **LLM-Ensemble** | 0.364 / 0.333 / **0.362** / **0.345** | Fulltext-30k | Table 4, p. 7 |
| — AttentionXML («complete failure») | 0.188 / 0.124 / 0.124 / 0.083 | Fulltext-30k | Table 4, p. 7; §5.1, p. 7 |
| — ZestXML / EBM / MLLM | 0.336/0.295/0.301/0.267 · 0.309/0.279/0.295/0.274 · 0.303/0.268/0.277/0.253 | Fulltext-30k | Table 4, p. 7 |
| Градуйована: g-F1 / g-Prec / g-Rec @5 — LLM-Ensemble | 0.576 / 0.604 / 0.593 (BT); 0.601 / 0.634 / 0.611 (FT) | обидва | Table 5, p. 8 |
| — XR-Transformer | 0.530 / 0.537 / 0.581 (BT); 0.512 / 0.531 / 0.543 (FT) | обидва | Table 5, p. 8 |
| — AttentionXML / Omikuji / ZestXML / EBM (g-F1) | 0.523 / 0.499 / 0.459 / 0.433 (BT); 0.337 / 0.525 / 0.451 / 0.488 (FT) | обидва | Table 5, p. 8 |
| Час виводу на запис (Book-Titles) | DiSMEC++, Omikuji, ZestXML <1 ms (40 CPU); NGAME 1.6; AttentionXML 3; EBM 9.4; XR-Transformer 10.5; MLLM 23; KI-FSPrompt 271; LLM-Ensemble 998 ms (2×A100) | Book-Titles | Table 6, p. 8 |
| Обладнання | 2× Xeon Gold 6338T (48 ядер) + 2× A100 80GB | — | §5.3, p. 8 |

## 6. Що бере огляд
- **§12 / §12.5 (метрики), T12:** три шари оцінювання — бінарні (AUCpr, F1*), хвостові (cps-* з оберненою схильністю) і градуйовані експертні (g-Prec/g-Rec) — дають **різні лідери**: за AUCpr — супервізовані XR-Transformer/Omikuji/DiSMEC++ на обох завданнях (§5.1, p. 7); за cps-F1* на Book-Titles — KI-FSPrompt 0.436 > XR-Transformer 0.421 (але cps-AUCpr 0.339 < 0.389); на Fulltext-30k за cps-* — LLM-Ensemble «clearly on top» (0.362/0.345 vs 0.339/0.307), і навіть EBM (cps-F1* 0.295) обходить PLT-метод Omikuji (0.277); за градуйованою релевантністю LLM-Ensemble перший на обох завданнях (Table 5, p. 8), бо дає менше «wrong» і більше «useful/slightly useful» (§5.2, p. 7–8). Теза для 12.5: бінарні P@k-подібні метрики не бачать ні градацій корисності, ні хвоста.
- **§9 (хвіст), App. C.2 (p. 13):** «LLM-based methods provide a wider coverage of the vocabulary, whereas supervised XMLC methods excel mainly in the domain of frequent labels»; якість нетренованих LLM-Ensemble/EBM не росте з частотою мітки, KI-FSPrompt (RAG few-shot із train) росте як супервізовані (Fig. 4, p. 15).
- **§7.7 (генеративні/LLM):** генерація термінів + зіставлення зі словником (гібридний пошук) як шлях LLM у простір міток 2·10⁵; ціна — ≥2 порядки часу виводу (Table 6, p. 8); KI-FSPrompt — «most promising» (§7, p. 9).
- **§5 (еволюція), §7.3:** підтвердження, що PLT (Omikuji) поступається OvA (DiSMEC++) і XR-Transformer; дельта XR-Transformer vs DiSMEC++ на Fulltext «hardly notable» — гіпотеза: короткий контекст трансформера, TF-IDF несе сигнал (§5.1, p. 7).
- **§11, T10:** GND-204K/Book-Titles/Fulltext-30k — найбільша ієрархічно-словникова номенклатурна колекція серед розглянутих (L=204K, N≈0.95M), німецька мова; zero-shot мітки визначено явно; таблиця T10 — статистики Table 2/7.
- **§8 (ієрархія):** словник GND має структуру, але бенчмарк трактує мітки плоско (лише ZestXML може вбудувати ієрархію в ознаки, §3.1.3, p. 4) і всі типи сутностей — однаково (§6, p. 8) → приклад «заданої, але не використаної таксономії».
- **§4/T4 (огляди):** не огляд, але містить компактний огляд сімейств (§3, Table 3).

## 7. Цитати ≤15 слів
- «A challenge for all methods is to reliably make suggestions from the long tail» (Abstract, p. 1)
- «algorithms that simply ignore rare labels and focus on head labels will dominate rankings» (§4.2, p. 6)
- «LLM-based methods are more resource-intensive by at least two orders of magnitude» (§5.3, p. 8)
- «supervised XMLC methods excel mainly in the domain of frequent labels» (App. C.2, p. 13)
- «In terms of absolute metrics, the supervised XMLC approach XR-Transformer shows best results» (§7, p. 9)

## 8. Розбіжності, застереження, зв'язки
- Статус KONVENS: у тексті v2 KONVENS не згадується; індексна нотатка «Submitted to KONVENS 2026» походить з arXiv-коментаря — цитувати як arXiv, доки не з'являться праці конференції.
- max_L: індекс мав null; текст дає GND-204K = 204,056 (Table 1) — оновлено; повний GND 1.4M (§1) — не простір міток бенчмарку.
- Висновок «LLM краще на хвості» спирається на cps-метрики і градуйовані оцінки; за головною бінарною метрикою AUCpr LLM-методи програють супервізованим на обох завданнях (Table 4); KI-FSPrompt і NGAME не оцінені на Fulltext-30k (NA). Твердження, що лексичний матчинг «can best» Omikuji у зважених метриках (§5.1), для MLLM межове (cps-F1* 0.277 = 0.277; cps-AUCpr 0.253 < 0.273), для EBM — так.
- Градуйована оцінка — лише top-5, ~520–590 док. на метод, без AttentionXML на Fulltext у C.2; g-метрики міряють «корисність як пошуковий запит», а не відповідність правилам RSWK (§4.2.1, p. 6) — інша цільова функція, ніж золотий стандарт.
- Часи виводу — лише для Book-Titles, «changing hardware setups» (§5.3, p. 8); часи навчання не збережено.
- Обмеження (§6, p. 8): лише наукова література DNB, німецька, специфіка GND, усі типи сутностей як однакові мітки.
- Зв'язки: tabatabaei2025llmhmc (retrieval→LLM на заданій динамічній таксономії, L≈2.8K) — протилежний масштаб; onishi2025closedform — обернена схильність як ваги навчання vs тут як ваги метрики (cps); zhang2021xrtransformer, dahiya2023ngame, you2019attentionxml — учасники; Jain et al. 2016 — джерело схильності.
