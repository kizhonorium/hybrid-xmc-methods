# prabhu2018swiftxml — SwiftXML: дерева над ПРИКЛАДАМИ з двома гіперплощинами (ознаки об'єктів + ознаки міток) для warm-start тегування/рекомендацій

**Бібл.:** Prabhu Y., Kag A., Gopinath S., Dahiya K., Harsola S., Agrawal R., Varma M. Extreme Multi-label Learning with Label Features for Warm-start Tagging, Ranking & Recommendation. WSDM 2018, pp. 441–449. DOI: 10.1145/3159652.3159660 · статус: verified (Crossref + DBLP conf/wsdm/PrabhuKGDHAV18)
**Повний текст:** прочитано повністю (анотація, §1–6, Табл. 1–4; додаток із PSP@1/3 і biased P@k, виведеннями та псевдокодом — недоступний)

## 1. Проблема, яку розв'язує
Екстремальна класифікація досі вивчалась лише для нових тестових точок; стаття формулює **warm-start** варіант: передбачення для НАВЧАЛЬНИХ точок із частково розкритими мітками (20–80 % розкрито), що дозволяє переформулювати warm-start тегування, ранжування й рекомендації як XMC, де кожен елемент (тег, товар, запит) — окрема мітка (Abstract; §1, p. 1). Класичні рекомендери (WRMF, SVD++, BPR, IMC, Matchbox) спираються на низькоранговість матриці оцінок, що не виконується в екстремальному режимі, і не масштабуються (§2, p. 2); існуючі XMC-дерева (PfastreXML) ігнорують ОЗНАКИ МІТОК (word2vec тегів, описи товарів), які несуть інформацію, недоступну з тексту об'єкта (§3 «motivating example», p. 3).

## 2. Метод
SwiftXML — розширення PfastreXML («developed as an extension of PfastreXML», §2, p. 2): ансамбль T дерев, що ростуть **рекурсивним поділом КОРИСТУВАЧІВ (точок даних) на 2 дочірні вузли** (§4, p. 3). Новизна — у кожному внутрішньому вузлі дві розділові гіперплощини: одна у просторі ознак користувача (w_x), друга у просторі «item-set features» (w_z) — агрегованих ознак міток, розкритих для цього користувача; обидві навчаються СПІЛЬНО з бінарним призначенням δ_i ∈ {−1,+1} і ранжувальними змінними r± чергувальною мінімізацією (obj. (1), §4, pp. 3–4). Перший рядок цілі — розріджені логістичні регресори (узагальнення), другий — чистота вузла через максимізацію PSnDCG над розкритими елементами з пропенсіті p_l (§4, p. 4). Ріст зупиняється, коли листки містять менше заданого числа користувачів; листок зберігає розподіл над елементами, пропорційний кількості користувачів листка, які їх обрали (§4, p. 3). Вивід: спуск по кожному дереву за знаком СЕРЕДНЬОГО двох гіперплощин, усереднення листкових розподілів E_j(x), а потім переранжування «tail label classifiers» як у PfastreXML: s_j = α log E_j(x) + (1−α) log B_j(x) (§4, p. 4). Ансамбль відрізняється лише випадковими сідами ініціалізації (§4, p. 3). Гібридизації в сенсі рубрики немає: дерево над прикладами + лінійні класифікатори; word2vec-ознаки міток — вхідні ознаки, а не окремий компонент вбудовування/індексу.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | label-features | text | stated (W, M) / inferred (P, G, R) |
- **P=none** — дерева розбивають ПРИКЛАДИ (користувачів), а не простір міток: «recursively partitioning the users into 2 child nodes» (§4, p. 3); за рубрикою кластеризація прикладів (FastXML-лінія) → P=none, «instance-partition». Індексні підказки (disjoint) — див. §8.
- **G=none** — жодної структури над мітками (ні заданої, ні навченої); дерево — над користувачами; листки зберігають плоский розподіл над усіма L елементами (§4, p. 3).
- **R=0** — структура міток у навчанні відсутня; дерево над прикладами є індексом швидкості для ПРИКЛАДІВ, а не для міток (глибина O(log N), §4, p. 4); ознаки міток входять у гіперплощину w_z, але не задають ні факторизацію, ні доданок втрат по структурі міток.
- **W=label-features** — заголовок і Abstract: «leveraging label features»; word2vec-вектори тегів/описи товарів формують item-set простір другої гіперплощини (§1, p. 1; §6, p. 6). Вторинно — propensity: PSnDCG із p_l у цілі вузла (§4, p. 4) і переранжування tail-класифікаторами за [15]=PfastreXML (§4, p. 4).
- **M=text** — Wikipedia-теги, Amazon-товари, EURLex, CitationNetwork, ad-landing pages Bing; ознаки — TF-IDF bag-of-words + 500-вимірні word2vec для міток (§6, p. 6).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| EURLex-4K | 3 993 | 15 539 | Table 1, p. 5 |
| Wiki10-31K | 30 935 | 14 149 | Table 1, p. 5 |
| AmazonCat-13K | 13 330 | 1 186 239 | Table 1, p. 5 |
| CitationNetwork-36K | 36 211 | 62 503 | Table 1, p. 5 |
| Amazon-79K (item-to-item) | 78 957 | 490 449 | Table 1, p. 5 |
| Wikipedia-500K | 501 070 | 1 813 391 | Table 1, p. 5 |
| Bing sponsored search (приватний, ad→queries) | — | — | §5, p. 4; Table 4, p. 6 |
**max_L:** 501 070 (Table 1, p. 5; §6, p. 5: «up to … 0.5 million labels»). L_unit: плоскі мітки (елементи), ієрархії немає.

## 5. Метрики та ключові числа
Основна метрика — **PSP@5** (unbiased propensity-scored Precision@5) при 20/40/60/80 % розкритих міток; PSP@1/3 і biased P@k — лише в додатку (Table 2 caption, p. 5).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| PSP@5 @80 %, SwiftXML (DiSMEC 51.63; PfastreXML 52.46; WRMF 22.85) | 55.70 | EURLex-4K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML (PfastreXML 14.77; DiSMEC 13.87) | 16.23 | Wiki10-31K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML (PfastreXML 76.30) | 87.83 | AmazonCat-13K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML (DiSMEC 18.49) | 19.34 | CitationNetwork-36K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML (DiSMEC 41.86; PfastreXML 35.40; SLEEC 31.33) | 49.44 | Amazon-79K | Table 2, p. 5 |
| PSP@5 @60 %, SwiftXML (DiSMEC 42.54) | 51.33 | Amazon-79K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML (PfastreXML 35.22) | 38.07 | Wikipedia-500K | Table 2, p. 5 |
| PSP@5 @80 %, SwiftXML vs PfastreXML-early / -late fusion | 49.44 vs 35.43 / 45.98 | Amazon-79K | Table 3, p. 6 |
| Live Bing: relative CTR / QOA / BR (Bing=100; PfastreXML 102/103/76) | 110 / 112 / 69 | Bing sponsored search | Table 4, p. 6 |
| Навчання | O(N (T log N + L̂)(D̂ + D̂′)) | — | §4, p. 4 |
| Вивід | O((T log N + c)(D̂ + D̂′)), глибина дерева O(log N) | — | §4, p. 4 |
Тут L̂, D̂, D̂′ — середнє число розкритих елементів, ненульових ознак користувача та ненульових item-set ознак; c — число переранжованих кандидатів (§4, p. 4).

## 6. Що бере огляд
- §5 (еволюція): 2018 — перше введення ОЗНАК МІТОК у деревний XMC (лінія FastXML→PfastreXML→SwiftXML), попередник DECAF/ECLARE/SiameseXML, де ознаки міток стають повноцінним енкодером.
- §7.3 / T6: ⟨none, none, 0, label-features, text⟩, instance-partition; hybrid=false; partition_pipeline=false (розбиття прикладів, не міток) — контрприклад до ототожнення «дерево» ≡ «розбиття простору міток».
- §7.5: механізм використання ознак міток — агрегація ознак розкритих елементів у другу гіперплощину вузла; word2vec (500-d) переміг GloVe/phrase2vec (§6, p. 6).
- §9 (хвіст): PSnDCG-ціль у вузлі + tail-класифікатори з переранжуванням (успадковано від PfastreXML); PSP@5 — єдина метрика основного тексту; діагноз «partitioning errors … reduce the support of tail labels» (§4, p. 3).
- §7.8 / T7: складність вище; train «dominated by» деревами, а не tail-класифікаторами (§4, p. 4).
- §11 / T10: 6 публічних колекцій репозиторію (до 501 070 міток) + приватний Bing.
- §12 / T12: PSP@k як основна метрика з припущенням про пропенсіті [15]; warm-start протокол (частка розкритих міток) — нестандартне припущення розбиття train/test, яке робить числа непорівнянними з cold-start таблицями.

## 7. Цитати ≤15 слів
- «two hyperplanes learnt jointly in the label and data point feature spaces» (Abstract, p. 1)
- «SwiftXML trees are grown by recursively partitioning the users into 2 child nodes» (§4, p. 3)
- «prone to predicting tail labels with low probabilities» (§4, p. 3)
- «PSnDCG is unbiased to missing items and boosts accuracy over rare and informative tail labels» (§4, p. 4)
- «The SwiftXML trees are well-balanced with O(log(N)) depth» (§4, p. 4)

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт з індексом:** обидві підказки (xmc-classic, xmc-tree-hybrid) дають ⟨disjoint, learned, 1⟩. Текст однозначний: дерево розбиває КОРИСТУВАЧІВ/точки даних (§4, p. 3), листок зберігає розподіл над усіма елементами — це FastXML/PfastreXML-тип instance-partition, який рубрика кодує як P=none, G=none, R=0. Перекодовано; label-features (W) підтверджено.
- Індекс axes: hybrid, hierarchy — за рубрикою hybrid=false (дерево + лінійні класифікатори), ієрархії міток немає; вісь «longtail» підтверджена (PSnDCG, tail-класифікатори).
- max_L: індекс — null; текст — 501 070 (Table 1, p. 5).
- Не належить до T9 (схеми розбиття міток) — розбиття над прикладами; у T6 позначити «instance-partition».
- Warm-start протокол (передбачення для навчальних точок) — окремий підклас задачі; числа Table 2 не зіставні з cold-start результатами тих самих колекцій в інших картках.
- Код: у тексті не згадано (датасети — з Extreme Classification Repository, §6, p. 6) → code_available=false.
- Зв'язки: [15] PfastreXML (jain2016pfastrexml) — базовий алгоритм, пропенсіті й tail-класифікатори; DiSMEC — найсильніший OvA-конкурент у Table 2; наступники з ознаками міток: DECAF, ECLARE, SiameseXML (dahiya2021siamesexml), NGAME.
