# prabhu2014fastxml — FastXML: ансамбль дерев над простором ОЗНАК із nDCG-оптимізованими вузловими розбиттями

**Бібл.:** Prabhu Y., Varma M. FastXML: A Fast, Accurate and Stable Tree-classifier for eXtreme Multi-label Learning. KDD 2014, pp. 263–272. DOI: 10.1145/2623330.2623651 · статус: verified (DBLP conf/kdd/PrabhuV14)
**Повний текст:** прочитано повністю (анотація, §1–6, Алг. 1–3, Табл. 1–7, Рис. 1; pdftotext -layout, 10 стор.; адреси — сторінки PDF 1–10)

## 1. Проблема, яку розв'язує
Екстремальна мультиміткова класифікація: 1-vs-All має навчання O(L N D̂) і вивід O(L D̂) (§2, p. 2). Деревні методи MLRF [2] і LPSR [35] вчать ієрархію з даних, бо «such a hierarchy is unavailable in many applications» (§1, p. 1), але оптимізують задачно-незалежні критерії (Gini / clustering error) і дорогі у навчанні: MLRF потребував кластера на 1000 вузлів, LPSR — навчання базового 1-vs-All + ієрархічного k-means + цілочислового призначення міток у листках (§1–2, pp. 2–3). Мета — деревний класифікатор, що навчається на >1 M міток на одному ядрі десктопа (§1, p. 2).

## 2. Метод
«FastXML learns a hierarchy, not over the label space … but rather over the feature space» (§3.1, p. 3). Кожен вузол ділить свої точки лінійним сепаратором w (не по одній ознаці, як у MLRF); активні мітки регіону — «the union of the labels of all training points present in that region» (§3.1, p. 3), як у MLRF і на відміну від LPSR. Вузлова ціль (eq. 5, p. 4): l1-регуляризована логістична втрата на w з мітками призначення δ_i ∈ {−1,+1} + Cr·Σ(1±δ_i)·L_nDCG@L(r±, y_i), де r± — ранжування ВСІХ L міток для двох дітей; максимізація nDCG@L (а не @k) дає неміопічні поділи (§3.2, p. 4). Оптимізація — чергова мінімізація по (r±, δ, w): r± замкнено як ранжування зважених сум міток за O(n log L + L̂ log L̂) (eq. 11, p. 5); δ — покомпонентно за O(n log L) (p. 5); w — newGLMNET/Liblinear, O(n D̂) на прохід, ≤10 проходів (§4, p. 6). Theorem 1: алгоритм не осцилює і завершується за скінченне число ітерацій (p. 6). Дерева ростуть до MaxLeaf=10 точок; у листку зберігаються k=20 найімовірніших міток; ансамбль T=50 дерев; вивід — усереднення листкових розподілів (Alg. 1–3, p. 3; параметри §5, p. 9). Балансувального доданка НЕМАЄ — nDCG-ціль «implicitly learns balanced partitions» (§1, p. 2; Table 6, p. 8: баланс 1.00–1.03). Гібридизації за рубрикою немає: одна компонента (дерево з лінійними сепараторами), без вбудовувань/нейроенкодерів/індексу над мітками.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | stated (instance-partition, G) / inferred (R) |
- **P=none** — instance-partition: дерева ділять простір ознак, «not over the label space» (§3.1, p. 3); мітки не розбиваються, у листках — union (перекриття між листками неминуче: Table 6, p. 8 — 11–69 середніх міток на листок при MaxLeaf=10). За конвенцією пакета (як jain2016extreme/NGAME) → P=none.
- **G=none** — таксономії над мітками не використовується; WikiLSHTC береться як плоска множина міток (Table 1, p. 7), ієрархія LSHTC не згадується; автори явно відмежовуються від «exploiting a pre-existing multi-label hierarchy [7, 9, 27]» (§2, p. 3).
- **R=0** — дерево є самим класифікатором (листкові розподіли), а не індексом для окремої структурно-сліпої втрати; nDCG-втрата у вузлі стосується ПРИКЛАДІВ у вузлі (ранжування міток для лівої/правої дитини), не структури над мітками. Вторинне прочитання R=1 («prediction costs … logarithmic», §3.3, p. 5) відхилено з тієї ж причини, що для MLRF: нема окремого класифікатора міток, кандидатів для якого структура звужує.
- **W=none** — жодного зважування частот/схильностей; nDCG@L у вузлі — ранжувальна, не хвостова, ціль; PSP та PfastreXML (2016) з'являться пізніше.
- **M=text** — bag-of-words TF-IDF (Ads: розширення запитів Bing, §5, p. 8), WikiLSHTC, RCV1-X, BibTeX, Delicious; MediaMill — відео-ознаки (D=120), але метод модально-агностичний; головні експерименти текстові.

## 4. Датасети й масштаб
| Колекція | L | N (train) | D | N (test) | Avg lbl/pt | Avg pt/lbl | Джерело |
|---|---|---|---|---|---|---|---|
| BibTeX | 159 | 4 880 | 1 836 | 2 515 | 2.40 | 111.71 | Table 1, p. 7 |
| Delicious | 983 | 12 920 | 500 | 3 185 | 19.02 | 311.61 | Table 1, p. 7 |
| MediaMill | 101 | 30 993 | 120 | 12 914 | 4.38 | 1 902.16 | Table 1, p. 7 |
| RCV1-X | 2 456 | 781 265 | 47 236 | 23 149 | 4.61 | 1 510.13 | Table 1, p. 7 |
| WikiLSHTC | 325 056 | 1 892 600 | 1 617 899 | 472 835 | 3.26 | 23.74 | Table 1, p. 7 |
| Ads-430K (приватний) | 434 594 | 1 118 084 | 87 890 | 502 926 | 2.10 | 7.86 | Table 1, p. 7 |
| Ads-1M (приватний) | 1 082 898 | 3 917 928 | 164 592 | 1 563 137 | 1.96 | 7.07 | Table 1, p. 7 |
**max_L:** 1 082 898 (Table 1, p. 7, Ads-1M; L_unit: плоскі мітки). Найбільша публічна — WikiLSHTC 325 056 (N_train 1 892 600 — відрізняється від пізніших 1 778 351 у Parabel; інший спліт).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, FastXML (LPSR-NB: 27.91 / 16.04 / 11.57) | 49.78 / 33.06 / 24.40 | WikiLSHTC | Table 3a, p. 7 |
| Train time (h) / test time (min), FastXML vs LPSR-NB | 9.14 / 5.10 vs 1.59 / 3.52 | WikiLSHTC | Table 3a, p. 7 |
| P@1 / P@5, FastXML (LPSR-NB: 19.69 / 9.70) | 27.24 / 11.91 | Ads-430K | Table 3b, p. 7 |
| Train time (h), FastXML / LPSR-NB | 1.81 / 0.84 | Ads-430K | Table 3b, p. 7 |
| P@1 / P@3 / P@5, FastXML (LPSR-NB: 17.08 / 11.38 / 8.83) | 23.45 / 14.21 / 10.41 | Ads-1M | Table 3c, p. 7 |
| Train (h) / test (min), FastXML vs LPSR-NB | 8.09 / 6.26 vs 3.78 / 19.32 | Ads-1M | Table 3c, p. 7 |
| P@1 / P@5, FastXML vs MLRF vs LPSR vs 1-vs-All | 69.65 / 59.36 vs 67.86 / 57.59 vs 65.55 / 53.99 vs 65.42 / 53.72 | Delicious | Table 2b, p. 7 |
| P@1, FastXML vs MLRF vs LPSR vs 1-vs-All | 91.23 vs 87.66 vs 90.04 vs 90.18 | RCV1-X | Table 2d, p. 7 |
| P@1, FastXML vs MLRF vs 1-vs-All | 87.35 vs 86.83 vs 82.31 | MediaMill | Table 2c, p. 7 |
| Train time, 16 ядер (прискорення) | 1.27 h (13.22×) / 0.19 h / 1.02 h (12.10×) | WikiLSHTC / Ads-430K / Ads-1M | Table 4, p. 7 |
| Баланс дерева (1 = ідеальний) / сер. міток на листок | 1.01 / 13.36; 1.00 / 11.03 | WikiLSHTC; Ads-1M | Table 6, p. 8 |
| Абляція: nDCG@L → nDCG@5 (P@1) | 63.26 → 51.75; 69.65 → 64.96 | BibTeX; Delicious | Table 7, p. 8 |
| Гіперпараметри | T=50, MaxLeaf=10, k=20, Cδ=Cr=1, 1 ітерація | усі | §5, p. 9 |
| Обладнання | 1 ядро Core 2 Duo 3.3 GHz, 8 GB RAM | усі | §5, p. 9 |

## 6. Що бере огляд
- §5 (еволюція): друге покоління instance-partition дерев — MLRF (Gini, одноознакові пороги, кластер) → FastXML (nDCG, лінійні сепаратори, один десктоп). Table 7 показує, що обидві заміни необхідні: MLRF-nDCG значно гірший за FastXML (§5, p. 9). Наступники: PfastreXML (2016, propensity-nDCG), потім поворот до дерев над МІТКАМИ (PLT 2016, Parabel 2018).
- §7.3 / T6: ⟨none, none, 0, none, text⟩, hybrid=false, partition_pipeline=false. Контрастний рядок до Parabel: та сама сім'я «дерева», але без структури над мітками (звідси й конвенція instance-partition=P none).
- §7.8 / T7: train — на вузол O(n D̂) на прохід (w, newGLMNET) + O(n log L) (δ) + O(n log L + L̂ log L̂) (r±) (§4, pp. 5–6); повне навчання — T дерев × глибина ≈ log N рівнів × n=N на рівень, формула не зведена авторами; емпірично 8–9 h на 1 M міток на одному ядрі (§5, p. 9); inference — O(T D H + T L̂ + L̂ log L̂) → O(T D log L) для збалансованих дерев (§3.3, p. 5); memory — не подано формули (модель = T дерев із щільними? w: у тексті l1-регуляризація дає розріджені w).
- §11 / T10: перше використання WikiLSHTC-325K як плоского XMC-бенчмарка (N_train 1 892 600 тут vs 1 778 351 у пізніших роботах — інший спліт); Ads-430K/1M приватні; глибина ієрархії — н/д (LSHTC-ієрархія не використана); частка рідкісних — не друкується (лише avg pts/label 7.07–23.74).
- §12 / T12: P@k як стандарт через «positive label sparsity» (§5, p. 9, eq. 16); nDCG — лише як ЦІЛЬ навчання, не метрика звіту.
- §8.5 / T9: НЕ схема розбиття міток — у T9 як «instance-partition» контраст-рядок (диз'юнктність ПРИКЛАДІВ, мітки перекриваються; балансу неявний, Table 6).

## 7. Цитати ≤15 слів
- «FastXML learns a hierarchy, not over the label space» (§3.1, p. 3)
- «rather over the feature space» (§3.1, p. 3)
- «such a hierarchy is unavailable in many applications» (§1, p. 1)
- «directly optimizing an nDCG based ranking loss function» (Abstract, p. 1)
- «the union of the labels of all training points present in that region» (§3.1, p. 3)
- «the overall cost of prediction becomes O(T D log L)» (§3.3, p. 5)
- «a balancing term does not need to be added» (§3.3, p. 5)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу (xmc-classic): P=disjoint, G=learned, R=1 — трактує дерево як розбиття міток. Текст (§3.1, p. 3) прямо каже: ієрархія над ОЗНАКАМИ, мітки в листках — union. За пакетною конвенцією instance-partition → P=none, G=none, R=0 (index-роль дерева — вторинна, у justification).
- max_L: індекс — null («more than a million»); текст — 1 082 898 (Table 1, p. 7). Індексна примітка «>1e6 qualitatively» узгоджується.
- Ads-1M «N=3.91M» у підписах Table 3/7 округлені; точні — Table 1.
- Порівняння на великих колекціях — лише з LPSR-NB (Naïve Bayes замість 1-vs-All), бо MLRF/1-vs-All «infeasible without using a large cluster» (§5, p. 9) — асиметричний бейзлайн.
- Вбудовувальні методи виключені з порівняння з мотивацією «none of these have been shown to consistently outperform the 1-vs-All» (§5, p. 9) — теза, яку SLEEC (2015) оскаржить.
- Код: «The FastXML code is publically available» (§6, p. 9) → code_available=true.
