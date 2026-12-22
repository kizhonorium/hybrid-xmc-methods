# khandagale2020bonsai — Bonsai: різноманітні й мілкі дерева міток (K-means без обмеження балансу в узагальненому просторі представлень міток)

**Бібл.:** Khandagale S., Xiao H., Babbar R. Bonsai: diverse and shallow trees for extreme multi-label classification. Machine Learning 109(11):2099–2119, 2020 (arXiv:1904.08249v2, 2019). DOI: 10.1007/s10994-020-05888-2 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v2: анотація, §1–5, Табл. 1–3, Alg. 1; Рис. 4–6 — лише підписи й текстові коментарі)

## 1. Проблема, яку розв'язує
Деревні XMC-методи страждають від «error propagation in the tree cascade» і особливо погано працюють на хвостових мітках (§1.1, p. 2). У Parabel це наслідок двох жорстких обмежень розбиття: (i) рівно два нащадки у вузлі, (ii) рівні за розміром частини — «the tail labels get subsumed by the head labels» (§1.1, p. 2). Формально: при K=2 на Amazon-3M дерево має глибину 16, і навіть за ймовірності 0.95 у кожному вузлі Pr(y_ℓ=1|x) = 0.95¹⁶ ≈ 0.46 (§2.4, p. 7). Понад половина міток WikiLSHTC-325K мають < 5 навчальних прикладів (Fig. 1, p. 2).

## 2. Метод
Два компоненти (§2, p. 4). (i) **Узагальнене представлення міток** у трьох просторах: вхідний V_i — нормована сума векторів ознак позитивних прикладів мітки (як у Parabel); вихідний V_o — вектор ко-зустрічності мітки з усіма іншими мітками (η = L); спільний V_j — конкатенація довжини D+L (§2.1, pp. 3–5). (ii) **Мілкі дерева**: множина міток S «iteratively partition[ed] … into disjoint subsets» K-means (алгоритм Ллойда) з косинусною відстанню d(v_ℓ,c_k)=1−v_ℓᵀc_k, eq. 2.5, БЕЗ обмеження балансу ‖|S_k|−|S_k'|‖ ≤ 1 і з великим K (≥100, типово K=100), поки глибина не перевищить d_max або |S_k| ≤ K (§2.2, p. 5). У кожному вузлі — K-way лінійний one-vs-all (як у DiSMEC) на прикладах, що мають хоч одну мітку вузла: у нелистках — «яким дітям іти», у листках — самі мітки (§2.3, p. 6; Alg. 1, p. 7). Вивід — обхід згори вниз з відсіканням, ймовірність мітки = добуток по шляху (eq. 2.7, p. 7). Три реалізації: Bonsai-i / -o / -io (§3.2, p. 8). Гібридизації в сенсі рубрики немає (дерево + лінійні OvA).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=disjoint** — «iteratively partition S into disjoint subsets» (§2.2, p. 5); одне дерево, без ансамблю → кожна мітка рівно в одному листку.
- **G=learned** — K-means над представленнями, обчисленими з X та Y навчальних даних (§2.1); Wikipedia/Amazon/EURLex — жодна зовнішня таксономія не використовується й не згадується.
- **R=2** — вузлові класифікатори навчаються передбачати дітей (мета-мітки) на відфільтрованих даних T_k, вивід — ланцюгове правило по шляху (eq. 2.7): top-down жорстке обмеження того самого класу, що Parabel/PLT; побічно — індекс швидкості (R=1). Підказки індексу — R=1, див. §8.
- **W=none** — жодного зважування: приріст на хвості структурний (мілкі незбалансовані дерева); PSP/coverage — лише метрики оцінювання (§4.2–4.3, p. 9).
- **M=text** — Wikipedia, Amazon, EURLex (Table 1, p. 8).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| EURLex-4K | 3 993 | 15 539 | Table 1, p. 8 |
| Wikipedia-31K | 30 938 | 14 146 | Table 1, p. 8 |
| WikiLSHTC-325K | 325 056 | 1 778 351 | Table 1, p. 8 |
| Wikipedia-500K | 501 070 | 1 813 391 | Table 1, p. 8 |
| Amazon-670K | 670 091 | 490 499 (sic; у Parabel Table 1 — 490 449) | Table 1, p. 8 |
| Amazon-3M | 2 812 281 | 1 717 899 | Table 1, p. 8 |
**max_L:** 2 812 281 (Table 1, p. 8; Amazon-3M; в анотації — «3 million labels»).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5, Bonsai-i (Parabel 82.2 / 57.5; DiSMEC 82.4 / 57.7) | 83.0 / 58.4 | EURLex-4K | Table 2, p. 10 |
| P@1 / P@5, Bonsai-i (Parabel 65.0 / 32.0; DiSMEC 64.4 / 31.5) | 66.6 / 33.0 | WikiLSHTC-325K | Table 2, p. 10 |
| P@1 / P@5, Bonsai-i (Parabel 68.7 / 38.6; DiSMEC 70.2 / 39.7) | 69.2 / 38.8 | Wikipedia-500K | Table 2, p. 10 |
| P@1 / P@5, Bonsai-io (Parabel 44.9 / 36.0; DiSMEC 44.7 / 36.1) | 45.7 / 36.9 | Amazon-670K | Table 2, p. 10 |
| P@1 / P@5, Bonsai-io (Parabel 47.5 / 42.5; DiSMEC 47.8 / 42.8) | 48.5 / 43.5 | Amazon-3M | Table 2, p. 10 |
| Відносний приріст prec_wt@5 (PSP@5) над Parabel | ≈ +6.7 % | WikiLSHTC-325K | §4.2, p. 9 (значення лише на Fig. 4) |
| PSP: DiSMEC/ProXML «still remain the best on this metric» | — | усі | Fig. 4 caption, p. 10 |
| Coverage@5, Bonsai vs Parabel | 46.37 vs 43.18 | WikiLSHTC-325K | Table 3, p. 11 |
| Coverage@5, Bonsai vs Parabel | 23.36 vs 21.81 | Amazon-3M | Table 3, p. 11 |
| Час навчання Bonsai vs Parabel (3 ядра) | ≈3 год vs 1 год (2–3×) | WikiLSHTC-325K | §4.5, p. 12 |
| Час навчання vs one-vs-rest | ≈200× швидше | Amazon-3M | Abstract, p. 1 |
| Глибина дерева при K=100 | 1 (EURLex, Wiki-31K) / 2 (WikiLSHTC, Wiki-500K) | — | §3.2, p. 8 |
| Ефект глибини | точність спадає зі зростанням глибини (10 прогонів) | EURLex / Wiki-31K / WikiLSHTC | §4.4 + Fig. 5, p. 11 |

## 6. Що бере огляд
- §5 (еволюція): прямий наступник Parabel (2019/2020) — знімає обмеження балансу й бінарності; показує, що глибина/баланс розбиття є регулятором хвоста.
- §7.3 / T6: ⟨disjoint, learned, 2, none, text⟩; hybrid=false; partition_pipeline=true.
- §8.3 / §8.5 / T9: диз'юнктність — так; джерело подібності — ТРИ варіанти (ознаки входу як у Parabel / ко-зустрічність міток як у HOMER / конкатенація), косинус; задана таксономія — ні; критерій балансу — ВІДСУТНІЙ навмисно («by not enforcing the balanced-ness constraint», §2.2, p. 5), K-way (K=100) Lloyd K-means, зупинка за d_max або |S_k| ≤ K; m=1; вартість побудови — 2–3× часу Parabel (§4.5), перебудова повна; вплив на хвіст — явно заявлений і виміряний: хвостові мітки можуть утворювати власні малі кластери, мілкість зменшує накопичення помилок, +6.7 % PSP@5 і +3.2 п.п. C@5 на WikiLSHTC (§4.2–4.3, Table 3), але лінійні OvA (DiSMEC/ProXML) на PSP усе ще кращі (Fig. 4).
- §7.8 / T7: формальної складності немає; вивід «does not come with logarithmic dependence on the number of labels» (§4.5, p. 12) — вартість ∝ K·D̂ на відвіданий вузол при глибині ≤ 2; ≈200× швидше за OvR на Amazon-3M.
- §9 (хвіст): степеневий закон N_r = N_1 r^{−β} (eq. 1.1, p. 1); «only ∼150,000 out of 325,000 labels have more than 5 training instances» (§1, p. 1) — цифра для T10/§3.3.
- §11 / T10, §13 (T13 звіряння): N_train Amazon-670K = 490 499 (Table 1, p. 8) проти 490 449 у Parabel/репозиторії — ймовірна друкарська помилка.
- §12 / T12: P@k, prec_wt@k / nDCG_wt@k (PSP), Coverage@k = |P|/|L| (§4.3, p. 9).

## 7. Цитати ≤15 слів
- «the constraint-free multi-way partitions learnt iteratively in these spaces lead to shallow trees» (Abstract, p. 1)
- «the tail labels get subsumed by the head labels» (§1.1, p. 2)
- «iteratively partition S into disjoint subsets» (§2.2, p. 5)
- «by not enforcing the balanced-ness constraint» (§2.2, p. 5)
- «Bonsai does not come with logarithmic dependence on the number of labels» (§4.5, p. 12)

## 8. Розбіжності, застереження, зв'язки
- Усі підказки індексу дають R=1; кодую R=2 (як Parabel/HOMER у цьому пакеті): вузлові класифікатори мають мета-мітки за цілі, вивід — добуток по шляху (eq. 2.7); індексна роль — другорядна. Для кодувального проходу: існуючі картки PECOS/AttentionXML стоять на R=1, Liu 2021 — на R=2; потрібна єдина конвенція для «мета-мітка як навчальна ціль».
- max_L: індекс 3 000 000 (анотація) → текст 2 812 281 (Table 1, p. 8).
- Індекс axes=hybrid; за рубрикою hybrid=false (дерево + лінійні OvA).
- Bonsai-o (ко-зустрічність) ≈ представлення HOMER, яке Parabel (Table 3) вважає гіршим; тут Bonsai-o конкурентний, а Bonsai-io найкращий на Amazon — тобто цінність простору подібності залежить від колекції (ALpP 36.1 на Amazon-3M).
- Parabel-o (представлення Bonsai-o всередині Parabel) програє Bonsai-o (Fig. 6, p. 12) — мілкість, а не представлення, дає основний приріст.
- Числа PSP подано лише графіком (Fig. 4); у тексті — лише відносні +6.7 % на WikiLSHTC.
- Код: https://github.com/xmc-aalto/bonsai (Abstract) → code_available=true.
