# wydmuch2021propensity — PS-PLT: Propensity-scored Probabilistic Label Trees (A*-пошук по дереву міток за зворотною схильністю)

**Бібл.:** Wydmuch M., Jasinska-Kobus K., Babbar R., Dembczyński K. Propensity-scored Probabilistic Label Trees. SIGIR 2021 (short paper), pp. 2252–2256; розширена версія arXiv:2110.10803. DOI: 10.1145/3404835.3463084 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–6, Табл. 1–2, Alg. 1; Додатки A–C: Табл. 3, Alg. 2, коментар до Табл. 4)

## 1. Проблема, яку розв'язує
У XMLC розподіл міток «highly imbalanced, consisting mostly of very rare tail labels», а релевантні мітки часто відсутні в даних (Abstract, p. 1). Модель схильностей (Jain et al. 2016): спостережена мітка ỹ_j з'являється з імовірністю p_j = P(ỹ_j=1 | y_j=1), незалежно від x (§2.2, p. 2); Байєс-оптимальне передбачення для propensity-scored precision@k — top-k міток за q_j η_j(x), де q_j = 1/p_j — зворотна схильність (§3, p. 2). Для PLT, що дають лише оцінки η̂_j через дерево, потрібна процедура виводу, яка ТОЧНО знаходить top-k за q_j η̂_j без перебору всіх міток.

## 2. Метод
PLT факторизує η_j(x) = ∏_{v∈Path(l_j)} η(x,v) по дереву T (eq. 6–8, §4.1, pp. 2–3). Замість uniform-cost search за η̂ вводиться вартість f(l_j,x) = log q_max − log q_j − Σ_{v∈Path(l_j)} log η̂(x,v) (eq. 10, §4.2, p. 3) і A*-пошук з оцінкою f̂(v,x) = g(v,x) + h(v,x): g — вартість шляху від кореня, h — евристика, що вважає ймовірності в піддереві рівними 1 і зводиться до найбільшої зворотної схильності в піддереві (§4.2, p. 3). Евристика допустима (h ≤ h*) і консистентна (монотонна), тож A* «finds an optimal solution» (top-k за q_j η̂_j) і є «optimally efficient» — жоден алгоритм із тією ж евристикою не розкриває менше вузлів (§4.2, p. 3; Alg. 1, pp. 3–4). Схильності оцінюються емпірично за Jain et al.: p_j = 1/(1 + C e^{−A log(N_j+B)}) з A,B на колекцію (eq. 14, §5, p. 4). Дерева: ансамбль 3 дерев, ієрархічний 2-means із кластерами розміру 100 «popularized by Parabel», вузлові класифікатори LIBLINEAR (logistic / squared hinge) у модифікованому napkinXC (§5, p. 4; App. C, p. 6). Варіант із beam search (b=10) — логарифмічний час, але без гарантії (App. B, p. 6). Навчання НЕ змінюється: «does not require any retraining of underlining classifiers if the propensities change» (§6, p. 5). Гібридизації в сенсі рубрики немає (дерево + лінійні вузлові класифікатори).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | propensity | text | stated (P, G, W, M) / inferred (R) |
- **P=disjoint** — дерева ієрархічного 2-means, кластери розміру 100 (§5, p. 4); мітка в одному листку кожного дерева; ансамбль із 3 дерев дає лише між-деревне перекриття.
- **G=learned** — структура Parabel-типу, навчена з даних; жодної зовнішньої таксономії.
- **R=2** — під час навчання дерево є PLT (вузлові класифікатори = факторизація η_j, eq. 6–8) — жорстке структурне обмеження класу PLT; на виводі те саме дерево — точний пошуковий індекс A* (R=1 як другорядна роль). Підказки індексу давали R=1 — див. §8.
- **W=propensity** — зворотна схильність q_j входить у функцію вартості пошуку (eq. 10); ціль — psp@k; це чисто інференційний механізм хвоста (Bayes plug-in), без зміни навчання.
- **M=text** — EurLex-4K, AmazonCat-13K, Wiki10-31K, WikiLSHTC-325K, WikipediaLarge-500K, Amazon-670K (Table 3, p. 6).

## 4. Датасети й масштаб
| Колекція | L (dim Y) | N train / test | A, B | Джерело |
|---|---|---|---|---|
| EurLex-4K | 3 993 | 15 539 / 3 809 | 0.55, 1.5 | Table 3, p. 6 |
| AmazonCat-13K | 13 330 | 1 186 239 / 306 782 | 0.55, 1.5 | Table 3, p. 6 |
| Wiki10-31K | 30 938 | 14 146 / 6 616 | 0.55, 1.5 | Table 3, p. 6 |
| WikiLSHTC-325K | 325 056 | 1 778 351 / 587 084 | 0.5, 0.4 | Table 3, p. 6 |
| WikipediaLarge-500K | 501 070 | 1 813 391 / 783 743 | 0.5, 0.4 | Table 3, p. 6 |
| Amazon-670K | 670 091 | 490 449 / 153 025 | 0.6, 2.6 | Table 3, p. 6 |
**max_L:** 670 091 (Table 3, p. 6; Amazon-670K).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| psp@1 / psp@5, PS-PLT vs PLT (Parabel 26.76 / 37.36; PW-DiSMEC 37.12 / 43.57; ProXML 34.80 / 41.00) | 32.84 / 39.20 vs 26.00 / 35.62 | WikiLSHTC-325K | Table 1, p. 4 |
| p@1, PS-PLT vs PLT (Parabel 65.04) | 64.57 vs 63.87 | WikiLSHTC-325K | Table 1, p. 4 |
| psp@1 / psp@5, PS-PLT vs PLT (Parabel 28.80 / 34.60; PW-DiSMEC 30.32 / 33.52; ProXML 33.10 / 39.40) | 34.12 / 38.14 vs 26.28 / 34.15 | WikipediaLarge-500K | Table 1, p. 4 |
| p@1, PS-PLT vs PLT | 67.53 vs 67.50 | WikipediaLarge-500K | Table 1, p. 4 |
| psp@1 / psp@5, PS-PLT vs PLT (Parabel 25.43 / 32.85; PW-DiSMEC 31.24 / 35.51) | 31.14 / 35.60 vs 26.31 / 33.83 | Amazon-670K | Table 1, p. 4 |
| p@1, PS-PLT vs PLT | 43.71 vs 45.01 | Amazon-670K | Table 1, p. 4 |
| psp@1, PS-PLT vs PLT vs PW-DiSMEC | 44.73 vs 36.00 vs 43.48 | EurLex-4K | Table 1, p. 4 |
| psp@1 / p@1, PS-PLT vs PLT | 21.83 / 74.12 vs 12.77 / 85.54 | Wiki10-31K | Table 1, p. 4 |
| psp@1, PS-PLT vs PLT vs PW-DiSMEC | 66.81 vs 50.02 vs 64.95 | AmazonCat-13K | Table 1, p. 4 |
| t_test/N_test [ms], PS-PLT vs PLT vs PfastreXML vs PW-DiSMEC | 12.40 vs 4.96 vs 4.10 vs ≈82 | WikiLSHTC-325K | Table 2, p. 4 |
| t_test/N_test [ms], PS-PLT vs PLT | 60.01 vs 26.40 | WikipediaLarge-500K | Table 2, p. 4 |
| t_train [h] (спільне для PLT/PS-PLT) vs PW-DiSMEC vs ProXML | 9.21 vs ≈1437 vs ≈151760 | WikiLSHTC-325K | Table 2, p. 4 |
| Найкращий сублінійний метод за psp@{1,3,5} | PS-PLT на 5 з 6 колекцій | усі | §5, p. 4 |

## 6. Що бере огляд
- §7.3 / §8 / T6: ⟨disjoint, learned, 2, propensity, text⟩ — рідкісний випадок, коли механізм хвоста ПОЄДНАНО зі структурою міток; hybrid=false за рубрикою; partition_pipeline=true.
- §9 (хвіст) / §12.2: точний Bayes plug-in для psp@k над деревом: q_j входить у вартість пошуку, а не у втрату; приріст psp@1 +5…+9 п.п. над PLT при зміні p@1 у межах ±1.5 п.п. на великих колекціях (Table 1); на малих (Wiki10-31K) p@1 падає на 11 п.п. — ціна хвостової оптимізації.
- §8.3 / §8.5 / T9: диз'юнктність — так; джерело подібності — ієрархічний 2-means (Parabel), кластери 100, 3 дерева; задана таксономія — ні; баланс — 2-means (збалансований за Parabel); m=1 (3 на рівні ансамблю); вартість побудови не обговорюється; перебудова не потрібна при зміні схильностей (§6, p. 5); хвіст — на рівні виводу, гарантовано точний.
- §7.8 / T7: A* — точний, «optimally efficient» для даної евристики, без явної оцінки складності; емпірично ≈2.5× повільніший вивід за PLT (Table 2); beam (b=10) — логарифмічний час без гарантії (App. B).
- §12 / T12: psp@k і p@k поряд; параметри A,B схильностей на колекцію (Table 3) — потрібні T12 для протоколу; ProXML/PW-DiSMEC — лінійні верхні орієнтири.
- §11 / T10: 6 колекцій репозиторію зі статистикою (Table 3, p. 6).

## 7. Цитати ≤15 слів
- «an inference procedure, based on the A*-search algorithm, that efficiently finds the optimal solution» (Abstract, p. 1)
- «assuming that all probabilities and propensities are known» (Abstract, p. 1)
- «PS-PLTs is the best sub-linear method» (§5, p. 4)
- «does not require any retraining of underlining classifiers if the propensities change» (§6, p. 5)
- «may suffer regret for precision@k [28], but it guarantees logarithmic time» (App. B, p. 6, про beam search)

## 8. Розбіжності, застереження, зв'язки
- Підказки індексу (longtail, xmc-tree-hybrid): R=1 з описом «роль у навчанні R=1, роль у виводі істотна». Кодую R=2, бо дерево під час навчання є PLT (той самий екземпляр R=2, що й extremeText за overrides.json), а на виводі — точний індекс; альтернативне прочитання R=1 залишаю для кодувального проходу разом із Parabel/Bonsai/HOMER цього пакета.
- max_L в індексі null → 670 091 (Table 3, p. 6).
- Індекс axes=hybrid; за рубрикою hybrid=false (дерево + LIBLINEAR).
- Автори перелічують Parabel, Bonsai, napkinXC, extremeText, AttentionXML, PECOS як PLT-моделі, до яких застосовна процедура (§6, p. 5) — підтримує єдине кодування родини.
- Гарантія оптимальності A* — за умови ІСТИННИХ η і p; на бенчмарках схильності — емпірична модель Jain et al. (eq. 14), тож «оптимальність» стосується лише plug-in-оцінок.
- Часи ProXML/PW-DiSMEC у Table 2 «approximated … using a subset of labels» (§5, p. 5).
- Код: репозиторій із кодом і скриптами (виноска 2, p. 4; модифікований napkinXC) → code_available=true.
