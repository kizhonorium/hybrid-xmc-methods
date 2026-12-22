# wydmuch2018extremetext — PLT як no-regret узагальнення hierarchical softmax; extremeText (XT)

**Бібл.:** Wydmuch M., Jasinska K., Kuznetsov M., Busa-Fekete R., Dembczyński K. A no-regret generalization of hierarchical softmax to extreme multi-label classification. NeurIPS 2018, pp. 6358–6368. arXiv: 1810.11671 · статус: verified (DBLP conf/nips/WydmuchJKBD18 + arXiv)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–9, Табл. 1, Рис. 1; Додаток E.3 Табл. 4; Додатки A–D, E.1–E.2 — лише за посиланнями в тексті)

## 1. Проблема, яку розв'язує
Hierarchical softmax (HSM) переноситься на мультиміткові задачі через евристику pick-one-label (fastText, LearnedTree): з прикладу випадково береться одна мітка (§1, p. 1). Автори доводять, що ця редукція змінює маргінальні ймовірності й «is in general inconsistent for precision@k» — приклад із η=(0.6,0.5,0.4) дає регрет 0.2 для precision@1 (§5, p. 5). Потрібне узагальнення HSM із нульовим регретом для оцінки маргіналів і precision@k.

## 2. Метод
Імовірнісні дерева міток (PLT, Jasinska et al. 2016): код мітки розширюється нулем z₀ («чи є хоч одна релевантна мітка»), η_j(x) = ∏ P(z_i | z^{i−1}, x) (eq. 4, §6, p. 6); бінарні класифікатори стоять у всіх вузлах, включно з листками, і навчаються незалежно на відфільтрованому розподілі. Theorem 1: |η_j − η̂_j| обмежено сумою регретів вузлових класифікаторів уздовж шляху (strongly proper composite loss, p. 6); Theorem 2: regret_{p@k} ≤ 2 max_l |η_l − η̂_l| (p. 6) — разом дають no-regret для precision@k; у мультикласовому випадку PLT збігається з HSM. Реалізація XT надбудована над fastText: онлайн-навчання логістичних вузлових класифікаторів зі ЩІЛЬНИМ представленням (TF-IDF-зважені вектори ознак розміру 500, L2-регуляризація, константний класифікатор у вузлах без негативів) (§7, p. 7). Структура дерева: «simple top-down hierarchical clustering» — профіль мітки = середнє векторів прикладів мітки, balanced k-means на 2+ кластери «with approximately the same size», рекурсивно до розміру < ~100; листкові батьки мають вищу арність, дерево збалансоване з логарифмічною глибиною (§7, p. 7). Гібридизовано: дерево міток + навчане щільне вбудовування входу (PLT як вихідний шар нейромережі).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated |
- **P=disjoint** — рекурсивний balanced k-means ділить мітки на кластери приблизно однакового розміру до листків; кожна мітка в одному листку (§7, p. 7).
- **G=learned** — кластеризація профілів міток (як у Parabel); альтернативи, з якими порівняно, — повне дерево за частотою (Jasinska 2016) і Huffman-дерево (fastText) — теж навчені з даних (частот), не задані ззовні (§7, p. 7; Табл. 4).
- **R=2** — дерево задає факторизацію η_j(x) і навчальні цілі всіх вузлових класифікаторів (eq. 4–5); гарантії Theorem 1–2 «holds regardless of the tree structure» (§7, p. 7). Побічно — індекс швидкості (beam/uniform-cost search, §4, p. 4).
- **W=none** — жодного механізму хвоста; PSP не звітується.
- **M=text** — Wiki-30K, Delicious-200K, WikiLSHTC, Wiki-500K, Amazon-670K, текстові версії від Liu et al. 2017 (§8, p. 8).

## 4. Датасети й масштаб
| Колекція | L (m) | N train / test | Джерело |
|---|---|---|---|
| Wiki-30K | 30 938 | 14 146 / 6 616 | Table 1, p. 9 |
| Delicious-200K | 205 443 | 196 606 / 100 095 | Table 1, p. 9 |
| WikiLSHTC | 325 056 | 1 778 351 / 587 084 | Table 1, p. 9 |
| Wiki-500K | 501 070 | 1 813 391 / 783 743 | Table 1, p. 9 |
| Amazon-670K | 670 091 | 490 449 / 153 025 | Table 1, p. 9 |
| EURLex, AmazonCat-13K (лише абляція) | — | — | Table 4, Appendix E.3 |
**max_L:** 670 091 (Table 1, p. 9; Amazon-670K).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5, XT (FT 80.78 / 36.79; Parabel 83.77 / 62.44; DiSMEC 85.20 / 65.90) | 85.23 / 63.39 | Wiki-30K | Table 1, p. 9 |
| P@1 / P@5, XT (Parabel 43.32 / 35.83; DiSMEC 44.71 / 34.7) | 47.85 / 39.13 | Delicious-200K | Table 1, p. 9 |
| P@1 / P@5, XT (FT 41.13 / 17.44; LT 50.15 / 23.59; Parabel 61.53 / 29.25; DiSMEC 64.94 / 31.5) | 58.73 / 29.26 | WikiLSHTC | Table 1, p. 9 |
| P@1 / P@5, XT (Parabel 66.12 / 36.45; DiSMEC 70.20 / 39.70; XML-CNN 59.85 / 29.81) | 64.48 / 35.46 | Wiki-500K | Table 1, p. 9 |
| P@1 / P@5, XT (FT 25.47 / 18.61; Parabel 41.59 / 33.85; DiSMEC 45.37 / 36.96; XML-CNN 35.39 / 32.64) | 39.90 / 32.04 | Amazon-670K | Table 1, p. 9 |
| T_train XT / Parabel / DiSMEC | 241 m / 8 m / 373 h | Amazon-670K | Table 1, p. 9 |
| T_test/point XT / Parabel (offline) / DiSMEC | 1.72 ms / 0.68 ms / 23 m | Amazon-670K | Table 1, p. 9 |
| Model size XT / Parabel / DiSMEC / FT | 1.5 G / 0.7 G / 3.8 G / 3.2 G | Amazon-670K | Table 1, p. 9 |
| Абляція P@1: Huffman+L2+TF-IDF vs Clus.+L2+TF-IDF | 42.83 vs 58.73 | WikiLSHTC-325K | Table 4, App. E.3 |
| Абляція P@1: Huffman+L2+TF-IDF vs Clus.+L2+TF-IDF | 49.80 vs 64.48 | Wiki-500K | Table 4, App. E.3 |
| Абляція P@1: Huffman+L2+TF-IDF vs Clus.+L2+TF-IDF | 32.11 vs 39.90 | Amazon-670K | Table 4, App. E.3 |
| Абляція P@1: Huffman+L2+TF-IDF vs Clus.+L2+TF-IDF | 47.85 vs 47.31 (Huffman краще) | Delicious-200K | Table 4, App. E.3 |
| Абляція P@1: Clus. без L2/TF-IDF vs Huffman+L2+TF-IDF | 34.39 vs 42.83 | WikiLSHTC-325K | Table 4, App. E.3 |

## 6. Що бере огляд
- §3 (постановка, 3.4 втрати): формальна база — регрет для precision@k (eq., §3, p. 3), Theorem 1–2 як гарантія консистентності PLT; неконсистентність pick-one-label (Proposition, §5, p. 5).
- §5 (еволюція): 2018 — PLT стає теоретично обґрунтованим ядром деревного покоління; XT = перший гібрид «PLT + щільне вбудовування fastText».
- §6 / §7.3 / T6: ⟨disjoint, learned, 2, none, text⟩; hybrid=true (tree + embedding); partition_pipeline=true. Екземпляр R=2 (override індексу).
- §8.3 / §8.5 / T9: диз'юнктність — так; джерело подібності — профілі міток (середнє векторів прикладів; як Parabel) АБО частоти (Huffman/повне дерево — без подібності); задана таксономія — ні; баланс — «approximately the same size»; арність змінна (k у внутрішніх, більша в батьків листків), розмір листка ~100; m=1; вартість побудови — не аналізовано; хвіст — не оцінювано; Табл. 4 показує, що кластеризація дає +16 п.п. P@1 на WikiLSHTC проти Huffman, але на Delicious-200K Huffman не гірший — вибір джерела структури залежить від колекції.
- §7.8 / T7: складність формально не дана; збалансоване дерево ⇒ глибина O(log L) (§7, p. 7); вузлові класифікатори навчаються ізольовано (паралелізм); модель XT 1.5–5.5 GB.
- §12 / T12: P@k і регрет для P@k як цільова величина; T_train/T_test/model size як табличні критерії (Table 1).
- §11 / T10: 5 колекцій + текстові версії (Liu et al. 2017) для XML-CNN/FT.

## 7. Цитати ≤15 слів
- «PLTs are a no-regret multi-label generalization of HSM when precision@k is used» (Abstract, p. 1)
- «the heuristic is in general inconsistent for precision@k» (§5, p. 5)
- «The vanishing regret for probability estimates and precision@k holds regardless of the tree structure» (§7, p. 7)
- «its depth is logarithmic in terms of the number of labels» (§7, p. 7)
- «top-down clustering alone gets worse results than Huffman trees with TF-IDF-based weighting and L2 regularization» (Appendix E.3)

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок: xmc-classic R=2 vs xmc-tree-hybrid R=1; overrides.json фіксує «екземпляр R=2». Розв'язано текстом: дерево визначає цілі вузлових класифікаторів і факторизацію (eq. 4), гарантії — від регретів вузлів; R=1 — лише другорядна роль на виводі.
- max_L в індексі null → 670 091 (Table 1, p. 9).
- Parabel (1 дерево) у Табл. 1 сильніший за XT на WikiLSHTC/Wiki-500K/Amazon-670K за P@1, але XT кращий на Wiki-30K/Delicious і має онлайн-навчання й щільну модель; часи Parabel — офлайн-передбачення (виноска ∗).
- Автори відносять Parabel до «PLT-like batch» моделей (§2, p. 2; §8, p. 8) — підтверджує спільну родину для кодування R.
- Huffman-дерево «no longer optimal even in terms of computational cost» для мультиміткового випадку (Appendix C, за §7, p. 7).
- Код: https://github.com/mwydmuch/extremeText (виноска 3, p. 7) → code_available=true.
