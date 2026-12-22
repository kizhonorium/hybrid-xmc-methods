# neves2025ihomer — iHOMER: онлайн ієрархічне розбиття простору міток у мультиміткових потоках

**Бібл.:** Neves L., Lourenço A., Cano A., Marreiros G. Online Hierarchical Partitioning of the Output Space in Extreme Multi-Label Data Streams. ECAI 2025 (Frontiers in AI and Applications). arXiv: 2507.20894. DOI: 10.3233/FAIA250975 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–5, Табл. 1–3, Alg. 1; Рис. 5–8 — лише підписи)

## 1. Проблема, яку розв'язує
Мультиміткове навчання на потоках (SMLL): експоненційний простір виходів, дисбаланс усередині й між мітками та дрейф концептів, що змінює «label definitions and correlations» (§1, p. 1). Локальні методи (BR-трансформації) ігнорують кореляції міток, глобальні (MLHAT, iSOUPT) моделюють увесь простір; гібридні розбиття (HOMER-подібні) існували лише в пакетному режимі. Потрібно ОНЛАЙН, без заданої ієрархії, розбивати мітки на корельовані кластери і перебудовувати розбиття при дрейфі.

## 2. Метод
(1) **Інкрементальна відстань**: Жаккарова несхожість пар міток d = 1 − a/(a+b+c) з лічильників спільних/окремих входжень, які оновлюються на кожному прикладі; граф несхожості перераховується лише при перевірці на поділ/злиття (eq. 1, §3.1, p. 3). (2) **Ріст ієрархії**: онлайн дивізивно-агломеративна кластеризація згори вниз; листок ділиться, коли відношення розкиду діаметрів (d₁−d₀)/|d₁+d₀−2d̄| > ε_k за межею Гефдінга (eq. 2–3, §3.2–3.3, pp. 3–4); пара найнесхожіших міток стає півотами двох підкластерів (§3.1, p. 3). (3) **Агрегація**: сусідні кластери зливаються, якщо діаметри більше не виправдовують поділ; друга стадія «balanced aggregation» — до мінімального безпечного розміру кластера, що дорівнює найчастішому розміру labelset (Majority Labelset classifier); «imposing a maximum number of labels per cluster is unnecessary» (§3.3, p. 4). (4) **Дрейф**: альтернативна кластеризація росте у фоні; Welch t-test помилок у вікнах ADWIN (eq. 5) замінює основну, якщо вона значуще краща (§3.4, p. 4). (5) **Базовий учень**: на кожен кластер — глобальний мультимітковий Hoeffding adaptive tree (MLHAT) з Бернуллієвим приростом інформації та заміною піддерев за межею Гефдінга (eq. 6–7, §3.5, p. 4). Оскільки моделі покривають диз'юнктні підмножини міток, ансамбль «in fact constitutes a single multi-label model» (§3, p. 2). Гібридизації в сенсі рубрики немає (розбиття + дерева рішень).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | none | text | stated (P, G) / inferred (R, W, M) |
- **P=disjoint** — «partitions the label space into disjoint, correlated clusters» (Abstract); «iHOMER ensures that labels are not repeated in label clusters» (§2, p. 2); розбиття ДИНАМІЧНЕ (поділ/злиття/заміна), але в кожен момент диз'юнктне.
- **G=learned** — Жаккарова несхожість із ко-зустрічності міток у потоці, «without relying on predefined hierarchies» (Abstract); зовнішня таксономія не використовується.
- **R=2** — розбиття є жорстким обмеженням гіпотези: кожен MLHAT навчається лише на мітках свого кластера, кореляції між кластерами неможливі; при виводі активні ВСІ кластерні моделі (не індекс кандидатів, R≠1). Підказки індексу: hier-htc R=1 / partition-ann R=2 — конфлікт розв'язано на користь 2.
- **W=none** — жодного зважування/схильностей; дисбаланс адресує лише базовий MLHAT (cardinality-aware, §2, p. 2), не схема розбиття; Macro F1 у iHOMER гірший за MLHAT (Table 2).
- **M=text** — номінально: найбільші колекції текстові (Ohsumed, D20ng, Tmc, Imdb, Bibtex, Stackex, Medical, Slashdot, Yelp, Langlog), але набір змішаний: аудіо (CAL500, Emotions), зображення (Scene, Nuswidec), біо (Yeast, VirusGO, Human, Eukaryote), синтетика (Hypercube, Hypersphere) — усі як готові вектори ознак (Table 1, p. 6).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Stackex | 227 | 1 675 | Table 1, p. 6 |
| CAL500 | 174 | 502 | Table 1, p. 6 |
| Bibtex | 159 | 7 395 | Table 1, p. 6 |
| Nuswidec | 81 | 269 648 | Table 1, p. 6 |
| Langlog | 75 | 1 460 | Table 1, p. 6 |
| Medical | 45 | 978 | Table 1, p. 6 |
| Imdb | 28 | 120 919 | Table 1, p. 6 |
| ще 16 колекцій (Flags … D20ng), L = 5…23 | ≤ 23 | 194 … 100 000 | Table 1, p. 6 |
**max_L:** 227 (Table 1, p. 6; Stackex). Проза §4.1 (p. 6) каже «up to 269,648 instances, 1836 features, and 374 labels» — 374 не відповідає жодному рядку Табл. 1 (максимум 227) → T13.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Subset Acc. / Micro F1 / Macro F1 / Hamming loss, iHOMER (середнє по 23 колекціях) | 0.387 / 0.553 / 0.282 / 0.093 | усі | Table 2, p. 6 |
| те саме, MLHAT (найкращий глобальний) | 0.351 / 0.550 / 0.445 / 0.105 | усі | Table 2, p. 6 |
| те саме, ABALR (найкращий локальний) | 0.279 / 0.435 / 0.318 / 0.109 | усі | Table 2, p. 6 |
| Приріст над MLHAT: Subset Acc. / Hamming loss | +10.26 % / −11.43 % | усі | §4, p. 6 |
| Wilcoxon iHOMER vs MLHAT: Macro F1 / Hamming loss (p) | 0.0001 / 0.0002 (значущі); Micro F1 p=0.482 | усі | Table 3, p. 7 |
| Перевага над 5 глобальними / 12 локальними базових ліній | 23 % / 32 % | усі | Abstract, p. 1 |
| Перевага над random search гіперпараметрів | 40 % | усі | Abstract, p. 1; §5, p. 7 |

## 6. Що бере огляд
- §7.3 / §8.3 / §8.6 (імпліцитна ієрархія) / §13: єдиний у пакеті приклад ДИНАМІЧНОГО навченого розбиття — індекс перебудовується (поділ/злиття/фонова альтернатива) при дрейфі; властивість, якої бракує статичним деревам Parabel/PECOS; масштаб — до-XMC (L ≤ 227), тому лише positioning-джерело.
- T6: ⟨disjoint, learned, 2, none, text⟩; hybrid=false; partition_pipeline=true.
- T9: диз'юнктність — так, явно контрольована; джерело подібності — інкрементальний Жаккар за ко-зустрічністю (eq. 1); задана таксономія — ні («without relying on predefined hierarchies»); критерій балансу — без верхньої межі розміру, але з НИЖНЬОЮ (мінімальний безпечний розмір = модальний розмір labelset; друга стадія «balanced aggregation»); m=1; вартість побудови — інкрементальна: O(1) оновлення лічильників на приклад, граф несхожості лише при тестах поділу/злиття (§3.1); перебудова — вбудована (Гефдінг-поділ, злиття, Welch-заміна в фоні); хвіст — не вимірюється per-label; Macro F1 нижчий за MLHAT «as iHOMER clusters disjoint label subsets» (§4, p. 6) — свідчення, що диз'юнктне розбиття шкодить label-wise метрикам.
- T7: формальної складності немає (complexity=null); усі кластерні моделі активні на виводі — вивід лінійний за кількістю кластерів.
- T10: 23 потокових колекції, L від 5 до 227 (Table 1, p. 6).
- T12: Subset Accuracy, Sample Accuracy, Hamming loss, Micro/Macro F1 (eq. 8–10, §4.1, p. 5–6); Friedman + Nemenyi, Wilcoxon — протокол потокового оцінювання (prequential / sliding window).

## 7. Цитати ≤15 слів
- «incrementally partitions the label space into disjoint, correlated clusters without relying on predefined hierarchies» (Abstract, p. 1)
- «iHOMER ensures that labels are not repeated in label clusters» (§2, p. 2)
- «since this ensemble of global models is concerned with disjoint sets of labels» (§3, p. 2)
- «imposing a maximum number of labels per cluster is unnecessary» (§3.3, p. 4)
- «This drop is expected, as iHOMER clusters disjoint label subsets» (§4, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Конфлікт підказок індексу (hier-htc R=1, M «tabular/text stream features» vs partition-ann R=2, M text): R=2 (розбиття — жорстке обмеження моделей, не індекс кандидатів: усі кластерні моделі активні); M=text номінально, з позначкою «змішані модальності як готові ознаки».
- T13: проза «374 labels» (§4.1, p. 6) vs максимум 227 у Табл. 1; беру таблицю.
- Індекс axes=hybrid; «hybrid partitions» у статті означає «глобальні моделі на локальних кластерах», а не гібрид за рубрикою → hybrid=false.
- Заголовок обіцяє «extreme», але L ≤ 227; не XMC-масштаб (index.notes погоджується).
- Зв'язок із HOMER (2008): та сама ідея «диз'юнктні кластери корельованих міток + локальний мультимітковий класифікатор», але ко-зустрічність через Жаккар замість евклідового balanced k-means, без жорсткої верхньої межі розміру, з нижньою межею й онлайн-перебудовою.
- Код: http://github.com/larasneves/iHomer (виноска 2, p. 2) → code_available=true.
