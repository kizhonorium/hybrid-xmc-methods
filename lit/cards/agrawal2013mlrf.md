# agrawal2013mlrf — Multi-Label Random Forests (MLRF): мільйони запитів як мітки, гейтинг-дерева у просторі ОЗНАК

**Бібл.:** Agrawal R., Gupta A., Prabhu Y., Varma M. Multi-Label Learning with Millions of Labels: Recommending Advertiser Bid Phrases for Web Pages. WWW 2013, pp. 13–24. DOI: 10.1145/2488388.2488391 · статус: verified (DBLP conf/www/AgrawalGPV13)
**Повний текст:** прочитано повністю (анотація, §1–6, Табл. 1–3, Рис. 1; pdftotext -layout, 12 стор.; адреси сторінок — за нумерацією PDF 1–12)

## 1. Проблема, яку розв'язує
Рекомендація bid-фраз для сторінки приземлення реклами. Панівна парадигма — ранжування кандидатів, витягнутих із самої сторінки (KEX) + розширення (KSP), — не може запропонувати запити, яких на сторінці немає (§1–2, p. 1–2). Автори переформульовують задачу як мультиміткову класифікацію, де кожен із ≈10 млн монетизованих запитів — окрема мітка (§1, p. 2: «around ten million»). Чотири перешкоди: нескінченний простір міток, відсутність анотованих даних, вартість навчання, вивід за мілісекунди (§1, p. 1). Додатково: розподіл запитів — важкий хвіст, «most labels (queries) have at most a handful of positive training examples» (§3, p. 3); мітки з клік-логів зашумлені й неповні (§3.1, p. 3).

## 2. Метод
Замість вивчення ієрархії у просторі МІТОК (складно, «none of the label-tree algorithms have been tried out on multi-label problems with ten million labels», §3.2, p. 4) — «gating tree in feature space» (§3.2, p. 4): дерево рекурсивно ділить простір ОЗНАК (ад-сторінок), а «active label set at a node is the union of the labels of all training points present in that node»; ріст триває, поки кількість активних міток у листку не стане логарифмічною від загальної (p. 4). Замість SVM у листках — рандомізовані дерева: ансамбль зі 100 дерев (§5.2, p. 7), листки ≤ 1000 точок. Критерій поділу — Gini-індекс над розподілом міток у дітях у припущенні незалежності міток (eq. 1–5, p. 5), що зводить вартість з експоненційної (по множині підмножин міток) до сублінійної, бо сторінка має лише O(log K) позитивних міток (p. 5). Розподіл p(l_k=1) у вузлі — суміш по точках з рівномірним p(l_k=1|i) на позитивних мітках (eq. 5, p. 5); відсутні мітки НЕ вважаються негативними. Вивід: сторінка проходить кожне дерево до листка, розподіли активних міток листків агрегуються й сортуються (§3.2, p. 4). Навчання — MapReduce на 1000 вузлів по 2 ГБ, з додатковим шаром worker/combiner/maximizer над Planet (§3.3.3, p. 6). Друга складова — розріджене напівкероване навчання (SSL): по клік-графу W (Wij = число запитів, що дали клік на обидва документи) згладжуються «beliefs» F ∈ 90M×10M з l0-обмеженням (eq. 6, p. 6–7), і ліс навчається на дійснозначних beliefs замість бінарних міток (§4, p. 6–7; β = 0.6, розрідженість L = 2× число позитивних міток, §5.2, p. 8–9). Гібридизації в сенсі рубрики немає: чистий ансамбль дерев (ознакове розбиття) без вбудовувань, нейроенкодерів чи індексу над мітками.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | none | text | inferred |
- **P=none** — дерева розбивають простір ПРИКЛАДІВ (ознак), не міток; мітка «активна» у стількох листках, у скількох є її позитивні приклади (§3.2, p. 4). За конвенцією пакета (instance-partition, як FastXML/NGAME-батчі) — P=none, «instance-partition» у justification.
- **G=none** — жодної таксономії над мітками: «hierarchies can be obtained … from Wikipedia or WordNet, this is not the case for us» (§2, p. 3); дерево — над ознаками, не над мітками.
- **R=0** — структура (гейтинг-дерево) не є ні факторизацією над мітками, ні індексом кандидатів для окремої втрати: вона САМА є класифікатором (листкові розподіли), а Gini-критерій — задачно-незалежний. Вторинне прочитання R=1 (структура лише звужує активні мітки, «prediction costs … logarithmic in the number of labels», Abstract) відхилено, бо звужувати нема чого — окремої «структурно-сліпої» втрати над мітками немає.
- **W=none** — жодного зважування/схильностей по частоті міток. Найближче: SSL-згладжування beliefs проти пропущених/хибних міток (§4) — це корекція шуму розмітки, не механізм хвоста; тому «none» із приміткою.
- **M=text** — HTML ад-сторінок → TF-IDF bag-of-words 6M-вимірний (§3.1, p. 3; §5.1, p. 7); Wikipedia для відтворюваності.

## 4. Датасети й масштаб
| Колекція | L | N (train) | D | N (test) | Джерело |
|---|---|---|---|---|---|
| Wikipedia (публічна) | 0.97 M | 1.53 M | 1.88 M | 0.66 M | Table 1, p. 6 |
| Ads1 (приватна) | 1.21 M | 8.00 M | 1.58 M | 0.50 M | Table 1, p. 6 |
| Web (приватна) | 1.21 M | 40.00 M | 2.62 M | 1.50 M | Table 1, p. 6 |
| Ads2 (приватна) | 9.70 M | 90.00 M | 5.80 M | 5.00 M | Table 1, p. 6 |
**max_L:** 9 700 000 (Table 1, p. 6, Ads2; L_unit: плоскі мітки-запити). Анотація каже «tens of millions of labels», §1/§3.3.3 — «10 million labels»; у таблиці — 9.70 M. Беру табличне.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@10 (click labels), KEX / MLRF / MLRF+SSL / MLRF+SSL+KSP | 11.63 / 15.72 / 18.53 / 18.01 | Wikipedia | Table 3, p. 9 |
| P@10 (click labels), KEX / MLRF / MLRF+SSL / MLRF+SSL+KSP | 12.45 / 15.91 / 17.12 / 19.24 | Ads2 | Table 3, p. 9 |
| P@10 (human verification), KEX / MLRF / MLRF+SSL / +KSP | 36.69 / 41.28 / 43.78 / 46.77 | Ads2 | Table 3, p. 9 |
| P@10 (click labels), KEX / MLRF+SSL | 11.96 / 19.88 | Ads1 | Table 3, p. 9 |
| P@10 (click labels), KEX / MLRF+SSL | 18.42 / 25.32 | Web | Table 3, p. 9 |
| Edit distance (менше — краще), KEX / MLRF / MLRF+SSL | 0.77 / 0.69 / 0.63 | Ads2 | Table 2, p. 7 |
| Edit distance, KEX / MLRF+SSL | 0.81 / 0.66 | Wikipedia | Table 2, p. 7 |
| Число дерев / макс. точок у листку | 100 / 1000 | усі | §5.2, p. 7 |
| Навчання: 90 M точок, 10 M міток, 6 M ознак | < 1 доби на 1000 вузлів × 2 ГБ | Ads2 | §3.3.3, p. 6 |
| Вивід | «a few milliseconds», < 10 GB RAM | — | §3.2, p. 4 |
| Вартість проходу дерева | логарифмічна від N («almost the same as … logarithmic in the total number of labels») | — | §3.2, p. 4 |

## 6. Що бере огляд
- §5 (еволюція): відправна точка XMC-генеалогії — перша робота з мільйонами міток, що прямо відкидає label-tree та compression (CS/PLST) як нескалабельні (§3.2, p. 4) і обирає instance-partition; FastXML (2014) замінює Gini на nDCG-критерій, Parabel (2018) повертає дерево над МІТКАМИ.
- §7.3 / T6: ⟨none, none, 0, none, text⟩, hybrid=false, partition_pipeline=false (instance-partition). Рядок-контраст до Parabel/PLT: те саме «дерево», але без структури над мітками.
- §7.8 / T7: train — MapReduce, 1000 вузлів, < 1 доби на 90M×10M×6M (§3.3.3); inference — O(T·глибина) ≈ логарифм від N (≈ log L) на дерево, агрегація листків логарифмічна (§3.2, p. 4); memory — < 10 GB на 100 дерев (§3.2, p. 4; Abstract). Формул із символами N, L, D̂ у тексті НЕМАЄ — лише словесні оцінки; в T7 позначити «словесно».
- §9 (хвіст): рання фіксація важкого хвоста запитів («a handful of positive training examples», §3, p. 3) без будь-якого механізму; пропущені мітки мотивують SSL — попередник missing-label/propensity лінії (LEML 2014, Jain 2016).
- §11 / T10: Wikipedia 0.97M міток (публічна, але це не WikiLSHTC), три приватні (Ads1/Web/Ads2 до 9.70M); глибина ієрархії — н/д (мітки плоскі); частка рідкісних — не друкується.
- §12 / T12: P@10 за клік-мітками vs людська перевірка (500 документів, 3 експерти, §5.1, p. 7) та edit distance [32]; автори обговорюють, що при мільйонах міток «Establishing relevance or irrelevance is no longer as straightforward» (§5.3, p. 9) і потрібні метрики, інваріантні до пропущених міток.

## 7. Цитати ≤15 слів
- «prediction costs that are logarithmic in the number of labels» (Abstract, p. 1)
- «We propose a simpler solution based on learning a gating tree in feature space» (§3.2, p. 4)
- «active label set at a node is the union of the labels» (§3.2, p. 4)
- «most labels (queries) have at most a handful of positive training examples» (§3, p. 3)
- «this is not the case for us» (про доступність ієрархій з Wikipedia/WordNet; §2, p. 3)
- «90 million points, 10 million labels and 6 million features in less than a day» (§3.3.3, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу (xmc-classic): P=disjoint, G=learned, R=1 — трактує гейтинг-дерево як розбиття міток. За текстом дерево ділить ПРИКЛАДИ, а мітки в листках перекриваються (union); за пакетною конвенцією instance-partition → P=none, G=none, R=0. Конфлікт розв'язано текстом (§3.2, p. 4).
- max_L: індекс — null («millions», без числа); текст — 9.70 M (Table 1, p. 6); в анотації «tens of millions», у §1 — «10 million»; беру табличне 9 700 000, розбіжність зафіксовано.
- Wikipedia тут (0.97 M міток, 1.53 M train) — не тотожна пізнішим WikiLSHTC-325K / Wiki-500K; у T10 позначити як окрему колекцію «Wikipedia (MLRF 2013)».
- Оцінка проводилась «for only those documents for which KEX was able to generate recommendations» (Table 3, p. 9) — зсув на користь бейзлайна, автори це зазначають.
- SSL-складова (§4) інколи згадується як механізм для рідкісних міток — за текстом це корекція зсуву автоматичної розмітки (missing/incorrect labels), не зважування хвоста.
- Код: не згадується → code_available=false. Дані Ads1/Web/Ads2 — приватні.
