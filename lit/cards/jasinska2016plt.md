# jasinska2016plt — Перші ймовірнісні дерева міток (PLT): розріджені оцінки ймовірностей для макро-F у XMLC

**Бібл.:** Jasinska K., Dembczyński K., Busa-Fekete R., Pfannschmidt K., Klerx T., Hüllermeier E. Extreme F-Measure Maximization using Sparse Probability Estimates. ICML 2016 (PMLR 48), pp. 1435–1444. URL: https://proceedings.mlr.press/v48/jasinska16.html · статус: verified (DBLP conf/icml/JasinskaDBPKH16)
**Повний текст:** прочитано повністю (анотація, §1–7, Алг. 1–4, Табл. 1–2, Рис. 1; додатки A–B — лише за посиланнями; pdftotext -layout, 10 стор.; адреси — сторінки PDF 1–10)

## 1. Проблема, яку розв'язує
XMLC-методи (FastXML, SLEEC, LPSR, Bloom-фільтри) оцінюють за P@K/nDCG@K; автори переходять до макро-F, «commonly used … in multi-label classification» і у варіанті LSHTC-змагання (§1, p. 1). У EUM-рамці макро-F максимізується порогуванням умовних імовірностей η(x, j) — по одному порогу на мітку (Koyejo 2014; Narasimhan 2014; §3, p. 2), але «tuning the threshold for each label through exhaustive search is computationally infeasible» при екстремальних m (§1, p. 1); наївна адаптація коштує O(m n log n) (STO, §4.1, p. 3). Потрібні класифікатори, що ефективно повертають розріджені оцінки ймовірностей (SPE) — лише для найімовірніших міток (§3, p. 2).

## 2. Метод
Дві складові. (1) Три методи налаштування порогів на SPE: STO (пошук по відсортованих CPE, O(mn log n)), FTA (фіксована сітка порогів у теоретично виправданому діапазоні, eq. 4–5: F* = 2τ*, тож τ* ≤ 0.5; спільний поріг для всіх міток стабільніший, §4.2, p. 3), OFO (онлайн-оновлення τ_{i,j} = a_{i−1,j}/b_{i−1,j}, eq. 8, з доведеною консистентністю Busa-Fekete 2015; пам'ять O(m), час O(n m'), §4.3, p. 4). (2) Probabilistic Label Trees (§5.1–5.2, pp. 4–5): дерево T висоти k, степеня b, листки = мітки; з кожним вузлом t пов'язана бінарна мета z_t = ⟦Σ_{j∈L(t)} y_j ≥ 1⟧; за ланцюговим правилом η(x, j) = Π_{t∈Path(j)} η_T(x, t), де η_T(x,t) = P(z_t = 1 | z_pa(t) = 1, x) (eq. 9, p. 5); навчання (Alg. 3) — у вузлі t використовуються лише приклади з z_pa(t)=1, кожен приклад потрапляє в ≤ s·b·k + 1 вузлів (s — число позитивних міток); вивід (Alg. 4) — обхід від кореня з відсіканням піддерев, де добуток p_t < τ; для top-K — черга з пріоритетом. Автори наголошують: узагальнення умовних дерев оцінювання ймовірностей (Beygelzimer 2009) і hierarchical softmax (§5.1, p. 4). Експерименти: «random complete b-ary trees (where b is a hyperparameter)» з L2-логістичною регресією в вузлах, SGD (Duchi & Singer), хешування ознак 2³⁰, спільне для всіх вузлів (§6, p. 7); SMAC для гіперпараметрів. Не гібрид у сенсі рубрики: дерево + лінійні вузлові класифікатори без вбудовувань/ANN/нейроенкодерів.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | none | 2 | none | text | stated (P, R, M) / inferred (G, W) |
- **P=disjoint** — кожна мітка — рівно один листок дерева («The leaves of T correspond to labels», §5.2, p. 5); ансамблю немає (одне дерево).
- **G=none (random)** — структура не задана ззовні й не вивчена з даних: «We used random complete b-ary trees» (§6, p. 7); «In general, T can be of any form» (§5.2, p. 5); онлайн-вивчення дерева лише згадано як можливість (§5.4, p. 6). Підказка індексу G=learned (позначена як provisional) — відхилено текстом; у T9 джерело подібності = «none (random)». Альтернативне прочитання «learned» (структура внутрішня, не зовнішня) — на розсуд кодувального проходу.
- **R=2** — дерево ФАКТОРИЗУЄ умовні ймовірності (eq. 9) і визначає навчальні цілі z_t та відбір прикладів у кожному вузлі (Alg. 3) — жорстке обмеження моделі (PLT/hierarchical softmax — прямо в рубриці R=2). Вторинно R=1: відсікання піддерев при виводі (Alg. 4).
- **W=none** — жодного зважування частот/схильностей у навчанні; макро-F як ЦІЛЬ (усі мітки рівноважні) і порогування по мітках — це рішення на виводі/метрика, не механізм навчання хвоста; але для §9 релевантно: макро-F робить рідкісні мітки видимими.
- **M=text** — шість колекцій Extreme Classification Repository (RCV1, AmazonCat, Wiki10, Delicious-200K, WikiLSHTC, Amazon-670K; Table 1, p. 8), BoW/TF-IDF.

## 4. Датасети й масштаб
| Колекція | L | N (train) | D | N (test) | inst./lab. | lab./inst. | Джерело |
|---|---|---|---|---|---|---|---|
| RCV1 | 2 456 | 623 847 | 47 236 | 155 962 | 1 218.56 | 4.79 | Table 1, p. 8 |
| AmazonCat | 13 330 | 1 186 239 | 203 882 | 306 782 | 448.57 | 5.04 | Table 1, p. 8 |
| Wiki10 | 30 938 | 14 146 | 101 938 | 6 616 | 8.52 | 18.64 | Table 1, p. 8 |
| Delicious(-200K) | 205 443 | 196 606 | 782 585 | 100 095 | 72.29 | 75.54 | Table 1, p. 8 |
| WikiLSHTC | 325 056 | 1 778 351 | 1 617 899 | 587 084 | 17.46 | 3.19 | Table 1, p. 8 |
| Amazon(-670K) | 670 091 | 490 449 | 135 909 | 153 025 | 3.99 | 5.45 | Table 1, p. 8 |
**max_L:** 670 091 (Table 1, p. 8, Amazon-670K; L_unit: листки = мітки).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, PLT (FastXML: 34.24 / 29.3 / 26.12); час навчання 54 vs 422 хв | 36.65 / 32.12 / 28.85 | Amazon-670K | Table 1, p. 8 |
| P@1 / P@3 / P@5, PLT (FastXML: 49.35 / 32.69 / 24.03); 653 vs 724 хв | 45.67 / 29.13 / 21.95 | WikiLSHTC | Table 1, p. 8 |
| P@1 / P@5, PLT (FastXML: 42.81 / 36.34); 1 327 vs 458 хв | 45.37 / 35.88 | Delicious-200K | Table 1, p. 8 |
| P@1 / P@5, PLT (FastXML: 81.71 / 56.70); 290 vs 16 хв | 84.34 / 62.72 | Wiki10 | Table 1, p. 8 |
| P@1 / P@5, PLT (FastXML: 92.95 / 62.51); 96 vs 561 хв | 91.47 / 61.02 | AmazonCat | Table 1, p. 8 |
| P@1 / P@5, PLT (FastXML: 91.13 / 52.67) | 90.46 / 51.86 | RCV1 | Table 1, p. 8 |
| Макро-F, PLT FTA / STO / OFO (FastXML: 21.24 / 20.41 / 20.84) | 12.31 / 16.22 / 14.00 | WikiLSHTC | Table 2, p. 8 |
| Макро-F, PLT FTA / STO / OFO (FastXML: 52.86 / 47.53 / 50.44) | 51.77 / 46.94 / 51.28 | Amazon-670K | Table 2, p. 8 |
| Макро-F, PLT FTA / STO / OFO (FastXML: 41.07 / 37.28 / 42.46) | 34.83 / 31.64 / 33.13 | AmazonCat | Table 2, p. 8 |
| Макро-F, PLT FTA / OFO (FastXML: 29.88 / 29.51) | 29.98 / 30.28 | Wiki10 | Table 2, p. 8 |
| Макро-F, PLT OFO (FastXML: 18.93) | 21.56 | RCV1 | Table 2, p. 8 |
| Час виводу, мс/приклад, PLT FTA (FastXML 1.17); скалярних добутків 175 vs 900 | 0.22 | WikiLSHTC | Table 2, p. 8 |
| Навчання: число вузлів на приклад | ≤ s·b·k + 1 | — | §5.2, p. 5 |
| Пам'ять: число моделей | ≤ 2m − 1 (бінарне дерево); спільні ознаки лише в сиблінгів | — | §5.2, p. 5 |
| Вивід: виклики класифікаторів при одній мітці над порогом | b·k + 1 | — | §5.2, pp. 5–6 |
| STO / OFO складність | O(mn log n) / O(nm′), пам'ять O(m) | — | §4.1, p. 3; §4.3, p. 4 |

## 6. Що бере огляд
- §5 (еволюція): 2016 — поворот від дерев над ПРИКЛАДАМИ (MLRF/FastXML) до дерев над МІТКАМИ з імовірнісною факторизацією; автори самі протиставляють: висота PLT логарифмічна від m, дерева FastXML — від n (§5.4, p. 6); Parabel (2018) додасть навчене збалансоване дерево, jasinskakobus2020 — теорію.
- §7.3 / T6: ⟨disjoint, none(random), 2, none, text⟩, hybrid=false, partition_pipeline=true (одне дерево, листки = мітки, вузлові класифікатори).
- §8.3 / §8.5 / T9: диз'юнктність — так; джерело подібності — НЕМАЄ (випадкове повне b-арне дерево); задана таксономія — ні; баланс — повне b-арне дерево за побудовою; m=1; вартість побудови — 0 (випадкова); вплив на хвіст — не вимірювано (макро-F побічно); max L 670 091. Це «нульова точка» T9: Parabel Table 3 (2018) і jasinskakobus2020 Table 8 покажуть, що заміна випадкового дерева k-means-деревом дає до +10–20 п.п.
- §7.8 / T7: train ≤ (s·b·k + 1) вузлів на приклад (§5.2, p. 5); inference b·k + 1 викликів у найкращому випадку, пріоритетна черга для top-K (§5.2–5.3); memory ≤ 2m−1 моделей + хешування ознак 2³⁰ (§6, p. 7).
- §12 / T12: макро-F у XMLC — порогові методи (STO/FTA/OFO), теоретичний діапазон порога (eq. 4–5); P@K як стандарт; Table 2 дає ОДНОЧАСНО макро-F, час і число скалярних добутків.
- §9 (хвіст): макро-F рівноважить мітки → перша XMLC-робота, де оптимізується метрика, чутлива до рідкісних міток; проте механізму навчання хвоста немає.

## 7. Цитати ≤15 слів
- «probability estimates restricted to the most probable labels» (Abstract, p. 1)
- «tuning the threshold for each label through exhaustive search is computationally infeasible» (§1, p. 1)
- «We used random complete b-ary trees (where b is a hyperparameter)» (§6, p. 7)
- «In general, T can be of any form» (§5.2, p. 5)
- «the height of a PLT scales logarithmically with the number of labels» (§5.4, p. 6)
- «is logarithmic in the number of training examples» (про FastXML; §5.4, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу (xmc-classic): P=disjoint, G=learned, R=2. G=learned помічено в індексі як provisional; текст — випадкове повне b-арне дерево → G=none(random). P і R підтверджено. Кодувальному проходу: якщо рубрика трактує «learned» як «внутрішня, не зовнішня структура», G=learned прийнятний — але джерело подібності в T9 усе одно «none».
- max_L: індекс — null; текст — 670 091 (Table 1, p. 8).
- Delicious у Table 1 = Delicious-200K (Table 2 називає явно); Amazon = Amazon-670K.
- PLT vs FastXML за P@K: PLT кращий на Amazon-670K, Wiki10, Delicious; гірший на WikiLSHTC, AmazonCat, RCV1 (Table 1) — не домінує; за макро-F FastXML переважно кращий (Table 2), крім RCV1/Wiki10.
- Час навчання PLT не монотонний від m: 54 хв на Amazon-670K vs 1 327 хв на Delicious-200K (75.54 міток на приклад) — автори пояснюють залежністю від щільності міток (§6.1, p. 7).
- Код: «Get code at https://github.com/busarobi/XMLC» (footnote 3, p. 7) → code_available=true.
