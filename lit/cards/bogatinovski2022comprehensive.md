# bogatinovski2022comprehensive — Comprehensive Comparative Study of Multi-Label Classification Methods (26 методів × 42 колекції × 20 мір, L ≤ 983)

**Бібл.:** Bogatinovski J., Todorovski L., Džeroski S., Kocev D. Comprehensive comparative study of multi-label classification methods. Expert Systems with Applications 203, 117215, 2022. DOI: 10.1016/j.eswa.2022.117215; arXiv:2102.07113v2 (16 Feb 2021) · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано (arXiv v2, двоколонковий IEEE-макет, 1627 рядків: анотація, §1–6, Fig. 1–14, TABLE 1; читано вибірково — §2.1, §3 (HOMER), §4.4–4.5, §6, бібліографія)

## 1. Проблема, яку розв'язує
Емпіричний бенчмарк, не метод. Попередні порівняння MLC «limited in the number of methods and datasets considered» (Abstract, p. 1). Мета — «the most comprehensive comparative study of MLC methods to date» (§6, p. 18): 26 методів на 42 колекціях за 20 мірами (18 predictive + 2 efficiency) у «large scale, time-budgeted experimental studies» (Abstract), з рекомендаціями, з якими базовими лініями порівнювати нові методи.

## 2. Метод (структура дослідження)
Методи поділено на **problem transformation** (BR, CC, LP, PS, RAkEL, HOMER, ECC, EBR тощо; Fig. 2–3) і **algorithm adaptation** (PCT/RFPCT, MLkNN, BPMLL, ML-C4.5, AdaBoost.MH, MLTSVM тощо; Fig. 4) — §3; TABLE 1 (p. 10) — асимптотична складність навчання/тестування кожного методу. §2.1 (p. 3): колекції з біології (GO-функції, локалізація), тексту (тематика новин, медичні звіти, теги оглядів), мультимедіа (сцени зображень, аудіо-жанри/емоції), медицини, хімії. Протокол (§4): підбір гіперпараметрів «under a time-budget constraint of 12» [одиницю в рядку обрізано; ймовірно годин] (p. 12), вибір за Hamming loss; статистика — «corrected Friedman test [72] and the post-hoc Nemenyi test [73]» (§4.5, p. 13), діаграми середніх рангів (Fig. 7–14). Fig. 6 (p. 13) — таксономія мір: bipartition-based {example-based: Hamming loss, accuracy, precision, recall, F1, subset accuracy; label-based: macro/micro P/R/F1}, ranking-based {one error, coverage, ranking loss, average precision}, threshold-independent {AUROC, AUPRC}, efficiency {training time, test time}. Результат: «RFPCT, RFDTBR, ECCJ48, EBRJ48 and AdaBoost.MH as best performing methods» (Abstract); RFPCT і RFDTBR — «clearly the top-performing… as well as the most efficient» (§6, p. 18); ECCJ48 сильний на recall-мірах і слабкий на precision — «this is reversed for AdaBoost.MH» (§6).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false, бенчмарк) |
Для §6 нашої статті: єдина «ієрархія» в дослідженні — навчена (HOMER: «tree-shaped hierarchy of simpler, better-balanced, MLC problems… using balanced clustering algorithm», §3.1, p. 7 — наш P=disjoint, G=learned, R=2), і PCT-ієрархії кластерів; заданих таксономій немає; «the constructed hierarchy is not utilized in problems with a smaller number [of labels]» (p. 7).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| 42 колекції (biology, text, multimedia, medicine, chemistry) | 4–374; один виняток 983 | — | §2.1, p. 3 |
| delicious, cal500 (label cardinality ≈19 та ≈26) | — | — | §2.1, pp. 3–4 |
**max_L:** 983 (§2.1, p. 3: «one dataset being an exception, containing 983 labels»; ім'я колекції в прочитаному фрагменті не назване — за репозиторієм MULAN це delicious). «Predominantly the number of labels is in the range from 4 until 53» (p. 3); ознак 19–9844 (p. 3).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Методів / колекцій / мір | 26 / 42 / 20 (18 predictive + 2 efficiency) | — | Abstract, p. 1; §6, p. 18 |
| Діапазон L | 4–374 (+1 × 983) | — | §2.1, p. 3 |
| Діапазон ознак | 19–9844 | — | §2.1, p. 3 |
| Часовий бюджет тюнінгу | 12 [одиниця обрізана] | — | §4.3, p. 12 |
| Кількість позицій бібліографії | 48 (підрахунок [n]) | — | References, pp. 19–21 |
| Найпізніший рік у бібліографії | 2020 | — | References |
Найкращі методи — RFPCT, RFDTBR, ECCJ48, EBRJ48, AdaBoost.MH (Abstract); числових значень мір у прочитаних фрагментах немає — результати подано як діаграми середніх рангів (Fig. 7–14).

## 6. Що бере огляд
- **§4 / T4:** масштаб 10⁴+ ✘ (L ≤ 983; «extreme multi-label classification» — лише як підгалузь у переказі огляду [15], p. 2; Jain et al. 2016 [60] цитовано); ієрархія ✘ як вісь (лише HOMER/PCT як методи з навченою кластерною ієрархією, без заданих таксономій і без ієрархічних мір); довгий хвіст ✘ («rare» 0, «imbalanc» 2; PSP 0); модальність — багатодоменні векторні дані (текст, зображення-сцени, аудіо, біологія) без крос-модальності. XMC/PLT/ANN-гібриди — 0. Кількісні порівняння ✔ — головний внесок (26×42×20, Friedman/Nemenyi, Fig. 7–14). Бібліографія 48 позицій, найпізніший 2020.
- **§6 / T5:** осі власної таксономії — problem transformation vs algorithm adaptation (+ ансамблеві варіанти), і дві «властивості задачі» — «exploit the potential label dependencies and handle the high-dimensionality of the label space» (§6, p. 18); таксономія мір (Fig. 6) — 4 групи. Критика: класична MLC-дихотомія Tsoumakas, ортогональна до наших P/G/R; «high-dimensional label space» ≤ 10³.
- **§12 / T12 (12.5 — вибір базових ліній і мір):** прямий аргумент, що ранжування методів залежить від міри (ECCJ48 vs AdaBoost.MH, §6) ⇒ у XMC вибір P@k/PSP/hF не нейтральний; протокол (бюджет часу, Friedman+Nemenyi) — зразок для §12/§13. Метрики: metric_sees — neither (усі плоскі; macro-F1 частково чутлива до рідкісних міток, але автори цього не тематизують).
- **§7.8 / T7:** TABLE 1 (p. 10) — таблиця складності 26 методів (нотація n_tr, f, число міток) — зразок формату для T7 у не-екстремальному режимі.

## 7. Цитати ≤15 слів
- «our study evaluates 26 methods on 42 benchmark datasets using 20 evaluation measures» (Abstract, p. 1)
- «The number of labels ranges from 4 to 374, with one dataset being an exception» (§2.1, p. 3)
- «the constructed hierarchy is not utilized in problems with a smaller number» (§3.1, p. 7, про HOMER)
- «RFPCT and RFDTBR are clearly the top-performing methods» (§6, p. 18)
- «this makes it difficult to select an optimal method» (§6, p. 18)

## 8. Розбіжності, застереження, зв'язки
- Індекс: «26/42/20 — з анотації arXiv» — підтверджено текстом; §6 уточнює 20 = 18 predictive + 2 efficiency (p. 18).
- Рік: arXiv v2 — 2021, ESWA — 2022; цитувати журнальну версію 2022 (індекс). Я читав arXiv v2, нумерація сторінок — за препринтом; можлива розбіжність із журнальною пагінацією.
- max_L=983 — назва колекції в прочитаному фрагменті не надрукована (у прочитаній частині §2.1 лише «one dataset… containing 983 labels»); ідентифікацію з delicious (MULAN) НЕ вважати підтвердженою текстом.
- Одиницю часового бюджету («12») обрізано на межі колонки (p. 12) — не стверджую «годин».
- Лічильник «tail» = 20 — переважно «detail»; тематичних згадок хвоста нема (див. перевірку в JSON notes).
- Зв'язки: tsoumakas2008homer (HOMER — єдиний «ієрархічний» метод), kocev PCT/Clus-HMC, jain2016extreme [60] (цитовано, але PSP не використано); контраст із XMC-бенчмарками (Bhatia repository) — L 10⁵–10⁶ проти ≤ 10³ тут.
