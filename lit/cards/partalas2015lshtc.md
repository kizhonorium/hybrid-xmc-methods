# partalas2015lshtc — LSHTC: A Benchmark for Large-Scale Text Classification (серія змагань LSHTC1–4, DMOZ + DBpedia/Wikipedia)

**Бібл.:** Partalas I., Kosmopoulos A., Baskiotis N., Artieres T., Paliouras G., Gaussier E., Androutsopoulos I., Amini M.-R., Galinari P. [sic, звично «Gallinari»]. LSHTC: A Benchmark for Large-Scale Text Classification. arXiv:1503.08581v1 [cs.IR], 30 Mar 2015 (9 с., без журнальної версії/DOI) · статус: verified (arXiv API v1).
**Повний текст:** прочитано повністю (анотація, §1–4, Табл. 1–4; Fig. 1 — лише підписи, чисел немає).

## 1. Проблема, яку розв'язує
Не метод, а опис бенчмарку: підсумок чотирьох змагань LSHTC (грудень 2009 – 2014) з великомасштабної ієрархічної класифікації текстів «in a large number of classes (up to hundreds of thousands)» (Abstract, p. 1). Мотивація — саме ті властивості, що є осями нашого огляду: масштаб (DMOZ «over one million categories», Wikipedia «more than 20,000 categories», §1, p. 2 — мотиваційні цифри, не розміри виданих колекцій), ієрархія зі складними зв'язками (дерево → DAG → граф із циклами) і розрідженість/дисбаланс: «it is one of the rare situations where data sparsity remains an issue» та «very high imbalance between the classes at different levels of the hierarchy» (§1, p. 1). Стаття фіксує формат даних, ієрархічні файли, треки, метрики (плоскі та ієрархічні) і переможців.

## 2. Метод (опис ресурсу)
Два джерела: DBpedia (англійські нерегіональні Extended Abstracts) та ODP/DMOZ (Content-вектори — індексація сторінки; Description-вектори — індексація редакторських описів) (§2.1, pp. 2–3). Формат — розріджені вектори «label(s) f:v …»; для кожного треку окремий файл ієрархії (LSHTC1 — шляхи корінь→листок; далі — пари батько→дитина) (§2.1.1, p. 3). **Ієрархія DMOZ — дерево з максимальною глибиною 5**; глибші приклади приписано предку на глибині 5. **Ієрархія DBpedia — граф** (вузол може мати кілька батьків), **що містить цикли**; у частині наборів цикли знято обходом від кореня; **класифікація дозволена лише в листки**; якщо внутрішній вузол мав приклади — додано штучний дочірній вузол (§2.1.1, p. 3). LSHTC1: DMOZ, single-label, 4 треки за комбінаціями Content/Description (Table 1, p. 4). LSHTC2: перехід до multi-label і недеревних ієрархій; три треки — DMOZ (дерево), Medium DBpedia (очищено до DAG), Large DBpedia (граф із циклами) (§2.1.3, pp. 4–5). LSHTC3: ті самі два DBpedia + сирий текст для Medium DBpedia; LSHTC4: лише Large DBpedia як трек «Very Large Supervised Learning» на Kaggle (§2.1.4, p. 5).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | не метод (бенчмарк) |
Для T10/T12: колекції мають **задану зовнішню таксономію** (DMOZ-дерево; DBpedia/Wikipedia-граф), тобто для методів, що на них навчаються, G=given-taxonomy; модальність — текст (розріджені BoW-вектори; сирий текст лише для Medium DBpedia у LSHTC3).

## 4. Датасети й масштаб
| Колекція (змагання) | L (категорій) | N train | N val | N test | Стемів (D) | Сер. міток/приклад | Глибина (deepest leaf) | Тип ієрархії | Джерело |
|---|---|---|---|---|---|---|---|---|---|
| DMOZ main (LSHTC1, single-label) | 12 294 | 93 805 | 34 905 (надрук. «34.905») | 34 880 (надрук. «34.880») | — | 1 | ≤5 | дерево | Table 2, p. 4; §2.1.1, p. 3 |
| DMOZ dry-run (LSHTC1) | 1 139 | 4 463 | 1 860 (надрук. «1.860») | 1 858 | — | 1 | ≤5 | дерево | Table 2, p. 4 |
| DMOZ (LSHTC2, multi-label) | 27 875 | 394 754 | — | 104 263 | 594 158 | 1,02 | 5 | дерево | Table 3, p. 5 |
| Medium DBpedia (LSHTC2 Track 2; LSHTC3) | 36 504 | 456 886 | — | 81 262 | 346 299 | 1,86 | 10 | DAG (цикли знято) | Table 3, p. 5; §2.1.3, p. 5 |
| Large DBpedia (LSHTC2 Track 3; LSHTC3; LSHTC4/Kaggle) | 325 056 | 2 365 436 | — | 452 167 | 1 617 899 | 3,26 | 14 | граф із циклами | Table 3, p. 5; §2.1.3–2.1.4, p. 5 |
**max_L:** 325 056 (Table 3, p. 5; Large DBpedia). **L_unit: leaves** (inferred) — «classification is only allowed to leaf nodes» (§2.1.1, p. 3), тож «Number of categories» — це цільові (листкові) категорії; кількість внутрішніх вузлів ієрархії не надрукована.
**Частка рідкісних міток:** не надрукована; Fig. 1 «Class distribution» (p. 5) без чисел → tail_share=null.
**Участь:** 4 видання, >150 команд (§3.2, p. 7); LSHTC1 — 4 треки, 19 учасників; LSHTC2 — 3 треки, 16; LSHTC3 — 16 у треку 1 (§3.2, p. 7).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Плоскі: accuracy, macro-P/R/F1; для multi-label — micro-F1 (за [10] Tsoumakas & Vlahavas) | означення | усі | §3.1, p. 6 |
| Ієрархічні міри (враховують зв'язки передбачених і золотих міток: «right, wrong or partially wrong») | за [3] Kosmopoulos et al. 2014 | усі | §3.1, pp. 6–7 |
| Найкращі системи: LSHTC1 — ієрархічні поліноміальні SVM (alpaca) та плоске online-навчання [6]; LSHTC2 — переможці плоскі ([1] асоціативна мережа, [11] kNN+BM25); LSHTC3 — ієрархічний meta-top-down [5] | якісно, без чисел | — | Table 4, p. 7; §3.2, pp. 7–8 |
Числових результатів (P@k, F1) стаття не друкує.

## 6. Що бере огляд
- §11.1–11.2 / **T10**: п'ять колекцій із таблиці вище зі стовпцями depth (5/10/14) і типом ієрархії (дерево/DAG/граф із циклами) — єдине в нашому корпусі першоджерело, де для XMC-масштабу (325K) надруковано глибину та мультибатьківство; tail_share не надруковано.
- §11 / **T10** (зв'язок): WikiLSHTC-325K репозиторію XC (L=325 056 — те саме число, що Large DBpedia, Table 3) походить із LSHTC4/Kaggle; але N_train у XC-репозиторії — 1 778 351 (картка prabhu2018parabel, Table 1, p. 7) або 1 892 600 (prabhu2014fastxml, Table 1, p. 7), а тут 2 365 436 (Table 3, p. 5) — інші розбиття; XC-репозиторій розповсюджує мітки плоско, без файлу ієрархії (за картками методів; текст репозиторію недоступний — див. bhatia2016repository).
- §8.1 (ролі ієрархії) / §12 / **T12**: змагання оцінювали і плоскими, і ієрархічними мірами (§3.1) — приклад протоколу, де метрика d_T присутня; висновок §3.2: «Flat and hierarchical approaches showed to be competitive» (p. 7) — ранній емпіричний аргумент, що задана ієрархія не гарантує виграшу.
- §5 (еволюція): LSHTC 2009–2014 як «доXMC-ера» ієрархічної класифікації; пряма спадкоємність до WikiLSHTC-325K і до серії PLT/Parabel.
- §3.3 (хвіст): текстова констатація розрідженості та міжрівневого дисбалансу (§1, p. 1) без кількісної оцінки.

## 7. Цитати ≤15 слів
- «it is one of the rare situations where data sparsity remains an issue» (§1, p. 1)
- «The hierarchy of the DMOZ datasets is a tree (each node has only one parent)» (§2.1.1, p. 3)
- «is a graph (a node can have more than one parents), which contains cycles» (про DBpedia; §2.1.1, p. 3)
- «In most datasets classification is only allowed to leaf nodes.» (§2.1.1, p. 3)
- «Interestingly, the winning systems in the different tasks are flat» (§3.2, p. 7)

## 8. Розбіжності, застереження, зв'язки
- Індекс: max_L=325 056 «table 3» — підтверджено (Table 3, p. 5). Індексна фраза «Large DBpedia з 325 056 категоріями … глибиною 14» узгоджена з текстом.
- Друкарські дефекти джерела: у Table 2 (p. 4) «34.905», «34.880», «1.860» — крапка замість роздільника тисяч (читаю як 34 905 / 34 880 / 1 860); «Trak» у Table 1; прізвище «Galinari» (на arXiv так; звична форма «Gallinari»).
- Одиниця L: за §2.1.1 класифікація лише в листки, тож L = листкові категорії (inferred); кількість усіх вузлів графа не надрукована — для T10 позначити «L_unit: leaves (inferred)».
- «Deepest leaf in graph» для Large DBpedia = 14 при графі з циклами — глибина визначена після зняття циклів обходом від кореня (§2.1.1, p. 3); для Medium DBpedia ієрархію очищено до DAG, для Large — ні (§2.1.3, p. 5).
- Мотиваційні «over one million categories» (DMOZ) і «more than 20,000 categories» (Wikipedia) (§1, p. 2) — не розміри виданих наборів (див. також facts:r2-add-missing).
- Тест-мітки приховані (категорія 0), оцінювання через онлайн-оракул (§2.1.1, p. 3; §4, p. 8) — результати учасників у статті не наведено числами.
- Дані доступні на lshtc.iit.demokritos.gr (§1, p. 2; §4, p. 8); коду методів немає → code_available=false (data_available=true).
