# murty2018hierarchical — Hierarchical Losses and New Resources for Fine-grained Entity Typing and Linking (TypeNet 1 941 типів + MedMentions/UMLS; білінійна/ComplEx-втрата на ребрах IS-A + транзитивне замикання цілей)

**Бібл.:** Murty S., Verga P., Vilnis L., Radovanovic I., McCallum A. Hierarchical Losses and New Resources for Fine-grained Entity Typing and Linking. ACL 2018 (Vol. 1: Long Papers), pp. 97–109. DOI: 10.18653/v1/p18-1010 · arXiv:1807.05127v1 · статус: verified (DBLP conf/acl/McCallumVVMR18; Crossref)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–8, Табл. 1–8, дод. A.1–A.5)

## 1. Проблема, яку розв'язує
Типування й лінкування сутностей «cast as prediction into a flat set of entity and type labels, neglecting the rich hierarchies over types and entities contained in curated ontologies» (Abstract, p. 1); попередні спроби врахувати ієрархію (Shimaoka et al. 2017) «yielded little improvement» і обмежені мілкими онтологіями: FIGER — 113 типів у 2 рівнях (§1, p. 1). Потрібні (а) ресурси з широкими й глибокими ієрархіями і (б) втрата, що вбудовує ієрархію у простір вкладень типів/сутностей.

## 2. Метод
**Ресурси (§2, p. 2–3):** MedMentions — 246 144 згадки з 3 704 анотацій PubMed, злінковані на UMLS (3.5 млн концептів, середня глибина 14.4, максимальна 43; UMLS не розрізняє типи й сутності); TypeNet — ручне вирівнювання 1 081 типу Freebase (з >20 сутностями) з 860 синсетами WordNet: 1 941 тип, глибина 14, середня 7.8; 13 parent-of, 727 child-of, 380 equivalence зв'язків; дерево доповнено ребрами FB→FB за умовними ймовірностями типів на 5 млн сутностей зі збереженням ациклічності (§2.2, p. 3). **Модель (§3–4):** CNN-енкодер згадки з контекстом і позиційними ознаками; mention-level typing — багатоміткова BCE над усіма типами, y_j = t_jᵀ m_F (§4.1, p. 4); entity-level typing — дистантна розмітка, MIML з LogSumExp-пулінгом по мішку згадок (§4.2, p. 4–5); linking — 100 кандидатів з alias-таблиці + косинус рядків, лінійна комбінація з нейронним балом, CE над кандидатами (§4.3, p. 5). **Ієрархічна втрата (§5, p. 5–6):** вкладення типів/сутностей навчаються як вузли графу знань з єдиним відношенням IS-A: білінійна s(c1,c2)=c1ᵀAc2 (RESCAL) або комплексна ComplEx-оцінка (асиметрична, для транзитивних відношень); для кожного позитивного ребра (child, parent) семплюються n негативних, BCE: L_struct = −log σ(s(c1,c2)) − Σ_N log(1−σ(s(c1,c2′))); L = L_type/link + γ L_struct (§5.2, p. 6). **Transitive:** без додаткової втрати — кожна сутність отримує додаткові мітки-предки (транзитивне замикання) (§6.1, p. 6). Вивід типів — як у Shimaoka: тип з найбільшою ймовірністю + інші понад поріг (дод. A.4, p. 13). Гібридизації в сенсі рубрики немає (CNN + вкладення міток; alias-таблиця — інстансний фільтр кандидатів для лінкування).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | inferred (P, R, W) / stated (G, M) |
- **P=none** — типування: BCE над усіма типами без звуження; лінкування: alias-таблиця дає 100 кандидатів на ЗГАДКУ (рядкова подібність) — інстансне звуження, не розбиття простору міток.
- **G=given-taxonomy** — WordNet/Freebase (TypeNet) і UMLS — зовнішні кураторські онтології (§2, p. 2–3).
- **R=3** — явний структурний доданок L_struct (KG-вкладення ребер IS-A з негативами), зважений γ, понад плоску BCE/CE; «Transitive» — розширення цілей предками (структура у ЦІЛЯХ, аналог «path labels»; без обмеження на модель → не R=2). Обидва — R=3-механізми; жодної факторизації/структурного виводу (не R=2/4).
- **W=none** — жодного зважування/схильностей; автори стверджують, що структура «aiding the classification of rarer types» (§1, p. 1; §6.2.1, p. 7 — «help our model predict lower frequency types»), але хвостових метрик немає; найближча альтернатива — augmentation (мітки-предки як додаткові позитиви) — на розсуд кодувального проходу.
- **M=text** — згадки в реченнях Вікіпедії, FIGER (W2M), PubMed-анотації (§6, p. 6–8).

## 4. Датасети й масштаб
| Колекція | L | N | Глибина | Джерело |
|---|---|---|---|---|
| FIGER (GOLD) / W2M train | 113 типів (§1, p. 1) / 112 (Table 3, p. 3) | — | 2 | §1, p. 1; §6.2, p. 6 |
| Wikipedia → TypeNet (entity-level typing) | 1 941 тип у ієрархії (1 081 Freebase + 860 WordNet); MAP лише по 1 081 Freebase-типах | 344 246 сутностей; low-data ≈150 000 прикладів (5 %) | 14 (avg 7.8) | Table 3–4, p. 3; §6.3, p. 7; A.4, p. 13 |
| MedMentions → UMLS (entity linking) | UMLS 3.5 млн концептів; 25 507 унікальних сутностей в анотаціях; 100 кандидатів/згадку | 246 144 згадки (199 977 / 24 026 / 22 141) | avg 14.4, max 43 | §2.1, p. 2; Table 1–2, p. 2–3 |
**max_L:** 1 941 (Table 3, p. 3: «TypeNet* 1,941 types, depth 14»; L_unit: all-nodes типової ієрархії, з яких оцінюються 1 081 Freebase-типів, §6.3, p. 7). Альтернативне прочитання: простір міток лінкування — UMLS (3.5·10^6 концептів, §2.1, p. 2), але модель ранжує лише 100 alias-кандидатів. Multi-label (типування), single-label (лінкування).

## 5. Метрики та ключові числа
Метрики: Accuracy / Macro-F1 / Micro-F1 (FIGER, Table 5); MAP по типах (TypeNet, Table 6); accuracy лінкування original / normalized (лише згадки з gold у кандидатах; макс. recall 81.82 %) (Table 7).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Acc / Macro-F1 / Micro-F1: CNN → +hierarchy | 57.0/75.0/72.2 → 58.4/76.3/73.6 | FIGER (GOLD) | Table 5, p. 6 |
| Acc / Macro-F1 / Micro-F1: CNN+Complex → +hierarchy (Shimaoka‡ з ручними ознаками: 59.6/78.9/75.3) | 57.2/75.3/72.9 → 59.7/78.3/75.4 | FIGER (GOLD) | Table 5, p. 6 |
| MAP full data: CNN / +hierarchy / +transitive / +both | 68.15 / 75.56 / 77.21 / 78.59 | Wikipedia-TypeNet | Table 6, p. 7 |
| MAP low data (5 %): CNN / +hierarchy / +transitive / +both | 51.72 / 54.82 / 57.68 / 58.74 | Wikipedia-TypeNet | Table 6, p. 7 |
| MAP full: CNN+Complex / +hierarchy / +transitive / +both | 69.83 / 72.86 / 72.18 / 77.21 | Wikipedia-TypeNet | Table 6, p. 7 |
| Відносний приріст MAP від ієрархії | +29 % | Wikipedia-TypeNet | §1, p. 2 |
| Linking acc original / normalized: tfidf / CNN / CNN+hier / CNN+Complex / CNN+Complex+hier | 61.09/74.66 · 67.42/82.40 · 67.73/82.77 · 67.23/82.17 · 68.34/83.52 | MedMentions | Table 7, p. 7 |
| Відносне зменшення помилки лінкування (абсолютне −1.1 %) | ≈6 % | MedMentions | §6.4, p. 8 |

## 6. Що бере огляд
- §8.4 / T8: рядок «Murty et al.: KG-link loss + transitive closure»: джерело штрафу — BCE над ребрами IS-A у просторі вкладень міток (білінійна/ComplEx) з негативними ребрами + мітки-предки в цілях; d_T у втраті — НІ (лише локальні ребра, без відстані); n_l — ні; multi-label; max L = 1 941 (all-nodes; 1 081 оцінюваних); partition — ні; текст; метрика приросту — MAP +10.4 п. (68.15 → 78.59, Table 6), Acc FIGER +2.5 п. — при тому, що базові моделі без структури «perform ~9 MAP worse» (§6.3.1, p. 7).
- §8.4 (текстова лінія до трансформерних HTC): один із найбільших багатоміткових прикладів R=3 (L≈2·10^3, глибина 14) до 2019; показує, що транзитивне замикання цілей само по собі дає більше, ніж явна втрата (77.21 vs 75.56 для CNN, Table 6) — аргумент для §8.6 (імпліцитна структура через цілі).
- §11 / T11 (номенклатури): TypeNet (1 941 тип, 1 081 FB + 860 WN, глибина 14, avg 7.8; потенційно 17k із повним WordNet — Table 3 note, p. 3), UMLS (3.5 млн концептів, avg depth 14.4, max 43), FIGER (113/112 типів, 2 рівні); MedMentions як корпус лінкування (246k згадок).
- §7.5 (ознаки міток): вкладення типів як вузлів графу знань (RESCAL/ComplEx) — попередник «label features» у XMC; спостереження, що ComplEx дає виграш на UMLS, а реальна білінійна — ні (§6.4, p. 8).
- §9 (хвіст): заявлений ефект на рідкісні типи (низькочастотні) без хвостових метрик; low-data режим (5 %) — приріст від структури більший (+7.0 п. MAP vs +10.4 п. при повних даних — абсолютно менший, відносно порівнянний).
- §12: MAP по типах (лише Freebase-рівень, щоб уникнути інфляції тривіальними «entity»-передбаченнями, §6.3, p. 7) — застереження про вибір рівня для оцінювання.

## 7. Цитати ≤15 слів
- «neglecting the rich hierarchies over types and entities contained in curated ontologies» (Abstract, p. 1)
- «previous attempts to incorporate hierarchical information yielded little improvement» (§1, p. 1)
- «Learning a hierarchy is analogous to learning embeddings for nodes of a knowledge graph» (§5.2, p. 6)
- «The structure can help our model predict lower frequency types» (§6.2.1, p. 7)
- «baseline models that do not incorporate any hierarchical information … perform ~9 MAP worse» (§6.3.1, p. 7)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, text⟩ підтверджена; опис індексу («R=3 з елементом R=2») — транзитивне замикання кодую як R=3-доданок у цілях, а не як жорстке обмеження (модель не примушується до консистентності батько–дитина на виводі).
- max_L: індекс 1 941 = Table 3, p. 3; фіксую альтернативу — UMLS 3.5 млн концептів у лінкуванні (§2.1, p. 2), де модель бачить лише 100 alias-кандидатів; оцінювані типи в TypeNet — 1 081 (§6.3, p. 7).
- Розбіжність усередині статті: FIGER — «113 types» (§1, p. 1; §6.2, p. 6) vs «Figer 112» (Table 3, p. 3). Не згладжую.
- Приріст від структури нерівний: для CNN «+transitive» > «+hierarchy» (77.21 vs 75.56), для CNN+Complex навпаки (72.18 vs 72.86); на MedMentions лише ComplEx-варіант дає значущий виграш (+1.11 п. normalized), реальна білінійна — +0.37 (Table 7, p. 7; §6.4, p. 8). Transitive closure на MedMentions не застосовано («difficulty incorporating it in our candidate generation», §6.4, p. 8).
- Нормалізований бал лінкування виключає згадки без gold у кандидатах; максимальний recall 81.82 % (Table 7 caption) — верхня межа задана alias-таблицею.
- Зв'язки: shimaoka2017 (базова лінія, attentive LSTM + ручні ознаки), nickel2011 RESCAL / trouillon2016 ComplEx (структурні моделі), vilnis2018 box / nickel2017 Poincaré (майбутня робота, §8), yaghoobzadeh2017 (типування), gupta2017 (спільне типування+лінкування); xu2022threestage — пізніше «ієрархічне label smoothing» для того самого завдання FET.
- Код і дані: github.com/MurtyShikhar/Hierarchical-Typing (p. 1); TypeNet — github.com/iesl/TypeNet; MedMentions — github.com/chanzuckerberg/MedMentions → code_available=true.
