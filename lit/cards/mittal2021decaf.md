# mittal2021decaf — DECAF: Deep Extreme Classification with Label Features (OvA-класифікатори з тексту мітки + плоский шортлістер на 2^17 кластерів)

**Бібл.:** Mittal A., Dahiya K., Agrawal S., Saini D., Agarwal S., Kar P., Varma M. DECAF: Deep Extreme Classification with Label Features. WSDM 2021, pp. 49–57. DOI: 10.1145/3437963.3441807; arXiv:2108.00368 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv-версія, 18 с.: анотація, §1–5, Табл. 1–6, додаток A.1–A.4 із Табл. 7–12)

## 1. Проблема, яку розв'язує
Провідні XML-методи (Astec, Bonsai, MACH, AttentionXML) «largely ignore label metadata such as textual descriptions of the labels» (Abstract, p. 1), а класичні представлювальні методи (сіамські мережі) не масштабуються до мільйонів міток. Задача — короткотекстові рекомендації товар→товар / сторінка→сторінка (3–10 слів у документі), де хвостові мітки з <5 прикладами домінують (§1, p. 1); треба зробити класифікатор мітки інформованим текстом мітки так, щоб рідкісні мітки «share classifier information with popular labels with which they share a token» (§3, p. 3), і водночас передбачати за частки мілісекунди.

## 2. Метод
Три компоненти (§3, p. 3): (1) легкий блок вбудовування тексту (токенні ембеддинги E + резидуальний шар; окремі екземпляри E_D для документів і E_L для міток); (2) OvA-класифікатор кожної мітки w_l = C_L(ẑ_l1, ẑ_l2) — комбінація вбудовування тексту мітки ẑ_l1 = E_L(z_l) і навчуваного вектора уточнення ẑ_l2, з поелементними вагами σ(α), σ(β) спільними для всіх міток (Fig. 3, p. 3); (3) шортлістер S = {C, H}: C — **збалансоване розбиття** L міток на K кластерів, H — K OvA мета-класифікаторів (p. 3–4). Кластери будуються «balanced hierarchical binary clustering [Parabel] … for 17 levels to generate K label clusters» над центроїдами міток c_l = Σ_{i: y_il=+1} x_i (§3.1, Module I, p. 4); «The hierarchy itself is discarded and each resulting cluster is now treated as a meta-label» (p. 4). Тобто дерево — лише інструмент побудови ПЛОСКОГО розбиття з величезним fan-out K = 2^17 ≈ 130K (2^15 для 131K-колекції, §4, p. 6). Навчання — 4-модульний DeepXML-конвеєр (§3.1, p. 4): Module I — мета-задача на K мета-мітках із обмеженою формою h_m = E_L(u_m), u_m = Σ_{l∈C_m} z_l (мета-текст = сума текстів міток кластера); Module II — перекластеризація за навченими центроїдами й донавчання шортлістера; Module III — ініціалізація ẑ_l2 = E z_l (дає +5–10 % проти випадкової, Tab 6, p. 4); Module IV — OvA-класифікатори за наближеною правдоподібністю L̃(Θ|S), що містить лише N·L·B/K ≪ N·L доданків (шортлист B кластерів, B ≈ 100), з гарантією Thm 3.1: надлишкова похибка O(s(1−r) ln(1/(s(1−r)))) при розрідженості s і повноті шортлиста r (p. 4). Вивід: s_l = σ(⟨w_l, x̂⟩)·σ(⟨h_m, x̂⟩) для l у топ-B кластерах (p. 4). Ансамбль із 3 екземплярів, що поділяють Module I (p. 5). Гібрид: навчена партиція міток (кластерний індекс) + нейронний енкодер + OvA.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | label-features | text | stated (P, G, W, M) / inferred (R) |
- **P=disjoint** — «a balanced clustering of the L labels» (p. 3): кожна мітка рівно в одному з K кластерів; ієрархія бінарного дерева відкидається, лишається плоска партиція з K = 2^17 (p. 4, 6). Ансамбль із 3 екземплярів дає між-екземплярне перекриття (Module II виконується незалежно, p. 5), як у Parabel T=3.
- **G=learned** — кластери з центроїдів документів c_l = Σ x_i (Module I) і перерахованих c_l = Σ E x_i (Module II), p. 4; жодної зовнішньої таксономії: автори прямо відкладають це — «other forms of label metadata, such as label hierarchies, could also lead to further gains» (§3, p. 3).
- **R=2** — партиція задає навчальні ЦІЛІ мета-класифікаторів (ỹ_im = +1, якщо будь-яка мітка кластера позитивна; Module I–II, p. 4), а на виводі оцінка факторизується як добуток мета- і листкової ймовірностей s_l = σ(⟨w_l,x̂⟩)·σ(⟨h_m,x̂⟩) (p. 4) — дворівневий PLT із fan-out 2^17, той самий клас, що AttentionXML/PECOS (рубрика R=2). Вторинна роль R=1: у Module IV шортлист лише звужує множину доданків структурно-сліпої логістичної втрати (L̃(Θ|S), p. 4), S заморожено. Підказка індексу давала R=1 — див. §8.
- **W=label-features** — головний внесок: w_l будується з тексту мітки ẑ_l1 (Fig. 3, p. 3), що «especially benefits tail labels» (§1, p. 1); квантильний аналіз Fig. 4 (p. 6): виграш найбільший у бінах хвостових міток; PSP@k як основна метрика. Жодного явного зважування/схильностей у втраті.
- **M=text** — короткі назви товарів/сторінок Вікіпедії, довготекстові версії у додатку (Table 7, p. 13).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131 073 | 294 805 | Table 7, p. 13 |
| LF-WikiSeeAlsoTitles-320K | 312 330 | 693 082 | Table 7, p. 13 |
| LF-WikiTitles-500K (товар→категорія) | 501 070 | 1 813 391 | Table 7, p. 13 |
| LF-AmazonTitles-1.3M | 1 305 265 | 2 248 619 | Table 7, p. 13 |
| LF-Amazon-131K / LF-WikiSeeAlso-320K / LF-Wikipedia-500K (довгий текст) | 131 073 / 312 330 / 501 070 | 294 805 / 693 082 / 1 813 391 | Table 7, p. 13 |
| LF-P2PTitles-300K (приватний, Bing) | 300 000 | 1 366 429 | Table 7, p. 13 |
| LF-P2PTitles-2M (приватний, Bing) | 1 640 898 | 2 539 009 | Table 7, p. 13 |
**max_L:** 1 640 898 (LF-P2PTitles-2M, Table 7, p. 13; приватний); найбільший публічний — 1 305 265 (LF-AmazonTitles-1.3M, Table 7). Індекс дає 1 300 000 з анотації — беру точні значення з Table 7. Хвіст: середньо 5,15 прикладів на мітку (131K), 4,68 (320K) — Table 7, p. 13; частка міток <5 прикладів не надрукована (є у sibling-статті ECLARE).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| PSP@1 / PSP@5 / P@1 / P@5, DECAF (Astec: 29.22 / 39.49 / 37.12 / 18.24) | 30.85 / 41.42 / 38.40 / 18.65 | LF-AmazonTitles-131K | Table 1, p. 5 |
| PSP@1 / PSP@5 / P@1 / P@5, DECAF (Astec: 13.69 / 17.50 / 22.72 / 11.43) | 16.73 / 21.01 / 25.14 / 12.86 | LF-WikiSeeAlsoTitles-320K | Table 1, p. 5 |
| PSP@1 / PSP@5 / P@1 / P@5, DECAF (Astec: 21.47 / 27.86 / 48.82 / 38.44) | 22.07 / 29.30 / 50.67 / 40.35 | LF-AmazonTitles-1.3M | Table 1, p. 5 |
| PSP@1 / PSP@5, PfastreXML (вище за DECAF на хвості!) | 28.71 / 32.51 | LF-AmazonTitles-1.3M | Table 1, p. 5 |
| Час виводу GPU (CPU), мс | 0.10 (1.15) / 0.09 (0.97) / 0.16 (1.73); AttentionXML 5.19 / 7.08 / 29.53 | 131K / 320K / 1.3M | Table 1, p. 5 |
| PSP@1 / PSP@5 / P@1 / P@5 / C@20, DECAF (Astec 32.75 / 41.0 / 36.34 / 28.74 / 95.3) | 36.65 / 45.15 / 40.27 / 31.45 / 93.08 | LF-P2PTitles-2M | Table 2, p. 6 |
| P@1 / PSP@1, DECAF vs AttentionXML (нестандартна версія) | 73.96 / 32.13 vs 82.73 / 34.00 | LF-Wikipedia-500K | Table 10, p. 15–16 |
| P@1 / PSP@1, DECAF vs Bonsai | 44.21 / 19.29 vs 40.97 / 16.58 | LF-WikiTitles-500K | Table 10, p. 15–16 |
| Шортлістер: PSP@1 / R@20 DECAF vs +HNSW vs +Parabel-shortlist | 30.85 / — vs 29.55 / 48.82 vs 24.88 / 39.36 | LF-AmazonTitles-131K | Table 5, p. 8 |
| Додавання тексту міток до Parabel: PSP@1 9.24 → 12.96; Bonsai 10.69 → 13.63; DiSMEC 10.56 → 12.46 | +1.5–3.7 п. | LF-WikiSeeAlsoTitles-320K | Table 4, p. 7 |
| Повнота шортлиста | 80 % при ≈50 мітках, 85 % при ≈100 | (Fig. 6) | §3.1, p. 4 |
| Складність навчання OvA | O(N D L) → O(N D log L); за мініпакет O(M D² log² L) | — | §1, p. 2; App. A.2, p. 11–12 |
| Складність виводу | O(K D) (K = 2^17 кластерів; 0.2 мс GPU / 2 мс CPU на 1.3M) | — | App. A.2, p. 11; §3, p. 4 |

## 6. Що бере огляд
- §5 (еволюція) / §7.5: відкриває лінію «ознаки міток» у групі Варми (DECAF → ECLARE → GalaXC → SiameseXML/NGAME → DEXA → OAK): текст мітки як ініціалізація й складова класифікатора; спадкоємець Parabel-кластеризації, але з ПЛОСКОЮ партицією величезного fan-out замість глибокого дерева.
- §7.3 / T6: ⟨disjoint, learned, 2, label-features, text⟩; hybrid=true (партиція міток + нейронний енкодер + OvA); partition_pipeline=true; max L = 1 640 898.
- §8.3 / §8.5 / T9: диз'юнктність — так (ансамбль ×3 — між-екземплярне перекриття); подібність — центроїди документів (обрано замість тексту міток: «Clustering labels using label centroids gave superior performance than using other representations such as label text», p. 4); задана таксономія — ні; баланс — збалансоване бінарне дерево на 17 рівнів, ієрархія відкидається; m=1; вартість побудови O(L D log K) (App. A.2, p. 12); вплив на хвіст — Table 5 (p. 8): заміна на Parabel-шортлист (малий fan-out) втрачає 6 п. PSP@1 і 9,5 п. R@20; ключова теза: «massive fanout of K = 2^17 ≈ 130K clusters whereas existing approaches either use much fewer (upto 8K)» (§4, p. 7).
- §7.8 / T7: формули складності вище; 22× швидший вивід за глибокі XML (Abstract).
- §9 / T8-хвіст: PSP-виграш на хвості пояснюється колаборативним навчанням через спільні токени (Fig. 4, p. 6), але на 1.3M PfastreXML має вищий PSP@1/PSP@5 (Table 1) — обмеження, яке варто зафіксувати в §9.
- §11 / T10: LF-* колекції репозиторію XMC (перші «label-feature» бенчмарки; Table 7, p. 13); §12 / T12: P@k, PSP@k, nDCG/PSN у додатку; C@20 (покриття) для приватних.

## 7. Цитати ≤15 слів
- «they largely ignore label metadata such as textual descriptions of the labels» (Abstract, p. 1)
- «The hierarchy itself is discarded and each resulting cluster is now treated as a meta-label» (§3.1, p. 4)
- «other forms of label metadata, such as label hierarchies, could also lead to further gains» (§3, p. 3)
- «a massive fanout of K = 2^17 ≈ 130K clusters» (§4, p. 7)
- «gains were more prominent on the data-scarce tail-labels» (§4, p. 7)

## 8. Розбіжності, застереження, зв'язки
- R: підказка індексу (xmc-tree-hybrid) — R=1. Кодую R=2, бо партиція задає навчальні цілі мета-класифікаторів (Module I–II) і факторизує оцінку на виводі як добуток σ(h_m)·σ(w_l) — структурно той самий дворівневий PLT, що AttentionXML/PECOS (рубрика → R=2). Проте факторизація мілка (один рівень, ієрархія відкинута), а у Module IV структура лише обмежує доданки втрати (R=1). Залишаю на арбітраж кодувального проходу; для T6 позначити «R=2 (мілкий PLT), вторинно 1».
- max_L: індекс 1 300 000 (анотація) → текст 1 305 265 публічно і 1 640 898 приватно (Table 7, p. 13).
- Граф/ієрархія міток НЕ використовується; кластери — з центроїдів документів, не з тексту міток (експериментально гірше, p. 4).
- GLaS не увійшов до порівняння: «their code was not publicly available» (§4, p. 5).
- Table 10: AttentionXML на LF-Wikipedia-500K рахувався на нестандартній версії датасету (p. 15) — числа не зіставні напряму.
- Хвостова перевага не універсальна: PfastreXML > DECAF за PSP@1 на LF-AmazonTitles-1.3M (28.71 vs 22.07, Table 1, p. 5).
- Код: https://github.com/Extreme-classification/DECAF (Abstract) → code_available=true.
