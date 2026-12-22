# liang2024mhe — Multi-Head Encoding (MHE): факторизація екстремального виходу у добуток коротких «локальних» голів (MHP / MHC / MHS)

**Бібл.:** Liang D., Zhang H., Yuan D., Zhang M. Multi-Head Encoding for Extreme Label Classification. IEEE TPAMI, 2024 (arXiv: 2412.10182, v1 13 Dec 2024; «Published in IEEE TPAMI 2024» за коментарем arXiv) · DOI: не знайдено · статус: verified (arXiv API)
**Повний текст:** прочитано повністю (arXiv v1, 21 с.: анотація, §1–6, Табл. 1–3, 5, 6, Fig. 1–3, 7; додатки — лише Table 11, G.2; теореми §5 і додатки A–F прочитано вибірково)

## 1. Проблема, яку розв'язує
«Classifier Computational Overload Problem (CCOP)»: при C міток вихідний шар має O(C·|F|) параметрів і нелінійних операцій, де |F| ≈ 1K (§3, p. 3, fn. 1); для XSLC/XMLC/претренування (розпізнавання облич з мільйонами ідентичностей) це робить one-hot класифікатор непрактичним (§1, p. 1). Існуючі виходи: семплінг softmax, hierarchical softmax, HLT/PLT, кластеризація міток (Parabel, X-Transformer, LightXML) — «complex» і потребують передобробки простору міток (§2, p. 2).

## 2. Метод
**MHE**: індекс мітки i ∈ {1..C} розкладається у координати H-вимірної ґратки (Eq. 4, p. 3): one-hot Y_i ≈ Kronecker-добуток H коротких one-hot векторів довжин |O^1|,…,|O^H| з ∏|O^h| ≥ C; кожна «голова» W^h над спільним ознаковим виходом F навчається на своїй локальній мітці; на виводі глобальний прогноз відновлюється з локальних argmax-ів (Fig. 2, p. 3). Кількість параметрів класифікатора падає з O(C·|F|) до O(Σ_h |O^h|·|F|) — «reduces the computational load geometrically» (Abstract, p. 1). Три реалізації (§4, pp. 4–5): **MHP** (XSLC) — добуток голів, «MHP is 17× faster than OHE» при 1 M міток (Fig. 7a, p. 10); **MHC** (XMLC) — каскад: голова 1 дає top-K «грубих» координат, які утворюють кандидатний набір C_1 для голови 2; вихід Õ^h = добуток вбудованого Ỹ^{h−1} і O^h, далі top-K, і так до голови H (§4.2, p. 5) — «a coarse-to-fine hierarchical prediction method», що «does not require preprocessing techniques like HLT or label clustering» (§4.2, p. 5); у XMLC-експериментах H=2 з довшою «головною» головою, напр. {5630; 89} для Wiki-500K, {8377; 80} для Amazon-670K, {8761; 321} для Amazon-3M (Table 3, p. 9; §6.2, p. 8); **MHS** (претренування) — оновлюються лише голови, де лежать позитивні мітки (+ негативні голови з батчу) (§4.3, p. 5). Теорія (§5, pp. 6–7): узагальнення низькорангової апроксимації з Frobenius-норми на крос-ентропію — MHE «approximately equivalent to that of the vanilla classifier» (Abstract), звідки висновок, що «label preprocessing techniques, e.g., HLT and label clustering», не є необхідними (p. 7). **Гібридизації** в сенсі рубрики немає: енкодер (BERT-подібний для тексту, ResNet для зображень) + факторизований вихідний шар; жодного явно побудованого індексу/дерева.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | none | 2 | none | text | inferred (P, G, R, W) / stated (M — текстові XMLC-колекції; окремо image) |
- **P=disjoint** (арбітраж «learned-index vs disjoint»): координата голови 1 ділить C міток на |O^1| неперетинних груп по |O^2| послідовних індексів (Eq. 4, p. 3; Table 3, p. 9), кожна мітка — рівно в одній групі; але розбиття задане ІНДЕКСНОЮ АРИФМЕТИКОЮ, а не навчене — «MHC allows arbitrary partitioning of the label space» (§6.2, p. 8), тому НЕ learned-index (індекс не навчається, ELIAS-тип виключено). Особливість: голова 2 — спільний класифікатор «позиції в групі» для ВСІХ груп (тензорна факторизація виходу, не дерево з класифікаторами у вузлах).
- **G=none** — ні заданої таксономії, ні навченої структури: групи довільні за порядком індексів, «does not require … HLT or label clustering» (§4.2, p. 5).
- **R=2** — факторизація вбудована у навчальну ціль: кожна голова навчається на локальних мітках, а глобальна мітка є Kronecker-добутком локальних (Eq. 4–6, pp. 3–4); каскад MHC — top-down по головах (§4.2, p. 5). Це той самий клас «випадкове/довільне розбиття як жорстке обмеження», куди рубрика відносить MACH (хешовані мета-мітки). Альтернативне прочитання R=0 (низькоранговий вихідний шар, як самі автори трактують у §5) — див. §8. Індексна підказка давала R=0.
- **W=none** — жодного зважування, пропенсіті, ознак міток; хвіст не аналізується.
- **M=text** для XMLC-частини (6 текстових колекцій з BERT-подібним енкодером, Table 2, p. 8); окремі image-експерименти: VOC2007/COCO2014 як label powerset (2^20 / 2^80, Table 1, p. 7), CIFAR-100 (Fig. 5c, p. 7), обличчя MS1MV2/MS1MV3 (Table 5, p. 9). Не cross-modal — модальність не змішується.

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Eurlex-4K | 3 956 | 15 449 | Table 11, p. 20 |
| Wiki10-31K | 30 938 | 14 146 | Table 11, p. 20 |
| AmazonCat-13K | 13 330 | 1 186 239 | Table 11, p. 20 |
| Amazon-670K | 670 091 | 490 449 | Table 11, p. 20 |
| Wiki-500K | 501 070 | 1 779 881 | Table 11, p. 20 |
| Amazon-3M | 2 812 281 | 1 717 899 | Table 11, p. 20 |
| VOC2007 / COCO2014 (label powerset, image) | 2^20 / 2^80 (номінально) | — | Table 1, p. 7 |
| MS1MV2 / MS1MV3 (обличчя, претренування MHS) | — (не прочитано) | — | Table 5, p. 9 |
**max_L:** 2 812 281 (Amazon-3M, Table 11, p. 20; Table 2, p. 8). L_unit: плоскі мітки. Номінальний простір powerset 2^80 для COCO (Table 1, p. 7) — не фактичні мітки, а розмір закодованого простору; у max_L не враховано (зафіксовано в notes).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5, MHC-3 (AttentionXML 50.86 / 48.00 / 45.82; X-Transformer 51.20 / 47.81 / 45.07) | 53.12 / 49.54 / 47.05 | Amazon-3M | Table 2, p. 8 |
| P@1 / P@3 / P@5, MHC-3 (LightXML 77.78 / 58.85 / 45.57; AttentionXML 76.95 / 58.42 / 46.14) | 79.74 / 60.90 / 47.21 | Wiki-500K | Table 2, p. 8 |
| P@1 / P@3 / P@5, MHC-3 (LightXML 49.10 / 43.83 / 39.85; XML-CNN 33.41 / 30.00 / 27.42; AnnexML 42.09 / 36.61 / 32.75) | 49.84 / 44.42 / 40.32 | Amazon-670K | Table 2, p. 8 |
| P@1 / P@5, MHC-3 (LightXML 89.45 / 69.85) | 89.51 / 70.35 | Wiki10-31K | Table 2, p. 8 |
| P@1 / P@5, MHC-3 (LightXML 96.77 / 68.70) | 96.81 / 68.75 | AmazonCat-13K | Table 2, p. 8 |
| P@1 / P@5, MHC-3 (LightXML 87.63 / 63.36) | 87.94 / 63.78 | Eurlex-4K | Table 2, p. 8 |
| Одна модель: P@1 / P@3 / P@5, MHC {5630;89} (LightXML 76.19 / 57.22 / 44.12; AttentionXML 75.01 / 56.49 / 44.41) | 78.38 / 59.53 / 46.04 | Wiki-500K | Table 3, p. 9 |
| Одна модель: P@1 / P@3 / P@5, MHC {8377;80} (LightXML 47.14 / 42.02 / 38.23) | 47.82 / 42.58 / 38.57 | Amazon-670K | Table 3, p. 9 |
| Одна модель: P@1 / P@3 / P@5, MHC {8761;321} | 50.26 / 47.34 / 44.58 | Amazon-3M | Table 3, p. 9 |
| Навчання (год, 1× V100): AttentionXML-3 / X-Transformer-9 / LightXML-3 / MHC-3 / MHC-3 паралельно на 8× V100 | 37.6 / 557.1 / 271.3 / 31.5 / 31.3 | Wiki-500K | Table 6, p. 10 |
| Навчання (год): AttentionXML-3 / X-Transformer-9 / LightXML-3 / MHC-3 / MHC-3 (8 V100) | 24.2 / 514.8 / 159.0 / 20.7 / 8.5 | Amazon-670K | Table 6, p. 10 |
| Навчання (год): AttentionXML-3 / X-Transformer-9 / LightXML-3 / MHC-3 / MHC-3 (8 V100) | 54.8 / 542.0 / – / 44.8 / 28.1 | Amazon-3M | Table 6, p. 10 |
| Швидкість при 1 M міток: MHP / MHE / MHS vs OHE | 17× / 4× / 8× | синтетика, Fig. 7a | p. 10 |
| Точність окремих голів (image, powerset) | >90 %, до 99.5 % (Head 1, VOC2007) | VOC2007 / COCO2014 | Fig. 6, p. 8 |

## 6. Що бере огляд
- §7.3 / §7.4 / T6: ⟨disjoint, none, 2, none, text⟩, hybrid=false, partition_pipeline=false; «нульова передобробка» — контрприклад до тези, що масштабування трансформера потребує навченого дерева/кластеризації (пор. Renee: повний OvA без дерева; MHE: факторизований вихід без дерева). Спорідненість з MACH (хешування міток у мета-мітки) і hierarchical softmax із довільним деревом — MHE є «product code» над індексами.
- §7.8 / T7: параметри виходу O(Σ_h |O^h|·|F|) замість O(C·|F|); Table 6 — прямі години навчання на V100 для 5 методів × 6 колекцій (найповніша порівняльна таблиця вартості серед карток пакета); число моделей в ансамблі позначено (AttentionXML-3, X-Transformer-9, LightXML-3, MHC-3).
- §8.3 / §8.6 (імпліцитна ієрархія): MHC — дворівнева coarse-to-fine схема без семантики груп; емпірично не гірша за семантичні кластери → аргумент для §13 «чи потрібна семантика розбиття?».
- §11 / T10: 6 стандартних XMLC колекцій (Table 11, p. 20) + image/face; нестандартні «powerset» задачі (2^80) — зафіксувати як приклад номінального L.
- §12 / T12: лише P@1/3/5; PSP/nDCG відсутні.
- §13 / T13: Table 3 наводить для X-Transformer однакові числа 44.8 / 40.1 / 34.6 і для Wiki-500K, і для Amazon-670K — ймовірна помилка (X-Transformer на Amazon-670K не відтворювався, за LightXML Table 3); LightXML-3 = 271.3 год на Wiki-500K (Table 6) проти 34.33 год/модель у самому LightXML (Table 6 LightXML) — різні відтворення.

## 7. Цитати ≤15 слів
- «MHE decomposes extreme labels into the product of multiple short local labels» (Abstract, p. 1)
- «This reduces the computational load geometrically» (Abstract, p. 1)
- «MHC is a coarse-to-fine hierarchical prediction method» (§4.2, p. 5)
- «does not require preprocessing techniques like HLT or label clustering» (§4.2, p. 5)
- «MHC allows arbitrary partitioning of the label space» (§6.2, p. 8)

## 8. Розбіжності, застереження, зв'язки
- **P: індексна підказка — learned-index; description_uk — «факторизований індекс, що вивчається спільно з моделлю».** Текст: розклад мітки за Eq. 4 — фіксована індексна арифметика («arbitrary partitioning», §6.2), навчаються лише класифікатори голів; індекс не навчається → P=disjoint (групи голови 1), G=none.
- **R: підказка — 0.** Перекодовано на R=2, бо факторизація виходу задає структуру навчальної цілі (по-головні втрати над локальними мітками, каскадний вивід) — аналог MACH/hierarchical softmax з довільним деревом, який рубрика кодує R=2. Альтернатива R=0 («низькоранговий вихідний шар», §5) правдоподібна, якщо кодувальний прохід вирішить, що довільне розбиття без семантики не є «структурою міток». Прапорець.
- **M:** підказка — «modality-agnostic». Для T6 кодую text (XMLC-частина, порівняння з XMC-методами); image-експерименти окремі, не cross-modal.
- max_L: індекс — null; текст — 2 812 281 (Amazon-3M). Номінальний powerset 2^80 (COCO) не рахую.
- Числа базових методів у Table 2 (AnnexML, XML-CNN, Parabel, …) збігаються з таблицями X-Transformer/LightXML (успадковані з AttentionXML) — не незалежне відтворення; XR-Linear і X-Transformer на Amazon-3M — з їхніх статей.
- Version: arXiv v1 (грудень 2024); TPAMI-версія може відрізнятися нумерацією сторінок/таблиць.
- Код: https://github.com/Anoise/MHE (Abstract, p. 1) → code_available=true.
- Зв'язки: medini2019mach (хешування міток — найближчий родич), morin2005hsoftmax (довільне дерево), jain2023renee (інший «без дерева» контраргумент), jiang2021lightxml / chang2020xtransformer / you2019attentionxml (порівняння й Table 6), yu2022pecos (XR-Linear у Table 2).
