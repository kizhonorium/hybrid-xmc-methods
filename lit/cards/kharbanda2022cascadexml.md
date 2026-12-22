# kharbanda2022cascadexml — CascadeXML: Rethinking Transformers for End-to-end Multi-resolution Training in Extreme Multi-label Classification

**Бібл.:** Kharbanda S., Banerjee A., Schultheis E., Babbar R. CascadeXML: Rethinking Transformers for End-to-end Multi-resolution Training in Extreme Multi-label Classification. NeurIPS 2022 (Advances in NeurIPS 35). arXiv: 2211.00640 · статус: verified (publisher-page)
**Повний текст:** прочитано повністю (lit/text/kharbanda2022cascadexml.txt, arXiv v1, 18 с.; вибірково: анотація, §1–4, Table 1–8). Сторінки — за маркерами в тексті.

## 1. Проблема, яку розв'язує
Трансформерні XMC-моделі (LightXML, XR-Transformer) використовують одне спільне представлення для всіх роздільностей дерева міток, тоді як AttentionXML тримає окремі ознаки на кожну роздільність, але потребує окремих BiLSTM (Table 1, p. 2). XR-Transformer дотреновує трансформер лише до 2^15 кластерів, заморожує, повторно кластеризує і перенавчає класифікатори на фіксованих ознаках (§1, p. 2). Мета — наскрізне багатороздільне навчання одного трансформера з окремими представленнями на роздільність.

## 2. Метод
Три компоненти (§3, p. 5): передтренована мовна модель Φ, з якої беруть [CLS]-ембединг на різних шарах a ∈ [A]; HLT H = R(1), …, R(T) із K_1 < … < K_T < L = K_{T+1} послідовно дрібнішими кластерами; лінійні класифікатори W(t) на кожен рівень. **Ключ:** мета-класифікатор рівня t читає ознаки з шару a_t трансформера (1 < a_1 < … < a_T < A) — ранні шари передбачають грубі кластери, останній — повну роздільність, з окремими картами уваги на кожну роздільність (§2–3, p. 3, 5). **Шортлист:** динамічний по роздільностях — top-k мета-міток рівня t уточнюються в їхніх дітей ∪ покриття істинних міток (teacher forcing) (Eq. 2–3, p. 5). **Втрата:** OVA-BCE над шортлистом на кожному рівні (Eq. 4), загальна ціль — зважена сума рівневих втрат, α(t) = |S(t)| / min_t |S(t)| (Eq. 5, p. 6); одна модель, один прямий прохід, наскрізне навчання без багатостадійності/повторної кластеризації. **HLT** будують збалансованим k-means по PIFA-репрезентаціях міток з TF-IDF, обираючи T рівнів із ⌊log₂ L⌋ (§2, p. 4–5); на Amazon-3M передостанній рівень має 2^16 кластерів (Table 7, p. 9). Ансамбль 3 моделей (BERT/RoBERTa/XLNet або 3 seed) (p. 7). Гібридизовано: навчене дерево міток + трансформер (рівні дерева ≙ шари) + опційно TF-IDF-ознаки в лінійних класифікаторах ([DNN ⊕ tf-idf]).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 3 | none | text | stated |
- **P = disjoint:** «The clusters C_k of each level form a disjoint partitioning of the clusters of the next» (§2, p. 4–5).
- **G = learned:** HLT з PIFA (TF-IDF) + збалансований k-means (§2, p. 5).
- **R = 3 (головна):** дерево задає рівневі втрати одного енкодера — «The overall objective is a weighted sum of the individual layer losses» (Eq. 5, p. 6); рівні дерева буквально прив'язані до шарів трансформера. Побічно R = 1: багатороздільний динамічний шортлист (Eq. 2–3, p. 5) і вивід O(T_dnn + d√L).
- **W = none:** механізму хвоста немає; заявляють кращий PSP над XR-Transformer/AttentionXML як наслідок архітектури (Table 6, p. 9).
- **M = text.**

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Wiki-500K | 501,070 | 1,779,881 | Table 8, Appendix A.1, p. 15 |
| Amazon-670K | 670,091 | 490,449 | Table 8, p. 15 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table 8, p. 15 |
| Wiki10-31K, AmazonCat-13K | (див. Table 8, p. 15) | | Table 3, p. 7 |
**max_L:** 2,812,281 (Amazon-3M, Table 8, p. 15; також Table 2, p. 7).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5, CascadeXML* [DNN ⊕ tf-idf], ансамбль 3 | 53.91 / 49.52 (XR-Transformer* 54.20 / 48.26) | Amazon-3M | Table 2, p. 7 |
| P@1, CascadeXML* лише DNN-ознаки | 52.75 (AttentionXML* 50.86) | Amazon-3M | Table 2, p. 7 |
| P@1 [DNN ⊕ tf-idf] | 81.13 (XR-Transformer* 79.40) | Wiki-500K | Table 2, p. 7 |
| P@1 [DNN ⊕ tf-idf] | 52.15 (XR-Transformer* 50.11) | Amazon-670K | Table 2, p. 7 |
| Одна модель: P@1 / год на 1 V100 / год на 4 GPU | 77.0 / 22.0 / 7.2 (XR-Transformer 78.1 / 29.2 / 12.5 на 8 GPU; LightXML 76.3 / 89.6) | Wiki-500K | Table 4, p. 8 |
| Одна модель: P@1 / год на 1 V100 | 48.8 / 7.5 (XR-Transformer 49.1 / 8.1) | Amazon-670K | Table 4, p. 8 |
| Вивід, мс/зразок | 16.9 (XR-Transformer 35.2; AttentionXML 130.5*) | Amazon-3M | Table 5, p. 8 |
| Вивід, мс/зразок | 16.0 / 16.6 (XR-Transformer 33.9 / 30.9) | Wiki-500K / Amazon-670K | Table 5, p. 8 |
| Навчання Amazon-3M | 24 год на одному A100 (X-Transformer: 9 моделей, 23 дні, 8 GPU) | Amazon-3M | §4, p. 7 |
| PSP@1 / PSP@5, ансамбль | 31.40 / 40.28 (XR-Transformer* 29.77 / 38.29) | Amazon-670K | Table 6, p. 9 |
| PSP@1 / PSP@5, ансамбль | 32.60 / 46.66 (XR-Transformer* 32.70 / 45.02) | Wiki-500K | Table 6, p. 9 |
| Абляція: 2^16 vs 2^15 кластерів vs без рескейлінгу, P@1 | 48.5 / 47.6 / 47.8 | Amazon-670K | Table 7, p. 9 |
Складність (T7): вивід — один прохід трансформера + послідовні шортлисти на T роздільностях: O(T_dnn + (|S(1)|+…+|S(T+1)|)·d) = O(T_dnn + d√L) для b-арного дерева з log_b L рівнями (§3, p. 6); навчання зводиться до вартості шортлисту O(√L) (§1, p. 1). Пам'ять: явно не заявлено (LightXML «не масштабується через GPU-пам'ять» на Amazon-3M, Table 2).

## 6. Що бере огляд
- §5/§6: найяскравіший приклад, коли ієрархія міток буквально визначає архітектуру енкодера (рівні ≙ шари); аргумент, що мультироздільність досяжна без ансамблів моделей на рівень.
- §7.3/7.4: трансформерний гібрид; порівняльна Table 1 (p. 2) як готова мініматриця «AttentionXML / LightXML / XR-Transformer / CascadeXML».
- §8.3 (індекс): динамічний багатороздільний шортлист з teacher forcing.
- §8.4 / T8: зважена сума рівневих BCE над HLT — джерело штрафу: роздільності дерева (не відстань), без d_T, без n_l, multi-label, max L 2.8M, partition-конвеєр, text, 5 колекцій; приріст: без рескейлінгу −0.7 P@1 (Table 7, p. 9).
- §8.5 / T9: диз'юнктне, PIFA-подібність, без таксономії, збалансований k-means, m = 1, T рівнів із ⌊log₂ L⌋, 2^16 кластерів на передостанньому рівні.
- T6, T7, T13.

## 7. Цитати ≤15 слів
- "they fail to keep separate feature representations for each resolution in a label tree" (Abstract, p. 1)
- "The overall objective is a weighted sum of the individual layer losses" (§3, p. 6)
- "taking only 24 hours to train on a single Nvidia A100 GPU" (§4, p. 7)
- "form a disjoint partitioning of the clusters of the next" (§2, p. 4–5)

## 8. Розбіжності, застереження, зв'язки
- Індексна підказка R = 3 підтверджена текстом (Eq. 5).
- На Amazon-3M найкращий P@1 має XR-Transformer* (54.20 vs 53.91), CascadeXML виграє P@3/P@5 і на Wiki-500K/Amazon-670K — «significantly outperforms» в анотації стосується не всіх метрик (T13).
- Заява «5–8% на PSP@3/5 над XR-Transformer» — відносна; абсолютно +2.0 PSP@5 на Amazon-670K (Table 6).
- Time-to-train у Table 4 порівнює різні бюджети GPU (4 vs 8).
- Зв'язки: AttentionXML, LightXML, XR-Transformer, Parabel/Bonsai; далі — MatchXML, ELIAS (цитує CascadeXML у ASTRA Table 2).
