# zhang2021xrtransformer — Fast Multi-Resolution Transformer Fine-tuning for Extreme Multi-label Text Classification (XR-Transformer)

**Бібл.:** Zhang J., Chang W.-C., Yu H.-F., Dhillon I. S. Fast Multi-Resolution Transformer Fine-tuning for Extreme Multi-label Text Classification. NeurIPS 2021. arXiv: 2110.00685 · статус: verified (publisher-page)
**Повний текст:** прочитано повністю (lit/text/zhang2021xrtransformer.txt, arXiv v2, 17 с.; вибірково: анотація, §1–3, Table 1–3, 6, 11). Сторінки — за маркерами в тексті.

## 1. Проблема, яку розв'язує
Дотренування трансформерів на XMC надто дороге: пряме дотренування на L мітках лінійне за часом і пам'яттю, а X-Transformer/LightXML дотреновують на ~L/100 кластерах (B ≤ 100), що на Amazon-3M і Wiki-500K коштує X-Transformer 23 і 25 днів на 8 V100 (§1, p. 2). Більші кластери прискорюють, але втрачають інформацію при агрегації міток (Fig. 1, p. 3).

## 2. Метод
Рекурсивне застосування тристадійного каркасу PECOS (розбиття → шортлист → ранжування) до самої задачі шортлисту, доки вихід не стане малим (L/B^D) (§3, p. 4). (a) **HLT (hierarchical label tree):** ознаки міток Z — векторизатор тексту міток або PIFA (Positive Instance Feature Aggregation) з TF-IDF, збалансований k-means (k = B) зверху вниз; дерево представлено індексними матрицями C(t) ∈ {0,1}^{K_t×K_{t−1}}, K_D = L (§3, p. 4). (b) **Багатороздільні цілі:** Y(t) = binarize(Y(t+1)·C(t+1)) (Eq. 5, p. 5); щоб не втрачати «скільки позитивних нащадків у кластері», вводять матриці релевантності R(t) = R(t+1)·C(t+1) з рядковою ℓ1-нормалізацією і вагою α для негативів (Eq. 6, p. 5) — cost-sensitive навчання, індуковане HLT. (c) **Шортлист:** на рівні t навчають лише на дітях top-k передбачених кластерів батьківського рівня ∪ дітях позитивних (Eq. 7–8, p. 5). (d) **Ціль рівня t:** Σ_i Σ_{ℓ: M(t)≠0} R̂(t)_{iℓ} L(Y(t)_{iℓ}, W(t)_ℓ^T Φ(x_i,Θ)) + λ‖W(t)‖² (Eq. 9, p. 5); один і той самий трансформер Θ дотреновується від низької роздільності до високої, ініціалізуючись з θ(t−1)* (p. 6); W(t) бутстрапиться розв'язком (11) на CPU (LIBLINEAR) (p. 7). (e) Після дотренування — уточнене HLT на конкатенації TF-IDF + щільних ембедингів, лінійні ранжувальники (XR-Linear) і beam search (p. 7). Ансамбль із 3 моделей. Гібридизовано: навчене дерево + трансформерний енкодер + розріджені й щільні ознаки в лінійних ранжувальниках.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 3 | none | text | stated |
- **P = disjoint:** збалансований k-means, індексні матриці C(t) призначають кожну мітку одному кластеру на кожному рівні (§3, p. 4).
- **G = learned:** HLT будується з PIFA/векторизованих ознак міток кластеризацією; таксономію не використовують (§3, p. 4).
- **R = 3 (головна):** структура входить у loss — «relevance matrices are recursively induced by the HLT structure» (p. 5), Eq. 6 і Eq. 9; серія рівневих цілей для одного енкодера; абляція Table 6 (p. 10): без cost-sensitive P@1 на Amazon-3M 50.2 → 52.6 з ним. Побічно R = 1: шортлист/beam search дає O(B log_B L) кандидатів (p. 4) та O(T_dnn + k·d·log L) на виводі (p. 7).
- **W = none:** механізму хвоста немає; PSP@k лише звітується (Table 11, p. 17).
- **M = text.**

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Eurlex-4K | 3,956 | 15,449 | Table 1, p. 7 |
| Wiki10-31K | 30,938 | 14,146 | Table 1, p. 7 |
| AmazonCat-13K | 13,330 | 1,186,239 | Table 1, p. 7 |
| Wiki-500K | 501,070 | 1,779,881 | Table 1, p. 7 |
| Amazon-670K | 670,091 | 490,449 | Table 1, p. 7 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table 1, p. 7 |
**max_L:** 2,812,281 (Amazon-3M, Table 1, p. 7).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5 (XR-Transformer*, ансамбль 3) | 54.20 / 50.81 / 48.26 | Amazon-3M | Table 2, p. 8 |
| P@1 X-Transformer* / AttentionXML* / LightXML* | 51.20 / 50.86 / – (GPU OOM) | Amazon-3M | Table 2, p. 8 |
| P@1 | 79.40 (AttentionXML* 76.74, LightXML* 77.89) | Wiki-500K | Table 2, p. 8 |
| P@1 | 50.11 (LightXML* 49.32) | Amazon-670K | Table 2, p. 8 |
| Навчання, год (XR-Transformer-3 / X-Transformer-9 / AttentionXML-3 / LightXML-3) | 29.3 / 542.0 / 54.8 / – | Amazon-3M | Table 3, p. 8 |
| Навчання, год | 38.0 / 557.1 / 37.6 / 271.3 | Wiki-500K | Table 3, p. 8 |
| Навчання, год | 10.5 / 514.8 / 24.2 / 159.0 | Amazon-670K | Table 3, p. 8 |
| P@1 без CS / з CS (одна модель) | 50.2 / 52.6 | Amazon-3M | Table 6, p. 10 |
| PSP@1 / PSP@5 | 20.52 / 25.79 (PfastreXML 21.38 / 24.52) | Amazon-3M | Table 11, p. 17 |
| PSP@1 | 35.76 (AttentionXML* 30.69) | Wiki-500K | Table 11, p. 17 |
| PSP@1 | 36.16 (AttentionXML* 30.25) | Amazon-670K | Table 11, p. 17 |
Складність (T7): пряме дотренування — час і пам'ять лінійні в L (§1, p. 2); кластерне — у найкращому разі O(√L) при K = √L (§2, p. 3); рекурсивне — O(B) кандидатів на рівень, разом O(B log_B L) (p. 4); вивід O(T_dnn + k·d·log L), k — beam, d — розмірність конкатенованих ознак (p. 7). Обладнання: p3.16xlarge, 8 V100 (Table 4, p. 8). Анотація: на Amazon-3M 20× швидше за X-Transformer, P@1 51 → 54.

## 6. Що бере огляд
- §5/§6: еталон деревного покоління з трансформерним енкодером; опорна точка для DEXML/RAEXMC/PINA/MatchXML.
- §7.3/7.4: один енкодер, прогресивно дотренований на всіх рівнях (протилежність AttentionXML із D енкодерами; p. 7).
- §8.3: HLT як індекс (шортлист, beam search) — механізм сублінійності №1.
- §8.4 / T8: **ієрархічно-обізнана втрата** — джерело штрафу: ваги релевантності, індуковані агрегацією по дереву (кількість позитивних нащадків, ℓ1-нормалізовані); метрику d_T не використовує; n_l не враховує; multi-label; max L 2.8M; так, у partition-конвеєрі; text; 6 колекцій; приріст P@1 +2.4 на Amazon-3M (Table 6, p. 10).
- §8.5 / T9: диз'юнктне, подібність — PIFA/текст міток, таксономію не враховує, збалансований k-means (B-арний), m = 1, повторна побудова після дотренування (refined HLT), вплив на хвіст — PSP звітується.
- T6, T7, T13.

## 7. Цитати ≤15 слів
- "recursively fine-tuning transformer models on a series of multi-resolution objectives" (Abstract, p. 1)
- "the relevance matrices are recursively induced by the HLT structure" (§3, p. 5)
- "the total number of considered labels is O(B log_B (L))" (§3, p. 4)
- "XR-Transformer trains the same transformer encoder progressively on all layers of the tree" (§3, p. 7)

## 8. Розбіжності, застереження, зв'язки
- **Арбітраж індексу (R = 1 у xmc-dense-llm vs R = 3 у xmc-tree-hybrid):** розв'язано на користь R = 3 — Eq. 6/9 і абляція Table 6 показують, що дерево є доданком loss (cost-sensitive ваги), а не лише індексом; R = 1 залишено як побічну роль.
- Стаття не вживає слово «таксономія»; структура — HLT з кластеризації.
- Ті самі числа XR-Transformer* відтворені в JMLR-статті PECOS (yu2022pecos, Table 3–4) — не подвоювати в T13.
- Wiki-500K L = 501,070 (тут) vs 501,008 (AttentionXML).
- Зв'язки: PECOS/XR-Linear (каркас), X-Transformer, LightXML, AttentionXML; наступники CascadeXML, MatchXML.
