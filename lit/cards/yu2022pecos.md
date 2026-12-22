# yu2022pecos — PECOS: Prediction for Enormous and Correlated Output Spaces

**Бібл.:** Yu H.-F., Zhong K., Zhang J., Chang W.-C., Dhillon I. S. PECOS: Prediction for Enormous and Correlated Output Spaces. Journal of Machine Learning Research 23(98):1–32, 2022. arXiv: 2010.05878 (v2, 2022-01-18) · статус: verified (publisher-page; JMLR без DOI)
**Повний текст:** прочитано повністю (lit/text/yu2022pecos.txt, arXiv v2, ~24 с. основного тексту; вибірково: анотація, §1–3.1, §6, Table 1–5). Сторінки — за маркерами в тексті arXiv-версії.

## 1. Проблема, яку розв'язує
Прогноз у величезних (мільйони–мільярди) вихідних просторах з довгим хвостом: на Wiki-500K лише 2.1% міток мають >100 навчальних прикладів (Fig. 1, p. 2). Лінійний OvA (one-vs-rest) — час L×T_binary, модель O(dL), вивід Ω(dL): для Wiki-500K ≈ 29 місяців на 1 CPU і ≈ 5 TB моделі (§1, p. 4). Потрібен модульний каркас, що використовує кореляції між мітками для сублінійності й пом'якшення розрідженості.

## 2. Метод
Тристадійний каркас **XMR (eXtreme Multilabel Ranking)** (§2, p. 5): (i) **семантичне індексування міток** — кластеризація міток у K ≪ L кластерів за репрезентаціями PIFA (сума ознак позитивних прикладів, p. 6), PIFA + ознаки міток (LF), або текст міток; Algorithm 1 — рекурсивне B-арне (сферичне) k-means, O(nnz(Z) × log_B K × #iter) замість лінійного в K (p. 6–7); (ii) **машинно-навчене зіставлення** g(x,k) — прогноз релевантних кластерів (індукована XMR-підзадача розміру K); (iii) **ранжування** h(x,ℓ) лише міток у top-b кластерах; важкі негативи для ранжувальника беруть із того самого кластера (§2.1, p. 5). **XR-LINEAR** (§3, p. 12–15) — рекурсивна реалізація з D індексних матриць C(t) (збалансована ієрархічна кластеризація, K_t = B^t), лінійними матчерами/ранжувальниками (LIBLINEAR), схемами негативів TFN/MAN, beam search і doubly-sparse структурами ваг; при D = 1 — vanilla OvA, при D = 2 — плоский PECOS (p. 13); Parabel — окремий випадок (PIFA + B = 2 + TFN, p. 18–19). **XR-TRANSFORMER** — та сама рекурсія з трансформерними матчерами (§4). Гібридизовано: навчене дерево-індекс + лінійний або нейронний матчер + ранжувальник на розріджених/щільних ознаках; як альтернативний індекс згадано approximate kNN (p. 4).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 1 | none | text | stated |
- **P = disjoint:** «each label is assigned to exactly one label cluster» при k-means; перекривна кластеризація — лише напрям майбутньої роботи (§2.1.3, p. 7).
- **G = learned:** індекс будується кластеризацією PIFA/LF-репрезентацій (§2.1, p. 5–7); каркас *допускає* задану ієрархію («this hierarchy can be directly used within XR-LINEAR», §3, p. 14), але в експериментах її немає → uses_given_taxonomy = false.
- **R = 1:** індекс будують офлайн до навчання, він скорочує кандидатів для матчера/ранжувальника і дає O(log L) вивід (§2, p. 5; §3.1, p. 15); у цілі матчера/ранжувальника структури немає (кластерні цілі та внутрішньокластерні негативи — індексна роль).
- **W = none:** явного механізму хвоста немає; заявлений ефект — «інформація від головних міток передається хвостовим» через спільні кластери (99.4% із 8,192 кластерів Wiki-500K мають >100 прикладів, p. 5) — це аргумент розбиття, не W-механізм.
- **M = text** (XMR із текстовим входом; каркас загальний).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Eurlex-4K | 3,956 | 15,449 | Table 2, p. 20 |
| Wiki10-31K | 30,938 | 14,146 | Table 2, p. 20 |
| AmazonCat-13K | 13,330 | 1,186,239 | Table 2, p. 20 |
| Wiki-500K | 501,070 | 1,779,881 | Table 2, p. 20 |
| Amazon-670K | 670,091 | 490,449 | Table 2, p. 20 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table 2, p. 20 |
**max_L:** 2,812,281 (Amazon-3M, Table 2, p. 20; в анотації «2.8 million»).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 XR-LINEAR (TFN) / (TFN+MAN) | 47.96 / 48.64 | Amazon-3M | Table 4, p. 22 |
| P@1 XR-TRANSFORMER / X-TRANSFORMER | 54.20 / 51.20 | Amazon-3M | Table 3, p. 21; Table 4, p. 22 |
| Навчання, с: XR-LINEAR TFN / TFN+MAN / XR-TRANSFORMER / X-TRANSFORMER | 1,453.5 / 4,971.6 / 105,480 / 1,951,324 | Amazon-3M | Table 4, p. 22 |
| P@1 XR-LINEAR (TFN) / XR-TRANSFORMER | 68.12 / 79.40 | Wiki-500K | Table 4, p. 22 |
| Навчання, с: XR-LINEAR TFN / XR-TRANSFORMER | 2,796.6 / 136,800 | Wiki-500K | Table 4, p. 22 |
| P@1 XR-LINEAR (TFN) / XR-TRANSFORMER / Parabel | 45.36 / 50.11 / 44.91 | Amazon-670K | Table 3, p. 21 |
| Латентність, мс/вхід: XR-LINEAR / NAPKINXC / Parabel / XR-TRANSFORMER / X-TRANSFORMER | 0.61 / 3.59 / 44.60 / 105.60 / 451.97 | Amazon-3M | Table 5, p. 23 |
| Латентність, мс: XR-LINEAR / Parabel | 2.26 / 175.00 | Wiki-500K | Table 5, p. 23 |
| OvA-оцінка: час / модель | ≈ 29 міс. на 1 CPU (1.8 міс. на 16) / ≈ 5 TB | Wiki-500K | §1, p. 4 |
| PECOS (лінійний): час / модель / вивід | 5 год на 16 CPU / ≈ 5 GB / O(log L) | Wiki-500K | §1, p. 4 |
Складність (T7): вивід тристадійно K·t_g + b·(L/K)·t_h → O(b·√L·d) при K = √L замість O(L·d) (§2, p. 5); рекурсивно O(b·log L·d) (§2, p. 5) / O(log L × b × T_h) при D = O(log_B L) (§3.1, p. 15); Table 1 (p. 16): doubly-sparse — час b·nnz(x)·D + b·nnz(ŵ)·(D + L/B^{D−1}), пам'ять nnz(ŵ)×L; кластеризація O(nnz(Z)·log_B K·#iter) (p. 7). Обладнання: XR-LINEAR на r5.24xlarge (96 CPU, 768 GB); трансформери на GPU (p. 22).

## 6. Що бере огляд
- §3/§3.6: базова мова опису гібридів «індекс → зіставлення → ранжування»; кількісна OvA-оцінка (29 міс., 5 TB) для аргументу про складність.
- §5/§6: каркас, на який лягають XR-Linear/XR-Transformer; Parabel як окремий випадок.
- §7.3: індекс — замінний модуль (кластери, задана ієрархія, approximate kNN); §8/8.3: роль структури — прискорення (R = 1); зауваження про перекривні кластери (§2.1.3, p. 7) → §8.5.
- T6 ⟨disjoint, learned, 1, none, text⟩; T7 (Table 1, 4, 5); T9: диз'юнктне, подібність PIFA/LF/текст міток, таксономія — допустима як індекс, не використана; збалансоване B-арне k-means (B = 32 у експериментах, p. 20); m = 1; вартість O(nnz(Z) log_B K); вплив на хвіст — заявлене перенесення head → tail; T13.

## 7. Цитати ≤15 слів
- "inference takes less than 1 millisecond per input on the dataset with 2.8 million labels" (Abstract, p. 1)
- "This allows the information from head labels to be “transferred” to tail labels" (§2, p. 5)
- "each label is assigned to exactly one label cluster" (§2.1.3, p. 7)
- "this hierarchy can be directly used within XR-LINEAR" (§3, p. 14)

## 8. Розбіжності, застереження, зв'язки
- Обидві індексні підказки збігаються (⟨disjoint, learned, 1, none, text⟩) — підтверджено.
- XR-Linear не має окремої статті — цитувати PECOS; XR-TRANSFORMER-числа тут ідентичні zhang2021xrtransformer (Table 2/3 там) — не дублювати в T13.
- Ганд-он KDD 2022 tutorial з тією ж назвою (DOI 10.1145/3534678.3542629) — не плутати.
- «Cost-sensitive» втрата згадана лише як властивість XR-TRANSFORMER (p. 19); для XR-LINEAR у цій статті не показано.
- Зв'язки: Parabel, Bonsai, NAPKINXC (бейзлайни латентності), AttentionXML, X-Transformer, LightXML.


---
**Кодекс-адюдикація 2026-09-07** (docs/codebook-adjudications.md):
- R: 1 → 2 — матчер індуковано кластерами — та сама PLT-факторизація