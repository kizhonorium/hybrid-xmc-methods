# jain2019slice — Slice: Scalable Linear Extreme Classifiers trained on 100 Million Labels for Related Searches

**Бібл.:** Jain H., Balasubramanian V., Chunduri B., Varma M. Slice: Scalable Linear Extreme Classifiers trained on 100 Million Labels for Related Searches. WSDM 2019, pp. 528–536. DOI 10.1145/3289600.3290979 · статус: verified (Crossref, DBLP)
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–8); додаткові матеріали (PSP-таблиця, визначення метрик) у файлі відсутні

## 1. Проблема, яку розв'язує
Рекомендація пов'язаних запитів на Bing переформульована як XMC: кожен із топ-100M запитів — мітка, вхід — запит користувача у **низьковимірних щільних** глибоких ознаках (D=64). Наявні екстремальні класифікатори не показано за межами 10M міток; лінійні OvA (DiSMEC, PPD-Sparse) коштують O(NDL) на навчанні й O(DL) на виводі; дерева Parabel «cannot be learnt accurately in low-dimensions», бо лінійний роздільник у вузлі не має ємності, щоб згрупувати схожі мітки (§3) — до 15 % гірше за Slice (Табл. 2).

## 2. Метод
Slice навчає L лінійних класифікаторів (w_l^D, b_l^D; квадратичний hinge — Slice-s, або log-loss — Slice-l), але для кожної мітки — лише на її позитивах P_l і на **вибірці негативів** N_l^µ, дібраній генеративною моделлю: за припущення, що негативи «розмиті», а позитиви сконцентровані, оцінка γ_l^−µ_l^− нехтується і P(y_l|x) наближається через µ_l^+ — середнє позитивних точок мітки (§3). Над L векторами µ_l^+ будується **HNSW-граф** (O(LD log L)); запит усіх N точок дає S(x_i) = {l : µ_l^+ ∈ ANNS(x_i)} за O(ND log L), звідки N_l^µ = {i : y_il = −1, l ∈ S(x_i)}. Загалом навчання O(ND log L); класифікатори навчаються незалежно й паралельно, по мережі передається O((N/L) log L) точок на класифікатор. На виводі той самий індекс дає шортлист S(x) з O(log L) міток за O(D log L), і лише для них рахуються дискримінативні P(y_l|x, w_l^D, b_l^D); фінальна ймовірність — байєсівська комбінація дискримінативної й генеративної (§3: дискримінативна краща для голови, генеративна — для хвоста). Гібридизовано: лінійні OvA + графовий ANN-індекс над параметрами міток + заморожені глибокі ознаки (XML-CNN для публічних колекцій; CDSSM-подібні для RS).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| learned-index | learned | 1 | none | text | stated |
- **P=learned-index** — розбиття міток немає; над **мітками** (їх генеративними параметрами µ_l^+) будується HNSW-індекс, «rather than over the training points x_i» (§3); індекс дає негативи на навчанні й шортлист на виводі.
- **G=learned** — структура (граф близькості HNSW над µ_l^+, оціненими з даних) породжена даними, не задана; таксономії немає.
- **R=1** — індекс лише скорочує кандидатів: негативи для навчання, O(log L) шортлист на виводі; у функцію втрат (1) не входить.
- **W=none** — явного механізму хвоста немає; побічно генеративна складова мотивована хвостом («generative model will work better for tail labels», §3), а виграш підтверджено PSP у додатку (§4); жоден клас W (reweighting/propensity/augmentation/label-features/transfer) не застосовано.
- **M=text** — запити (текст) у щільних ознаках; публічні колекції — текст з ознаками XML-CNN (§4).

## 4. Датасети й масштаб
| Колекція | L | N (train) | D | Джерело |
|---|---|---|---|---|
| EURLex-4K | 3,956 | 11,585 | 1,024 | Табл. 1 |
| RS-19K | 19,450 | 739,563 | 64 | Табл. 1 |
| Wikipedia-500K | 501,070 | 1,646,302 | 512 | Табл. 1 |
| Amazon-670K | 670,091 | 490,449 | 512 | Табл. 1 |
| RS-2M | 1,944,958 | 37,178,983 | 64 | Табл. 1 |
| RS-33M | 33,104,673 | 133,263,449 | 64 | Табл. 1 |
| RS-101M | 101,135,892 | 240,754,546 | 64 | Табл. 1 |
**max_L:** 101,135,892 (RS-101M, Табл. 1); у заголовку/анотації — «100 million labels and 240 million training points». RS-* — пропрієтарні (логи Bing), 80/20 випадковий поділ (§4).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 Slice-s / DiSMEC-s / Parabel / PPD-Sparse / SLEEC / kNN-HNSW | 37.77 / 37.60 / 33.93 / 33.16 / 18.77 / 31.44 | Amazon-670K | Табл. 2 |
| Час навчання (год) / вивід (ms) Slice-s vs DiSMEC-s | 1.92 / 3.49 vs 788.84 / 429 | Amazon-670K | Табл. 2 |
| P@1 Slice-s (|S|=300 / |S|=2000) / DiSMEC-s / Parabel / kNN-HNSW | 59.89 / 62.62 / 63.70 / 59.34 / 60.20 | Wikipedia-500K | Табл. 2 |
| P@1 Slice-s / DiSMEC-s / Parabel / SLEEC | 77.72 / 76.12 / 74.54 / 74.31 | EURLex-4K | Табл. 2 |
| P@1 Slice-s / Parabel / PfastreXML | 25.59 / 16.25 / 21.10 | RS-2M | Табл. 3 |
| P@1 Slice-s / Slice-Generative | 16.99 / 11.80; 5.08 / 2.45 | RS-33M; RS-101M | Табл. 4 |
| Навчання RS-101M: T_HNSW / T_Nµ / T_wD (хв); модель | 425 / 40.05 / 84.10; 103.17 GB | RS-101M | Табл. 4 |
| Вивід RS-101M: шортлист t_S / фінал t_y (ms) | 2.95 / 1.05 (Табл. 4); текст: 2.95 / 1.95 | RS-101M | Табл. 4; §4 |
| Онлайн A/B на Bing: покриття тригерів / щільність пропозицій / успішність | +52.01 % / +33.0 % / +2.62 % | production | Табл. 7 |
| Гіперпараметри | |S|=300, HNSW M=100, efC=300, efS=|S|; C=1 (hinge²), 10 (log) | — | §4 |

## 6. Що бере огляд
- §7.1 + §7.6 + §8.3 (T6): ⟨learned-index, learned, 1, none, text⟩, hybrid = OvA + ANN(HNSW) над мітками + заморожений енкодер; теза: перший XMC-метод, де графовий ANN-індекс над **параметрами міток** є механізмом масштабування (10^8 міток) як для негативів, так і для шортлиста — предок DeepXML/NGAME/ASTRA.
- §7.8 (T7): навчання O(ND log L) = µ⁺ + HNSW O(LD log L) + вибір негативів + оптимізація (§3); вивід O(D log L) + O(|S|D); RS-101M: ≈9 год розподілено, HNSW 7 год/32 ядра, класифікатори 84 хв на 100×10 ядрах, <5 ms на точку (§4, Табл. 4).
- §5 / §6: аргумент «дерева міток не працюють на низьковимірних щільних ознаках» (Parabel −15 %) — межа застосовності P=disjoint; порівняння з kNN-HNSW (+8 %) — чому OvA-класифікатор поверх індексу кращий за чистий kNN.
- §9 (T12): PSP@k названо «more suitable loss function [22]» і використано для доказу виграшу на хвості (додаток) — приклад раннього переходу до PSP.
- §11 (T10): RS-19K…RS-101M пропрієтарні; Wikipedia-500K тут N=1,646,302 (репозиторій 1,813,391) — інший поділ/ознаки XML-CNN → T13.

## 7. Цитати ≤15 слів
- «reducing the training and prediction times from linear to logarithmic in the number of labels» (Abstract)
- «carrying out ANNS over the generative model parameters µl+ rather than over the training points» (§3)
- «Parabel's tree cannot be learnt accurately in low-dimensions» (§3)
- «Slice's performance gains arose from the accurate prediction of many tail labels» (§4)

## 8. Розбіжності, застереження, зв'язки
- **Конфлікт підказок** (partition-ann: P=none, G=none; xmc-classic: learned-index, learned; xmc-tree-hybrid: learned-index, none) розв'язано текстом: HNSW будується над µ_l^+ — по одному вектору на **мітку** («rather than over the training points x_i», §3) → P=learned-index; граф породжений даними → G=learned. Нотатка індексу «the ANN graph indexes training points» хибна (це стосується базового kNN-HNSW, не Slice).
- Роль HNSW на виводі, яку індекс позначав як непідтверджену, підтверджено: S(x) = {l : µ_l^+ ∈ ANNS(x)}, O(D log L) (§3).
- Внутрішня розбіжність: t_y для RS-101M — 1.05 ms у Табл. 4 проти «another 1.95 milliseconds» у тексті §4 → T13.
- На Wikipedia-500K DiSMEC-s точніший (63.70 vs 59.89/62.62) — визнано в тексті («except on Wikipedia-500K»).
- Код доступний: «Slice's source code can be downloaded from [21]» (Abstract).
- Зв'язки: DiSMEC/PPD-Sparse (OvA-бази), Parabel (дерево — критика), SLEEC (18.77 на Amazon-670K), XML-CNN [29] (ознаки), HNSW [32]; спадкоємці — DeepXML/Astec, NGAME, ASTRA (індекс над класифікаторами замість µ_l^+).
