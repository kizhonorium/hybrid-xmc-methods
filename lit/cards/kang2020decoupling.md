# kang2020decoupling — Decoupling Representation and Classifier for Long-Tailed Recognition (cRT / NCM / τ-normalization / LWS: хвіст лікується перебалансуванням лише класифікатора)

**Бібл.:** Kang B., Xie S., Rohrbach M., Yan Z., Gordo A., Feng J., Kalantidis Y. Decoupling Representation and Classifier for Long-Tailed Recognition. ICLR 2020. arXiv: 1910.09217 (v2, 19 Feb 2020) · статус: verified (arXiv journal_ref «Published as a conference paper at ICLR 2020»)
**Повний текст:** прочитано повністю (arXiv v2, 17 с.: анотація, §1–6, Табл. 1–4, Fig. 1–2; додатки A–B — вибірково; адреси — сторінки arXiv-версії)

## 1. Проблема, яку розв'язує
У довгохвостому розпізнаванні «instance-rich (or head) classes dominate the training procedure» (§1, p. 1); всі відомі ліки (ресемплінг, перезважування втрат, перенос голова→хвіст) «adhere to the scheme of jointly learning representations and classifiers» (Abstract, p. 1). Питання: де саме сидить шкода від дисбалансу — у представленні f(x; θ) чи в класифікаторі W?

## 2. Метод
Двостадійна схема. **Стадія 1 — представлення**: навчання backbone із чотирма стратегіями семплінгу p_j ∝ n_j^q / Σ_i n_i^q (eq. 1, p. 3): instance-balanced (q=1), class-balanced (q=0), square-root (q=1/2), progressively-balanced p_j^PB(t) = (1−t/T)p_j^IB + (t/T)p_j^CB (eq. 2, p. 4). **Стадія 2 — класифікатор** при замороженому f (§4, p. 4–5): (a) **cRT** — переініціалізувати й донавчити W, b на 10 епох із class-balanced семплінгом; (b) **NCM** — найближче середнє класу (косинус / L2-нормована евклідова); (c) **τ-normalization** — без донавчання: w̃_i = w_i / ‖w_i‖^τ, τ ∈ (0,1) (eq. 3, p. 5), мотивовано спостереженням, що після instance-balanced навчання «the norms of the weights ‖w_j‖ are correlated with the cardinality of the classes n_j» (p. 4–5; Fig. 2, p. 7); (d) **LWS** — навчити лише скаляри f_i у w̃_i = f_i·w_i із class-balanced семплінгом (eq. 4, p. 5). Висновки: (1) «data imbalance might not be an issue in learning high-quality representations» — instance-balanced семплінг дає найкраще представлення; (2) достатньо перебалансувати класифікатор (Abstract, p. 1). Backbones ResNet-{10,50,101,152}, ResNeXt-{50,101,152}, SGD, 90 епох (§5.1, p. 5). Структура класів не використовується.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | image | inferred |
- **P=none** — плоский softmax-класифікатор над C ≤ 8 142 класами.
- **G=none** — таксономія відсутня; **структура міток не використовується** (ієрархія видів iNaturalist проігнорована).
- **R=0** — жодної структурної ролі.
- **W=reweighting** (найближче) — механізм хвоста — **перебалансування класифікатора після навчання**: class-balanced ресемплінг для донавчання W (cRT/LWS) або пряме перемасштабування норм ваг класів (τ-norm, eq. 3), тобто частотно-залежна корекція ваг на рівні класифікатора/логітів, а не втрати; підказка індексу — «classifier re-balancing (cRT / τ-normalisation / LWS) decoupled from representation» — узгоджено.
- **M=image** — ImageNet-LT, Places-LT, iNaturalist 2018 (§5.1, p. 5).
- **multilabel=false** — single-label, top-1 accuracy.

## 4. Датасети й масштаб
| Колекція | C (класів) | Зображень/клас (max–min) | Split many/medium/few | Джерело |
|---|---|---|---|---|
| ImageNet-LT (штучно проріджений ImageNet-2012) | 1 000 | 1 280 – 5 | >100 / 20–100 / <20 | §5.1, p. 5 |
| Places-LT (з Places-2) | 365 | 4 980 – 5 | те саме | §5.1, p. 5 |
| iNaturalist 2018 (природно довгохвостий) | 8 142 | не надруковано | те саме | §5.1, p. 5 |
**max_L:** 8 142 класи (§5.1, p. 5; L_unit: single-label класи). N train не надруковано в основному тексті.

## 5. Метрики та ключові числа (top-1 accuracy, %)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| ResNeXt-50 All: Joint / NCM / cRT / τ-norm / LWS | 44.4 / 47.3 / 49.5 / 49.4 / 49.9 | ImageNet-LT | Table 2, p. 8 |
| ResNeXt-152 All: Joint / NCM / cRT / τ-norm / LWS | 47.8 / 51.3 / 52.4 / 52.8 / 53.3 | ImageNet-LT | Table 2, p. 8 |
| ResNet-10 All: OLTR† / Focal† / Joint / cRT / LWS | 35.6 / 30.5 / 34.8 / 41.8 / 41.4 | ImageNet-LT | Table 2, p. 8 |
| ResNeXt-50, що донавчати: B+C / B+C(0.1×lr) / LB+C / лише C — All | 46.3 / 48.8 / 48.9 / 49.5 | ImageNet-LT | Table 1, p. 6 |
| те саме — Few-shot | 24.5 / 22.8 / 24.5 / 27.0 | ImageNet-LT | Table 1, p. 6 |
| Приріст decoupled над joint: All / medium / few | ≈+5 % / +5 % / +11 % (Fig. 1) | ImageNet-LT | §5.2, p. 6 |
| ResNet-50 (90/200 епох): CB-Focal† / LDAM† / LDAM+DRW† / Joint / cRT / τ-norm / LWS | 61.1 / 64.6 / 68.0 / 61.7–65.8 / 65.2–67.6 / 65.6–69.3 / 65.9–69.5 | iNaturalist 2018 | Table 3, p. 9 |
| ResNet-152 (200 епох): Joint / cRT / τ-norm / LWS | 69.0 / 71.2 / 72.5 / 72.1 | iNaturalist 2018 | Table 3, p. 9 |
| ResNet-152: Joint Many/Medium/Few/All vs τ-norm | 45.7 / 27.3 / 8.2 / 30.2 vs 37.8 / 40.7 / 31.8 / 37.9 | Places-LT | Table 4, p. 9 |
| Places-LT OLTR† All 35.9 vs τ-norm 37.9 | — | Places-LT | Table 4, p. 9 |
Ціна: many-shot падає (Places-LT 45.7 → 37.8 при τ-norm) — компроміс голова↔хвіст, керований τ (§5.2, p. 7: «as τ increases from 0, many-shot accuracy decays dramatically while few-shot accuracy increases»).

## 6. Що бере огляд
- §9 (механізми хвоста, лінія «класифікатор, не енкодер»): емпіричний аргумент, що дисбаланс не псує представлення, а зсув у голову сидить у нормах ваг класифікатора (Fig. 2) — для XMC це обґрунтовує архітектури «заморожений енкодер + перенавчені/перенормовані OvA-класифікатори чи ембединги міток» (двоенкодери, NGAME-подібні пайплайни, PECOS-ранжувальники); τ-norm — post-hoc корекція без даних; cRT — корекція з class-balanced ресемплінгом.
- §3.3 / §9: three-split протокол many/medium/few (>100 / 20–100 / <20) — конвенція, успадкована з OLTR (Liu 2019), що використовує і wu2020distribution.
- §12: single-label accuracy; для XMC переносимо лише механізм; T12 — фіксувати пороги 100/20.
- §13 (відкрите): чи переноситься «decoupling» на мультимітковий OvA із мільйонами міток, де класифікатор хвостової мітки має 1–5 позитивів — нормування ваг за τ вимагає кореляції ‖w_l‖ ~ n_l, яку в XMC треба перевірити.
- T6: ⟨none, none, 0, reweighting, image⟩, multilabel=false, hybrid=false; донор механізму.

## 7. Цитати ≤15 слів
- «data imbalance might not be an issue in learning high-quality representations» (Abstract, p. 1)
- «achieve strong long-tailed recognition ability by adjusting only the classifier» (Abstract, p. 1)
- «the norms of the weights ‖w_j‖ are correlated with the cardinality of the classes n_j» (§4, p. 4)
- «Fine-tuning the whole network yields the worst performance» (§5.2, p. 6)
- «without need of carefully designed losses or memory units» (§6, p. 9)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу W «classifier re-balancing (cRT / τ-normalisation / LWS) decoupled from representation» → кодовано reweighting як найближче з п'яти; альтернативно можна розглядати як «augmentation» через class-balanced ресемплінг у стадії 2 — відкинуто, бо τ-norm працює без жодного семплінгу.
- Table 3: LDAM+DRW† 68.0 (Cao 2019, 90 епох) vs cRT 65.2 / τ-norm 65.6 / LWS 65.9 при 90 епохах — decoupled програє LDAM+DRW за рівного бюджету; перевага з'являється при 200 епохах (69.3–69.5). Заява «new state-of-the-art» на iNaturalist спирається на довше навчання — зафіксувати.
- OLTR* (відтворення авторським кодом, 37.7 на ResNeXt-50) vs OLTR** (з представленням авторів, 46.3) — велика частка приросту OLTR іде від стадії представлення (Table 2, p. 8).
- N train для ImageNet-LT/Places-LT/iNaturalist не надруковано; only per-class max–min.
- Структура міток не використовується; uses_tree_distance=false.
- Код: https://github.com/facebookresearch/classifier-balancing (Abstract, p. 1) → code_available=true.
- Зв'язки: cui2019classbalanced (CB-Focal — бейзлайн, програє), LDAM/DRW (Cao 2019), OLTR (Liu 2019 — протокол і бенчмарки), wu2020distribution (мультимітковий long-tail — інший вектор: втрата), schultheis2024consistent (теоретичний аналог post-hoc афінного перезважування маргіналів у мультимітці), huang2021balancing (перезважування втрат над BERT — протилежна лінія).
