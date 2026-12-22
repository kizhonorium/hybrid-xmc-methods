# kim2024hierarchyaware — HBM: ієрархічно-обізнана margin-втрата зі зміщеними навчуваними межами для «юнітних» HTC-моделей (HPT, HiDEC)

**Бібл.:** Kim G., Im S., Oh H.-S. Hierarchy-aware Biased Bound Margin Loss Function for Hierarchical Text Classification. Findings of ACL 2024, pp. 7672–7682. DOI: 10.18653/v1/2024.findings-acl.457 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (ACL Anthology PDF з пагінацією 7672–7682).

## 1. Проблема, яку розв'язує
Юнітні HTC-моделі (HPT — юніт = рівень; HiDEC — юніт = діти одного батька) перевершили глобальні, але з BCE/ZLPR «still face static thresholding and label imbalance challenges» (Abstract): (1) фіксований поріг 0.5 неоптимальний і різний для різних юнітів; (2) «Label imbalance can lead to over-training on frequent labels and undertraining on infrequent ones» (§1, p. 7672) через домінування численних високовпевнених міток у втраті. Обидві проблеми «become more critical in large-scale hierarchies» (Abstract).

## 2. Метод
Для кожного юніта U (підмножина міток, задана стратегією базової моделі — «for-each-level» у HPT, «for-each-parent» у HiDEC; §3.1, §3.3) HBM (eq. 3, p. 7675) — це ZLPR-подібна log-sum-exp ранжувальна втрата, де (a) **навчувана межа t_U** (FFN на представленні юніта r_U) відокремлює логіти позитивів від негативів і на виводі слугує **динамічним порогом** Ŷ_U = {vᵢ | l_vᵢ > t_U}; (b) **зміщення b_pos, b_neg = α·std(логітів цільової множини)** (з відрізаними градієнтами) піднімають межу для позитивів і опускають для негативів — «to promote training on the low-confidence labels» (p. 7675); (c) **маржа m** вилучає з втрати високовпевнені мітки (s < 1−m для позитивів, s > m для негативів), «regarded as high-confidence labels dominating a loss» (p. 7675). При t_U=0, без зміщень і маржі HBM = ZLPR (§4.4, p. 7678). Додаткові параметри — лише один FFN на межі (§3.3, p. 7676). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | reweighting | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — юніти — це фрагменти заданої таксономії (рівень / діти батька), а не побудований індекс над мітками.
- **G=given-taxonomy** — RCV1-v2, NYT, EURLEX57K (Table 1, p. 7674); юніти W визначаються з дерева.
- **R=2** (головна; проти підказки індексу R=3) — втрата факторизована по структурних юнітах: L = (1/|W|) Σ_U [·] із log-sum-exp ВСЕРЕДИНІ юніта (eq. 3) поверх top-down/порівневої факторизації базових моделей (HPT — рівні, HiDEC — батько→діти); жодного члена, зваженого відстанню/рівнем понад цю факторизацію. **Вторинно R=3:** «hierarchy-aware» у назві означає, що межа й зміщення обчислюються ПО ЮНІТУ (з r_U, який містить текст+ієрархію), тобто структура параметризує втрату — можна читати як структурно-залежний доданок.
- **W=reweighting** — механізм хвоста без частот: зміщення (за std логітів) і маржа (вилучення впевнених міток) перерозподіляють вагу у втраті на користь недонавчених/низьковпевнених міток — «mitigate label imbalance» (Abstract). nₗ у втрату НЕ входить (confidence-based, не frequency-based) — зафіксовано для T8.
- **M=text**.

## 4. Датасети й масштаб
| Колекція | Рівнів | |V| | |W| юнітів (HPT / HiDEC) | Avg |Y_d| | Train / Dev / Test | Джерело |
|---|---|---|---|---|---|---|
| RCV1-v2 | 4 | 103 | 4 / 22 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1, p. 7674 |
| NYT | 8 | 166 | 8 / 52 | 7.60 | 23 345 / 5 834 / 7 292 | Table 1, p. 7674 |
| EURLEX57K | 6 | 4 271 | 6 / 1 168 | 5.00 | 45 000 / 6 000 / 6 000 | Table 1, p. 7674 |
**max_L:** 4 271 (EURLEX57K, Table 1, p. 7674; L_unit: усі мітки ієрархії). **Хвіст:** «83% of labels occurring fewer than 50 times» (EURLEX57K, §4.5, p. 7678); «few-shot» = <50 входжень, «zero-shot» = 0 (Appendix A.1) — zero-shot мітки виключено з оцінки, бо HPT/HiDEC «were not designed to handle zero-shot settings». Середня кількість негативів у юніті EURLEX57K: 751.32 (HPT) / 4.09 (HiDEC) (Table 1) — дисбаланс різко залежить від стратегії юнітів.

## 5. Метрики та ключові числа (середнє 10 прогонів ± std; Table 2, p. 7676)
| Модель / втрата | RCV1-v2 Micro / Macro | NYT Micro / Macro | EURLEX57K Micro / Macro |
|---|---|---|---|
| HPT + BCE | 87.65 / 69.87 | 79.49 / 68.66 | 71.57 / 25.34±0.59 |
| HPT + ZLPR | 87.82 / 70.23 | 80.04 / 69.69 | 75.54 / 28.46 |
| HPT + HBM | 87.82 / 70.55 | 80.42 / 70.23 | 75.78 / 28.70±0.22 |
| HiDEC + BCE | 87.70 / 70.82 | 80.13 / 69.80 | 75.14 / 27.91 |
| HiDEC + ZLPR | 87.59 / 70.61 | 80.25 / 70.14 | 76.16 / 28.68 |
| HiDEC + HBM | 87.81 / 71.47 | 80.52 / 70.69 | 76.48 / 28.77 |
- Приріст Macro-F1 HBM над BCE на EURLEX57K: +3.36 (HPT), +0.86 (HiDEC); над ZLPR: +0.24 / +0.09 — більшість приросту над BCE дає вже ZLPR (log-sum-exp), HBM додає десяті частки (обчислено з Table 2).
- Абляція (Table 3, p. 7677): межі самі по собі «seem insignificant», зміщення «effective in all settings, particularly on RCV1v2 and NYT», комбінація найкраща (§4.4, p. 7678).
- **Розріз за частотою (Fig. 4, p. 7678; 5 квантилів міток за частотою; лише графік, без чисел):** на RCV1-v2 «low-frequency clusters have more benefits than the high-frequency clusters»; на EURLEX57K «HBM is effective, particularly for high-frequency clusters, but there is a diminishing tendency from high- to low-frequency clusters» — пояснюється тим, що 83 % міток <50 входжень.
- Динамічні пороги зменшують хибні передбачення, але «the bounds optimized on the training set may be suboptimal» (§4.3, p. 7678); «infrequent positive labels struggle to increase logits than bounds» (p. 7678).

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **маржинальна / ранжувальна (log-sum-exp у юніті, ZLPR-узагальнення) з навчуваними межами**; джерело штрафу — **юніт** (рівень або батько), не шлях і не d_T; nₗ — ні (confidence-based); multi-label; max L = 4 271; partition — ні; текст; метрика приросту — Micro/Macro-F1 та розріз за частотними квантилями.
- §9 (хвіст, «задана таксономія як механізм хвоста при L≤10⁴») — ключове, але ДВОЗНАЧНЕ свідчення: на L=10² хвіст виграє більше, на L=4·10³ із 83 % міток <50 прикладів виграш зосереджений у голові; приріст над ZLPR ≤0.3 Macro-F1. Стандартні відхилення (10 прогонів) — рідкісний приклад належної статистики в HTC (T13).
- §12.5 / T12: явний аргумент проти статичного порога 0.5 (пор. plaud2024revisiting); zero-shot мітки виключені з Macro-F1 — припущення метрики.
- §11 / T10: EURLEX57K 4 271 / рівень 6 / 45 000 train / 83 % міток <50 прикладів (Table 1, §4.5).

## 7. Цитати ≤15 слів
- «still face static thresholding and label imbalance challenges» (Abstract, p. 7672)
- «to promote training on the low-confidence labels» (§3.2, p. 7675)
- «low-frequency clusters have more benefits than the high-frequency clusters» (§4.5, p. 7678, RCV1-v2)
- «83% of labels occurring fewer than 50 times» (§4.5, p. 7678, EURLEX57K)

## 8. Розбіжності, застереження, зв'язки
- **R (конфлікт з індексом R=3):** текстом — втрата є усередненням по юнітах структурно факторизованих log-sum-exp членів без окремого структурно-зваженого доданка; це кодекс-клас R=2 (факторизація по дереву/рівнях). Кодую R=2, R=3 — вторинне прочитання (структура параметризує межі). Залишено на розсуд кодувального проходу.
- **Глибина EURLEX57K:** тут «Level 6» (Table 1), у im2023hidec — Depth 5; не згладжую.
- **Обмеження методу для хвоста:** механізм не використовує частоту; на найбільшому наборі виграш іде голові — це ослаблює тезу «HBM = хвостовий механізм»; пряме цитування Fig. 4 без чисел неможливе.
- Порівняння з «офіційними» числами: HiDEC (Im 2023) 87.96/69.97 на RCV1-v2 vs власна реалізація з BCE 87.70/70.82 (Table 2) — розбіжність відтворення.
- Код: https://github.com/whitepurple/HBM-loss-for-HTC (fn. 1, p. 7672) → code_available=true.
- Зв'язки: базові моделі — HPT (Wang 2022b) і im2023hidec; ZLPR — Su et al. 2022; порівняти з plaud2024revisiting (logit adjustment за частотою — протилежний, frequency-based підхід до тієї самої проблеми порога/дисбалансу).
