# wu2020distribution — Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets (R-BCE: перезважування з урахуванням спів-входження + NTR: толерантність до негативів)

**Бібл.:** Wu T., Huang Q., Liu Z., Wang Y., Lin D. Distribution-Balanced Loss for Multi-Label Classification in Long-Tailed Datasets. ECCV 2020 (LNCS), pp. 162–178. DOI: 10.1007/978-3-030-58548-8_10; arXiv: 2007.09654 (v4, 4 Dec 2021) · статус: verified (Crossref)
**Повний текст:** прочитано повністю (arXiv v4, 21 с.: анотація, §1–5, Табл. 1–2, Fig. 1–4; додаток про побудову VOC-MLT/COCO-MLT — не читано; адреси — сторінки arXiv-версії)

## 1. Проблема, яку розв'язує
Довгий хвіст у **мультимітковому** розпізнаванні відрізняється від single-label двома ефектами (Abstract, p. 1): (1) **спів-входження міток** — ресемплінг за класами (class-aware sampling) у мультимітці «will inevitably influence the sample numbers of the other classes co-occurring» (§3.1, p. 4): вибираючи приклади хвостової мітки, ми тягнемо за ними головні, тож дисбаланс «is not necessarily eliminated and may even be exaggerated» (p. 4) і виникає внутрішньокласовий дисбаланс; (2) **домінування негативів** — у OvA-BCE кожен клас має переважно негативні приклади, і симетрична BCE «suffers from over-suppression for negative labels» (§3.2, p. 6), що зсуває класифікатори хвоста (class-specific over-fitting, p. 6).

## 2. Метод
Дві модифікації BCE. **(1) Re-balanced weighting (R-BCE)**: оцінка розподілу класів після class-aware ресемплінгу через умовні ймовірності p(i|j) = n_{i∩j}/n_j: p̂_i = (1/C)Σ_j p(i|j) (eq. 1, p. 5). Для прикладу x^k і позитивної мітки i: очікувана частота на рівні класу P_i^C(x^k) = (1/C)(1/n_i), на рівні прикладу P^I(x^k) = (1/C)Σ_{y_i^k=1} 1/n_i (eq. 2); вага r_i^k = P_i^C/P^I (eq. 3) закриває розрив між «очікуваним» і «фактичним» числом вибірок; згладжування r̂_i^k = α + 1/(1+exp(−β(r_i^k − μ))) (eq. 4) — α = 0.1, β = 10, μ = 0.3/0.2 (§4.3, p. 10); множник застосовується і до позитивних, і до негативних членів BCE (eq. 5, p. 5) «to keep a consistency at class-level». **(2) Negative-tolerant regularization (NT-BCE)**: негативний член log(1+e^{λ(z_i−ν_i)})/λ з масштабом λ (градієнт швидко спадає нижче порога) і клас-специфічним зсувом ν_i = −κ·b̂_i, де b̂_i = −log(1/p_i − 1) — мінімізатор апроксимованої BCE при випадковій ініціалізації з пріором p_i = n_i/N (eq. 7–9, p. 7); λ = 5 (VOC) / 2 (COCO), κ = 0.05 (§4.3, p. 10). Для хвоста поріг нижчий — «a larger margin is needed for rare classes» (пор. LDAM, p. 7). **DB-loss** = r̂ × NT-BCE (eq. 10, p. 7); DB-Focal — з focal-модуляцією. Працює поверх class-aware re-sampling (RS) — тобто це **ресемплінг + корекція ваг + регуляризація негативів**. Backbone ResNet-50 (ImageNet-претрен., §4.2, p. 9). Структура міток не використовується (жодної таксономії; спів-входження — статистика даних, не ієрархія).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | image | stated (W, M) / inferred (P, G, R) |
- **P=none** — плоский OvA-сигмоїдний класифікатор над C = 20/80 класами.
- **G=none** — таксономія відсутня; матриця спів-входжень n_{i∩j} — навчена статистика, не структура міток у сенсі G (не використовується як граф/дерево).
- **R=0** — **структура міток не використовується**.
- **W=reweighting** — per-instance-per-label множник r̂_i^k (eq. 3–4) + перемасштабування негативного члена 1/λ і зсув ν_i (eq. 7) — все всередині втрати; поєднано з ресемплінгом (RS), який теж є частотним механізмом.
- **M=image** — VOC-MLT, COCO-MLT (§4.1, p. 8).
- **multilabel=true** — перша з групи зорових long-tail робіт, що явно мультиміткова.

## 4. Датасети й масштаб
| Колекція | C (класів) | N train (images) | max / min на клас | Test | head/medium/tail (класів) | Джерело |
|---|---|---|---|---|---|---|
| VOC-MLT (з VOC2012 train-val, Парето α=6) | 20 | 1 142 | 775 / 4 | VOC2007 test, 4 952 | 6 / 6 / 8 | §4.1, p. 8; §4.3, p. 10 |
| COCO-MLT (з COCO-2017, α=6) | 80 | 1 909 | 1 128 / 6 | COCO2017 test, 5 000 | 22 / 33 / 25 | §4.1, p. 8; §4.3, p. 10 |
Пороги: head >100, medium 20–100, tail <20 прикладів (§4.2, p. 9). **max_L:** 80 (COCO-MLT, §4.1, p. 8; L_unit: класи/мітки). Хвіст: 8/20 = 40 % (VOC-MLT) і 25/80 = 31 % (COCO-MLT) класів мають <20 прикладів (обчислено з §4.3, p. 10).

## 5. Метрики та ключові числа (mAP, %: total / head / medium / tail)
| Метод | VOC-MLT | COCO-MLT | Адреса |
|---|---|---|---|
| ERM (BCE) | 70.86 / 68.91 / 80.20 / 65.31 | 41.27 / 48.48 / 49.06 / 24.25 | Table 1, p. 10 |
| RW (обернена частота) | 74.70 / 67.58 / 82.81 / 73.96 | 42.27 / 48.62 / 45.80 / 32.02 | Table 1, p. 10 |
| Focal Loss | 73.88 / 69.41 / 81.43 / 71.56 | 49.46 / 49.80 / 54.77 / 42.14 | Table 1, p. 10 |
| RS (class-aware re-sampling) | 75.38 / 70.95 / 82.94 / 73.05 | 46.97 / 47.58 / 50.55 / 41.7 | Table 1, p. 10 |
| RS-Focal (найкращий бейзлайн) | 76.45 / 72.05 / 83.42 / 74.52 | 51.14 / 48.90 / 54.79 / 48.30 | Table 1, p. 10 |
| CB-Focal (Cui 2019) | 75.24 / 70.30 / 83.53 / 72.74 | 49.06 / 47.91 / 53.01 / 44.85 | Table 1, p. 10 |
| LDAM | 70.73 / 68.73 / 80.38 / 69.09 | 40.53 / 48.77 / 48.38 / 22.92 | Table 1, p. 10 |
| OLTR | 71.02 / 70.31 / 79.80 / 64.95 | 45.83 / 47.45 / 50.63 / 38.05 | Table 1, p. 10 |
| R-BCE | 76.34 / 71.40 / 82.76 / 75.22 | 49.43 / 48.77 / 53.00 / 45.33 | Table 1, p. 10 |
| R-BCE-Focal | 77.39 / 72.44 / 83.16 / 76.77 | 52.75 / 50.20 / 56.52 / 50.02 | Table 1, p. 10 |
| DB | 78.65 / 73.16 / 84.11 / 78.66 | 52.53 / 50.25 / 56.33 / 49.54 | Table 1, p. 10 |
| **DB-Focal** | **78.94 / 73.22 / 84.18 / 79.30** | **53.55 / 51.13 / 57.05 / 51.06** | Table 1, p. 10 |
Текстові підсумки: R-BCE над RS-Focal +1.0 total, +2.2 tail (VOC); DB над R-BCE +1.6 total, +2.5 tail — «NTR is especially beneficial for the tail classes» (§4.3, p. 10). На VOC хвіст > голови, бо «the tail classes for VOC usually appear as single-label» (p. 10); на COCO «tail classes always co-occur with head classes» (p. 10).

## 6. Що бере огляд
- §9 (механізми хвоста в мультимітці — джерело DB/NTR): формальне пояснення, чому ресемплінг/перезважування за частотою у мультимітці не усуває дисбаланс (eq. 1–3, p. 5) — саме те, що робить XMC-хвіст відмінним від single-label; NTR як відповідь на домінування негативів в OvA-BCE — прямий міст до XMC (L бінарних задач із ~100 % негативів). Емпірика: NTR дає найбільший приріст хвоста (Table 1), RW (обернена частота) на COCO майже не допомагає (42.27 vs ERM 41.27).
- §3.4 (втрати): eq. 5, 7, 10 — точні форми R-BCE / NT-BCE / DB для T8-суміжних порівнянь (без структурного члена: не входить у T8, бо не ієрархічно-обізнана).
- §10 (модальність): зоровий мультимітковий long-tail; перенесено в текст без змін (huang2021balancing) — механізм модально-інваріантний.
- §12: протокол head/medium/tail за порогами 100/20 і mAP по підмножинах — інша конвенція, ніж XMC-репозиторій (P@k/PSP@k); для T12 зафіксувати.
- T6: ⟨none, none, 0, reweighting, image⟩, multilabel=true, hybrid=false; масштаб (≤80 класів) не екстремальний — донор механізму.

## 7. Цитати ≤15 слів
- «the co-occurrence of labels and the dominance of negative labels» (Abstract, p. 1)
- «re-sampling instances from one specific class will inevitably influence the sample numbers» (§3.1, p. 4)
- «the class imbalance is not necessarily eliminated and may even be exaggerated» (§3.1, p. 4)
- «suffers from over-suppression for negative labels because of the dominance of negative classes» (§3.2, p. 6)
- «NTR is especially beneficial for the tail classes» (§4.3, p. 10)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, none, 0, loss-reweighting (co-occurrence-aware + NTR), image⟩ — без конфлікту.
- **Розбіжність між таблицями**: RS на COCO-MLT — 46.97 / 47.58 / 50.55 / 41.7 (Table 1, p. 10) vs 47.7 / 46.44 / 51.93 / 43.23 (Table 2, p. 13) для того самого методу [31]; CB-Focal COCO 49.06 (Table 1) vs RS+CB-Focal 50.07 (Table 2) — можливо, різні конфігурації (з/без RS), але для RS це один метод; не згладжую.
- DB (без focal) на COCO-MLT поступається R-BCE-Focal (52.53 vs 52.75); перевага DB-Focal над R-BCE-Focal на COCO — +0.8 total / +1.0 tail; на VOC ефект NTR більший (+1.6 / +2.5). Тобто «NTR особливо корисний для хвоста» тримається на VOC, де хвостові класи single-label.
- Колекції штучно проріджені (Парето, 1 142 і 1 909 зображень) — дуже малі; висновки про масштаб не переносяться напряму.
- Гіперпараметри (α, β, μ, λ, κ) підібрані на тесті? — у тексті лише «we choose» (§4.3); валідаційний протокол не описано.
- Структура міток не використовується; матриця спів-входжень — статистика для ваг, не граф у навчанні (не G=learned).
- Код: https://github.com/wutong16/DistributionBalancedLoss (Abstract, p. 1) → code_available=true.
- Зв'язки: cui2019classbalanced (CB-Focal — бейзлайн, програє DB), LDAM (Cao 2019 — ідея більшого відступу для рідкісних класів, p. 7), OLTR (Liu 2019 — джерело протоколу head/medium/tail і Парето-проріджування), huang2021balancing (перенос у текст, 18 211 міток), kang2020decoupling (альтернативна лінія: не втрата, а класифікатор).
