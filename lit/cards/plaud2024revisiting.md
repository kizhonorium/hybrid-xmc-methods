# plaud2024revisiting — Revisiting HTC: інференс і метрики (hF1-AUC без порога, новий набір HWV, умовний softmax із logit adjustment як сильний бейзлайн)

**Бібл.:** Plaud R., Labeau M., Saillenfest A., Bonald T. Revisiting Hierarchical Text Classification: Inference and Metrics. CoNLL 2024, pp. 231–242. DOI: 10.18653/v1/2024.conll-1.18 · arXiv: 2410.01305 · статус: verified (arXiv + Crossref + ACL Anthology)
**Повний текст:** прочитано повністю (arXiv v2, 11 Oct 2024; посилання — на таблиці/секції/рівняння).

## 1. Проблема, яку розв'язує
Останні HTC-моделі «treat HTC as a conventional multilabel classification problem, therefore evaluating it as such» (Abstract): BCE + поріг τ=0.5, плоскі Micro/Macro-F1. Автори показують, що (i) поріг 0.5 мінімізує Hamming-втрату лише за незалежності міток, «there is … no evidence of the optimality of such a predictor in a hierarchical setting» (§3.3), а оптимальний поріг для F1 залежить від P(·|x) (Appendix C.1.2; контрприклад Fig. 2); (ii) плоскі метрики не вимірюють здатність кодувати структуру; (iii) наявні бенчмарки (WOS, RCV1, BGC) замалі й неглибокі, щоб розрізнити методи.

## 2. Метод / внесок
1. **Метрики (§3):** ієрархічна F1 (hF1, Kiritchenko 2006 / Kosmopoulos 2014): передбачення й істина доповнюються предками, Ŷ^aug = ∪A(ŷ) (eq. 1), hP/hR/hF1 (eq. 2); **Proposition 1:** у micro/samples-режимі, якщо всі передбачення когерентні, hF1 ≡ F1 — тобто hF1 інформативна саме там, де моделі НЕ гарантують когерентності. Замість порога — **hF1-AUC**: криві precision-recall для hF1 «by browsing all possible thresholds» (§3.3) — оцінювання, незалежне від правила виводу.
2. **Набір HWV (Hierarchical WikiVitals, §5.1):** анотації «vital articles» Вікіпедії рівня 4; 1 186 вузлів (953 листки), 6 рівнів (11-109-381-437-244-4), 6 408 / 1 602 / 2 003 документів, 3.7 мітки/документ (Table 1); single-path-leaf; «around half of labels having less than 10 instances in total» (§4.2).
3. **Бейзлайни (§4):** *conditional softmax* — лінійний шар над BERT дає sₓ∈ℝ^{|Y|}, softmax по кожному «братству» C(π(y)) (eq. 3) моделює P(y | x, parent); втрата — крос-ентропія листка, що розкладається на суму по предках (eq. 4) — «coherent and exhaustive probability distribution», O(|Y|) (§4.1); *logit-adjusted conditional softmax* (Menon 2021): до логіта додається τ·log ν(y|π(y)), де ν — емпірична умовна частота (eq. 5, §4.2) — «to enhance performances on the under-represented classes»; *conditional sigmoid* (Brust & Denzler 2020) для multi-path наборів, Proposition 2 — еквівалентність градієнтів (§4.3). Порівнюються з BCE, CHAMP, HBGL, HGCLR, HiTIN на єдиному BERT-енкодері, 4 seed'и, 95 % ДІ (§5.3).

## 3. Кодування ⟨P, G, R, W, M⟩ (для запропонованого бейзлайна cond. softmax + LA)
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | reweighting | text | stated (G, M, W) / inferred (P, R) |
- **P=none** — один лінійний шар над усіма |Y| вузлами; розбиття немає.
- **G=given-taxonomy** — таксономії HWV/WOS/RCV1/BGC; softmax по братствах C(π(y)) береться з дерева.
- **R=2** (проти обох підказок індексу R=4) — умовний softmax = chain-rule факторизація P(y|x)=Π P(node|parent,x) (eq. 3–4): прямий приклад кодекс-класу R=2 («PLT/chain-rule по дереву»). **Вторинно R=4:** правила виводу (когерентність, поріг, top-down/bottom-up) — центральний об'єкт дослідження, а когерентність передбачень cond. softmax гарантована за побудовою; але сам МЕТОД навчання — факторизація.
- **W=reweighting** (hier-losses підказка; metrics-eval підказка «none» відхилена) — logit adjustment на емпіричну умовну частоту ν(y|π(y)) (eq. 5) явно націлений на «under-represented classes»; **nₗ використовується** (через частоту, умовну на батька).
- **M=text**.

## 4. Датасети й масштаб
| Колекція | Вузлів (листків) | Вузлів по рівнях | Глибина | Avg міток | Train / Val / Test | Режим | Джерело |
|---|---|---|---|---|---|---|---|
| HWV (новий) | 1 186 (953) | 11-109-381-437-244-4 | 6 | 3.7 | 6 408 / 1 602 / 2 003 | SPL | Table 1, §5.1 |
| WOS | 141 (134) | 7-134 | 2 | 2.0 | 30 070 / 7 518 / 9 397 | SPL | Table 1 |
| RCV1 | 103 (82) | 4-55-43-1 | 4 | 3.2 | 23 149 / – / 781 265 | MP | Table 1 |
| BGC | 146 (120) | 7-46-77-16 | 4 | 3.0 | 58 715 / 14 785 / 18 394 | MP | Table 1 |
**max_L:** 1 186 (HWV, Table 1; L_unit: усі вузли; листків 953). **Хвіст HWV:** ≈50 % міток мають <10 прикладів (§4.2).

## 5. Метрики та ключові числа (95 % ДІ, 4 seed'и)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro-F1 / Micro-F1 / hF1-AUC / Hamming(‰): **Cond. Softmax + LA** | 54.39 / 87.51 / 90.97 / 0.782 | HWV | Table 2 |
| те саме, Cond. Softmax | 53.79 / 87.49 / 90.94 / 0.788 | HWV | Table 2 |
| те саме, HiTIN (найкращий SOTA) | 51.73 / 87.49 / 90.72 / 0.776 | HWV | Table 2 |
| те саме, BCE | 45.56 / 85.86 / 89.23 / 0.854 | HWV | Table 2 |
| те саме, HGCLR (гірше за BCE) | 44.89 / 84.92 / 88.35 / 0.922 | HWV | Table 2 |
| HBGL на HWV | не вмістився у 32 GB GPU | HWV | Table 2 (підпис) |
| Macro-F1: BCE / HBGL / Cond. Softmax + LA | 81.19 / 81.86 / 80.11 | WOS | Table 2 |
| Macro-F1: BCE / HBGL / HGCLR / Cond. Sigmoid | 66.47 / 70.20 / 67.49 / 63.90 | RCV1 | Table 3 |
| Macro-F1: BCE / HBGL / Cond. Sigmoid | 62.33 / 65.94 / 62.65 | BGC | Table 3 |
| HWV обрізаний до глибини 2, Macro-F1: BCE / HiTIN / Cond. S. LA | 78.42 / 79.59 / 79.38 | HWV-d2 | Table 4 |
| Macro-F1 за глибиною (Fig. 3) | перевага cond. softmax (+LA) зростає з глибиною (крім рівня 6 із 4 класами) | HWV | §5.4 (текст) |
| Macro-F1 за квантилями частоти (Fig. 4) | LA-версія краща на малочастотних класах | HWV | §5.4 (без чисел) |

## 6. Що бере огляд
- §12 / §12.5 / T12 (головна роль): (a) рекомендовані метрики — **ієрархічна hF1 (з доповненням предками) + hF1-AUC без порога**, поряд із Hamming і плоскими F1 для зіставності; (b) Proposition 1 — hF1 і F1 збігаються за когерентності, тому hF1 потрібна саме для порогових/плоских моделей; (c) поріг 0.5 не має обґрунтування в ієрархічному режимі, оптимальний поріг залежить від P(·|x) — оцінювання має бути «inference-free»; (d) припущення метрик: hF1 «assumes an equivalence between depth and specificity» (§3.2) — визнане обмеження; для DAG/непослідовних глибин потрібні інформаційні варіанти (Valmadre 2022, згадано в Limitations).
- §8.4 / T8: cond. softmax + LA — **генеративно-факторизована (chain-rule) крос-ентропія з частотним зсувом логітів**; джерело штрафу — умовна частота ν(y|π(y)) по ребру батько–дитина; d_T — ні; nₗ — так; single-path (SPL) для softmax, multi-path через cond. sigmoid; max L = 1 186; partition — ні; текст; приріст — Macro-F1 +0.6 над cond. softmax і +8.8 над BCE на HWV (Table 2).
- §9: LA-версія «useful in presence of label imbalance as we can see with macro F1-score» (§6); HWV — перший HTC-бенчмарк із ≈50 % міток <10 прикладів.
- §11 / T10: HWV 1 186 / глибина 6 / 6 408 train / ≈50 % міток <10 прикладів (Table 1, §4.2).
- §13 / T13 (звіряння): SOTA-моделі на HWV «less able to integrate that complex hierarchical information … than a simple model» (§6); HGCLR гірше за BCE на HWV; на WOS BCE серед найкращих — «the WOS dataset has a low complexity» (§5.4).

## 7. Цитати ≤15 слів
- «treat HTC as a conventional multilabel classification problem, therefore evaluating it as such» (Abstract)
- «no evidence of the optimality of such a predictor in a hierarchical setting» (§3.3)
- «around half of labels having less than 10 instances in total» (§4.2, HWV)
- «hierarchical metrics bring useful insights on HTC evaluation» (§6)

## 8. Розбіжності, застереження, зв'язки
- **R (конфлікт з обома підказками R=4):** метод — chain-rule факторизація (R=2); R=4 стосується ПРЕДМЕТА ДОСЛІДЖЕННЯ (правила виводу), не механізму навчання. Кодую R=2/вторинно 4 і фіксую для кодувального проходу.
- **W (конфлікт підказок reweighting vs none):** текст eq. 5 однозначний — logit adjustment за частотою → reweighting.
- **Межі тези «простий бейзлайн ≥ SOTA»:** справедлива для HWV (single-path, глибина 6); на WOS cond. softmax гірший за BCE (80.11 vs 81.19 Macro), на multi-path RCV1/BGC cond. sigmoid програє BCE і HBGL (Table 3), а cond. softmax там незастосовний. У T8 «приріст» треба подавати з цим застереженням.
- hF1-AUC вимірює якість розподілу, не конкретного правила виводу — для практичного розгортання все одно потрібен вибір порога/правила (risk minimization, Appendix C).
- Код і набір: https://github.com/RomanPlaud/revisitingHTC (Abstract) → code_available=true.
- Зв'язки: kim2024hierarchyaware (динамічні пороги — інша відповідь на проблему τ=0.5); yu2022seq2tree / ji2023hierverb (C-/P-метрики — інший клас «структурних» метрик, через когерентність шляху); Bertinetto 2020 (DAG, mistake severity).
