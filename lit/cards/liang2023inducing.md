# liang2023inducing — HAFrame: Inducing Neural Collapse to a Fixed Hierarchy-Aware Frame for Reducing Mistake Severity (фіксований класифікатор із косинусами = f(LCA-відстань) + косинусна допоміжна втрата)

**Бібл.:** Liang T., Davis J. Inducing Neural Collapse to a Fixed Hierarchy-Aware Frame for Reducing Mistake Severity. ICCV 2023, pp. 1443–1452. DOI: 10.1109/iccv51070.2023.00139 · arXiv:2303.05689v2 · статус: verified (Crossref; arXiv v2 9 Aug 2023)
**Повний текст:** прочитано повністю (arXiv v2: анотація, §1–5, Табл. 1–6, Рис. 1–4; доведення — у supplementary, недоступне)

## 1. Проблема, яку розв'язує
Neural collapse: наприкінці навчання внутрішньокласові середні ознак і вектори класифікатора «collapse to the vertices of a simplex Equiangular Tight Frame (ETF)» (Abstract, p. 1), де всі класи рівновіддалені — тому «it is mainly random due to its equiangular nature» (§1, p. 1). Попередні роботи фіксують класифікатор на заздалегідь обчисленому ETF для боротьби з дисбалансом (minority collapse); HAFrame натомість замінює ETF на фрейм, у якому кути між класами відтворюють відстані в заданій ієрархії, щоб помилки падали на «ближчі» класи (§1, p. 1–2).

## 2. Метод
(1) Відстань між листками — висота LCA: d_ij = height(LCA(y_i, y_j)) (eq. 1, §3.1, p. 3). (2) Експоненційне відображення відстані у косинус: S_ij = (1−s_min)·exp(−γ·d_ij/d_max) + s_min (eq. 2, p. 3), γ керує «spacing» між сусідніми класами, s_min добирається пошуком з кроком 0.02 так, щоб S була додатно визначеною (p. 3). (3) **HAFrame** (Definition 1, §3.2, p. 3): набір K одиничних векторів у R^K з wᵢᵀwⱼ = S_ij; аналітичний розв'язок через власний розклад S = QDQᵀ і випадкову ортонормальну U: W = U D^{1/2} Qᵀ (eq. 5–6, p. 4); доведено, що W задовольняє умову фрейму при додатно визначеній S (p. 4). (4) Класифікатор ФІКСУЄТЬСЯ на W без зсуву; вивід ŷ = argmax_i cos∠(w_i, h) (eq. 7, p. 4). (5) Трансформаційний шар із PReLU + BN + резидуальні зв'язки перед класифікатором (§3.3, p. 4) і 1×1-згортка, що звужує канали до K (type-II модель). (6) Допоміжна косинусна втрата L_COS = Σ_i (cos∠(w_i,h) − cos∠(w_i,w_y))² (eq. 8, p. 4) — тягне ознаку h до вектора її класу; загальна L = (1−α)L_CE + αL_COS (eq. 9, p. 4). Гібридизації в сенсі рубрики немає (один енкодер + фіксована лінійна голова).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | inferred (P, R, W) / stated (G, M) |
- **P=none** — повний softmax над K листками, жодного звуження кандидатів; K=1010 максимум.
- **G=given-taxonomy** — «The hierarchies required in our approach are given» (§3, p. 3): оригінальна ієрархія FGVC-Aircraft, ієрархія CIFAR-100 за Flamingo [7], iNaturalist2019/tieredImageNet-H за Bertinetto [4] (§4, p. 5).
- **R=3** — структура задає геометрію фіксованого класифікатора (W з матриці S, обчисленої з d_T) і входить у явний доданок втрат L_COS (eq. 8), зважений цією геометрією; CE залишається стандартною. Не R=2: факторизації/обмеженого декодування немає (вивід — плоский argmax по листках, eq. 7); не R=4. Елемент «зафіксований класифікатор» — жорстка параметризація, але це обмеження на ВАГИ, не на факторизацію цільової функції.
- **W=none** — хоч мотивація виходить із ETF-фіксації для дисбалансу (§1, p. 1), жодного механізму для рідкісних класів не введено; iNaturalist2019 — довгохвостий, використовується як у [4].
- **M=image** — 4 зорові датасети (Table 1, p. 5); ResNet-50 / WideResNet-28 (§4, p. 5).

## 4. Датасети й масштаб
| Колекція | L (листків) | N (train / val / test) | Висота ієрархії | Джерело |
|---|---|---|---|---|
| FGVC-Aircraft | 100 | 3 334 / 3 333 / 3 333 | 3 | Table 1, p. 5 |
| CIFAR-100 | 100 | 45 000 / 5 000 / 10 000 | 5 | Table 1, p. 5 |
| iNaturalist2019 | 1 010 | 187 385 / 40 121 / 40 737 | 7 | Table 1, p. 5 |
| tieredImageNet-H | 608 | 425 600 / 15 200 / 15 200 | 12 | Table 1, p. 5 |
**max_L:** 1 010 (Table 1, p. 5; L_unit: leaves — «Classes» = K, розмір фрейму W∈R^{K×K}). Single-label.

## 5. Метрики та ключові числа
Метрики як у [4, 25, 17] (§4, p. 5): top-1 accuracy; average mistake severity (середня висота LCA між помилковим передбаченням і істиною); HierDist@k, k=1,5,20; 5 прогонів, 95 % CI. Порівняння з CE, CRM [25], Flamingo [7], HAFeature [17] у двох архітектурних варіантах (type-I/type-II).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top-1 / severity / HD@1 / HD@5 / HD@20, HAFrame (type-II CE: 79.58 / 2.15 / 0.44 / 2.11 / 2.67) | 80.49 / 2.02 / 0.39 / 1.74 / 2.45 | FGVC-Aircraft | Table 2, p. 6 |
| Top-1 / severity, Flamingo type-I (найкращий top-1) | 81.00 / 2.04 | FGVC-Aircraft | Table 2, p. 6 |
| Top-1 / severity / HD@1 / HD@5 / HD@20, HAFrame (type-I CE: 77.65 / 2.34 / 0.52 / 2.25 / 3.19; CRM: 77.63 / 2.30 / 0.51 / 1.11 / 2.18) | 77.71 / 2.21 / 0.49 / 1.11 / 2.18 | CIFAR-100 | Table 3, p. 6 |
| Top-1 / severity / HD@1 / HD@5 / HD@20, HAFrame (type-I CE: 70.68 / 2.22 / 0.65 / 1.95 / 3.37; CRM: 70.67 / 2.16 / 0.63 / 1.17 / 1.75) | 70.89 / 2.04 / 0.59 / 1.14 / 1.73 | iNaturalist2019 | Table 4, p. 7 |
| Top-1 / severity / HD@1 / HD@5 / HD@20, HAFrame (type-I CE: 73.63 / 6.94 / 1.83 / 5.70 / 7.34; CRM: 73.54 / 6.89 / 1.82 / 4.82 / 6.03) | 74.00 / 6.89 / 1.79 / 4.94 / 6.15 | tieredImageNet-H | Table 5, p. 7 |
| Ablation iNat2019 severity: CE → +T(·) → +HAF (фіксований фрейм) → +L_COS | 2.22 → 2.26 → 2.19 → 2.04 | iNaturalist2019 | Table 6, p. 8 |
| Ablation iNat2019 HD@5: CE → +T → +HAF → +L_COS | 1.95 → 1.97 → 1.39 → 1.14 | iNaturalist2019 | Table 6, p. 8 |
| Обрані (α, γ): Aircraft (0.5, 1.0), CIFAR-100 (0.4, 2.0), iNat2019 (0.4, 5.0), tiered (0.5, 3.0) | — | — | §4, p. 6 |

## 6. Що бере огляд
- §8.4 / T8: рядок «HAFrame»: джерело штрафу — фіксована геометрія класифікатора з косинусами S_ij=f(d_ij) + косинусна допоміжна втрата до цієї геометрії; d_T у ВТРАТІ — ТАК (висота LCA → S_ij → цільові косинуси в L_COS, eq. 1–2, 8); n_l — ні; single-label; max L = 1 010 (leaves); partition — ні; image; метрика приросту — mistake severity / HierDist@k при незмінному або кращому top-1 (Table 4: severity 2.04 vs 2.22 CE, top-1 70.89 vs 70.68).
- §7.2 / §8.4: спорідненість із garnot2021leveraging (прототипи з метричним доданком) — там прототипи НАВЧАЮТЬСЯ під d_T, тут фрейм обчислюється АНАЛІТИЧНО і фіксується; обидва — «структура як геометрія простору вкладень», а не як факторизація.
- §12 / T12: той самий набір метрик Bertinetto-лінії, 5 прогонів × 95 % CI; критерій «конкурентоспроможні = severity у межах 0.05 від найкращого» (§4.1, p. 6).
- §9 (хвіст, як застереження): мотивація з minority collapse при дисбалансі (§1) не перевіряється хвостовими метриками — HAFrame не є хвостовим механізмом.
- §7.8: обмеження масштабу — фрейм W∈R^{K×K}, трансформаційний шар з K прихованих одиниць, 1×1-згортка до K каналів (§3.2–3.3, p. 4): пам'ять O(K²) — непридатно для L≈10^5–10^6 без низькорангових замін (авторами не обговорюється).

## 7. Цитати ≤15 слів
- «it is mainly random due to its equiangular nature» (§1, p. 1)
- «fix the linear classifier of a deep neural network to a Hierarchy-Aware Frame» (Abstract, p. 1)
- «the lowest common ancestor (LCA) … as the measurement of their hierarchical distance» (§3.1, p. 3)
- «hierarchies of heights ranging from 3 to 12» (Abstract, p. 1)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ підтверджена; max_L: індекс 1010 = Table 1, p. 5.
- Індекс каже «height 7» для iNat2019 і «height 12» для tiered; garg2022learning для тих самих даних дає «#Levels 8» та «13» (Table 1, p. 8 там) — різниця в одиниці (висота vs кількість рівнів із коренем); фіксую, не згладжую.
- uses_tree_distance=true — сильніше, ніж у garg2022/chan2026: числова d_T (висота LCA) входить у S (eq. 2) і через фіксовані w_i — у цільові косинуси L_COS (eq. 8).
- Розбіжності всередині результатів: на FGVC-Aircraft Flamingo type-I має кращий top-1 (81.00 vs 80.49), на tieredImageNet-H HAFrame ділить найкращу severity (6.89) із CRM type-I та HAFeature type-I (Table 5, p. 7) — приріст на найглибшій ієрархії мінімальний, як і в HAF (garg2022). Type-II базові лінії (Flamingo/HAFeature) на tiered деградують (66.46/68.32 top-1), тож частина переваги HAFrame — від архітектурних правок (T(·), 1×1-згортка), що ablation Table 6 показує явно: сам фіксований фрейм без L_COS дає лише ~0.03–0.07 severity.
- Автори не описують складність/пам'ять; O(K²) для фрейму — мій висновок із визначення W∈R^{K×K}.
- Зв'язки: papyan2020 (neural collapse), yang2022 (фіксований ETF при дисбалансі), bertinetto2020making (HXE/soft labels, датасети), karthik2021 (CRM), chang2021flamingo, garg2022learning (HAFeature/HAF — базова лінія), barz2019 (лінійне відображення d→cos, Fig. 2), ge2021embedding (OT-втрата, цитується як [18]).
- Код: github.com/ltong1130ztr/HAFrame (Abstract) → code_available=true.
