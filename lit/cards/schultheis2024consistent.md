# schultheis2024consistent — Consistent algorithms for multi-label classification with macro-at-k metrics (оптимальний класифікатор = top-k афінно перезважених маргіналів; консистентний Frank–Wolfe)

**Бібл.:** Schultheis E., Kotłowski W., Wydmuch M., Babbar R., Borman S., Dembczyński K. Consistent algorithms for multi-label classification with macro-at-k metrics. ICLR 2024 (poster). arXiv: 2401.16594 (v3, 29 Jun 2024) · статус: verified (OpenReview XOnya9gSdF + arXiv)
**Повний текст:** прочитано повністю (анотація, §1–7, Табл. 1–2, Algorithm 1, Appendix I / Table 8; додатки B–H з доведеннями та Tables 3–7 — переглянуто вибірково)

## 1. Проблема, яку розв'язує
Метрики XMC поділяються на instance-wise (P@k, nDCG@k), micro та macro (§1, p. 1). Macro-усереднення «treats all the labels equally important», що «prevents ignoring labels with a small number of positive examples» (§1, p. 2); навпаки, «one can remove tail labels from the training set with almost no drop of performance in terms of … precision@k and nDCG@k» (§1, p. 2; Wei & Li 2019). Але macro-precision/recall без бюджету вироджуються («predict nothing … or everything», §1, p. 2), тому потрібне обмеження «рівно k міток на приклад» — **macro-at-k**. Проблема: at-k обмеження «couples the otherwise independent binary classification tasks» (Abstract), і задача перестає розкладатися по мітках.

## 2. Метод
Population-utility (PU) постановка: класифікатор h: X→{0,1}^m з ‖h(x)‖₁=k; метрика Ψ(h)=Ψ(C(h)) — функція тензора матриць плутанини C_j (Def. 3.1–3.2, p. 4); macro-at-k — лінійне усереднення Ψ = m⁻¹Σ_j ψ(C_j) (eq. 3, p. 4), ψ — будь-яка бінарна міра з Table 1 (accuracy, precision, recall, F_β, Jaccard, balanced accuracy, G-mean, AUC; p. 4). **Theorem 4.1** (p. 5): для лінійних Ψ = G·C оптимальний класифікатор — h*(x) = top_k(a ⊙ η(x) + b), де a_j = G_j⁰⁰+G_j¹¹−G_j⁰¹−G_j¹⁰, b_j = G_j⁰¹−G_j⁰⁰, η_j(x) = P(y_j=1|x) (eq. 5–6); приклади: macro-precision@k → top-k за η_j; macro-recall@k → top-k за η_j(x)/P(y_j=1) (p. 5). **Theorem 4.4** (p. 6): для нелінійних Ψ (F1, G-mean…) за припущеннями 4.2–4.3 оптимальний C* існує, і h* максимізує лінійну корисність з G = ∇Ψ(C*). Оскільки C* невідомий, **Algorithm 1** (Frank–Wolfe, p. 7): розбити вибірку на S₁ (оцінювач η̂) і S₂ (оцінка C), ітеративно розв'язувати лінеаризовану задачу через Theorem 4.1 і будувати **рандомізований** класифікатор як суміш top-k правил; **Theorem 5.1** (p. 7) — консистентність за умови консистентності оцінювача η̂ (регрет ∝ L1-похибка η̂). Збігається за 3–10 ітерацій (§6, p. 9). Структура міток не використовується; для AmazonCat як оцінювач η̂ взято розріджене лінійне дерево міток (PLT), але лише як чорну скриньку для ймовірностей (§6, p. 8).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | text | inferred |
- **P=none** — метод працює над маргіналами η̂(x) для всіх m міток; розбиття простору міток відсутнє (PLT-оцінювач для AmazonCat — зовнішній компонент, не частина внеску).
- **G=none** — жодної таксономії; єдина «структура» — апріорні частоти P(y_j=1).
- **R=0** — **структура міток не використовується** ні у втраті, ні у виводі.
- **W=reweighting** — механізм хвоста: (i) вибір цільової метрики macro-at-k, «balanced emphasis across labels independent of their frequencies» (§3, p. 4); (ii) реалізація — **афінне перезважування маргіналів на виводі** a_j η_j(x) + b_j з вагами, які FW навчає з матриць плутанини (Theorem 4.1, Algorithm 1); бейзлайни TOP-K+w_POW (w_j = p̂_j^{−0.5}) і w_LOG — евристичні варіанти того самого важеля (§6, p. 9). Індексна підказка — «none (metric-level)»; див. §8.
- **M=text** (домінантно): RCV1X, AmazonCat — текст; MediaMill (відео-ознаки), Flickr (теги зображень) — малі, нетекстові; модальність для методу не має значення (працює над η̂).

## 4. Датасети й масштаб
| Колекція | L (m) | N train | N test | E‖y‖₁ | сер. позитивів/мітку | Оцінювач η̂ | Джерело |
|---|---|---|---|---|---|---|---|
| MediaMill | 101 | 30 993 | 12 914 | 4.36 | 1338.8 | MLP | Table 2, p. 8 |
| Flickr | 195 | 56 359 | 24 154 | 1.34 | 412.6 | MLP | Table 2, p. 8 |
| RCV1X | 2 456 | 623 847 | 155 962 | 4.80 | 1218.6 | MLP | Table 2, p. 8 |
| AmazonCat | 13 330 | 1 186 239 | 306 782 | 5.04 | 448.6 | sparse linear PLT | Table 2, p. 8; §6, p. 8 |
**max_L:** 13 330 (Table 2, p. 8, AmazonCat; L_unit: плоскі мітки). Хвіст: на AmazonCat «the majority of labels have only a few (less than 10) positive instances» (§6, p. 9).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro-P@5 / Macro-R@5 / Macro-F1@5: TOP-K | 46.43 / 32.72 / 35.06 | AmazonCat | Table 2, p. 8 |
| Macro-P@5 / Macro-R@5 / Macro-F1@5: TOP-K+w_POW | 44.85 / 53.78 / 46.30 | AmazonCat | Table 2, p. 8 |
| Macro-P@5 / Macro-R@5 / Macro-F1@5: MACRO-P_FW / MACRO-R_FW / MACRO-F1_FW | 55.85 / 66.98 / 41.92 | AmazonCat | Table 2, p. 8 |
| Instance-P@5: TOP-K vs MACRO-F1_FW (ціна macro-оптимізації) | 63.63 vs 55.73 | AmazonCat | Table 2, p. 8 |
| Macro-F1@5: TOP-K / TOP-K+w_POW / ℓ_FOCAL / ℓ_ASYM / MACRO-F1_FW | 7.64 / 13.64 / 7.75 / 8.41 / 13.68 | RCV1X | Table 2, p. 8 |
| Macro-F1@5: TOP-K / MACRO-F1_FW | 7.71 / 13.82 | MediaMill | Table 2, p. 8 |
| Macro-F1@5: TOP-K / MACRO-F1_FW | 23.49 / 29.43 | Flickr | Table 2, p. 8 |
| **Чутливість до хвоста** (PLT, повний vs 1 000 head-міток, тест на всіх): P@5 | 63.74 → 58.21 (−8.67 %) | AmazonCat-13k | Table 8, p. 30 |
| те саме: PSP@5 | 70.35 → 57.41 (−18.40 %) | AmazonCat-13k | Table 8, p. 30 |
| те саме: Macro-P@5 / Macro-R@5 / Macro-F1@5 | 44.16 → 4.32 (−90.21 %) / 30.57 → 4.10 (−86.59 %) / 32.84 → 3.77 (−88.51 %) | AmazonCat-13k | Table 8, p. 30 |
| Збіжність FW | 3–10 ітерацій; вивід усереднено по 10 прогонах | усі | §6, p. 9 |

## 6. Що бере огляд
- §12.2 / T12 (означення й припущення): формальне означення macro-at-k (eq. 3 + ‖h(x)‖₁=k, p. 4), список бінарних мір (Table 1), PU-постановка й консистентність (Def. регрету, p. 4); припущення T12: відома/оцінена η(x), рандомізований класифікатор, at-k бюджет; **не** визначає coverage@k (індексний опис це приписує — неточно, див. §8).
- §12.2 / §9 (метрика визначає видимість хвоста): Table 8 — прямий кількісний контраст: відкидання >90 % простору міток коштує P@5 −8.7 %, PSP@5 −18.4 %, macro@5 −86…−90 % (p. 30); це аргумент, що навіть PSP «майже не бачить» хвоста — узгоджено з wei2019does і посилено проти Jain et al. 2016.
- §3.3 (формальна частина хвоста): at-k обмеження зв'язує незалежні бінарні задачі (§3, p. 4); Theorem 4.1 — оптимальне правило «top-k афінно перезважених маргіналів» — теоретичне обґрунтування post-hoc перезважування (пор. kang2020decoupling τ-norm/LWS у single-label зорі).
- §9 / T6: ⟨none, none, 0, reweighting, text⟩; hybrid=false; механізм хвоста — вибір метрики + перезважування на виводі, повністю відокремлений від енкодера (працює над будь-яким η̂, зокрема PLT).
- §13: обмеження — на найбільшій колекції FW «sometimes fail», бо більшість міток має <10 позитивів і η̂, C оцінюються погано; евристика w_POW може бути кращою (§6, p. 9) — відкрите питання оцінювання η для хвоста.
- §7.8 (побічно): вартість — лише post-hoc над готовим η̂; часи в Table 5 (Appendix G).

## 7. Цитати ≤15 слів
- «the at-k constraint couples the otherwise independent binary classification tasks» (Abstract, p. 1)
- «Macro-averaging treats all the labels equally important» (§1, p. 2)
- «selecting the k highest-scoring labels based on an affine transformation of the marginal label probabilities» (§1, p. 2)
- «This is specifically the trade-off we want to achieve for tail labels!» (fn. 2, p. 4)
- «macro-at-k measures decrease between 60% and 90% if tail labels are ignored» (App. I, p. 30)
- «decreases by just 1%-20% despite discarding over 90% of the label space» (про PSP; App. I, p. 30)

## 8. Розбіжності, застереження, зв'язки
- **Підказка індексу** W = «none (metric-level; macro-at-k objective)». Кодую W=reweighting: операційний механізм — афінне перезважування маргіналів a_j η_j + b_j на виводі (Theorem 4.1) з вагами, навченими FW; «вибір метрики» сам по собі не є механізмом навчання/виводу, а рубрика просить те, що метод РОБИТЬ. Залишаю на розсуд кодувального проходу; P/G/R/M без конфлікту.
- Індексний опис (description_uk) згадує «coverage@k» — у тексті такої метрики немає (Table 1: accuracy, precision, recall, F_β, Jaccard, balanced accuracy, G-mean, AUC); не використовувати цю статтю як джерело означення coverage@k.
- Модальність змішана (MediaMill — відео, Flickr — зображення/теги, RCV1X/AmazonCat — текст); M=text за найбільшими колекціями та XMC-контекстом; метод модально-агностичний.
- Table 8 (App. I) відтворює дизайн Wei & Li 2019 (відсікання хвоста) — але з протилежним висновком щодо macro-метрик; зауважити, що обидві статті використовують AmazonCat/PLT-подібні моделі, тож порівняння коректне.
- MACRO-R_FW точно відтворює MACRO-R_PRIOR (закрита форма) в усіх випадках (Table 2) — валідація алгоритму.
- Структура міток не використовується; uses_tree_distance=false; PLT для AmazonCat — лише оцінювач η̂.
- Код: https://github.com/mwydmuch/xCOLUMNs (fn. 5, p. 8) → code_available=true.
- Зв'язки: wei2019does (мотивація Table 8), babbar2019data / Jain 2016 (PSP), qaraei2021convex (propensity у навчанні — інший важіль), kang2020decoupling (post-hoc перезважування класифікатора в зорі), huang2021balancing (focal/DB-loss — бейзлайни ℓ_FOCAL/ℓ_ASYM тут дають малий приріст macro).
