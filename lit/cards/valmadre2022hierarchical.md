# valmadre2022hierarchical — Hierarchical classification at multiple operating points (робочі криві «правильність–специфічність», порогове виведення внутрішніх вузлів, soft-max-margin)

**Бібл.:** Valmadre J. Hierarchical classification at multiple operating points. NeurIPS 2022 (Advances in NeurIPS 35), pp. 18034–18045. DOI: 10.52202/068431-1311 · arXiv:2210.10929v2 · статус: verified (Crossref; arXiv v2 10 Feb 2023)
**Повний текст:** прочитано повністю (arXiv v2: анотація, §1–7, Табл. 1–2, Рис. 1–3; додаток — лише Табл. 3 і Рис. 4 за посиланнями)

## 1. Проблема, яку розв'язує
Ієрархічний класифікатор може передбачати будь-який вузол дерева, не лише листок (NMLNP — Non-Mandatory Leaf-Node Prediction, §2, p. 2): «more general predictions contain less information but have a greater chance of being correct» (§1, p. 1). Компроміс керується порогом на виводі, але «most works on hierarchical classification consider only a single operating point» (§1, p. 1). Потрібен (а) ефективний спосіб будувати повну робочу криву для БУДЬ-ЯКОГО методу, що дає бал кожному вузлу, і (б) чесне порівняння втрат і правил виводу на всьому діапазоні.

## 2. Метод
Постановка: дерево класів Y (листки L ∪ суперкласи), єдиний шлях (siblings mutually exclusive), розмічені лише листки (§3.1, p. 3). Специфічність вимірюється інформаційним вмістом I(y) = log|L| − log|L(y)| (кількість листків-нащадків; надається перевага перед глибиною d(y), бо «better accounts for an imbalanced tree», §3.2, p. 4); правильність — Correct(y,ŷ)=[ŷ⊇y]; Precision/Recall = I(lca(y,ŷ))/I(ŷ) та /I(y) (eq. 3, p. 4). **Виведення:** confidence-threshold inference — вузол максимальної інформації з p(y|x) ≥ τ (§4.1, p. 4); τ=0.5 — majority inference; варіанти plurality, information-threshold, expected-information (Deng), CRM (Karthik/Deng) узагальнено на не-листкові вузли (p. 4–5). **Робоча крива (§5, p. 6–7):** множина досяжних передбачень при всіх τ — Парето-множина «впевненіший ∧ інформативніший» (eq. 19); упорядкована Парето-множина одного прикладу — O(|Y| log |Y|), для збалансованого дерева й τ≥0.5 її розмір обмежений глибиною O(log|Y|), що дає O(N|Y| log|Y|) + злиття O(N log N log|Y|) для всієї вибірки (p. 7). **Втрати/параметризації (§4.2, p. 5–6):** flat softmax по листках (імовірність внутрішнього вузла = сума нащадків, A·softmax); multilabel sigmoid / focal; conditional softmax (YOLO-9000) і conditional sigmoid (HXE-лінія Bertinetto) — top-down по батьках; Deep RTC зі стохастичним розрізом дерева; **PS softmax** — авторська абляція Deep RTC: параметр θ∈R^Y, логіт листка = сума θ по предках (β_L = A_Lᵀθ), тобто лінійна репараметризація flat softmax через спільні параметри (p. 6); **soft-max-descendant** — новий, для кожного предка CE проти «неправильних» вузлів з нормуванням на |L(u)| (eq. 17) — заявлений negative result; **soft-max-margin** — новий, м'яка структурна hinge: CE над усіма вузлами з logit-зсувом α·C(y,y′), C(y,y′)=1−Correct(y,y′), α=5, лише під час навчання (eq. 18, p. 6). Гібридизації немає: один ResNet-18/50 з повним лінійним шаром над |Y| вузлами.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 4 (вторинно 3) | none | image | inferred |
- **P=none** — усі параметризації — повний softmax/sigmoid над Y або L без звуження кандидатів; автор сам застерігає, що повний лінійний шар «may not scale to millions of classes» (§7, p. 10).
- **G=given-taxonomy** — біологічна таксономія iNat21 (7 рівнів, §6, p. 7) і WordNet-ієрархія ImageNet-1k «of [2]» (Bertinetto, §6.1, p. 8).
- **R=4 (головне)** — центральний внесок: вивід САМ обирає вузол дерева (вузол максимальної інформації над порогом τ, Парето-множина eq. 19), і оцінювання проводиться по всій кривій робочих точок; автор показує, що правило виводу й параметризація важать не менше за втрату (flat softmax без жодної ієрархії в навчанні домінує top-down-класифікатори, §7, p. 10). **Вторинно R=3** — запропонована soft-max-margin (eq. 18) є явним структурно-зваженим доданком (margin за Correct(y,y′)); conditional softmax/sigmoid, PS softmax і Deep RTC — R=2 (структура у факторизації/параметризації). Підказка індексу R=4 збережена.
- **W=none** — довгий хвіст не адресується; логіт-корекція Menon [25] узята лише як натхнення для margin-втрати (p. 6); «evaluate hierarchical loss functions in a long-tail setting» — майбутня робота (§7, p. 10). iNat21-Mini збалансований (50 прикладів на вид).
- **M=image** — iNat21-Mini, ImageNet-1k (ResNet-50 із нуля; лінійна голова над CLIP ViT-B/32) (§6.1, p. 8).

## 4. Датасети й масштаб
| Колекція | L (класів-листків) | N (train) | Глибина | Джерело |
|---|---|---|---|---|
| iNat21-Mini | 10 000 видів | 500 000 (= 50 прикладів × 10 000 видів, обчислено з §6) | 7 рівнів | §6, p. 7 |
| ImageNet-1k (ієрархія Bertinetto [2]) | 1 000 | не надруковано в статті | не надруковано | §6.1, p. 8 |
| iNat21 «unseen»: половина листків вилучена з навчання й ієрархії | 5 000 seen (обчислено) | — | — | §6.3, p. 10 |
**max_L:** 10 000 (§6, p. 7: «10,000 biological species in a seven-level taxonomy»; L_unit: leaves — загальна кількість вузлів |Y| у основному тексті не надрукована). Single-label (single-path), вивід не-листкових вузлів.

## 5. Метрики та ключові числа
Метрики (§3.2, p. 4): Correct/Exact; інформаційні Precision/Recall через LCA (eq. 3); інтегральні — AP (∫Precision dRecall), AC (∫Correct dRecall), R@90C / R@95C (Recall при 90/95 % Correct); F1 для majority і leaf inference. Усі — з інформацією, не глибиною (Table 1 caption, p. 8).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| AP / AC / R@90C / R@95C, Flat softmax | 66.90 / 64.71 / 52.44 / 45.88 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, Cond softmax (top-down) | 60.72 / 57.47 / 42.03 / 35.71 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, Cond sigmoid (HXE-лінія) | 60.64 / 57.13 / 40.52 / 34.29 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, Deep RTC* | 66.05 / 60.67 / 30.56 / 17.64 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, PS softmax* | 68.90 / 66.86 / 55.55 / 49.13 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, Soft-max-descendant | 66.46 / 64.19 / 49.15 / 43.29 | iNat21-Mini val | Table 1, p. 8 |
| AP / AC / R@90C / R@95C, Soft-max-margin | 67.63 / 65.97 / 56.53 / 50.65 | iNat21-Mini val | Table 1, p. 8 |
| Leaf-F1: Flat / PS softmax = Deep RTC / Soft-max-margin | 69.86 / 71.65 / 69.89 | iNat21-Mini val | Table 1, p. 8 |
| AP All / Seen / Unseen: Flat, Cond softmax, PS softmax, Soft-max-margin | 59.2/69.3/49.5; 57.3/63.4/51.6; 61.3/70.6/52.3; 59.1/70.0/48.3 | iNat21 (½ листків небачені) | Fig. 3 table, p. 9 |
| AC All / Seen / Unseen: Flat, Cond softmax, PS softmax, Soft-max-margin | 36.7/50.8/23.5; 31.0/38.9/24.1; 38.2/51.2/26.4; 38.7/54.0/23.9 | iNat21 (½ листків небачені) | Fig. 3 table, p. 9 |
| Оптимальні гіперпараметри label smoothing і HXE = flat softmax; оптимальна ймовірність розрізу Deep RTC = 0 | — | iNat21-Mini | §6.1, p. 8; Fig. 4 (appendix) |
| Складність кривої: Парето-множина O(|Y| log|Y|)/приклад; O(N|Y| log|Y|) + O(N log N log|Y|) | — | — | §5, p. 7 |

## 6. Що бере огляд
- §12 / T12: головне джерело для тези «одна робоча точка вводить в оману»: криві Correct–Recall(I) та Precision–Recall(I) з інформаційною специфічністю (I(y)=log|L|−log|L(y)|), а не глибиною; припущення метрик — єдиний шлях, повна листкова розмітка, рівномірний розподіл по листках для I(y); Парето-алгоритм O(N|Y| log|Y|).
- §8.4 / T8: рядок «soft-max-margin»: джерело штрафу — margin C(y,y′)=1−Correct(y,y′) (бінарний: предок чи ні, БЕЗ d_T і без I(y) у втраті); n_l — ні; single-label (NMLNP); max L = 10 000 (leaves); partition — ні; image; метрика приросту — AP/AC/R@XC з робочих кривих (+5.7 п. R@90C проти flat softmax при рівному leaf-F1, Table 1). Рядки для conditional softmax/sigmoid (R=2), Deep RTC, PS softmax — як контрольні.
- §8.4 / §8.2: емпіричний удар по top-down (R=2): «top-down classifiers are dominated by a naïve flat softmax classifier across the entire operating range» (Abstract), пояснення — грубі класи «better learned using a union of low-level classifiers» (§6.2, p. 9; Table 2). Для XMC-огляду це аргумент проти жорсткого top-down-навчання за заданою таксономією і за «плоске навчання + структурний вивід» (R=4).
- §9 (хвіст): експеримент із небаченими листками (§6.3, p. 10) — top-down (cond softmax/sigmoid) конкурентоспроможніші саме на unseen-класах, soft-max-margin «relatively poor for unseen classes»; PS softmax найкращий у обох режимах — місток до 7.5 (label-features/zero-shot) і 9.
- §7.8 / T7 (частково): явне застереження про масштаб — повний лінійний шар над |Y| «may not scale to millions of classes, where embeddings or metric learning are more suitable» (§7, p. 10).
- §11 / T10: iNat21-Mini (10 000 листків, 7 рівнів, 50/клас — збалансований); ImageNet-1k з ієрархією Bertinetto.

## 7. Цитати ≤15 слів
- «most works on hierarchical classification consider only a single operating point» (§1, p. 1)
- «top-down classifiers are dominated by a naïve flat softmax classifier across the entire operating range» (Abstract, p. 1)
- «We prefer information as it better accounts for an imbalanced tree» (§3.2, p. 4)
- «this loss is ineffective; it is included as a negative result» (§4.2, p. 6; про soft-max-descendant)
- «it may not scale to millions of classes, where embeddings or metric learning» (§7, p. 10)

## 8. Розбіжності, застереження, зв'язки
- Індексна підказка ⟨none, given-taxonomy, 4, none, image⟩ — прийнята; R=3 (soft-max-margin) і R=2 (PS softmax, conditional softmax) зафіксовано як вторинні, бо стаття порівнює ціле сімейство. Для T8 доцільно заводити окремі рядки на рівні втрат, а не статті.
- max_L: індекс 10 000 = текст (§6, p. 7). |Y| (усі вузли) не надруковано; для ImageNet-1k глибина/N не надруковані.
- uses_tree_distance=false: у ВТРАТАХ немає числової відстані — margin-вартість бінарна (1−Correct); LCA та інформаційний вміст I(y) живуть лише в метриках і в правилі виводу. Це важливо для T8: інформаційна специфічність — метрика, не штраф.
- N для iNat21-Mini (500 000) обчислено з «50 examples each for 10,000 species» — не надруковано явно.
- Розбіжність усередині статті: PS softmax найкращий на iNat21-Mini (Table 1), але на ImageNet-1k «PS softmax underperformed the flat softmax» (§6.1, p. 8); soft-max-margin стабільно кращий за існуючі методи на обох. Deep RTC та PS softmax — фактично одна модель (виноска до Table 1: оптимальна ймовірність розрізу = 0).
- Multilabel: автор зазначає, що ієрархічну класифікацію «can be seen as multi-label classification» через предків (§3.1, p. 3), але постановка — single-path, взаємовиключні сиблінги → multilabel=false.
- Зв'язки: bertinetto2020making (HXE = cond sigmoid; soft labels ≈ label smoothing — обидва зводяться до flat softmax при оптимальних гіперпараметрах, §6.1), karthik2021 / deng2012 (CRM, expected information), wu2020 (Deep RTC), redmon2017 (conditional softmax), menon2021 (logit adjustment → soft-max-margin), garg2022learning / liang2023inducing (та сама лінія mistake severity, але одна робоча точка).
- Код: github.com/jvlmdr/hiercls, MIT (Abstract; §6, p. 7) → code_available=true.
