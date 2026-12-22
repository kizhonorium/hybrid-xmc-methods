# ullah2024labels — Labels in Extremes: How Well Calibrated are Extreme Multi-label Classifiers? (ECE@k / calibration@k; 9 моделей × 4 сімейства × 7 колекцій; ізотонічна регресія)

**Бібл.:** Ullah N., Schultheis E., Zhang J., Babbar R. Labels in Extremes: How Well Calibrated are Extreme Multi-label Classifiers? arXiv: 2411.04276 (v1, 6 Nov 2024) · статус: verified (arXiv API; конференційна версія не підтверджена)
**Повний текст:** прочитано повністю (arXiv v1, 22 с. з додатками: анотація, §1–7, Табл. 1–4, Fig. 1–2, 5; Appendices A–C, Tables 7–8 — не читано; адреси — сторінки arXiv-версії)

## 1. Проблема, яку розв'язує
XMC-класифікатор виконує дві неявні задачі: оцінити «worth» кожної мітки і вибрати кандидатів; стандартна оцінка (P@k, PSP@k) бачить лише **порядок**, тоді як застосунки (реклама: «whether to pay the fee to be allowed to display the corresponding ad», Abstract, p. 1; ICD-кодування; абстиненція) потребують **каліброваних ймовірностей**. Калібрування у XMC «has hitherto not been done in this field» (Abstract, p. 1). Наївна ECE безглузда в довгохвостому просторі міток.

## 2. Метод (метрика + протокол)
Маргінальна калібрація: ∀j E[Y_j | φ_j(X) = η_j] = η_j (eq. 5, p. 3), ECE = Σ_j E|P[Y_j=1|φ_j(X)] − φ_j(X)| (eq. 6, p. 3). Проблема: «As most labels are tail labels, and thus φ_j(X) ≪ 1 for much of the probability mass, the expectation above will mainly focus on accurately estimating the unlikely tail labels» (p. 3) — для Eurlex/Renee ECE = 0.05 («almost perfect»), тоді як обмежена top-5 масою **ECE@k = E Σ_{j∈top_k φ(X)} |P[Y_j=1|φ_j(X)] − φ_j(X)|** (eq. 7, p. 3) дає 9.25 (p. 3). Означення: **calibration@k** — калібрація лише на k передбачених мітках; узагальнює confidence calibration (k=1). Контрприклад (Table 1, p. 3): маргінальна калібрація кожної мітки **не** гарантує top-k калібрації — «top-k selection introduces a bias» (p. 3). Оцінка — біннінг (eq. 8, p. 3): ECE (рівні біни), ACE (квантильні), Brier як доповнення (§4, p. 5). Пост-хок: ізотонічна регресія (непараметрична, k-fold на тесті: навчити на k−1 фолдах, застосувати до решти, p. 5) vs Platt scaling. Моделі (§3, pp. 4–5): лінійні OvA (DiSMEC), PLT (napkinXC, 3 дерева), глибокі (AttentionXML), трансформери з мета-класифікаторами (LightXML, CascadeXML, Renee), моделі з ознаками міток (NGAME, GalaXC, Gandalf, Renee); ELIAS — окремо для аналізу мета-класифікаторів (p. 7). Структуру міток метрика не бачить; аналіз впливу дерев (мета-класифікаторів) — емпіричний спостережний.

## 3. Кодування ⟨P, G, R, W, M⟩
Не метод (is_method=false): бенчмарк/метричне дослідження; P..M = null. Для T12: ECE@k **не** зважує мітки за частотою (не бачить хвіст явно, лише через top-k масу) і **не** бачить таксономію («metric_sees=neither», індексна корекція підтверджена текстом). Модальність усіх колекцій — текст (короткі/довгі тексти, ознаки міток).

## 4. Датасети й масштаб (Table 3, p. 5)
| Колекція | N train | L | N test | сер. міток/приклад | сер. прикладів/мітку |
|---|---|---|---|---|---|
| Eurlex-4K | 15 449 | 3 956 | 3 865 | 5.30 | 20.79 |
| AmazonCat-13K | 1 186 239 | 13 330 | 306 782 | 5.04 | 448.57 |
| Wiki-500K | 1 779 881 | 501 070 | 769 421 | 4.75 | 16.86 |
| Amazon-670K | 490 449 | 670 091 | 153 025 | 5.45 | 3.99 |
| Amazon-3M | 2 812 281 | 1 717 899 | 742 507 | 36.17 | 31.64 |
| LF-Amazon-131K | 294 805 | 131 073 | 134 835 | 5.15 | 2.29 |
| LF-WikiSeeAlso-320K | 693 082 | 312 330 | 177 515 | 4.68 | 2.11 |
| LF-AmazonTitles-131K | 294 805 | 131 073 | 134 835 | 5.15 | 2.29 |
**max_L:** 1 717 899 (Amazon-3M, Table 3, p. 5; L_unit: плоскі мітки). Примітка: у Table 3 вісім рядків, хоча анотація каже «seven benchmark datasets» (LF-Amazon-131K і LF-AmazonTitles-131K мають ідентичні статистики — один корпус, різні ознаки). Частка хвоста явно не подана; лише сер. прикладів/мітку (2.11–3.99 для LF-колекцій і Amazon-670K).

## 5. Метрики та ключові числа (ECE@5, %, Table 2, p. 5; Table 4, p. 7)
| Модель | Eurlex-4K | AmazonCat-13K | Wiki-500K | Amazon-670K | Адреса |
|---|---|---|---|---|---|
| DiSMEC → DiSMEC-I | 32.86 → 0.05 | 58.38 → 0.05 | – | 17.76 → 0.04 | Table 2, p. 5 |
| PLT → PLT-I | 9.67 → 0.96 | 4.63 → 0.05 | 13.3 → 0.04 | 19.7 → 0.04 | Table 2, p. 5 |
| AttentionXML → -I | 10.9 → 0.32 | 2.65 → 0.04 | 10.01 → 0.05 | 16.11 → 0.02 | Table 2, p. 5 |
| LightXML → -I | 13.28 → 0.26 | 4.16 → 0.01 | 10.23 → 0.03 | 12.86 → 0.05 | Table 2, p. 5 |
| CascadeXML → -I | 12.76 → 0.43 | 8.28 → 0.13 | 12.26 → 0.03 | 14.54 → 0.04 | Table 2, p. 5 |
| Renee → Renee-I | 9.25 → 0.59 | 3.6 → 0.06 | 10.13 → 0.04 | 14.94 → 0.05 | Table 2, p. 5 |
| Модель (з ознаками міток) | LF-AmazonTitles-131K | LF-WikiSeeAlso-320K | | | |
| GalaXC → -I | 28.78 → 0.04 | 18.09 → 0.07 | | | Table 4, p. 7 |
| NGAME → -I | 19.29 → 0.04 | 21.3 → 0.09 | | | Table 4, p. 7 |
| Renee → -I | 13.23 → 0.05 | 12.29 → 0.06 | | | Table 4, p. 7 |
| Gandalf → -I | 10.26 → 0.05 | 12.15 → 0.05 | | | Table 4, p. 7 |
Якісні висновки (§5, pp. 5–7): (1) трансформери/глибокі — «classical overconfidence curve»; (2) лінійні та PLT — «consistent under-confidence»; (3) двоенкодери (contrastive) — ймовірності стиснуті в середині діапазону, «opposite shape» до трансформерів; аугментаційні методи з ознаками міток і симетричною BCE (Renee, Gandalf) калібровані краще за двоенкодери (NGAME, GalaXC); **м'які** мітки Gandalf > жорстких Renee (p. 6). **Мета-класифікатори**: від випадкових (LightXML-random, найгірша ECE) до навчених (ELIAS — «superior calibration across all k values») калібрація зростає; але **CascadeXML** (мульти-роздільний мета-класифікатор) калібрований гірше за одно-роздільні — «hierarchical strategies, while potentially enhancing precision, may not necessarily improve probability estimates» (p. 7). **Масштаб**: ECE@k Renee росте від 4K до 3M міток (Fig. 5, p. 7) через спадання прикладів/мітку; AmazonCat-13K калібрований краще за Eurlex-4K (448.57 vs 20.79 прикладів/мітку). Ізотонічна > Platt (App. C); спільна vs роздільна top-k калібрація — без різниці (App. B); після ізотонії ECE ≈ ACE ≈ 0, і «we cannot reliably rank the recalibrated models» (p. 7). Ізотонія «without compromising prediction accuracy» (§7, p. 8).

## 6. Що бере огляд
- §12 / T12 (означення й припущення): ECE@k = calibration@k (eq. 7, p. 3) + контрприклад про маргінальну vs top-k калібрацію (Table 1); припущення: OvA-декомпозиція, вибір top-k, біннінг (ECE фіксовані / ACE квантильні), тест-фолди для ізотонії; метрика не зважує частоти й не бачить структуру.
- §12.3 / §13 (відкриті проблеми): у гібридних (дерево + трансформер) архітектурах мета-класифікатор змінює калібрацію: навчений індекс (ELIAS) — краще, каскад різних роздільностей (CascadeXML) — гірше; «unclear whether the resulting two-level scoring rule is still a proper loss» (p. 7) — пряме питання для §8.3/§13 про ймовірнісну коректність гібридів; калібрація на рівні окремих міток (хвіст) відкладена як майбутня робота (§7, p. 8).
- §9 (хвіст): наївна ECE «ховає» помилки у масі хвостових φ_j ≪ 1; ECE@k росте з L при спаданні прикладів/мітку (Fig. 5) — калібрація як ще один вимір «ціни хвоста».
- §7.6 / §7.5: контраст калібрації contrastive-двоенкодерів vs BCE-аугментації ознаками міток — аргумент на користь симетричної BCE/м'яких міток для ймовірнісних виходів.
- §11 / T10: Table 3 — 8 колекцій із N/L/N_test і середніми; Amazon-3M L = 1 717 899.
- T4 (як бенчмарк): осі — калібрація × сімейства моделей × масштаб; найпізніший рік у джерелах — 2024 (Renee, Gandalf); структурна вісь не покрита.

## 7. Цитати ≤15 слів
- «only the relative order of scores matters» (Abstract, p. 1)
- «naive application of Expected Calibration Error (ECE) leads to meaningless results» (Abstract, p. 1)
- «top-k selection introduces a bias» (§2, p. 3)
- «hierarchical strategies, while potentially enhancing precision, may not necessarily improve probability estimates» (§5, p. 7)
- «unclear whether the resulting two-level scoring rule is still a proper loss» (§5, p. 7)
- «improves model calibration without compromising prediction accuracy» (§7, p. 8)

## 8. Розбіжності, застереження, зв'язки
- «Seven benchmark datasets» (Abstract) vs 8 рядків у Table 3 (LF-Amazon-131K = LF-AmazonTitles-131K за статистикою) — рахувати як 7 корпусів.
- «Nine models from four families» (Abstract): у Tables 2/4 — DiSMEC, PLT, AttentionXML, LightXML, CascadeXML, Renee, NGAME, GalaXC, Gandalf = 9; ELIAS згадано в аналізі мета-класифікаторів (p. 7) як десятий — деталі, ймовірно, в Appendix (не читано).
- Ізотонія навчається k-fold **на тестовій вибірці** (p. 5) — протокол легітимний для оцінки калібровності, але числа «-I» не є результатом «чистого» деплою.
- Точність (P@k) моделей у картці не наведена (Fig. 3 — P@5 vs ECE@5 для LF-AmazonTitles-131K, графік).
- Індексна корекція «metric_sees=neither» підтверджена: ECE@k без частотних ваг і без структури; калібрація по окремих мітках — future work.
- Структура міток не використовується у метриці; вплив структури (мета-класифікаторів) досліджено лише емпірично.
- Код: не анонсовано в основному тексті (лише посилання на napkinXC, AttentionXML репозиторії, p. 4) → code_available=null.
- Зв'язки: schultheis2024consistent (той самий колектив; macro@k vs calibration@k — два «неранжувальні» виміри якості), babbar2019data (DiSMEC — найгірше калібрований до ізотонії: 58.38 на AmazonCat), dodge2019show (звітність — тут аналогічно: калібрацію не звітують), wei2019does (top-k як єдине, що бачить стандартна оцінка).
