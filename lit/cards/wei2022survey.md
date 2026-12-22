# wei2022survey — A Survey on Extreme Multi-label Learning

**Бібл.:** Wei T., Mao Z., Shi J.-X., Li Y.-F., Zhang M.-L. A Survey on Extreme Multi-label Learning. arXiv:2210.03968 (v1, 8 жовт. 2022; єдина версія, коментар «A preliminary version»), 18 стор. · статус: verified (DBLP: лише CoRR; журнальної версії немає станом на 2026-09-07 ⇒ препринт)
**Повний текст:** прочитано (економно: анотація, §1–3 з заголовками, Fig. 2, Tables 3–7, §4.3, §5–6, список джерел); `lit/text/wei2022survey.txt`, 163 К символів, 18 сторінок (сторінки відновлено за колонтитулами).

## 1. Проблема, яку розв'язує
Перший спеціалізований огляд екстремального мультиміткового навчання (extreme multi-label learning, XML): формальне означення задачі, порівняння з суміжними постановками, таксономія методів за трьома «перспективами», зведення складності, ресурси (код, датасети), відкриті проблеми. Самопозиціювання: «As far as we know, this is the first pioneer survey related to XML.» (§1.2, p. 2). Не метод: `is_method=false`.

## 2. Структура і власна таксономія (для T4/T5)
**Перелік секцій (заголовки з тексту):**
1 Introduction — 1.1 Real-world Examples (1.1.1 Recommender Systems; 1.1.2 Search Engines); 1.2 Motivation and Contribution; 1.3 Organization of the Survey
2 An Overview of Extreme Multi-label Learning — 2.1 Problem Definition of XML; 2.2 Comparison with Other Settings (Table 3, p. 3); 2.3 The Challenges of XML (Volume / Quantity / Quality)
3 Taxonomy of XML — 3.1 Model Architecture (3.1.1 Binary Relevance, Table 4 складності, p. 4; 3.1.2 Embedding-based methods; 3.1.3 Tree-based methods, Table 5, p. 7; 3.1.4 Additional Model Speedup Techniques: shortlisting, negative sampling, ANNS); 3.2 The Long-Tailed Label Distribution (Definition 1 head/tail, p. 8; 3.2.1 Robust Loss Function; 3.2.2 Data Manipulation; 3.2.3 Knowledge Transfer); 3.3 Weakly Supervised XML (missing labels, zero-shot: ZestXML, MACLR; open-vocabulary: GROOV)
4 Run Experiments in XML — 4.1 Implementations (Table 7, p. 11: 37 методів × властивості P1–P5 + посилання на код); 4.1.1 Dataset Statistics (Table 6, p. 11); 4.2 Commonly Used Benchmark Datasets; 4.3 Evaluation Metrics (p. 12–13)
5 Future Research Directions — 5.1 Problems of Existing Methodologies; 5.2 The Tail Label Problem; 5.3 Weakly Supervised XML; 5.4 Modeling Label Correlations; 5.5 XML Meets Computer Vision
6 Conclusion. Fig. 6 (p. 12) — хронологічний огляд репрезентативних робіт.

**Осі власної таксономії (Fig. 2, p. 4)** — таксономія «від викликів» (§2.3, p. 3):
- *Volume → Model Assumption*: Binary Relevance (One-vs-Rest, Speedup Training, Sparse Regularization) · Tree-based (Instance Tree, Label Tree) · Embedding-based (Non-linear, Linear). Три припущення про простір міток: «label independent assumption, low-rank assumption, and the hierarchical structure assumption» (§2.3, p. 3) ↔ BR / вбудовування / дерева.
- *Quantity → Tail-label Learning*: Sparse Assumption (sparse decomposition) · Knowledge Transfer (weight sharing) · Data Manipulation (re-sampling, data augmentation, label-specific feature) · Robust Loss Function (propensity-scored loss, adversarial training loss).
- *Quality → Weak Supervision*: Zero-shot (feature similarity) · Missing Label (unbiased loss) · Streaming Label (knowledge distillation) · Multi-instance (label enhancement).
- Внутрішня неузгодженість: §3.1 (p. 3) називає «три гілки» (BR, embedding, tree), але Table 7 (p. 11) і Fig. 6 (p. 12) оперують четвертою категорією «Deep Learning». Fig. 4 (p. 7, «Domain relevance of different types of XML methods») визнає перетин категорій: «Note that the introduced XML methodologies may overlap with each other.» (§3.1.3, p. 7) — але гібридність як клас не виділено (слово hybrid — 0 входжень).

**Які методи покриває (Table 7, p. 11, 37 методів):** AnnexML, ExMLDS, LEML, DEFRAG, W-LTLS, SLEEC, LdSM, PfastreXML, PLT, FastXML, SwiftXML, CRAFTML, DiSMEC, Label Filters, PD-Sparse, PPD-Sparse, Parabel, ProXML, Bonsai, Slice, MACH, GLaS, fastTextLearnTree, XML-CNN, AttentionXML, LightXML, APLC-XLNet, X-Transformer, XR-Linear, XR-Transformer, ZestXML, MACLR, DECAF, SiameseXML, Astec, ECLARE, GalaXC. Лише в тексті: HOMER (§3.1.3, p. 7), LTLS, REML, PECOS, NGAME, GROOV, EAGLE, MALTOR, MLRF, MUFIN (§5.5, p. 14).

**Покриття осей (підрахунок по тексту):** extreme ✓; хвіст ✓ (§3.2 + §5.2; «tail» 95 входжень); ієрархія ✗ як задана таксономія («hierarch» 7 входжень: 3 у списку джерел, HOMER, «hierarchical structure assumption», «hierarchical clusters», «hierarchical binary decision tree» — усі про НАВЧЕНІ дерева; CPV/ICD/WordNet/MeSH — 0); мультимодальність — лише як напрям (§5.5, p. 14: «Almost existing studies in XML use text data for model evaluation»; MUFIN — 1 згадка; «multi-modal» 2 входження); LLM — 0 входжень; двоенкодери згадано через SiameseXML/ANNS (§3.1.4, p. 7–8), не як клас.
**Список джерел:** 167 позицій ([1]–[167], p. 14–18); найпізніший рік — 2022 (8 позицій), 2023 — 0.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (огляд, не метод) |
Не застосовується: `is_method=false`. Для T5 корисно відобразити їхні осі на наші: «Model Assumption» ≈ наша P (label independence → none; hierarchical structure → disjoint/дерево) при G=learned лише; «Tail-label Learning» ≈ наша W (robust loss ≈ reweighting/propensity; data manipulation ≈ augmentation; knowledge transfer ≈ transfer; label-specific feature ≈ label-features); осі R (роль структури) і G=given-taxonomy та M у них відсутні.

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| Bibtex | 159 | 4,880 | Table 6, p. 11 |
| Delicious | 983 | 12,920 | Table 6, p. 11 |
| EUR-Lex | 3,993 | 15,539 | Table 6, p. 11 |
| Wiki10 | 30,938 | 14,146 | Table 6, p. 11 |
| DeliciousLarge | 205,443 | 196,606 | Table 6, p. 11 |
| WikiLSHTC-325K | 325,056 | 1,778,351 | Table 6, p. 11 |
| Wiki-500K | 501,070 | 1,813,391 | Table 6, p. 11 |
| Amazon-670K | 670,091 | 490,499 | Table 6, p. 11 |
Table 6 також містить D (features), M (test), avg labels/point, avg points/label; Amazon-3M у таблиці ВІДСУТНІЙ. Глибина ієрархії, частка міток <5 прикладів — не друкуються.
**max_L:** 670,091 (Amazon-670K, Table 6, p. 11).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@k, nDCG@k, PSP@k, PSnDCG@k | означення (15)–(18), без чисел | — | §4.3, p. 12–13 |
| Coverage = \|∪ R_i\| / L (адаптація з RecSys, власна пропозиція) | означення | — | §4.3, p. 13 |
| Performance (P5) | зірковий рейтинг «?»…«?????», не числа | — | Table 7, p. 11 |
Числових результатів огляд НЕ звіряє (T13 — не живить). Складність (Table 4, p. 4): vanilla BR — train O(NDL), test O(DL), memory O(DL); Label Filter test O(D L̂); Label Pruning train O(N D L̂), memory O(D L̂); Weight Pruning test/memory O(‖W‖₀); Parallelization O(NDL/k); Negative Sampling train O(N̂DL); Dense Feature O(N D̂ L). Дерева: прогноз «scales logarithmic in the number of labels» (§3.1.3, p. 7); shortlisting — O(log L) негативів (§3.1.4, p. 7). Table 5 (p. 7): instance tree = binary/deep/discriminative/single path vs label tree = K-ary/shallow/probabilistic/multiple paths.
**Критика методології оцінювання — ТАК:** (i) параметри propensity A, B, C «are set in a heuristic manner» (§4.3 Remark, p. 13); (ii) P@k і PSP@k «cannot be simultaneous optimized» (§5.2, p. 13); (iii) за Schultheis et al. [151]: «The current propensity metrics seem to evaluate both tail labels and missing labels together» (§5.2, p. 13) — пропонують оцінювати окремо на head/body/tail-розбитті; (iv) ProXML стверджує, що hamming loss придатніший за top-k (§4.3, p. 13).

## 6. Що бере огляд (секції статті, теза, роль у таблицях)
- **§4 (огляди), T4/T5:** рядок матриці покриття — масштаб ✓, хвіст ✓, ієрархія ✗ (лише навчена; жодної заданої таксономії), модальність ~ (лише як майбутній напрям), LLM ✗, гібриди ✗ (перетин визнано на Fig. 4, але не класифіковано); 167 джерел, останній рік 2022; препринт, 18 стор. Теза: найближчий попередник за осями масштаб+хвіст, порожній за осями ієрархія/модальність/LLM — це і є ніша нашої статті.
- **§5 (еволюція):** Fig. 6 (p. 12) — хронологія; Table 3 (p. 3) — XML vs традиційна/few-shot/transfer/imbalanced/multi-label (feature size, train size, label size, # tail labels, distribution).
- **§7.1/7.2/7.3/7.8, T7:** Table 4 — складність BR-технік; Table 5 — instance tree vs label tree; «label tree can be seen as a special type of shortlisting» (§3.1.4, p. 8).
- **§9 (хвіст):** Definition 1 (p. 8, поріг h за частотою; у §2.1 — поріг τ∈(0,1) частки міток, p. 2); 4 відкриті питання §5.2 (як ділити head/tail; trade-off P@k↔PSP@k; як будувати втрати; як оцінювати).
- **§11 (дані), T10:** Table 6.
- **§12 (метрики), T12:** §4.3 + пропозиція coverage; що бачить кожна метрика: PSP/PSnDCG — рідкісність (rarity) через propensity; tree-distance — ніде.
- **§13 (відкриті проблеми):** §5.1–5.5, зокрема 5.4 «How to incorporate domain knowledge?» — єдине місце, де зовнішнє знання (Wikipedia для схожості міток) розглянуто як обмеження в цільовій функції; 5.5 — образи як недосліджена модальність.

## 7. Цитати ≤15 слів (з локацією)
1. «As far as we know, this is the first pioneer survey related to XML.» — §1.2, p. 2.
2. «label independent assumption, low-rank assumption, and the hierarchical structure assumption» — §2.3, p. 3.
3. «Note that the introduced XML methodologies may overlap with each other.» — §3.1.3, p. 7.
4. «the parameters A, B, and C are set in a heuristic manner» — §4.3 Remark, p. 13.
5. «The current propensity metrics seem to evaluate both tail labels and missing labels together» — §5.2, p. 13.
6. «Almost existing studies in XML use text data for model evaluation» — §5.5, p. 14.
7. «there is no ideal method that supports all the required properties» — §6, p. 14.

## 8. Розбіжності, застереження, зв'язки з іншими джерелами
- Індексний abstract називає 4 класи (BR, tree, embedding, deep); текст §3.1 — 3 гілки, Fig. 2 — 3 гілки, Table 7/Fig. 6 — 4 категорії з «Deep Learning». У картці зафіксовано обидва: таксономія = 3 архітектурні гілки, порівняльна таблиця = 4.
- Індексна нотатка «multimodal 17» не відтворюється: за regex `multi-?modal` — 2 входження (§5.5, p. 14); MUFIN [167] — 1 згадка. Індексне «hierarch 7» підтверджено.
- Table 7 цитує LightXML як [60] (той самий номер, що AttentionXML) — друкарська помилка джерела; «Official (Pyton)» — теж.
- Table 6: N(Amazon-670K)=490,499 (не 490,449, як у прикладі шаблону).
- Зв'язки: dasgupta2023review — другий огляд (ширша хронологія, є LLM/мультимодальність, але так само без заданої таксономії); ключі методів з Table 7 (Parabel, Bonsai, XR-Transformer, SiameseXML, ECLARE, GalaXC, ZestXML, MACLR тощо) — перевіряти за власними картками, а не за зірковим рейтингом P5.
- Версія: лише v1 (2022); жодних оновлень після 2022 ⇒ для T4 «найпізніший рік = 2022».
