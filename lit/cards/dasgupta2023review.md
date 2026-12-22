# dasgupta2023review — Review of Extreme Multi-label Classification

**Бібл.:** Dasgupta A., Lamba P., Kushwaha A., Ravish K., Katyan S., Das S., Kumar P. Review of Extreme Multi-label Classification. arXiv:2302.05971 (v1 12 лют. 2023 — 4 автори; v3 15 трав. 2025 — 7 авторів), 63 стор., 14 рис., 4 табл.; шаблон JMLR («Editor: None») · статус: verified (DBLP: CoRR abs/2302.05971 із застарілим списком авторів v1; журнальної версії немає ⇒ препринт)
**Повний текст:** прочитано (економно: анотація, §1–3 повністю, Fig. 2, §4 вступ і заголовки 4.1–4.8, §4.3 вступ, Tables 3–4, §4.6–4.8, §5, список джерел); `lit/text/dasgupta2023review.txt`, 247 К символів, 63 сторінки (сторінки відновлено за розривами сторінок).

## 1. Проблема, яку розв'язує
Розлогий оглядовий препринт XMC, організований за алгоритмічними сімействами («basic philosophy of the algorithm», §4, p. 5) з переказом ключових статей кожного сімейства, двома порівняльними таблицями (дерева, глибокі) і розділами про застосування. Самообмеження: «We do not claim to include all papers» (§4, p. 5). Не метод: `is_method=false`.

## 2. Структура і власна таксономія (для T4/T5)
**Перелік секцій:**
1 Introduction (Table 1 — нотація, p. 2)
2 Problem Formulation and Important Definitions — 2.1 Ranking; 2.2 Head and Tail Labels (Fig. 1, p. 3 — хвостові розподіли 4 колекцій)
3 Datasets and Metrics — 3.1 Datasets (лише наратив, БЕЗ таблиці статистик; відсилає до XMLC repository); 3.2 Metrics (3.2.1 Precision@k; 3.2.2 DCG@k and nDCG@k; 3.2.3 Propensity Based Metrics; 3.2.4 Macro Metrics — переказ Schultheis et al. 2024: confusion tensor, ETU, BCA, coverage)
4 Review (Fig. 2 — таксономія, p. 6) — 4.1 Compressed-Sensing Based Methods (Fig. 3; Table 2, p. 13 — біти MACH); 4.2 Linear-Algebra Based Methods (Figs. 4–7); 4.3 Tree-Based Methods (Fig. 8, p. 26; Table 3, p. 31); 4.4 One-versus-All Methods; 4.5 Deep-Learning-Based Methods (Figs. 9–12; Table 4, p. 47); 4.6 LLM-Assisted Methods (p. 48–49); 4.7 Multi-modal Extreme Classification (p. 49); 4.8 Miscellaneous (CascadeXML, p. 49–50)
5 Applications of Extreme Classification — 5.1 Document Tagging; 5.2 Product Recommendation; 5.3 Advertising; 5.4 Other Applications (Valdeira et al. 2023 — рекомендація лікарів) (Fig. 13 timeline, p. 51; Fig. 14, p. 52)
Acknowledgments; References (p. 52–63). Розділів Conclusion / Future directions НЕМАЄ. Після кожного сімейства — абзац «Comparison between above stated methods» (p. 14, 24, 31, 46).

**Осі власної таксономії:** одна головна — алгоритмічне сімейство (Fig. 2, p. 6): Compressed-sensing (CS'09, PLST'12, CPLST'12, R-BF'13, MLCSSP'13, LTLS'16, MACH'19) · Linear-algebra (LEML'14, REML'14/'16, SLEEC'15, PD-Sparse'16, AnnexML'17, DEFRAG'19, ReimannXML'21) · Tree-like (FastXML'14, Parabel'18, CRAFTML'18, Bonsai'20, XReg'20, DXML'21) · One-vs-All (DiSMEC'17, Slice'19) · Other Deep-learning (XML-CNN'17, AttentionXML'19, DECAF'21, GalaXC'21, ECLARE'21, BoostXML'22, NGAME'23, LightDXML'23) · Transformer/LLM-assisted (X-Transformer'20, LightXML'21, XR-Transformer'21, ASTEC'21, SiameseXML'21, PINA'23, MatchXML'24) · Multimodal (MUFIN'22, MLFM'23). «Due to popularity of Transformer/LLM based embeddings, we kept them as separate class.» (Fig. 2 caption, p. 6).
Внутрішня неузгодженість кількості класів: текст §4 — «four categories» (p. 5); підпис Fig. 2 — «6 classes» (p. 6); на рисунку — 7 гілок; підсекцій 4.1–4.8 — вісім.
**Вторинні осі (табличні стовпці):** Table 3 (p. 31, дерева: FastXML, Parabel, CRAFTML, Bonsai, XReg) — тип дерева (instance/label), кількість дітей, явне балансування, метод розбиття, класифікатор у листку; §4.3 (p. 25) поділ на label partitioning vs sample/instance partitioning. Table 4 (p. 47, 12 глибоких методів: XML-CNN, AttentionXML, X-Transformer, APLC-XLNet, LightXML, XR-Transformer, SiameseXML, ASTEC/DeepXML, NGAME, DEXA, BoostXML, MatchXML) — енкодер, редукція простору міток/пошук (none / PLT / k-means clusters / ANNS / recursive HLT), негативне семплювання (random / static / dynamic / hard), «tail-label specific tricks», час навчання (slow…very fast; «fast» = <2× XR-Transformer на Amazon-3M, примітка p. 47).

**Які методи покриває (текст, окрім Fig. 2):** MLRF, LPSR, XReg, DEPL, PINA, DEXA, CascadeXML, ICXML (Zhu & Zamani 2024), BiCross-Encoder + active learning (Li et al. 2023), MUFIN, Valdeira et al. 2023 (DECAF у рекомендації лікарів), Schultheis et al. 2024 (метрики). Найчастіші згадки: SLEEC 23, AttentionXML 20, Parabel 16, NGAME 16, XR-Transformer 15, FastXML 13, LightXML 13.

**Покриття осей:** масштаб ✓ (сімейства + час навчання у Table 4); хвіст ✓ (§2.2: «98% of labels have less than 100 training instances» для Wiki-500K, p. 3; §3.2.3–3.2.4; стовпець Table 4); ієрархія — лише НАВЧЕНА («hierarch» 14 входжень: PLT/HLT/hierarchical clustering; §4.3: «Tree Based methods rely on the inherent hierarchy of the data to speed up», p. 25); задана таксономія — лише як джерело міток (Elsevier Compendex, 11,486 міток, §4.6, p. 49), без ієрархічних втрат/метрик; мультимодальність ✓ (§4.7: MUFIN — ViT-32 + msmarco-distilBERT, крос-увага, MM-AmazonTitles-300K; згадано Velioglu 2024, Revanur 2021, Tan 2019; MLFM'23 на Fig. 2); LLM ✓ (§4.6, v3: ICXML — генерація демонстрацій + переранжування, zero-shot на LF-Amazon-131K і LF-WikiSeeAlso-320K; Li et al. 2023 — Bi-Encoder + HNSW + Cross-Encoder, ChatGPT-асистована оцінка); двоенкодери ✓ (Table 4: SiameseXML, NGAME, DEXA; §4.6); гібриди — не клас («hybrid» 3 входження), але CascadeXML описано як такий, що «combines the strengths» дерев і трансформерів (§4.8, p. 49).
**Список джерел:** 134 позиції (author-year, p. 52–63); найпізніший рік — 2024 (15 позицій); 2025 — 0, попри дату v3 (травень 2025).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (огляд, не метод) |
Для T5: їхня «Label-space reduction / Retrieval» (Table 4) ≈ наша P (none / PLT≈disjoint / ANNS≈none з індексом); «Tail-label specific tricks» ≈ наша W; «Negative sampling» — вісь, якої в нас немає (належить до §7.6/7.8); осі G=given-taxonomy та R відсутні; M — лише як окреме сімейство «Multimodal».

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Eurlex-4K, Wiki10-31K, AmazonCat-13K, Wiki-500K, Amazon-670K, Amazon-3M, AmazonTitles-3M, LF-AmazonTitles-131K, LF-Amazon-131K, LF-Wikipedia-500K, LF-WikiSeeAlso-320K, MM-AmazonTitles-300K | не надруковано | не надруковано | §3.1 p. 3; §4.5 p. 40, 44–45; §4.6 p. 49; §4.7 p. 49; §5.2 p. 51 |
| Compendex (Elsevier taxonomy; Li et al. 2023) | 11,486 | 14 M документів (корпус); AL: пул 30,000, тест 5,000 | §4.6, p. 49 |
| Рекомендація лікарів (Valdeira et al. 2023) | 1,064 (лікарі = мітки) | 1,003,809 пацієнтів; 2,890,042 взаємодій | §5.4, p. 52 |
Таблиці статистик колекцій НЕМАЄ; Fig. 1 (p. 3) — частотні криві 4 колекцій без чисел; єдина хвостова статистика: Wiki-500K — 98 % міток мають <100 навчальних прикладів (§2.2, p. 3; повтор §4.5, p. 35).
**max_L:** null — для найбільших названих колекцій (Amazon-3M, Wiki-500K) числове L у тексті не надруковано; найбільше НАДРУКОВАНЕ L = 11,486 (Compendex, §4.6, p. 49) — це переказ чужого експерименту, не таблиця огляду.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@k, DCG@k, nDCG@k, PSP@k, PSDCG@k, PSnDCG@k | означення | — | §3.2.1–3.2.3, p. 4 |
| Macro metrics: macro-F, coverage; ETU-апроксимація, BCA | означення/переказ | — | §3.2.4, p. 4–5 |
| Recall@10 (Li et al. 2023, після 100 ітерацій AL) | 0.85 | Compendex | §4.6, p. 49 |
| ΔP@k MUFIN vs найкращі text/image/multimodal baselines | ≥ +3 % | MM-AmazonTitles-300K | §4.7, p. 49 |
| ΔPSP@3, ΔPSP@5 CascadeXML vs XR-Transformer/LightXML | +5–8 % | не вказано | §4.8, p. 50 |
| Час навчання: X-Transformer 23 дні × 8 GPU vs CascadeXML 24 год × 1 A100; вивід ~1.5× швидше за LightXML, ~2× за XR-Transformer | — | не вказано | §4.8, p. 50 |
| CRAFTML 20× швидше навчання за SLEEC | — | не вказано | §4.3, p. 31 |
Повних таблиць результатів немає (T13 не живить).
**Критика методології оцінювання — ТАК, помірна:** propensity-метрики «primarily developed to handle missing labels rather than focusing explicitly on the long-tail problem» (§3.2.4, p. 4); macro-усереднення та coverage «more suitable» для довгого хвоста (там само). Оцінні узагальнення без чисел: «Most tree based methods do not outperform the baseline one-vs-all scores» (§4.3, p. 31); «deep learning based methods have outperformed all other methods in terms of performance» (§4.5, p. 47).

## 6. Що бере огляд (секції статті, теза, роль у таблицях)
- **§4 (огляди), T4/T5:** рядок матриці — масштаб ✓, хвіст ✓, ієрархія ✗ як задана (лише навчена, «для прискорення»), модальність ✓ (1 метод глибоко), LLM ✓ (2 методи), двоенкодери ✓, гібриди ✗ як клас; 134 джерела, останній рік 2024; препринт v3, 63 стор. Теза: найширший за хронологією конкурент, але без осі «роль структури» і без заданих таксономій — саме прогалина нашої §8.
- **§5 (еволюція):** Fig. 13 (p. 51) — timeline за категоріями.
- **§7 (сімейства):** відповідність 4.1–4.5 нашим 7.1 (OvA), 7.2 (вбудовування: CS + лінійна алгебра), 7.3 (дерева; Table 3), 7.4 (глибокі; Table 4), 7.6 (двоенкодери в Table 4), 7.7 (§4.6 LLM); §7.8 — стовпець «Train time» Table 4.
- **§9 (хвіст):** §2.2, §3.2.3–3.2.4 (Schultheis 2024 як міст до macro-метрик).
- **§10 (мультимодальність):** §4.7 — MUFIN як cross-modal-in-domain (одна таксономія товарів, текст+зображення).
- **§11 (дані), T10:** попередження — статистик немає, лише назви; L для Amazon-3M не друкується.
- **§12 (метрики), T12:** PSP/PSnDCG — rarity; macro/coverage — rarity; tree-distance — ніде; критика propensity.

## 7. Цитати ≤15 слів (з локацією)
1. «98% of labels have less than 100 training instances» — §2.2, p. 3.
2. «primarily developed to handle missing labels rather than focusing explicitly on the long-tail problem» — §3.2.4, p. 4.
3. «We do not claim to include all papers» — §4, p. 5.
4. «Due to popularity of Transformer/LLM based embeddings, we kept them as separate class.» — Fig. 2 caption, p. 6.
5. «Tree Based methods rely on the inherent hierarchy of the data to speed up» — §4.3, p. 25.
6. «Most tree based methods do not outperform the baseline one-vs-all scores» — §4.3, p. 31.
7. «deep learning based methods have outperformed all other methods in terms of performance» — §4.5, p. 47.

## 8. Розбіжності, застереження, зв'язки з іншими джерелами
- Кількість класів таксономії суперечлива всередині статті (4 / 6 / 7 / 8) — у T5 подавати «7 гілок Fig. 2 + 8 підсекцій», з приміткою.
- Авторство залежить від версії (v1: 4, v3: 7); DBLP-запис застарілий — цитувати v3 із 7 авторами.
- Fig. 2 відносить ASTEC і SiameseXML до «Transformer/LLM-assisted», хоча в Table 4 ASTEC = «any transformer (plug-in)» родини DeepXML; BoostXML'22 цитується як Li et al. (2024); MatchXML — '22 у Table 4 і '24 на Fig. 2.
- Індексна нотатка «джерела до 2024» і «hierarch 14 — усі про навчені дерева» підтверджені; «LLM 11» ≈ мої 10 (regex `LLM|large language`).
- Хоча v3 датовано травнем 2025, жодного джерела 2025 р. — для T4 «найпізніший рік = 2024».
- Зв'язки: wei2022survey (вужчий, 2022, без LLM/мультимодальності); картки методів CascadeXML, MUFIN, ICXML, NGAME, DEXA, PINA, MatchXML — перевіряти числа за першоджерелами, огляд подає лише відносні прирости.
