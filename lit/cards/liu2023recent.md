# liu2023recent — Recent Advances in Hierarchical Multi-label Text Classification: A Survey (стислий arXiv-огляд HMTC: 13 колекцій, 4 сімейства, плоскі метрики)

**Бібл.:** Liu R., Liang W., Luo W., Song Y., Zhang H., Xu R., Li Y., Liu M. Recent Advances in Hierarchical Multi-label Text Classification: A Survey. arXiv:2307.16265v1 [cs.CL], 30 Jul 2023 (препринт, без DOI/venue) · статус: verified (arXiv abs)
**Повний текст:** прочитано повністю (14 с.: анотація, §1–7, Table 1, 34 позиції бібліографії)

## 1. Проблема, яку розв'язує
Огляд, не метод. Мотивація: «few literature has summarized these methods» для HMTC (§1, p. 2). Задача формалізована як f: X → Y*, де кожен елемент Y* — «an ordered tag sequence (y1,…,yk), representing the hierarchical path from the root node to the leaf node» (§1, p. 1) — тобто автори бачать HMTC як передбачення кореневих шляхів, а не довільних підмножин вузлів. Структура: §2 колекції, §3 чотири сімейства методів, §4 стратегії навчання, §5 метрики, §6 виклики, §7 висновки й напрями.

## 2. Метод (структура огляду)
Чотири сімейства (§3, p. 4): **tree-based** (§3.1) — явно ототожнене з PLT з екстремальної класифікації: «probabilistic label tree, which was originally developed for extreme multi-label classification» (p. 4); перелік — Parabel, fastText, extremeText, AttentionXML, FastXML (MLRF + LPSR), Bonsai (плоске різноманітне дерево, «high space complexity»), HPT (ієрархічний prompt/MLM); плюси — точніше використання структури й пояснюваність; мінуси — потреба в заданій точній ієрархії, слабке моделювання складних залежностей міток (p. 5). **Embedding-based** (§3.2), **graph-based** (§3.3; GNN над таксономією; за авторами — «the main stream», §7, p. 12), **ensemble** (§3.4; «the current state of art… but few formal results are published in academia», §7). §4 — стратегії навчання (мета-навчання, RL-policy HiLAP, контрастне, zero-shot). §6 — чотири виклики: розрідженість/дисбаланс міток = «long-tail distribution of the labels» (p. 11; згадано HMCN-F, HTF-CNN, HiAGM, HiLAP, ARS2, Meta-LMTC, balancing loss [9]); мало розмічених даних/zero-shot («convert it into a nearest neighbor search problem», p. 11); нижча точність на глибоких рівнях (рідкісніші глибокі мітки + поширення помилок); «Extreme multiple label problem» — «clustering and ranking algorithms are often leveraged before the classification step» (Divide and Conquer [3], Seq2Set [4], p. 11).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false) |
Для §6 нашої статті: таксономія Liu et al. — за ТИПОМ МОДЕЛІ (дерево / вбудовування / граф / ансамбль), без кодування ролі структури у втраті (R) чи джерела структури (G): у «tree-based» змішано навчені k-means-дерева XMC (Parabel, Bonsai — наш G=learned, R=2) і HPT над заданою таксономією (G=given), а GNN-методи (HiAGM тощо — наш R=3) відділені від «tree» лише архітектурою енкодера.

## 4. Датасети й масштаб
| Колекція | L | Глибина | N | Джерело |
|---|---|---|---|---|
| YELP | 539 | – | – | Table 1, p. 3 |
| Amazon 3M («product reviews») | 2 812 281 | – | «about 8 million reviews» (текст) | Table 1, p. 3 |
| IMDB-Multi | 81 742 | 21 | 81 742 movies (текст) | Table 1, p. 3 |
| WOS | – (текст: 134 catalogues) | – | 46 985 | Table 1 + p. 3 |
| Pubmed | 17 693 | 15 | – | Table 1, p. 3 |
| NYTimes | 2 318 | 10 | 1.8 M articles (текст) | Table 1, p. 3 |
| BGC-EN | 146 | 4 | 91 892 | Table 1 + p. 3 |
| WIPO-alpha | 5 229 | 4 | – | Table 1, p. 3 |
| SciHTC | 1 233 | – | 186 160 | Table 1 + p. 3 |
| Arxiv, Reuters (RCV1/RCV2), HUPC, DBpedia | – | – | – | Table 1 (прочерки) |
**max_L:** 2 812 281 (Table 1, p. 3, рядок «Amazon 3M»; заголовок колонки — «Number of labels» — тепер звірено з текстом). Усього 13 колекцій (§2, p. 2). Частка міток з <5 прикладами — не подано.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Кількість колекцій у Table 1 | 13 | — | §2, p. 2 |
| Кількість позицій бібліографії | 34 | — | References, pp. 12–14 |
| Найпізніший рік у бібліографії | 2022 (0 позицій 2023) | — | References |
| Кількість сімейств методів | 4 | — | §3, p. 4 |
Метрики (§5, p. 10): три групи — label-based (P/R/F1), example-based (accuracy, Hamming loss, subset accuracy, «information contrast model [1]» = Amigó & Delgado 2022), ranking-based (P@k, MRR). Жодної ієрархічної міри (hP/hR/hF, LCA-F, H-loss) не згадано; PSP/propensity — 0 згадок. Кількісних таблиць порівняння методів немає.

## 6. Що бере огляд
- **§4 / T4:** ієрархія ✔ (але лише як HMTC-текст; дерево vs DAG не обговорюється); масштаб 10⁴+ ✔ частково — Amazon-3M/IMDB-Multi/Pubmed у Table 1 і «Extreme multiple label problem» як виклик (p. 11), PLT/Parabel/Bonsai/AttentionXML описані в §3.1; довгий хвіст ✔ частково — один абзац «Label sparsity and imbalance» (p. 11) з переліком ARS2/Meta-LMTC/balancing loss, без метрик хвоста; модальність ✘ (image/multimodal — 0). ANN-гібриди — лише «nearest neighbor search» для zero-shot (p. 11), без індексів; LLM — один абзац напрямів (ChatGPT/GPT-4 zero-shot, §7). Кількісних таблиць — немає; 34 джерела; найпізніший рік 2022.
- **§6 / T5:** осі власної таксономії — тип моделі {tree, embedding, graph, ensemble} + окремо «стратегії навчання» (§4) + виклики (§6). Критика: сімейство «tree» = наші P∈{disjoint}, G=learned, R=2 для Parabel/Bonsai, але туди ж потрапляє HPT (G=given); «graph» = наш R=3 (GNN над заданою таксономією); отже осі G і R у них згорнуто в архітектуру.
- **§8 (ролі ієрархії):** цінна теза-місток: PLT «originally developed for extreme multi-label classification» тепер трактується як «tree-based HMTC» — доказ конвергенції HTC і XMC, яку ми фіксуємо в §5 (еволюція).
- **§11 / T10:** Table 1 — 13 колекцій із глибиною (IMDB-Multi 21, Pubmed 15, NYTimes 10, BGC-EN 4, WIPO-alpha 4); бракує N і частки рідкісних міток.
- **§12 / T12:** приклад огляду, що для HMTC подає ЛИШЕ плоскі міри (P@k, F1, Hamming) — аргумент, що ієрархічні метрики не стали стандартом у NLP-гілці.

## 7. Цитати ≤15 слів
- «probabilistic label tree, which was originally developed for extreme multi-label classification» (§3.1, p. 4)
- «Label sparsity and imbalance refers to the long-tail distribution of the labels» (§6, p. 11)
- «clustering and ranking algorithms are often leveraged before the classification step» (§6, p. 11)
- «The ensemble approach is quite effective but few formal results are published in academia» (§7, p. 12)
- «Currently, the graph neural network based approach is the main stream» (§7, p. 12)

## 8. Розбіжності, застереження, зв'язки
- Індекс: «найпізніший рік у списку джерел 2022» — підтверджено (0 × 2023 серед 34 позицій); «колонки інтерпретовано як (labels, depth)… заголовок колонки не перевірено» — тепер перевірено: Table 1 має заголовки «Number of labels | Label depth» (p. 3), отже max_L = 2 812 281 підтверджено.
- Індексні підрахунки («hierarch 82, extreme 14, tree 15, tail 3, image 0») — мої: extreme 13, tail 4 (long-tail 3), imbalanc 7, image/multimodal 0, PSP 0, hP/hF/LCA 0 — узгоджено в межах похибки пошуку.
- Table 1 підписує Amazon 3M як «product reviews» і IMDB-Multi як L=81 742 (це число фільмів, а не міток — у тексті «meta data for 81,742 movies»); WOS у таблиці без L, у тексті «134 catalogues». Розбіжності не згладжую — фіксую як недбалість джерела.
- Препринт (v1 єдина версія; без рецензії) — вага в T4 нижча, ніж у zangari2024hierarchical.
- Зв'язки: zangari2024hierarchical (повніший рецензований огляд HTC 2024), silla2011survey (термінологія), amigo2022 (information contrast model — єдина «ієрархічна» міра, згадана опосередковано), prabhu2018parabel / khandagale2020bonsai / you2019attentionxml (їхнє «tree-based» сімейство).
