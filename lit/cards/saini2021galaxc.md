# saini2021galaxc — GalaXC: Graph Neural Networks with Labelwise Attention for Extreme Classification (GNN над спільним графом документ–мітка + поміткова увага по стрибках + OvA + ANNS-шортлист)

**Бібл.:** Saini D., Jain A. K., Dave K., Jiao J., Singh A., Zhang R., Varma M. GalaXC: Graph Neural Networks with Labelwise Attention for Extreme Classification. WWW 2021, pp. 3733–3744. DOI: 10.1145/3442381.3449937 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (WWW-версія, 12 с.: анотація, §1–6, Табл. 1–9, Fig. 1–6)

## 1. Проблема, яку розв'язує
Два недоліки провідних XC-методів (Abstract, p. 1): (1) припущення, що «documents and labels reside in disjoint sets», хоча в багатьох застосуваннях (пов'язані товари, «See also» у Вікіпедії) вони «cohabit the same space»; (2) невикористання метаданих — тексту й кореляцій міток. Метадані доступні «in various forms such as label text, label correlations or label hierarchies» (§1, p. 2). Прямі GNN (GraphSAGE) для XC деградують зі збільшенням числа стрибків: P@1 17.63 → 15.30 → 11.85 при K = 1/2/3 на LF-WikiSeeAlsoTitles-320K (Table 1, p. 4). Додатково — теплий старт (частково відомі мітки тестового документа) і надвеликі масштаби спонсорованого пошуку (50M ключових слів).

## 2. Метод
Спільний двочастковий граф G = (D ∪ L, E), ребра (i, l) для y_il = +1 (§3, p. 2/4); початкові вбудовування документів і міток x̂_i0 = E x_i, ẑ_l0 = E z_l з ЗАМОРОЖЕНИХ токенних ембеддингів Astec/CDSSM (p. 6). Легка GNN на K = 3 стрибки з субдискретизованими сусідствами (fanout FO[k], Table 3, p. 8), зважена сума як згортка; **багатороздільні** вбудовування x̂_i^k зберігаються по стрибках (§4, p. 4–5). **Поміткова увага**: для кожної мітки l скаляри e_lk → α_lk = softmax; x̂^(l) = Σ_k α_lk x̂^k; оцінка s_l = ⟨w_l, x̂^(l)⟩ з OvA-класифікатором w_l (§4, p. 5) — «tail labels … might benefit from embeddings that cover a larger neighborhood» (p. 5), додаткові O(LK) параметрів, +10 % часу навчання. Холодний старт: тестовий документ вводиться в граф ребрами до 4 найближчих сусідів за ANNS над x̂0 (можуть бути й мітки, й документи); теплий старт — ребра до відомих міток (p. 5). **Шортлістер — ANNS (HNSW) над усередненими вбудовуваннями міток z̄_l = (1/K)Σ_k ẑ_l^k; топ-500 сусідів x̄ → S; поміткова увага рахується лише для S; вивід O(D log L) (§4, p. 5). Повнота топ-100: 49 % за початковими vs 64 % за згорнутими вбудовуваннями (p. 5). Навчання — DeepXML-конвеєр одним запуском: Module I — онлайн + випадкові негативи; Module II — ANNS-шортлист → жорсткі негативи; Modules III–IV — BCE лише на P_i ∪ N̂_i (внутрішньопакетні позитиви + жорсткі негативи інших документів, p. 6); «on some of the datasets, GalaXC did not require hard negative mining … Modules II, III, IV are never used» (p. 6). Втрата — BCE. Дерева/розбиття міток немає. Гібрид: графовий нейронний енкодер + ANNS-індекс + OvA.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 1 | label-features | text | stated (P, W, M) / inferred (G, R) |
- **P=none** — простір міток не розбивається: кандидати — «a second ANNS graph is created over the averaged embeddings» (§4, p. 5), топ-500 за HNSW; жодних кластерів/мета-міток. Підказка індексу P=disjoint («на припущенні DECAF-шортлістера») спростована текстом — див. §8.
- **G=learned** — структура = двочастковий граф документ–мітка, взятий із розмітки (ко-окурентність через 2-стрибкові сусідства) + ANNS-ребра для нових документів; жодної заданої таксономії: «label hierarchies» згадані лише як вид метаданих у §1 (p. 2), в архітектурі не використані. Строго кажучи, граф не «навчається» алгоритмом, а є інцидентністю навчальних даних — фіксую в notes.
- **R=1** — у навчанні структура (ANNS над вбудовуваннями міток, побудованими GNN) лише постачає жорсткі негативи для структурно-сліпої BCE (Module II, p. 6); факторизації/структурного доданка втрат немає. Головна роль графа — АРХІТЕКТУРНА (агрегація сусідств у представлення; рубрика такої категорії не має); на частині колекцій Modules II–IV не використовуються (p. 6), тоді структура в навчанні зводиться до R=0 (лише представлення).
- **W=label-features** — текст міток як початкові вбудовування ẑ_l0 (p. 6); поміткова увага по стрибках — хвостові мітки обирають ширші сусідства (Fig. 6, p. 10); «GalaXC's primary gains are due to more accurate tail label predictions» (Fig. 5 caption, p. 9). Явного зважування/схильностей у втраті немає.
- **M=text** — назви товарів, заголовки сторінок Вікіпедії, запити → ключові слова Bing (Table 2, p. 7).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131 073 | 294 805 | Table 2, p. 7 |
| LF-WikiSeeAlsoTitles-320K | 312 330 | 693 082 | Table 2, p. 7 |
| LF-AmazonTitles-1.3M | 1 305 265 | 2 248 619 | Table 2, p. 7 |
| Q2K-450K (приватний, Bing) | 443 146 | 541 197 | Table 2, p. 7 |
| Q2K-50M (приватний, Bing) | 50 000 000 | 97 205 641 | Table 2, p. 7 |
**max_L:** 50 000 000 (Q2K-50M, Table 2, p. 7; приватний; навчання на 4×32GB V100 «within 4 days», §5.1, p. 11 — анотація: «less than 100 hours»); публічний максимум 1 305 265. Хвіст: 5,15 / 4,68 середньо прикладів на мітку (Table 2); частка міток <5 не надрукована.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / PSP@1 / PSP@5, GalaXC (DECAF 38.40 / 30.85 / 41.42) | 39.17 / 32.50 / 43.95 | LF-AmazonTitles-131K | Table 5, p. 9 |
| TT год / PT мс / MS ГБ, GalaXC (DECAF 2.16 / 0.10 / 0.81) | 0.42 / 1.54 / 0.67 | LF-AmazonTitles-131K | Table 5, p. 9 |
| P@1 / PSP@1 / PSP@5, GalaXC (DECAF 25.14 / 16.73 / 21.01) | 27.87 / 19.77 / 24.47 | LF-WikiSeeAlsoTitles-320K | Table 5, p. 9 |
| TT год / PT мс, GalaXC (DECAF 11.16 / 0.09) | 1.08 / 1.65 | LF-WikiSeeAlsoTitles-320K | Table 5, p. 9 |
| P@1 / PSP@1 / PSP@5, GalaXC (DECAF 50.67 / 22.07 / 29.30 — DECAF вищий за P@1) | 49.81 / 25.22 / 31.44 | LF-AmazonTitles-1.3M | Table 5, p. 9 |
| TT год / PT мс / MS ГБ, GalaXC (DECAF 74.47 / 0.16 / 9.62; AttentionXML 380.02 / 29.53 / 28.84) | 9.55 / 2.69 / 5.80 | LF-AmazonTitles-1.3M | Table 5, p. 9 |
| Теплий старт: P@1 / PSP@1, GalaXC (DECAF 36.58 / 30.66; SwiftXML 30.05 / 24.11) | 44.23 / 38.80 | LF-AmazonTitles-131K | Table 6, p. 10 |
| Теплий старт: P@1 / PSP@1, GalaXC (DECAF 21.94 / 16.48) | 28.89 / 22.05 | LF-WikiSeeAlsoTitles-320K | Table 6, p. 10 |
| Абляція P@1 / PSP@1: GraphSAGE / GIN / GalaXC-NoAtt / GalaXC | 35.28 / 28.66; 37.94 / 30.34; 38.39 / 32.26; 39.17 / 32.50 | LF-AmazonTitles-131K | Table 7, p. 10 |
| Recall@100 ANNS над вбудовуваннями міток: fastText / Astec / DECAF / GalaXC | 38.15 / 49.04 / 51.41 / 64.03 | LF-AmazonTitles-131K | Table 4, p. 8 |
| GraphSAGE P@1 при K = 1 / 2 / 3 стрибків | 17.63 / 15.30 / 11.85 | LF-WikiSeeAlsoTitles-320K | Table 1, p. 4 |
| A/B на Bing: Click Yield / CTR / Query Coverage | +1.52 % / +0.74 % / +1.11 % | Bing sponsored search (live) | §5.1, p. 11 |
| Складність виводу | O(D log L) (ANNS + увага на топ-500) | — | §4, p. 5 |

## 6. Що бере огляд
- §7.5 (графи міток): альтернатива ECLARE — замість окремого графу міток (L×L) використано СПІЛЬНИЙ граф документ–мітка, тобто ко-окурентність не матеріалізується, а обходиться GNN по стрибках; поміткова увага по роздільності = механізм, що дає хвостовим міткам ширший контекст (Fig. 6).
- §7.6 / T6: ⟨none, learned, 1, label-features, text⟩; hybrid=true (графовий енкодер + ANNS-індекс + OvA); partition_pipeline=false; max L = 50 000 000 — найбільший L у пакеті.
- §8.6 (імпліцитна структура): граф — інцидентність розмітки, а не таксономія; ієрархії міток згадані й не використані (p. 2) — доведено текстом; для CPV це означає, що GalaXC-подібний граф «тендер–код» будується без ДК 021.
- §7.8 / T7: TT/PT/MS у Table 5 — навчання 2–50× швидше за глибокі XC, але ВИВІД повільніший за DECAF (2.69 vs 0.16 мс на 1.3M) через ANNS + увагу — фіксувати обидва боки.
- §9: PSP@1 на 1.3M 25.22 vs 22.07 (DECAF) при нижчому P@1 — типовий компроміс «хвіст vs голова»; Fig. 6 (p. 10): хвостові квантилі надають більшу вагу стрибку 2, усі — малу стрибку 3.
- §11 / T10: Q2K-50M (50M міток, 97,2M документів) — найбільша колекція лінії; §12 / T12: P@k, N@k, PSP@k, PSN@k, Recall@100, онлайн CY/CTR/QC.
- §13 (відкриті проблеми): теплий старт як окремий режим оцінювання (Table 6).

## 7. Цитати ≤15 слів
- «even though in several applications, labels and documents cohabit the same space» (Abstract, p. 1)
- «label metadata in various forms such as label text, label correlations or label hierarchies» (§1, p. 2)
- «GNNs are unable to make optimal use of higher-order neighborhoods» (§3, p. 4)
- «tail labels do not have sufficient context because of their low connectivity in the graph» (§4, p. 5)
- «a second ANNS graph is created over the averaged embeddings» (§4, p. 5)
- «GalaXC's primary gains are due to more accurate tail label predictions» (Fig. 5 caption, p. 9)

## 8. Розбіжності, застереження, зв'язки
- P: індекс — disjoint (з приміткою «на припущенні шортлістера як у DECAF — перевірити»). Текст: шортлист — HNSW над усередненими вбудовуваннями міток (§4, p. 5; Module II, p. 6), кластерів немає → P=none. Виправлено.
- G: «learned» умовно — граф є розміткою (двочастковий) + ANNS-ребрами; не результат кластеризації. Для T9 GalaXC НЕ є схемою розбиття.
- R=1 умовно: на частині колекцій жорсткі негативи не потрібні й Modules II–IV не запускаються (p. 6) — тоді структура в навчанні лише архітектурна (R=0 за рубрикою). Головний внесок графа — представлення, що рубрика R не кодує; фіксую у justification.
- max_L: індекс 50 000 000 (анотація) = Table 2, p. 7 (50,000,000 рівно; N = 97 205 641). Час: анотація «less than 100 hours», §5.1 — «within 4 days» (96 год) — узгоджено.
- DECAF зберігає вищі P@1/P@3/P@5 на LF-AmazonTitles-1.3M (Table 5, p. 9); GalaXC повільніший на виводі (1.54–2.69 мс vs 0.09–0.16 мс).
- Токенні ембеддинги заморожені (p. 6) — GalaXC залежить від зовнішнього претрену (Astec/CDSSM); Table 8 (p. 10): з fastText P@1 35.83 vs 39.17 з Astec на 131K.
- Код: https://github.com/Extreme-classification/GalaXC (Abstract) → code_available=true.
