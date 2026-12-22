# ye2024matchxml — MatchXML: An Efficient Text-Label Matching Framework for Extreme Multi-Label Text Classification

**Бібл.:** Ye H., Sunderraman R., Ji S. MatchXML: An Efficient Text-Label Matching Framework for Extreme Multi-Label Text Classification. IEEE Transactions on Knowledge and Data Engineering 36(9), 2024. DOI: 10.1109/TKDE.2024.3374750; arXiv: 2308.13139 (v2, 2024-03-11) · статус: verified (crossref)
**Повний текст:** прочитано повністю (lit/text/ye2024matchxml.txt, arXiv v2, 13 с.; вибірково: анотація, §I, §III, Table I, V, VIII–XI, Algorithm 1). Сторінки — за номерами вгорі сторінок IEEE-макета.

## 1. Проблема, яку розв'язує
Ознаки міток PIFA (сума TF-IDF позитивних текстів), якими XR-Transformer будує HLT, — великі розріджені вектори, що дорого обробляються і потребують наявних TF-IDF-ознак (§I, p. 1); дотренування трансформера на XMC — дороге. Мета: щільні семантичні ембединги міток для кращого HLT, ефективніше дотренування як «зіставлення текст–мітка», найкраща швидкість навчання серед глибоких методів.

## 2. Метод
Чотири етапи (Algorithm 1, p. 5): (1) **label2vec** — мітки одного зразка трактують як невпорядковану «послідовність» токенів, Skip-gram із негативним семплінгом навчає щільні ембединги міток (без субсемплінгу частих міток, без обмеження вікна) (§III.B, p. 3); (2) **HLT** глибини D — збалансований k-means по label2vec-векторах; цілі рівнів Y(t) породжуються з Y(t+1) (Eq. 3, §III.C, p. 3); (3) **зіставлення текст–мітка** — для кожного рівня t HLT трансформер (BERT/RoBERTa) дотреновують на двочастковому графі G(U, V(t), E), де V(t) = мітки рівня t (мета-мітки): контрастивні втрати «текст→мітка» (Eq. 4, з важкими негативами) та «мітка→текст» (Eq. 5, лише позитиви батчу), L = λL_tl + (1−λ)L_lt (Eq. 6, p. 4); один енкодер дотреновують зверху вниз по рівнях у 3 (4 для Amazon-3M) стадії (p. 4, 7); ембединги міток E(t) бутстрапляться з попереднього рівня; (4) **лінійний ранжувальник** на конкатенації TF-IDF + дотренованих щільних ознак + статичних ембедингів Sentence-Transformer, навчений по рівнях з шортлистом M̂(t) (Eq. 7, p. 5); вивід — beam search по уточненому HLT, O(T1 + k_b·d·log L) (Eq. 1, p. 3). Гібридизовано: навчені щільні ембединги міток → дерево-індекс → трансформер із контрастивним зіставленням → лінійне ранжування на розріджених + щільних ознаках.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 3 | none | text | inferred |
- **P = disjoint:** збалансований k-means дає кластерні призначення C(t); кожна мітка — в одному кластері рівня (§III.C, p. 3).
- **G = learned:** дерево з label2vec-ембедингів (спільна зустрічальність міток) + k-means; таксономії немає (§III.B–C, p. 3).
- **R = 3 (головна):** рівні HLT задають послідовні цілі зіставлення одного енкодера — «fine-tuning ... for the t-th layer of HLT, ... label set V(t) (i.e., training labels Y(t))» (Fig. 1, p. 4), тобто структура входить у навчання як рівневі втрати (шаблон XR-Transformer, який рубрика відносить до R = 3). Побічно R = 1: шортлист M̂(t) у ранжувальниках (Eq. 7) і beam search (Eq. 1). Застереження: на відміну від XR-Transformer явного дерево-зваженого доданка (R̂) у контрастивній втраті немає — за суворішим читанням R = 1.
- **W = none:** label2vec — репрезентація міток для кластеризації, не механізм хвоста; тексту міток не використовують; PSP лише звітується (Table VIII, p. 9).
- **M = text:** обидві «модальності» двочасткового графа — текст і мітки; формулювання запозичене з image-text matching, але вхід текстовий.

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| EURLex-4k | 3,956 | 15,449 | Table I, p. 5 |
| AmazonCat-13k | 13,330 | 1,186,239 | Table I, p. 5 |
| Wiki10-31k | 30,938 | 14,146 | Table I, p. 5 |
| Wiki-500k | 501,070 | 1,779,881 | Table I, p. 5 |
| Amazon-670k | 670,091 | 490,449 | Table I, p. 5 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table I, p. 5 |
**max_L:** 2,812,281 (Amazon-3M, Table I, p. 5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5 MatchXML (XR-Transformer) | 54.22 / 50.84 / 48.27 (52.60 / 49.40 / 46.90) | Amazon-3M | Table V, p. 7 |
| P@1 MatchXML (XR-Transformer, AttentionXML) | 79.80 (78.10, 75.10) | Wiki-500K | Table V, p. 7 |
| P@1 MatchXML (XR-Transformer, LightXML) | 50.83 (49.10, 47.30) | Amazon-670K | Table V, p. 7 |
| PSP@1 / PSP@5 MatchXML-3 (XR-Transformer-3*) | 35.87 / 47.50 (35.45 / 46.74) | Wiki-500K | Table VIII, p. 9 |
| PSP@1 / PSP@5 MatchXML-3 (XR-Transformer-3*, Parabel) | 17.00 / 23.16 (16.61 / 22.55; PfastreXML 21.38 / 24.52) | Amazon-3M | Table VIII, p. 9 |
| Навчання, год, одна модель: MatchXML / XR-Transformer / AttentionXML / X-Transformer | 8.3 / 9.7 / 18.27 / 60.2 | Amazon-3M | Table IX, p. 9 |
| Навчання, год: MatchXML / XR-Transformer / LightXML / APLC-XLNet | 11.1 / 12.5 / 90.4 / 118.9* | Wiki-500K | Table IX, p. 9 |
| label2vec, год | 3.60 (Wiki-500K 0.27) | Amazon-3M | Table X, p. 9 |
| Розмір репрезентацій міток, MB: label2vec vs TF-IDF | 1,073.0 vs 7,422.4 | Amazon-3M | Table XI, p. 9 |
Складність (T7): вивід O(T1 + k_b·d·log L), T1 — енкодер, k_b — beam, d — розмірність конкатенованих ознак (Eq. 1, p. 3); HLT зменшує O(L) до O(log L) (§I, p. 1). Обладнання: 8 × Tesla V100 + 64 CPU (p. 8). Час бейзлайнів — з XR-Transformer, з перерахунком на одну модель (p. 10).

## 6. Що бере огляд
- §7.3/7.4: як деревна парадигма XR-Transformer поглинає щільні ознаки міток і контрастивне навчання; PSP на Amazon-3M гірше за PfastreXML — межа деревних гібридів на хвості.
- §7.5 (ознаки міток): label2vec — навчені щільні ембединги міток зі спільної зустрічальності як заміна PIFA/TF-IDF; аргумент про розмір (Table XI).
- §8.3/8.5 / T9: диз'юнктне; подібність — label2vec (Skip-gram по спільній зустрічальності); таксономію не враховує; збалансований k-means; m = 1; вартість — label2vec 3.6 год на Amazon-3M + k-means; вплив на хвіст — PSP (Table VIII).
- §8.4 / T8 (умовно): рівневі контрастивні втрати над HLT; без d_T, без n_l; multi-label; 2.8M; partition-конвеєр; text; 6 колекцій; приріст над XR-Transformer +1.62 P@1 на Amazon-3M (Table V).
- T6, T7, T13.

## 7. Цитати ≤15 слів
- "we formulate the multi-label text classification as a text-label matching problem in a bipartite graph" (Abstract, p. 1)
- "label2vec approach has better generalization than PIFA as it does not require the TF–IDF features" (§I, p. 1)
- "the HLT from the top layer to the bottom layer in multiple stages" (§III.D, p. 4)
- "Overall, our approach has shown the fastest training speed on all the six datasets" (§IV, p. 10)

## 8. Розбіжності, застереження, зв'язки
- **Арбітраж індексу:** xmc-dense-llm ⟨…, R = 1, W = label-features⟩ vs xmc-tree-hybrid ⟨…, R = 3, W = none⟩. R → 3 (рівневі цілі одного енкодера по HLT, Fig. 1/Algorithm 1), із застереженням про відсутність явного дерево-зваженого доданка; W → none (label2vec — репрезентація для розбиття, не тайл-механізм; тексту міток немає).
- max_L в індексі був null — тепер 2,812,281 (Table I).
- XR-Transformer-числа в Table V частково відтворені авторами (*), частково з оригіналу — у T13 брати оригінальні.
- Зв'язки: XR-Transformer (каркас, шортлист), CascadeXML, LightXML, APLC-XLNet, MACLR (контрастивне), Sentence-Transformer.


---
**Кодекс-адюдикація 2026-09-07** (docs/codebook-adjudications.md):
- R: 3 → 2 — немає явного доданка втрат, зваженого деревом — лише факторизація рівнів