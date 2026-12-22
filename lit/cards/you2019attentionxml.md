# you2019attentionxml — AttentionXML: Label Tree-based Attention-Aware Deep Model for High-Performance Extreme Multi-Label Text Classification

**Бібл.:** You R., Zhang Z., Wang Z., Dai S., Mamitsuka H., Zhu S. AttentionXML: Label Tree-based Attention-Aware Deep Model for High-Performance Extreme Multi-Label Text Classification. NeurIPS 2019 (Advances in Neural Information Processing Systems 32). arXiv: 1811.01727 · статус: verified (publisher-page)
**Повний текст:** прочитано повністю (lit/text/you2019attentionxml.txt, pdftotext -layout, arXiv v3, 16 с.; вибірково: анотація, §1–2.6, Table 1–5, §3.5). Нумерація сторінок — за маркерами сторінок у тексті.

## 1. Проблема, яку розв'язує
Екстремальна мультиміткова класифікація тексту (XMTC) на мільйонах міток. Автори називають три вади попередників: (1) глибокі моделі на кшталт XML-CNN дають одне представлення тексту для всіх міток і не виділяють релевантний «підтекст» для кожної мітки (§1, p. 1–2); (2) поміткова увага без дерева коштує O(BLN̂T̂) часу та O(BL(N̂+T̂)) пам'яті на батч, що не вміщується в GPU при L>100K (§2.6, p. 5); (3) глибокі й вузькі ймовірнісні дерева міток (PLT, probabilistic label tree) типу Parabel об'єднують хвостові мітки з несхожими у великі кластери й погіршують хвіст (§1, p. 2).

## 2. Метод
Гібрид «PLT + нейронний енкодер». (a) **Дерево:** кожну мітку представлено нормованою сумою BOW-ознак її позитивних текстів; рекурсивний збалансований 2-means (як у Parabel) до розміру кластера M дає початкове дерево T0, яке потім *стискається* у мілке й широке K-арне дерево T_H висотою H (M = K = 2^c); для Amazon-670K/Amazon-3M H = 3, K = 8; для Wiki-500K H = 1, K = 64 (§2.2, p. 3; Table 2, p. 6). (b) **Навчання по рівнях (top-down):** для кожного рівня d — окрема модель AttentionXML_d (GloVe → BiLSTM → поміткова увага → FC → sigmoid, BCE); рівень d>1 навчається лише на кандидатах g(x) — дітях top-C вузлів рівня d−1, до яких примусово додають позитиви; ваги (крім шару уваги) ініціалізують з AttentionXML_{d−1} (§2.3, p. 4; §2.5, p. 5). (c) **Вивід:** ймовірність мітки — за chain rule уздовж шляху PLT, з beam search по top-C вузлах кожного рівня (§2.3 крок 3, p. 4). (d) Ансамбль із 3 дерев (Table 5, p. 9). Гібридизовано: навчене дерево-розбиття міток (індекс) + BiLSTM-енкодер із поміткоспецифічною увагою.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 1 | none | text | inferred |
- **P = disjoint:** кожна мітка — рівно один листок PLT (збалансований 2-means зі стисканням); три дерева ансамблю — три незалежні диз'юнктні розбиття (§2.2, p. 3).
- **G = learned:** дерево виведено з даних (BOW-профілі міток + k-means); зовнішня таксономія не використовується (§2.2, p. 3).
- **R = 1 (головна):** дерево існує задля масштабованості — зменшує вихідний простір моделі рівня 1 до L/K^H, а моделей d>1 до C×K кандидатів (§2.6, p. 5); у функції втрат рівня дерево не фігурує (звичайний BCE над вузлами рівня). Побічно: chain rule + beam search обмежують допустимі шляхи (елемент R=2), а цілі кожного рівня індуковані деревом (зародок R=3, який XR-Transformer/CascadeXML доводять до рівневих втрат одного енкодера).
- **W = none:** явного механізму хвоста немає; аргумент про хвіст архітектурний (мілке широке дерево + поміткова увага), перевірений PSP@k (§3.5, p. 8).
- **M = text:** сирий токенізований текст.

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| EUR-Lex | 3,956 | 15,449 | Table 1, p. 5 |
| Wiki10-31K | 30,938 | 14,146 | Table 1, p. 5 |
| AmazonCat-13K | 13,330 | 1,186,239 | Table 1, p. 5 |
| Amazon-670K | 670,091 | 490,449 | Table 1, p. 5 |
| Wiki-500K | 501,008 | 1,779,881 | Table 1, p. 5 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table 1, p. 5 |
**max_L:** 2,812,281 (Amazon-3M, Table 1, p. 5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 (ансамбль 3 дерев) | 50.86 | Amazon-3M | Table 3, p. 7 |
| P@1 (1 дерево, AttentionXML-1) | 49.08 | Amazon-3M | Table 3, p. 7 |
| P@5 (ансамбль) | 45.83 | Amazon-3M | Table 3, p. 7 |
| P@1 (ансамбль) | 76.95 | Wiki-500K | Table 3, p. 7 |
| P@1 (ансамбль) | 47.58 | Amazon-670K | Table 3, p. 7 |
| P@1 бейзлайни Amazon-3M: Parabel 47.42, Bonsai 48.45, DiSMEC* 47.34, AnnexML 49.30 | — | Amazon-3M | Table 3, p. 7 |
| Навчання / вивід / модель | 31.67 год · 5.92 мс/зразок · 16.14 GB | Amazon-3M | Table 2, p. 6 |
| Навчання / вивід / модель | 19.55 год · 2.46 мс · 3.11 GB | Wiki-500K | Table 2, p. 6 |
| Навчання / вивід / модель | 13.90 год · 5.27 мс · 5.52 GB | Amazon-670K | Table 2, p. 6 |
| PSP@k | якісно: AttentionXML > Parabel, Bonsai на всіх наборах; числа лише у Fig. 2 та Appendix | 3 великі набори | §3.5, p. 8 |
Обладнання: 8 × Nvidia GTX 1080Ti (§3, p. 9). Складність (T7): без PLT O(BLN̂T̂) час і O(BL(N̂+T̂)) пам'ять на батч; з PLT — H+1 моделей, рівень 1 має L/K^H виходів, рівні d>1 — C×K кандидатів (§2.6, p. 5); O(log L) явно не заявлено.

## 6. Що бере огляд
- §5 (еволюція): вузлова точка переходу від лінійних деревних моделей (Parabel/Bonsai) до глибоких гібридів; перша глибока модель на Amazon-3M.
- §7.3/7.4: шаблон «дерево як індекс, енкодер як представлення»; окрема модель на рівень — протилежність XR-Transformer (один енкодер) і CascadeXML (рівні = шари).
- §8.3 (індекс): аргумент мілке-широке vs глибоке-вузьке дерево; стискання дерева як операція над розбиттям.
- §8.5 / T9: диз'юнктне розбиття, подібність — BOW-профілі міток, задану таксономію не враховує, збалансований 2-means + компресія, m = 1 (3 дерева в ансамблі), вартість — k-means, вплив на хвіст — заявлене покращення PSP.
- T6 (⟨disjoint, learned, 1, none, text⟩, max L 2.8M), T7 (Table 2), T13 (P@1 Amazon-3M 50.86; Wiki-500K 76.95).

## 7. Цитати ≤15 слів
- "a shallow and wide probabilistic label tree (PLT), which allows to handle millions of labels" (Abstract, p. 1)
- "many tail labels are combined with other dissimilar labels and grouped into one cluster" (§1, p. 2)
- "AttentionXML trains a single deep model for each level of a given PLT" (§2.3, p. 4)
- "the predicted score ŷij for j-th label can be computed easily based on the probability chain rule" (§2.3, p. 4)

## 8. Розбіжності, застереження, зв'язки
- Індексна підказка ⟨disjoint, learned, 1, none, text⟩ прийнята; застереження: формально це PLT з chain rule, який рубрика зараховує до R=2; обрано R=1, бо дерево навчене, не має семантики і не входить у loss. У T6 дати примітку.
- Wiki-500K тут L = 501,008 (Table 1), тоді як XR-Transformer, PECOS, MatchXML, CascadeXML друкують 501,070 для «того самого» набору — різні версії даних (T13).
- Числа DiSMEC/PfastreXML на Amazon-3M взяті з XC Repository (зірочка), не відтворені.
- Зв'язки: Parabel (побудова дерева), Bonsai (мілкі дерева), XML-CNN (глибокий бейзлайн), X-Transformer/LightXML/XR-Transformer/CascadeXML (наступники).


---
**Кодекс-адюдикація 2026-09-07** (docs/codebook-adjudications.md):
- R: 1 → 2 — PLT chain-rule факторизація (rubric R=2 приклад); текст: 'trains a single deep model for each level of a given PLT'