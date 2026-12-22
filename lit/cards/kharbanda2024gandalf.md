# kharbanda2024gandalf — Gandalf: Learning Label-label Correlations in Extreme Multi-label Classification via Label Features

**Бібл.:** Kharbanda S., Gupta D., Schultheis E., Banerjee A., Hsieh C.-J., Babbar R. Gandalf: Learning Label-label Correlations in Extreme Multi-label Classification via Label Features. KDD 2024, pp. 1360–1371. DOI 10.1145/3637528.3672063; arXiv: 2405.04545 · статус: verified (crossref)
**Повний текст:** прочитано повністю (arXiv v1, 12 с., заголовок без префікса «Gandalf:»; анотація, §1–6, Табл. 1–5, Fig. 1–2; Додаток A: Табл. 6). Сторінки нижче — за arXiv-препринтом.

## 1. Проблема, яку розв'язує
Short-text XMC з ознаками міток (запит→ключова фраза, назва товару→суміжний товар): розподіл міток за Ципфом, більшість міток — хвіст із ≤5 позитивами при ≥10⁶ навчальних точок (§1, p. 1). Наявні методи (DECAF, ECLARE, SiameseXML/NGAME) вчать кореляції «мітка–мітка» лише імпліцитно через архітектуру; енкодери «still struggle in learning good embeddings w_l for tail labels», бо мітки, що не зустрічаються разом у даних, майже не мають шансу отримати схожі представлення (§1, p. 2).

## 2. Метод
Постулат (§2, p. 2): у short-text XMC приклад і текст мітки походять з одного простору, тож «data instances are interchangeable with their respective labels' features». Gandalf (Graph AugmeNted DAta with Label Features) робить із тексту кожної мітки z_j **додатковий навчальний приклад**, а вектор цілей y^G_j для нього бере з емпіричної матриці спільної зустрічальності Ĝ: P[Y_i=1 | Y_j=1] ≈ Ĝ_ij/Ĝ_jj (Eq. 5, p. 3–4), з порогуванням шуму при δ (Eq. 6; оптимум δ=0.1, Table 5, p. 7). Сурогатний набір Z = {(z_j, y^G_j)}_{j=1..L} навчають тією ж XMC-втратою (Eq. 7, p. 4) і просто конкатенують: G = D ∪ Z (Fig. 1, p. 3). Симетричний варіант S_ij = 0.5(Ĝ_ij/Ĝ_jj + Ĝ_ij/Ĝ_ii) (Eq. 9) пов'язано з регуляризатором GLaS (§3.2, p. 4). Метод **архітектурно-агностичний**, plug-and-play: застосований до Astec, DECAF, ECLARE, InceptionXML, InceptionXML-LF, NGAME+Renee (Table 3, p. 6). Сам по собі — не гібрид, а data-centric аугментація. Ключове спостереження: навчання лише на Z (|Z| = L < N/2) б'є оригінальний D за PSP@k (Table 2, p. 4).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 3 | augmentation | text | stated |
- **P=none** — Gandalf не розбиває простір міток; він змінює дані, а не індекс; хости зберігають власні шортлисти (Astec/InceptionXML — ANNS, за рубрикою P=none). Підказка xmc-tree-hybrid «disjoint/R=1» описувала хости, а не Gandalf.
- **G=learned** — граф спільної зустрічальності Ĝ будується з навчальних міток (Eq. 5–6); зовнішня таксономія не використовується ніде (ієрархія міток у статті не згадується як джерело).
- **R=3** — структура (граф) входить у навчання як **м'які цілі** для аугментованих прикладів у втраті L_Z (Eq. 7) — саме «Gandalf soft targets» з рубрики; другорядно — ні індекс, ні обмеження.
- **W=augmentation** — ознаки міток стають новими навчальними точками; label-features — сировина (вторинний тег). Індексна нотатка-override казала «W=label-features»; текст: «leverages the label features to construct valid training instances» (Abstract, p. 1) → механізм = аугментація.
- **M=text** — 4 короткотекстові бенчмарки (Table 1, p. 2).

## 4. Датасети й масштаб
| Колекція | L | N (train) | APpL / ALpP / AWpP | Джерело |
|---|---|---|---|---|
| LF-AmazonTitles-131K | 131,073 | 294,805 | 5.15 / 2.29 / 6.92 | Table 1, p. 2 |
| LF-WikiSeeAlsoTitles-320K | 312,330 | 693,082 | 4.67 / 2.11 / 3.01 | Table 1, p. 2 |
| LF-WikiTitles-500K | 501,070 | 1,813,391 | 17.15 / 4.74 / 3.10 | Table 1, p. 2 |
| LF-AmazonTitles-1.3M | 1,305,265 | 2,248,619 | 38.24 / 22.20 / 8.74 | Table 1, p. 2 |
(APpL — середня кількість точок на мітку, ALpP — міток на точку, AWpP — слів на точку.)
**max_L:** 1,305,265 (LF-AmazonTitles-1.3M, Table 1, p. 2); анотація каже «up to 1.3M labels» — узгоджено.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| InceptionXML: P@1 / PSP@1 — original D | 35.62 / 27.53 | LF-AmazonTitles-131K | Table 2, p. 4 |
| InceptionXML: P@1 / PSP@1 — лише сурогат Z (|Z|<N/2) | 29.68 / 28.76 | LF-AmazonTitles-131K | Table 2, p. 4 |
| InceptionXML: P@1 / PSP@1 — G = Z ∪ D | 43.52 / 36.96 | LF-AmazonTitles-131K | Table 2, p. 4 |
| InceptionXML: P@1 / PSP@1 — U(G,N) (той самий бюджет N) | 38.46 / 32.29 | LF-AmazonTitles-131K | Table 2, p. 4 |
| InceptionXML: P@1 / PSP@1 — Z₁∪D (one-hot self-annotation) | 37.59 / 30.75 | LF-AmazonTitles-131K | Table 2, p. 4 |
| InceptionXML: P@1 / PSP@1 — D → Z → G | 21.53/13.06 → 22.88/22.03 → 31.31/24.31 | LF-WikiSeeAlsoTitles-320K | Table 2, p. 4 |
| Astec → +Gandalf: P@1 / PSP@1 | 37.12→43.95 / 29.22→37.40 | LF-AmazonTitles-131K | Table 3, p. 6 |
| InceptionXML → +Gandalf: P@1 / PSP@1 | 36.79→44.67 / 28.50→37.98 | LF-AmazonTitles-131K | Table 3, p. 6 |
| NGAME+Renee → +Gandalf: P@1 / PSP@1 | 46.05→45.86 / 38.47→40.49 | LF-AmazonTitles-131K | Table 3, p. 6 |
| SiameseXML (довідково): P@1 / PSP@1 | 41.42 / 35.80 | LF-AmazonTitles-131K | Table 3, p. 6 |
| InceptionXML → +Gandalf: P@1 / PSP@1 | 23.10→32.54 / 14.15→25.27 | LF-WikiSeeAlsoTitles-320K | Table 3, p. 6 |
| Astec → +Gandalf: P@1 / PSP@1 | 44.40→45.24 / 18.31→21.72 | LF-WikiTitles-500K | Table 3, p. 6 |
| ECLARE → +Gandalf: P@1 / PSP@1 | 50.14→53.87 / 23.43→28.86 | LF-AmazonTitles-1.3M | Table 3, p. 6 |
| NGAME+Renee → +Gandalf: P@1 / PSP@1 | 56.04→56.88 / 28.54→26.56 | LF-AmazonTitles-1.3M | Table 3, p. 6 |
| InceptionXML-LF + Gandalf, δ = 0.0 / 0.1 / 0.2: P@1 | 41.71 / 42.09 / 41.73 | LF-AmazonTitles-131K | Table 5, p. 7 |
| Приріст PSP@k базових моделей | «upto 11%» | — | §4.1, p. 5 |
| Середній відносний приріст, 6 методів × 4 колекції | 5% | — | Abstract, p. 1 |
| Квантильний аналіз P@5 по 5 бінах частоти | приріст у всіх бінах, більший у хвостових | LF-AmazonTitles-131K | Fig. 2, p. 5 |
| coverage@k (InceptionXML ± Gandalf) | таблиця в додатку | 131K, 320K | Table 6, Appendix A, p. 11 |

## 6. Що бере огляд
- **§9 (хвіст), T6:** ⟨none, learned, 3, augmentation, text⟩, hybrid=false; теза: структурна інформація про простір міток допомагає хвосту навіть без явної ієрархії — навчений граф спільної зустрічальності замінює її.
- **§8.6 (імпліцитна ієрархія) + §8.4, T8:** джерело штрафу — умовні ймовірності спільної зустрічальності (Eq. 5–6) як м'які цілі; d_T — ні; n_l — так, неявно (нормалізація на Ĝ_jj і поріг δ); multi-label; max L 1,305,265; partition-конвеєр — залежить від хоста; текст; 4 LF-колекції; метрика приросту — PSP@k (до 11%, §4.1).
- **§7.5 (ознаки міток):** контраст «архітектура vs дані»: DECAF/ECLARE/SiameseXML/NGAME вбудовують текст міток у модель, Gandalf — у навчальний набір; Astec+Gandalf ≈ ECLARE, InceptionXML+Gandalf ≈ InceptionXML-LF (§4.1, p. 5–6).
- **§6 (таксономія):** приклад ортогональності осей W і R до P.
- **§7.8, T7:** нульовий overhead на виводі; навчання додає L точок (|Z| < N/2 на 4 бенчмарках); за фіксованого бюджету U(G,N) все одно виграє (Table 2).
- **§11, T10:** статистики Table 1 (APpL/ALpP/AWpP) для LF-колекцій.
- **T13:** довідкові числа SiameseXML (131K: P@1 41.42, PSP@1 35.80, Table 3) звіряти з dahiya2021siamesexml.

## 7. Цитати ≤15 слів
- «uses the label graph for generating the corresponding soft-label targets» (Abstract, p. 1)
- «data instances are interchangeable with their respective labels' features» (§2, p. 2)
- «with more profound gains on bins with more tail labels» (§4.1, p. 5)
- «the empirical performance peaks at a δ value of 0.1» (§4.2, p. 8)
- «without incurring any computational overheads in inference latency or training memory footprint» (§6, p. 8)

## 8. Розбіжності, застереження, зв'язки
- Індексні підказки конфліктували: longtail ⟨none, learned, 3, augmentation+label-features⟩, xmc-dense-llm ⟨none, learned, 3, augmentation⟩, xmc-tree-hybrid ⟨disjoint, learned, 1, augmentation⟩. За текстом Gandalf — data-centric plug-in без власного індексу → P=none, R=3; підказка tree-hybrid стосується хостів.
- Приріст **не** «uniformly across all methods» (§6): NGAME+Renee на LF-AmazonTitles-1.3M втрачає PSP@1 28.54→26.56, на 131K — P@1 46.05→45.86 (Table 3, p. 6); найсильніший хост виграє найменше.
- Ефект залежить від щільності: на LF-WikiTitles-500K (~17 точок/мітку) приріст «relatively mild» (§4.1, p. 6); на 1.3M (~22 мітки/точку) знову помітний.
- Механізм спирається на симетрію «запит ↔ мітка» short-text; для long-text XMC симетрія «quite ambiguous» — відкрито (§6, p. 8).
- Прочитано arXiv v1 із коротшим заголовком («Learning label-label correlations…»); KDD-версія додає «Gandalf:». Посилання на код у тексті v1 не знайдено (grep github/code — порожньо) → code_available=null.
- Зв'язки: SiameseXML/NGAME (двоетапне навчання, w_l = Φ(z_l)+η_l, §4.1, p. 5) — Gandalf як дешевша альтернатива; GLaS-регуляризатор (§3.2); ELIAS/XR-Transformer — не згадані як хости.
