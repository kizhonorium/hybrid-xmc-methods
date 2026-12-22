# im2023hidec — HiDEC: HTC як генерація послідовності під-ієрархії (рекурсивне порівневе розкриття «батько → діти» з BCE; розмір моделі не залежить від розміру ієрархії)

**Бібл.:** Im S., Kim G., Oh H.-S., Jo S., Kim D. H. Hierarchical Text Classification as Sub-hierarchy Sequence Generation. AAAI 2023, 37(11), pp. 12933–12941. DOI: 10.1609/aaai.v37i11.26520 · arXiv: 2111.11104 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (arXiv v3, 7 Nov 2023; посилання — на таблиці/рівняння/секції).

## 1. Проблема, яку розв'язує
Глобальні HTC-моделі (HiAGM, HiMatch, HGCLR) вбудовують ієрархію в СТРУКТУРУ моделі через структурний енкодер, тому «the model structure depends on the hierarchy size» (Abstract): на EURLEX57K (4 271 мітка) HiMatch потребує 6 211M параметрів, HiAGM — 5 915M (Table 3), і навчання «was infeasible because of the large model size» на A6000 48GB (§Experiments, fn. 2). Мета — перенести ієрархічну інформацію з моделі у ЦІЛЬОВУ ПОСЛІДОВНІСТЬ.

## 2. Метод
Текстовий енкодер (BiGRU або BERT) → матриця H (eq. 1). Цільові мітки документа утворюють під-ієрархію; вона серіалізується у послідовність із дужковою нотацією (Fig. 1–2) і подається у **Hierarchy DECoder**: вкладення міток + level embedding (eq. 3), **hierarchy-aware masked self-attention** (маска M за eq. 5 дозволяє токену бачити лише свій шлях від кореня, eq. 4), text-hierarchy attention (eq. 6–7). **Sub-hierarchy decoding:** для кожного батька vᵢ обчислюються оцінки дітей cᵢⱼ = Uᵢ·W_S·I_vⱼ ∀vⱼ∈child(vᵢ) (eq. 8), sigmoid (eq. 9), і **BCE по дітях кожного батька** (eq. 10) — «We reduced the label space of HTC by focusing on the child labels of a parent label of interest». Вивід (Algorithm 1): рекурсія від кореня, на кожному кроці всі батьки одного рівня розкриваються одночасно, поріг 0.5; число кроків = глибина ієрархії, не довжина послідовності. Параметри ростуть лінійно з |L| лише через вкладення міток (Table 3). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — розбиття простору міток як окремого індексу немає; «юніти» (діти одного батька) — це сама задана таксономія, а не побудований поділ.
- **G=given-taxonomy** — RCV1-v2, NYT, EURLEX57K (Table 1); маска, level embedding і множини child(vᵢ) беруться з неї.
- **R=2** (головна; арбітраж за кодексом, проти підказки індексу R=4) — навчальна мета факторизована по дереву: BCE лише над child(vᵢ) для кожного батька (eq. 10) — «for-each-parent» top-down факторизація (так її класифікує і kim2024, §1–2), вивід — рекурсивне порівневе розкриття з порогом (level-constrained decoding). **Вторинно R=4:** вивід є під-ієрархією (послідовністю шляхів), а декодер бачить її як структурний контекст (масковане self-attention по шляху). На відміну від Seq2Tree (yu2022), тут немає авторегресивної генерації токенів із NLL — «generation» номінальна.
- **W=none** — жодного механізму частоти/хвоста (це саме той пробіл, який закриває kim2024hierarchyaware для HiDEC).
- **M=text**.

## 4. Датасети й масштаб
| Колекція | |L| | Глибина | Avg міток | Train / Val / Test | Джерело |
|---|---|---|---|---|---|
| RCV1-v2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1 |
| NYT | 166 | 8 | 7.60 | 23 345 / 5 834 / 7 292 | Table 1 |
| EURLEX57K | 4 271 | 5 | 5.00 | 45 000 / 6 000 / 6 000 | Table 1 |
**max_L:** 4 271 (EURLEX57K, Table 1; «57,000 documents and 4,271 labels», §Datasets; L_unit: усі мітки-вузли ієрархії EUROVOC у наборі). Частка міток <5 прикладів не надрукована.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro / Macro-F1, HiDEC без PLM (HiMatch 84.73 / 64.11) | 85.54 / 65.08 | RCV1-v2 | Table 2(a) |
| Micro / Macro-F1, HiDEC без PLM (HiAGM 74.97 / 60.83) | 76.42 / 63.99 | NYT | Table 2(a) |
| Micro / Macro-F1, HiDEC+BERT (HGCLR 86.49 / 68.31; HiMatch 86.33 / 68.66) | 87.96 / 69.97 | RCV1-v2 | Table 2(a) |
| Micro / Macro-F1, HiDEC+BERT (HGCLR 78.86 / 67.96) | 79.99 / 69.64 | NYT | Table 2(a) |
| Micro-F1, HiDEC без PLM (BiGRU-LWAN 69.80; HiMatch спрощений 71.11) | 71.23 | EURLEX57K | Table 2(b) |
| Micro-F1, HiDEC+BERT (BERT 73.20) | 75.29 | EURLEX57K | Table 2(b) |
| Параметри без PLM: HiDEC / HiAGM / HiMatch | 21M / 5 915M / 6 211M («295x smaller») | EURLEX57K | Table 3, §Model Parameters |
| Параметри з PLM: HiDEC / HGCLR / BERT | 127M / 425M / 112M | EURLEX57K | Table 3 |
| Абляція (без PLM), Micro/Macro RCV1-v2 · Micro EURLEX: повна → +residual → −masking → −level emb. | 85.54/64.04 · 71.31 → 84.69/60.32 · 69.97 → 85.46/63.73 · 71.22 → 85.51/63.91 · 70.90 | — | Table 4 |
| Порівнева продуктивність (GRU-моделі) | HiDEC найкраща на всіх 8 рівнях; «significant improvements were obtained at the deep levels» | NYT | Fig. 4 (без чисел) |

## 6. Що бере огляд
- §7.7 / §8.2 / T8: «генеративний» HTC із структурою у формі виводу, але з **BCE-втратою по дітях кожного батька** (eq. 10); джерело штрафу — жодне понад top-down факторизацію (ані рівень, ані шлях, ані d_T); nₗ — ні; multi-label; max L = 4 271; partition — ні (юніт = діти батька в заданому дереві); текст; метрика — Micro/Macro-F1.
- §7.8 / T7 (складність): параметри O(|L|) лише через вкладення міток проти O(|L|·d) проєкцій структурних енкодерів (Table 3: 21M vs ~6 000M на 4 271 мітці); кроків декодування = глибина (5–8), а не число міктів.
- §8.1 (ролі) — приклад арбітражу R=2 vs R=4: зовні «генерація під-ієрархії», механічно — top-down класифікація; для T6 важливо розрізняти з yu2022seq2tree (справжня авторегресія з NLL).
- §9: непрямий сигнал — найбільші прирости на глибоких рівнях NYT (Fig. 4), де мітки рідші; але без розрізу за частотою; хвостовий механізм додає kim2024 (HBM для HiDEC).
- §11 / T10: EURLEX57K 4 271 / глибина 5 / 45 000 train (Table 1).

## 7. Цитати ≤15 слів
- «the model structure depends on the hierarchy size» (Abstract)
- «classifying all parents at the same level into children at once» (Abstract)
- «We reduced the label space of HTC by focusing on the child labels» (§Sub-Hierarchy Decoding)
- «only requires 21M parameters, which are 295x smaller than HiMatch» (§Model Parameters)

## 8. Розбіжності, застереження, зв'язки
- **R (конфлікт з індексом):** підказка R=4; текстом — навчальна мета eq. 10 є BCE по дітях кожного батька, вивід — порогова рекурсія по рівнях; це категорія кодексу R=2 (top-down / level-constrained decoding), а «sequence generation» описує ФОРМАТ входу декодера (масковане self-attention по шляху), не вільну генерацію. Кодую R=2 з R=4 вторинним; kim2024 незалежно відносить HiDEC до «unit-based, for-each-parent» моделей.
- **Глибина EURLEX57K:** тут Depth 5 (Table 1), у kim2024 Table 1 — Level 6 (імовірно з коренем). Не згладжую.
- **Внутрішня розбіжність чисел:** HiDEC без PLM на RCV1-v2 Macro-F1 = 65.08 (Table 2) vs 64.04 (Table 4); EURLEX Micro 71.23 (Table 2) vs 71.31 (Table 4) — різні прогони/seed'и, автори не коментують.
- HiMatch на EURLEX57K — спрощена версія без text-propagation (§Comparison Models), інші ієрархічно-обізнані бейзлайни не навчилися (OOM).
- Код: https://github.com/SangHunIm/HiDEC (§1, fn. 1) → code_available=true.
- Наступник: kim2024hierarchyaware (HBM-втрата замість BCE для HiDEC/HPT, ті самі три колекції).
