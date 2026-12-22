# yu2022seq2tree — Seq2Tree: HTC як генерація DFS-лінеаризованого піддерева міток з обмеженим декодуванням (динамічний словник)

**Бібл.:** Yu C., Shen Y., Mao Y., Cai L. Constrained Sequence-to-Tree Generation for Hierarchical Text Classification. SIGIR 2022 (short), pp. 1865–1869. DOI: 10.1145/3477495.3531765 · arXiv: 2204.00811 · статус: verified (Crossref; авторський склад — див. §8)
**Повний текст:** прочитано повністю (arXiv v2, 19 Apr 2022, 5 сторінок; посилання — на таблиці/секції).

## 1. Проблема, яку розв'язує
Більшість HTC-робіт трактують задачу як плоску мультиміткову, що «inevitably leads to “label inconsistency” problem» (Abstract) — передбачений листок без предка / «inconsistent paths» (§1). Стандартні Micro/Macro-F1 цього не бачать; автори вводять **path-constrained C-MicroF1 / C-MacroF1**: вузол зараховується як true «only when all its ancestor nodes have been predicted» (§3.1).

## 2. Метод
(1) **Лінеаризація міток (LL, §2.2):** цільова множина міток документа = піддерево T; обхід DFS дає послідовність із службовим токеном POP (повернення вгору): «Root–Entertainment–Movie–Documentation–POP–POP–POP–Business–Company–POP–POP». (2) **Seq2Tree (§2.3):** енкодер-декодер на базі T5-Base; декодер породжує DFS-послідовність токен за токеном, навчання — NLL по лінеаризованій послідовності (label smoothing, AdamW). (3) **Обмежене декодування (CD, Algorithm 1):** на кожному кроці динамічний словник DV_ŷᵢ = діти вузла, згенерованого на попередньому кроці (стек вузлів + POP); уже згенеровані токени виключаються (§3.1) — «the candidate labels generated at each time step will be limited to the children of the parent node» (§1); вивід — beam search (§2.3). Узгодженість міток гарантується за побудовою. Гібридизації в сенсі рубрики немає (один seq2seq-трансформер; дерево — лише формат цілі й маска декодування).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 4 | none | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — генеративний вивід над усім словником міток; розбиття простору міток немає.
- **G=given-taxonomy** — «T={V,E} is a predefined taxonomic hierarchy» (§2.1); RCV1-V2, WOS, BGC.
- **R=4** (арбітраж за кодексом) — вивід САМ є структурною сутністю: модель генерує DFS-серіалізоване піддерево (шляхи з відкатами), а не множину міток; **вторинно R=2** — CD з динамічним словником є жорстким обмеженням декодера (level/child-constrained decoding). Втрата — структурно-сліпий NLL по послідовності; структура входить у ЦІЛЬ, не у втрату (R=3 відсутнє).
- **W=none** — жодного механізму частоти/хвоста.
- **M=text**.

## 4. Датасети й масштаб
| Колекція | |V| | Глибина | Avg |V| / документ | Train / Val / Test | Джерело |
|---|---|---|---|---|---|
| RCV1-V2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 2, §3.1 |
| WOS | 141 | 2 | 2 | 30 070 / 7 518 / 9 397 | Table 2, §3.1 |
| BGC | 146 | 4 | 3.01 | 58 715 / 14 785 / 18 394 | Table 2, §3.1 |
**max_L:** 146 (BGC, Table 2; L_unit: усі вузли, «|V| is the total number of labels»). WOS — single-path, RCV1-V2 і BGC — multi-path (§3.1).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro / C-Micro / Macro / C-Macro-F1, Seq2Tree | 86.88 / 86.88 / 70.01 / 70.01 | RCV1-V2 | Table 1, §3.2 |
| те саме, HiMatch-BERT | 86.33 / 85.25 / 68.66 / 67.15 | RCV1-V2 | Table 1 |
| те саме, HiMatch-BERT + post-processing | 85.37 / 85.37 / 67.01 / 67.01 | RCV1-V2 | Table 1 |
| Micro / Macro-F1, Seq2Tree (HiMatch-BERT) | 87.20 / 82.50 (86.70 / 81.06) | WOS | Table 1 |
| Micro / Macro-F1, Seq2Tree (HiMatch-BERT) | 79.72 / 63.96 (78.89 / 63.19) | BGC | Table 1 |
| Приріст над HiMatch-BERT: Micro / C-Micro / Macro / C-Macro | +0.55 / +1.63 / +1.35 / +2.86 | RCV1-V2 | Table 1 («↑») |
| Абляція: Seq2Tree → w/o CD → w/o CD&LL (=SGM-T5), Micro / C-Micro / Macro / C-Macro | 86.88/86.88/70.01/70.01 → 85.31/84.98/66.23/65.15 → 84.39/83.75/65.09/64.55 | RCV1-V2 | Table 3, §3.3 |
Усі власні результати — середнє 5 прогонів (§3.1). Для методів із гарантованою узгодженістю (HiLAP-RL, HiMatch+pp, Seq2Tree) метрика і її C-варіант збігаються (підпис Table 1).

## 6. Що бере огляд
- §7.7 / §8.2 / T8: генеративний HTC (T5) з жорстко обмеженим декодуванням; форма втрати — **генеративна (NLL по DFS-послідовності)**; джерело штрафу — жодне у втраті (структура в цілі й у масці декодера: шлях/діти поточного вузла); d_T — ні; nₗ — ні; multi-label (multi-path); max L = 146; partition — ні; текст; метрика приросту — Micro/Macro-F1 та C-Micro/C-Macro-F1.
- §8.1 (ролі): чистий R=4 з R=2-компонентом — приклад для арбітражу «генерація vs обмежене декодування»; попередник XLGen/HECTOR у XMC-масштабі.
- §12.5 / T12: C-MicroF1/C-MacroF1 — метрики, що штрафують неузгоджені передбачення; різниця Macro vs C-Macro у HiMatch-BERT 68.66 → 67.15 показує масштаб «прихованої» неузгодженості у плоских моделях (≈1.5 п.); ці метрики перейняті ji2023hierverb.
- §11 / T10: BGC (146 міток, глибина 4, 58 715 train) — Table 2.

## 7. Цитати ≤15 слів
- «inevitably leads to “label inconsistency” problem» (Abstract)
- «the candidate labels generated at each time step will be limited to the children» (§1)
- «only when all its ancestor nodes have been predicted» (§3.1, визначення C-метрик)
- «Removing CD results in significant performance degradation» (§3.3)

## 8. Розбіжності, застереження, зв'язки
- **Автори:** індекс фіксує розбіжність Crossref/OpenAlex (3 автори) vs arXiv/S2 (4). Текст arXiv v2 і CCS-цитата в ньому («Chao Yu, Yi Shen, Yue Mao, and Longjun Cai. 2022», §1) підтверджують 4 авторів — приймаю 4.
- **R:** підказка індексу — 4; підтверджую R=4 (вивід = піддерево), R=2 — вторинне (CD-маска). Це той самий арбітраж, що для im2023hidec, але HiDEC порівнево класифікує дітей (BCE), а Seq2Tree генерує DFS-послідовність (NLL) — різні втрати за однакової ролі виводу.
- Прирости над HiMatch-BERT малі на плоских метриках (+0.5–1.4) і більші на C-метриках (+1.5–2.9); ефект CD у абляції (+1.6 Micro / +3.8 Macro) більший за ефект LL (+0.9 / +1.1).
- Масштаб: L ≤ 146; послідовність цілі росте з кількістю міток документа (Avg 3.24 → DFS-послідовність із POP ~2×), декодування послідовне — для XMC-масштабу не оцінено.
- Код не згадано → code_available=false.
- Short paper (5 с.): немає аналізу складності, без розрізу за частотою міток.
