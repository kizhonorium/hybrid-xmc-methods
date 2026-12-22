# wang2022incorporating — HGCLR: ієрархічно-керована контрастивна регуляризація текстового енкодера (ієрархія лише під час навчання)

**Бібл.:** Wang Z., Wang P., Huang L., Sun X., Wang H. Incorporating Hierarchy into Text Encoder: a Contrastive Learning Approach for Hierarchical Text Classification. ACL 2022 (Long), pp. 7109–7119. DOI: 10.18653/v1/2022.acl-long.491 · arXiv: 2203.03825 · статус: verified (Crossref + arXiv)
**Повний текст:** прочитано повністю (arXiv v2, 23 Mar 2022; сторінки за arXiv-розміткою, ACL-пагінація 7109–7119 не відтворюється у файлі).

## 1. Проблема, яку розв'язує
Попередні HTC-моделі (HiAGM, HTCInfoMax, HiMatch) кодують текст і таксономію окремо графовим енкодером і змішують представлення, але «the hierarchy remains unchanged for all input text» (Abstract), тому графовий енкодер «provides exactly the same representation regardless» вхідного тексту (§1) — надлишковий на виводі. Мета: вбудувати ієрархію в самий текстовий енкодер так, щоб після навчання «the HGCLR enhanced text encoder can dispense with the redundant hierarchy» (Abstract).

## 2. Метод
BERT-енкодер тексту (§4.1) + модифікований Graphormer над ЗАДАНОЮ таксономією як енкодер міток (§4.2; ознаки міток — вкладення імен міток + spatial/edge encoding). Генерація позитивних прикладів (§4.3): увага «токен × ознака мітки» (eq. 7) → Gumbel-softmax (eq. 8) → зберігаються лише токени, важливі для істинних міток; позитивний зразок x̂ подається в той самий BERT. Втрата (eq. 19): L = L_C + L̂_C + λ·L_con, де L_C — BCE над плоским списком міток («flatten the hierarchy for multi-label classification», §4.4), L̂_C — той самий BCE на позитивному зразку, L_con — NT-Xent (eq. 13–15) між парами (hᵢ, ĥᵢ) з іншими елементами батчу як негативами. На виводі — лише BERT + лінійна голова (§4.4). Гібридизації в сенсі рубрики немає (нейроенкодер + графовий енкодер, без індексу/дерева над мітками).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — плоска сигмоїдна голова над усіма |Y| мітками (eq. 16–17, §4.4); розбиття простору міток немає.
- **G=given-taxonomy** — таксономії WOS / NYT / RCV1-V2 (Table 1, §5.1) подаються у Graphormer як граф міток; ієрархія не вивчається.
- **R=3** — явний доданок λ·L_con (eq. 19), у якому структура задає, ЯКІ позитивні пари формуються (через ознаки міток Graphormer); факторизації навчальної мети по дереву немає (BCE плоский), вивід — не структурна сутність. Абляція «-r.m. contrastive loss» (λ=0) — Table 3.
- **W=none** — жодного механізму частоти/хвоста; найближче — «augmentation» (автори самі: модель без контрастивної втрати «is similar to a pure data augmentation approach», §5.3), але воно не орієнтоване на рідкісні мітки.
- **M=text** — WOS (анотації), NYT і RCV1-V2 (новини) (§5.1).

## 4. Датасети й масштаб
| Колекція | |Y| | Глибина | Avg |yᵢ| | Train / Dev / Test | Джерело |
|---|---|---|---|---|---|
| WOS | 141 | 2 | 2.0 | 30 070 / 7 518 / 9 397 | Table 1, §5.1 |
| NYT | 166 | 8 | 7.6 | 23 345 / 5 834 / 7 292 | Table 1, §5.1 |
| RCV1-V2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1, §5.1 |
**max_L:** 166 (NYT, Table 1; L_unit: усі вузли таксономії — «|Y| is the number of classes»; частка міток <5 прикладів не надрукована). WOS — single-path, NYT/RCV1-V2 — multi-path (§5.1).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro-F1 / Macro-F1, HGCLR | 87.11 / 81.20 | WOS | Table 2, §5.2 |
| Micro-F1 / Macro-F1, BERT (own impl.) | 85.63 / 79.07 | WOS | Table 2, §5.2 |
| Micro-F1 / Macro-F1, HGCLR | 78.86 / 67.96 | NYT | Table 2, §5.2 |
| Micro-F1 / Macro-F1, BERT (own impl.) | 78.24 / 65.62 | NYT | Table 2, §5.2 |
| Micro-F1 / Macro-F1, HGCLR | 86.49 / 68.31 | RCV1-V2 | Table 2, §5.2 |
| Micro-F1 / Macro-F1, BERT+HiMatch (Chen 2021) | 86.33 / 68.66 | RCV1-V2 | Table 2, §5.2 |
| Приріст над BERT, Micro / Macro | +1.5 / +2.1 (WOS); +2.3 Macro (NYT) | — | §5.2 (текст) |
| Абляція (dev WOS): HGCLR → −contrastive loss → −graph encoder → BERT | 87.46/81.52 → 86.72/80.97 → 86.67/80.11 → 85.75/79.36 | WOS dev | Table 3, §5.3 |
| Graphormer без name embedding / spatial / edge encoding (Micro/Macro) | 86.40/80.40 · 86.88/80.42 · 87.25/80.54 (база 87.46/81.52) | WOS dev | Table 4, §5.3 |
Приріст Macro-F1 систематично більший за Micro-F1 — непрямий сигнал на користь рідших міток, розрізу за частотою немає.

## 6. Що бере огляд
- §8.2 / §8.4 / T8: форма втрати — **контрастивна** (NT-Xent) + BCE; джерело штрафу — ієрархічно-керовані ПОЗИТИВНІ пари (ознаки міток із Graphormer над таксономією), не рівень і не шлях; d_T у втраті — ні (Graphormer'ів spatial encoding використовує відстань найкоротшого шляху як зсув уваги В ЕНКОДЕРІ, не у втраті → uses_tree_distance=false, з приміткою); nₗ — ні; multi-label; max L = 166; partition — ні; текст; метрика приросту — Micro/Macro-F1.
- §8.1 (ролі): взірцевий приклад «структура лише в навчанні, вивід структурно-сліпий» — сумісний з будь-яким XMC-конвеєром, де на виводі потрібен лише енкодер (дуал-енкодери §7.6).
- §11 / T10: WOS 141/глибина 2, NYT 166/глибина 8, RCV1-V2 103/глибина 4 (Table 1).
- §12 / T12: лише Micro/Macro-F1, без ієрархічних метрик і без обмеження узгодженості на виводі.

## 7. Цитати ≤15 слів
- «the HGCLR enhanced text encoder can dispense with the redundant hierarchy» (Abstract)
- «the hierarchy remains unchanged for all input text» (Abstract)
- «is similar to a pure data augmentation approach» (§5.3, про модель без L_con)
- «RCV1-V2 dataset provides no label name, which invalids our name embedding» (§5.2)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, text⟩ — підтверджена текстом без конфлікту.
- **uses_tree_distance=false строго:** відстань по графу міток входить лише як spatial encoding Graphormer (§4.2; абляція Table 4 «-w/o spatial encoding»: −1.1 Macro-F1), а не як член/множник втрати.
- Приріст над BERT — 0.6–2.3 F1-пункти; на RCV1-V2 HiMatch кращий за Macro-F1 (68.66 vs 68.31), автори пояснюють відсутністю імен міток у RCV1-V2 (§5.2) — залежність від ТЕКСТУ міток (зв'язок із §7.5).
- Автори не могли відтворити BERT-результати Chen et al. 2021 (Table 2, підпис) — типовий приклад нестабільності бейзлайнів для T13.
- Код: https://github.com/wzh9969/contrastive-htc (§1) → code_available=true.
- Наступник тих самих авторів — wang2024hiadv (локальна ієрархія + адверсарне навчання), де HGCLR — одна з двох базових моделей.
