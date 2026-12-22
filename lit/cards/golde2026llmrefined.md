# golde2026llmrefined — TaxMorph: LLM переписує задану таксономію (rename / rearrange / generate / merge), і HTC на «LLM-уточненій» ієрархії виграє до +2.9 F1

**Бібл.:** Golde J., Jedema N., Krishnan R., Le P. Hierarchical Text Classification with LLM-Refined Taxonomies. EACL 2026 (long), pp. 214–228. DOI: 10.18653/v1/2026.eacl-long.10 · arXiv: 2601.18375v1 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (анотація, §1–6, Табл. 1–5, Fig. 3–4, Limitations; сторінки за arXiv v1)

## 1. Проблема, яку розв'язує
HTC залежить від людських таксономій, які «introduce ambiguities, such as identical leaf names under similar parent nodes» («Design» під «Web» і «Fashion»), що заважає LM вивчити чіткі межі класів (Abstract; §1, p. 1). Питання: «whether the structure of a given taxonomy is actually learnable by a language model» (§1, p. 2). Попередні HTC-методи «typically assume that the underlying taxonomy is fixed and well-formed» (§5, p. 8).

## 2. Метод
TaxMorph — двостадійне уточнення таксономії (Fig. 2, p. 2). **Стадія 1 (§2.2, p. 3):** LLM отримує ВСЮ таксономію G=(V,E) як множину шляхів P={P_v} і повертає JSON {original_path: new_path}; «prompt the LLM to process the entire taxonomy at once» для узгоджених перейменувань/злиттів між гілками. Типи трансформацій: Renamed, Rearranged (інший батько), Generated (нові проміжні вузли; нові листки не створюються), Merged. **Стадія 2 (§2.3, p. 3):** постобробка — ключі, що не відповідають існуючим шляхам, зіставляються нормованою відстанню Левенштейна, за потреби — людина (0.6 % випадків, §4.1, p. 5); невідновлювані — відкидаються; «without modifying the original training data or requiring reannotation». LLM: Haiku, Sonnet-3, Sonnet-3.5 (Anthropic Claude), по 3 незалежні уточнення (§3.1, p. 4). **Класифікатор (§3.1, p. 4):** двоенкодер зі спільними вагами θ (DistilBERT; BERT у додатку), s=θ(X_i)ᵀ·θ(y), сигмоїда + BCE, поріг 0.5 на виводі, 10 000 кроків — плаский мультимітковий класифікатор без будь-якої структурної втрати. Представлення міток: Single Node (лише ім'я листка), Full Path (шлях від кореня), контролі Linear Layer (індекси) і Structured Identifier (код «1.10.20»). Гібридизації в сенсі рубрики немає: LLM працює офлайн над таксономією-артефактом, класифікатор — один двоенкодер.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 0 | none | text | inferred |
- **P=none** — плаский класифікатор над усіма мітками, без розбиття (§3.1, p. 4).
- **G=learned** — вхідна таксономія задана людьми (Amazon, Books, WOS), але робоча ієрархія G′ — результат LLM-трансформацій «given → learned»: Sonnet-3 перейменовує 397 із 584 вузлів Amazon, Sonnet-3.5 переставляє 138 із 145 вузлів рівня 2 WOS і додає 82 проміжні вузли (Table 3, p. 5; §4.1, p. 4–5). uses_given_taxonomy=true як вхід.
- **R=0** — у навчанні класифікатора структура не бере участі: BCE над плоскими мітками (§3.1, p. 4); ієрархія впливає лише через (i) склад/імена міток після уточнення і (ii) текст шляху у варіанті Full Path (label-features). Підказка індексу R=3 — не підтверджена текстом (жодного структурного доданка втрат); див. §8.
- **W=none** — механізму хвоста немає; few-shot k∈{2,4,8,16} на листок (§4.3, p. 6) — режим дефіциту даних, а не перезважування.
- **M=text** — відгуки Amazon, анотації книжок (Books), реферати WOS (§3, p. 3).

## 4. Датасети й масштаб
| Колекція | L (усі вузли) | Глибина | Мітки за рівнями | N train / val / test | Джерело |
|---|---|---|---|---|---|
| Amazon (Kaggle) | 584 | 3 | 6 / 64 / 514 | 37.7k / 4.7k / 4.7k | Table 1–2, p. 3 |
| Books (BGC, Aly 2019) | 152 | 4 | 7 / 52 / 77 / 16 | 58.7k / 14.8k / 18.4k | Table 1–2, p. 3 |
| WOS | 152 | 2 | 7 / 145 | 32.9k / 7.0k / 7.0k | Table 1–2, p. 3 |
**max_L:** 584 (Table 1, p. 3; L_unit: all-nodes, 6+64+514). Текст двічі каже «four ... benchmarks» (§3, p. 3; Fig. 3, p. 6), але таблиці й результати містять три — розбіжність для T13.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Macro-F1, Human-Curated, Single Node: Amazon / Books / WOS / Avg | 0.457 / 0.583 / 0.785 / 0.608 | усі | Table 4, p. 6 |
| Macro-F1, TaxMorph (Sonnet-3.5), Single Node: Amazon / Books / WOS / Avg | 0.460 / 0.612 / 0.802 / 0.625 | усі | Table 4, p. 6 |
| Macro-F1, TaxMorph (Haiku), Single Node (найкраще на Amazon) | 0.475 | Amazon | Table 4, p. 6 |
| Найбільший приріст (Books, 0.583 → 0.612) | +2.9 п.п. | Books | §4.2, p. 5 |
| Macro-F1 Avg, контролі: Linear Layer / Structured Identifier | 0.403 / 0.542 | усі | Table 4, p. 6 |
| Macro-F1, Full Path vs Single Node (Sonnet-3.5, Books) | 0.607 vs 0.612 | Books | §4.2, p. 5 |
| Few-shot k=16, human → TaxMorph (Sonnet-3.5) | 0.462 → 0.484 (Books); 0.667 → 0.691 (WOS) | Books / WOS | §4.3, p. 6 |
| Few-shot k=2, human → TaxMorph (Sonnet-3.5) | 0.401 → 0.458 | WOS | §4.3, p. 6 |
| BERT-класифікатор, Single Node Avg: human / Sonnet-3.5 | 0.607 / 0.628 | усі | Table 5, p. 13 |
| Кількість трансформацій: Sonnet-3 Renamed (Amazon); Sonnet-3.5 Rearranged / Generated (WOS); Haiku Invalid (WOS) | 397; 138 / 82; 20.7 | — | Table 3, p. 5 |
Метрика — macro-F1 (Table 4 caption, p. 6); TPM (Taxonomy Probing Metric, §4.4, p. 6–7) — власна пробна метрика структурної узгодженості, корелює з F1, тоді як CS/PCS попередніх робіт падають під час навчання (§4.4, p. 7).

## 6. Що бере огляд
- §8.6 (імпліцитна/уточнена ієрархія): задана таксономія — не константа, а об'єкт оптимізації; LLM як «таксономіст» над усією ієрархією; емпірично уточнена ієрархія менш роздільна у просторі вкладень, але краще збігається з патернами плутанини моделі (Abstract; §4.4).
- §13 (відкриті проблеми): (i) масштабна межа HTC — 10² міток (584/152), три Claude-моделі, без генеративних/графових класифікаторів (Limitations, p. 9); (ii) семантична валідність LLM-правок не оцінена людьми; (iii) інструментальна ідея для CPV/ДК 021: LLM-ревізія назв/злиття вузлів перед навчанням без переанотації.
- §8.1 / T6: ⟨none, learned, 0, none, text⟩; G-вісь «given → learned»; hybrid=false; uses_given_taxonomy=true; max L = 584 (all-nodes).
- §11 / T10: Amazon 584 (3 рівні), Books 152 (4), WOS 152 (2) — Table 1–2, p. 3; частка міток <5 прикладів не надрукована.
- §12 / T12: macro-F1 з порогом 0.5 (§3.1, p. 4); контрольні представлення міток (Linear vs Structured ID vs текст) — аргумент, що семантика назв міток важливіша за структуру шляху (0.403 < 0.542 < 0.608).

## 7. Цитати ≤15 слів
- «uses large language models (LLMs) to transform entire taxonomies» (Abstract, p. 1)
- «human-curated taxonomies lead to more easily separable clusters in embedding space» (Abstract, p. 1)
- «prompt the LLM to process the entire taxonomy at once» (§2.2, p. 3)
- «without modifying the original training data or requiring reannotation» (§2.3, p. 3)
- «typically assume that the underlying taxonomy is fixed and well-formed» (§5, p. 8)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, learned, 3, none, text⟩: R перекодовано 3 → 0. Текст описує класифікатор як двоенкодер + BCE + поріг 0.5 без жодного структурного доданка (§3.1, p. 4); структура впливає лише через склад міток після уточнення і (у Full Path) через текст шляху — це label-features, а не втрата. Якщо кодувальний прохід трактує «текст шляху в представленні мітки» як структурний вплив, найближче — R=1? ні: не індекс; залишаю R=0 з приміткою.
- G=learned із застереженням: вихідна таксономія задана (uses_given_taxonomy=true), уточнена — LLM; для T6 це єдиний у пакеті випадок осі «given → learned».
- «four commonly-used benchmarks» (§3, p. 3) vs три в таблицях — розбіжність тексту; індекс подає Amazon 584 / WOS 152 і не згадує Books.
- Індексний max_L_source каже «Amazon 584 labels (3 levels), WOS 152 (2 levels)» — підтверджено Table 1–2 (p. 3); L_unit — усі вузли.
- Single Node > Full Path майже скрізь (Table 4) — суперечить інтуїції «глибший контекст допомагає»; автори: «deeper hierarchical context may introduce redundancy or noise» (§4.2, p. 5).
- Обмеження авторів (p. 9): лише Anthropic Claude, фіксовані промпти, без людської оцінки правок, лише енкодерні класифікатори.
- Код/дані: посилання на репозиторій у тексті не знайдено → code_available=false.
- Зв'язки: Paletto 2024 (метрики когерентності таксономій), HGCLR/HiTIN-подібні contrastive HTC (§5, p. 8) як «фіксована таксономія»; для огляду — пара до chen2025hmg (§3.4: нові теми поза таксономією) і до §8.6.
