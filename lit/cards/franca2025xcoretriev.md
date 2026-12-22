# franca2025xcoretriev — xCoRetriev: двоетапний конвеєр «retrieve-and-fuse» з динамічним нарізанням простору міток, tail-favouring злиттям sparse+dense і RAG-згенерованими описами міток

**Бібл.:** França C., Rabbi G., Salles T., Cunha W., Rocha L., Gonçalves M. A. Optimizing Tail-Head Trade-off for Extreme Multi-Label Text Classification (XMTC) with RAG-Labels and a Dynamic Two-Stage Retrieval and Fusion Pipeline. SIGIR 2025, pp. 1392–1401. DOI: 10.1145/3726302.3730052 · статус: verified (Crossref, level strong)
**Повний текст:** недоступний (ACM DL, препринту під цією назвою немає; lit/text/franca2025xcoretriev.txt відсутній). Картка — ЛИШЕ з індексу (анотація за Semantic Scholar через DOI, description_uk, notes) і facts:r2-sweep-2024-2026 (тотожність авторського колективу з franca2025rankfusion). Усі кодування — inferred, низька впевненість; числа — без адрес у статті.

## 1. Проблема, яку розв'язує
Компроміс голова/хвіст у XMTC, розкладений на три виміри (за анотацією): обсяг (volume) простору міток, скошеність (skewness) розподілу частот і якість (quality) текстів міток. Суміжний технічний звіт того ж колективу (franca2025rankfusion) показує, що компонент злиття рангів сам по собі не ізолює приріст від злиття і не розбиває простір міток структурно — xCoRetriev додає до нього нарізання і RAG-мітки.

## 2. Метод (за анотацією)
Двоетапний конвеєр: (1) retrieval — sparse (BM25-подібний) і dense (донавчений енкодер) ретривери над простором міток, який «dynamically slices the label space (volume)»; (2) fusion — злиття ранжувань, що «favouring tail labels (skewness)»; додатково простір міток збагачується «retrieval-augmented-generated 'RAG-labels' (quality)» — описами міток, згенерованими LLM з підтягнутим контекстом. Заявлено: на чотирьох бенчмарках із «hundreds of thousands of labels» метод «among the most efficient» і дає «up to 48% on propensity-scored metrics» (анотація, індекс; без адреси таблиці). Механізм «динамічного нарізання» в анотації не описано: у компаньйоні rankfusion (§4, p. 3) простір кандидатів нарізається за ЧАСТОТОЮ (64 tail + 64 head на ретривер) — імовірно, xCoRetriev робить це адаптивно. Гібридизація: sparse-ретривер + dense-ретривер (embedding) + LLM-генерація описів міток (RAG) + злиття рангів.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint (умовно) | none | 1 | reweighting (+ label-features) | text | inferred (лише анотація) |
- **P=disjoint (умовно)** — «dynamically slices the label space»: нарізання = кожна мітка в одному зрізі; але якщо зрізи частотні (голова/хвіст, як у rankfusion), це стратифікація за частотою, а не кластеризація за подібністю — тоді для T9 це не «схема розбиття» у сенсі Parabel/Bonsai. Підказка індексу P=disjoint «provisionally» (notes) — залишаю з тим самим застереженням.
- **G=none** — жодної таксономії чи навченого дерева в анотації; EUR-Lex/Amazon/Wiki-мітки плоскі.
- **R=1** — зрізи, за анотацією, лише формують пул кандидатів для ретриверів/злиття (індексна роль); втрати структурно сліпі (припущення за компаньйоном rankfusion: NT-Xent для dense-енкодера).
- **W=reweighting** — злиття «favouring tail labels» = зважування рангів на користь хвоста за частотою; вторинно **label-features/augmentation** — RAG-labels (LLM-згенеровані описи міток, підвищують якість подання рідкісних міток). Propensity — лише у метриках (PSP).
- **M=text** — XMTC-бенчмарки.

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| чотири бенчмарки XMTC, «hundreds of thousands of labels» | не вказано | не вказано | анотація (індекс) |
**max_L:** null (не надруковано в доступних джерелах). Кандидат для звірки: у компаньйоні franca2025rankfusion (Table 1, p. 3) ті самі 4 колекції — Eurlex-4k, Wiki10-31k, Amazon-670k (L=670 091), AmazonCat-13k; збіг набору колекцій НЕ підтверджено текстом xCoRetriev.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Приріст на propensity-scored метриках (PSP@k / PSnDCG@k — не уточнено) | «up to 48%» | не вказано | анотація (індекс); без таблиці |
| Ефективність | «among the most efficient methods» | — | анотація (індекс) |
Голова/хвіст окремо, час, пам'ять — недоступні. Для T13: 48 % — відносний приріст невідомо від якого бейзлайну.

## 6. Що бере огляд
- §9 (хвіст): SIGIR-2025 представник лінії «хвіст через злиття sparse+dense + LLM-описи міток»; механізми — частота (tail-favouring fusion) і текст міток (RAG-labels), НЕ структурна відстань таксономії → підтримує тезу §9. Порівняти з zhang2023longtailed (описи міток генерує SVM, а не LLM).
- §7.7 (генеративні/LLM): RAG-labels — LLM у ролі генератора ознак міток, а не класифікатора; §7.6 — dense-ретривер над мітками.
- §8.3: «динамічне нарізання простору міток» — розбиття без дерева; у T9 подавати з приміткою «частотне/динамічне, механізм невідомий» або не включати до T9 до отримання повного тексту.
- T6: ⟨disjoint?, none, 1, reweighting, text⟩, hybrid=true (sparse + dense + LLM-RAG + fusion), partition_pipeline=умовно true; max L=null.
- T12: propensity-scored метрики як головний критерій (48 %) — приклад, коли заголовний приріст залежить від PSP.

## 7. Цитати ≤15 слів
- «dynamically slices the label space (volume)» (анотація, індекс)
- «fuses sparse and dense retrievers while favouring tail labels (skewness)» (анотація, індекс)
- «retrieval-augmented-generated 'RAG-labels' (quality)» (анотація, індекс)
- «gains up to 48% on propensity-scored metrics» (анотація, індекс)

## 8. Розбіжності, застереження, зв'язки
- Повний текст не читано: усі кодування — з анотації; перед включенням у T9 (схеми розбиття) потрібен текст (диз'юнктність, критерій нарізання, вартість).
- facts:r2-sweep-2024-2026: той самий список 6 авторів у тому ж порядку на сторінці прийнятих робіт SIGIR 2025; індекс приписав venue SIGIR 2025 і препринту rankfusion — за прочитаним текстом rankfusion (шаблонні заповнювачі, без RAG-labels і нарізання) це радше супровідний технічний звіт; SIGIR-статтею є саме xCoRetriev.
- Індексна підказка W=reweighting збережена; RAG-labels дають другу, не менш важливу категорію (label-features) — зафіксовано в coding_justification.
- Абстракт — із Semantic Scholar (notes), не з ACM-сторінки; формулювання «up to 48%» — вторинне.
- Код: невідомо (у rankfusion заявлено відкриття коду без URL).
- Зв'язки: franca2025rankfusion (компонент злиття, ті самі 4 колекції), zhang2023longtailed (згенеровані описи міток для хвоста), roy/ortego LLM-XMC (генерація ознак міток).
