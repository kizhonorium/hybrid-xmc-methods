# chen2025hmg — Hierarchical Multi-Label Generation з імовірнісним обмеженням за рівнями (PLC): seq2seq-Transformer генерує мітки рівень за рівнем заданої таксономії MAG через порівневі маски словника

**Бібл.:** Chen L., Wang W., Wu W., Zhong H. Hierarchical Multi-Label Generation with Probabilistic Level-Constraint. arXiv: 2505.03775v1 (PatSnap), 2025 · статус: verified (arXiv API); можлива camera-ready версія під іншою назвою на NLPCC 2025 — не підтверджено (див. §8)
**Повний текст:** прочитано повністю (анотація, §1–8, Табл. 1–6, Fig. 1–5; сторінки за arXiv v1)

## 1. Проблема, яку розв'язує
Ієрархічна XMC у доменній таксономії (MAG) із «substantial number of labels» (Abstract, p. 1). Три вади попередників (§1, p. 1): кластерні/багатофазні класифікатори ігнорують цілісну структуру системи міток; «partitioning the label space into distinct subsets may introduce biases»; жорсткі шляхові обмеження (path following, HECTOR) дають «bias and error propagation» — до того ж у самій таксономії MAG «there are many errors in the path» (§3.1, p. 3; Fig. 2). Генеративні методи (XLGen, GROOV) не контролюють вихід: «unable to properly control the output of the generative model» (Abstract). LLM (власна 70B доменна модель) для HMG непридатні — виходи поза таксономією, «uncontrollable generation results» (§4, p. 3–4).

## 2. Метод
Задача переформульована як Hierarchical Multi-Label Generation: p(Y|X)=∏_i P(l_i | l_<i, X) (eq. 1, §3, p. 2); енкодер-декодер Transformer на базі THUMT, 768-d (§5.3, p. 4). BPE над текстами міток скорочує словник декодера «from approximately 700K to a manageable number below 30K»; beam search — час залежить від ширини beam і довжини міток, а не від L (§3.1, p. 3). **PLC (§3.2, p. 3):** для кожного з шести рівнів таксономії будується маска уваги над вихідним словником — маска рівня 0 обнуляє всі виміри, що не належать токенам міток рівня 0 (зберігаючи BOS/EOS), і так далі; при декодуванні виконується «a sequence of softmax computations using label token attention masks across different levels»; вектор імовірностей рахується один раз, накладні витрати незначні. Автори називають це «soft constraint», бо обмежується лише рівень токена, а не шлях батько→дитина. **§3.3:** мітки генеруються рівень за рівнем до EOS; мітки верхнього рівня подаються як контекст для наступного через невеликий адаптер у крос-увазі. **§3.4:** строгий фільтр «реальних міток» відкидає все поза L; мітки поза таксономією трактуються як нові теми й розміщуються за подібністю вкладень до батьківського вузла та сусідніх рівнів. Гібридизації за рубрикою немає: один seq2seq-Transformer; задана таксономія входить лише через порівневі маски й порядок генерації — без кластерів, дерева чи індексу («without relying on preliminary operations like clustering», Abstract).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | text | stated (P, G, M) / inferred (R, W) |
- **P=none** — простір міток не розбивається; явна відмова від кластеризації (Abstract; §1, p. 1); кандидати обмежуються лише рівнем через маску словника.
- **G=given-taxonomy** — рівні й перелік міток беруться із заданої таксономії MAG (шість рівнів, §3.2, p. 3; MAG-CS, §5.1, p. 4).
- **R=2** — структура вбудована в декодування як жорстке обмеження: порівневі маски забороняють токени інших рівнів (level-constrained decoding, за кодексом R=2), хоч автори звуть це «soft», бо не нав'язують шлях батько→дитина (§3.2, p. 3; §6.6, p. 7). Вторинно R=4: мітки верхнього рівня генеруються першими і умовлюють нижчі (§3.3, p. 3) — вихід є рівневою послідовністю, але не шляхом.
- **W=none** — жодного механізму хвоста; macro-метрики лише звітуються (Table 1, p. 5).
- **M=text** — анотації статей і патентів MAG (§5.1, p. 4; Table 2, p. 5).

## 4. Датасети й масштаб
| Колекція | L | N train / dev / test | Джерело |
|---|---|---|---|
| MAG-CS (той самий, що в Ostapuk et al. 2024; 105 CS-конференцій, 1990–2020) | не надруковано (оцінка по рівнях L=2…5) | не надруковано | §5, §5.1, p. 4 |
| MAG-Paper (випадкова підвибірка MAG) | не надруковано; 16.90M входжень міток у train, 8.54 мітки/док | 1.97M / 5 000 / 5 000 | Table 2, p. 5 |
| MAG-Patent | не надруковано; 22.98M входжень, 6.15 мітки/док | 3.73M / 5 000 / 5 000 | Table 2, p. 5 |
| MAG-Mixed (статті + патенти) | — | — | §6.1, p. 5–6 |
**max_L:** ≈700 000 (наближено: «the layers 2–5 contain almost 700 thousand labels», §6, p. 5; «approximately 700K» суб-словних міток до BPE, §3.1, p. 3; рівні 0–1 — «approximately 200»; L_unit: all-nodes рівнів 2–5 MAG). Точного числа унікальних міток жодна таблиця не містить; «Labels 16.90M/22.98M» у Table 2 — це входження, а не унікальні мітки.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / µF1 / MF1 на L=5: OURS (HECTOR 0.8946 / 0.7848 / 0.6516; AttentionXML 0.8612 / 0.7530 / 0.5096; XR-Transformer 0.8213 / 0.7397 / 0.5621) | 0.9125 / 0.8305 / 0.6707 | MAG-CS | Table 1, p. 5 |
| P@1 / µF1 на L=2: OURS (HECTOR 0.8917 / 0.7416; AttentionXML 0.8665 / 0.7522) | 0.9021 / 0.7622 | MAG-CS | Table 1, p. 5 |
| N@5 на L=5: OURS (HECTOR 0.9370) | 0.9557 | MAG-CS | Table 1, p. 5 |
| Micro-F1 (%) рівні 0–1: Ours / SGM / SGM+PLC / BERT / BERT+PLC | 79.48 / 66.14 / 68.37 / 75.03 / 78.11 | MAG-Mixed | Table 3, p. 6 |
| Micro-F1 (%) рівні 0–5: Ours / SGM / SGM+PLC | 76.10 / 61.25 / 63.43 | MAG-Mixed | Table 3, p. 6 |
| Середня кількість згенерованих міток Lv0/Lv1/Lv2, Paper: MAG (істина) / HECTOR / Ours | 0.80/1.59/3.64 · 2.10/3.33/5.01 · 0.98/1.86/4.03 | MAG-Paper | Table 4, p. 6 |
| F1 за навчальними рівнями: 0–1 / 2–5 / 0–5 | 71.80 / 59.10 / 64.03 | MAG-Patent | Table 5, p. 7 |
| Micro-F1 (%) рівень 0, середнє по 7 доменах: Ours / SGM / SGM+PLC | 65.66 / 50.43 / 52.99 | MAG-Paper | Table 6, p. 7 |
Головна метрика — micro-F1 (§5.2, p. 4); також P@k, N@k, macro-P/R/F1. Складність: вивід — beam search, «depends not on the size of the label set L» (§3.1, p. 3); формальних оцінок навчання/пам'яті немає.

## 6. Що бере огляд
- §7.7: генеративний аналог ієрархічно-обізнаних обмежень — таксономія входить не як кластер-префікс (XLGen) і не як шлях (HECTOR), а як порівнева маска словника + порядок генерації «зверху вниз»; контроль кількості/рівня/довжини виходу (Table 4) як окрема вимога практики.
- §8.2 / §8.4: «hard way or soft way» (§6.6, p. 7; Fig. 5) — емпіричний аргумент проти шляхових обмежень при помилковій таксономії: PLC vs PATH на MAG-Paper; підтверджує §8.1 «роль структури = обмеження декодування, а не втрата».
- §6 / T6: ⟨none, given-taxonomy, 2, none, text⟩; hybrid=false; uses_given_taxonomy=true; max L ≈ 700K (наближено).
- T8: не втрата, а обмеження декодування — у T8 не входить; згадати в §8.4 як «constraint-not-loss» контрприклад.
- §11 / T10: MAG-CS (глибина 6 рівнів; спільний з HECTOR) — але L і частка рідкісних не надруковані.
- §12 / T12: micro-F1 як головна метрика для генерації (як у XLGen); P@k лише додатково; порівняння з класифікаторами через порогування (T13).
- §13: суперечливість «soft» (автори) vs «hard» (кодекс: маска = жорстка заборона токенів); генерація нових тем поза таксономією (§3.4) — місток до §8.6.

## 7. Цитати ≤15 слів
- «all relevant labels across levels for each document without relying on preliminary operations like clustering» (Abstract, p. 1)
- «partitioning the label space into distinct subsets may introduce biases» (§1, p. 1)
- «Using the path between labels is not a good way to predict the label» (§3.1, p. 3)
- «from approximately 700K to a manageable number below 30K» (§3.1, p. 3)
- «the layers 2–5 contain almost 700 thousand labels» (§6, p. 5)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 2, none, text⟩ підтверджена. Індекс вагався між R=2 (жорстка маска) і R=3 (м'який доданок): текст показує, що «probabilistic/soft» стосується відсутності шляхового обмеження, а сама маска рівня жорстко обнуляє чужі токени в softmax (§3.2, p. 3) — отже R=2 (level-constrained decoding), без жодного доданка втрат.
- max_L: індекс — null; текст дає лише «almost 700 thousand» (§6, p. 5) для рівнів 2–5 MAG — беру наближено 700 000 з позначкою; для T13 не зводити з HECTOR, де L не надруковано в анотації.
- Table 1 (MAG-CS) не містить N і L; чи це той самий зріз, що в HECTOR, стверджують автори (§5, p. 4) — перевірити за повним текстом HECTOR (недоступний).
- HECTOR у Table 4 (p. 6) над-генерує мітки (2.10 vs 0.80 на рівні 0) — єдине незалежне свідчення про поведінку HECTOR у наявних текстах.
- Table 3: «Rouge-2» 47,25 і m-R 72,33 з комою — друкарські дефекти; BERT без рівнів 0–5, бо «BERT lacks a decoder architecture» (§6, p. 5).
- Індекс: можливий збіг із «Control Extreme Multi-label Generation via Level-Guided Token Filtering» (NLPCC 2025, ті ж 4 автори) — назва інша, повний текст цієї версії не звірено; venue залишаю arXiv.
- Код: реалізація на THUMT (§5.3, p. 4), власного репозиторію не вказано → code_available=false.
- Зв'язки: XLGen (кластер-префікс, R=4), HECTOR (шляхи, R=4), GROOV/SGM (генерація без обмежень), AttentionXML/XR-Transformer/MATCH (кластерні класифікатори-бейзлайни).
