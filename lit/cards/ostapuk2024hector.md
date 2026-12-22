# ostapuk2024hector — HECTOR: ієрархічно-обізнане доповнення екстремального мульти-міткового тегування — Transformer передбачає шляхи «корінь→листок» у заданому дереві міток (Follow the Path)

**Бібл.:** Ostapuk N., Audiffren J., Dolamic L., Mermoud A., Cudré-Mauroux P. Follow the Path: Hierarchy-Aware Extreme Multi-Label Completion for Semantic Text Tagging. WWW 2024 (Proceedings of the ACM Web Conference 2024), pp. 2094–2105. DOI: 10.1145/3589334.3645558 · arXiv: немає · статус: verified (Crossref; DBLP conf/www/OstapukADMC24; OpenAlex W4396757547)
**Повний текст:** недоступний (lit/text/ostapuk2024hector.txt відсутній; PDF за ACM cookie-wall, arXiv-версії немає — index.notes). Картка складена з анотації індексу (index.json: abstract, description_uk, notes), факту facts:r2-add-missing (#5) і вторинного джерела — повного тексту chen2025hmg, де HECTOR є головним бейзлайном на тому самому наборі MAG-CS.

## 1. Проблема, яку розв'язує
Extreme multi-label **completion** для семантичного тегування: частина міток документа вже відома (зокрема лише грубі верхньорівневі), потрібно доповнити їх дрібнішими вузлами заданої таксономії; існуючі XML-completion методи трактують мітки як незалежні й не використовують послідовну структуру шляхів дерева (анотація за індексом; S2/OpenAlex-парафраз). Сценарій «label refinement» — коли спостерігаються лише coarse top-level labels (index.abstract).

## 2. Метод (за анотацією та вторинним джерелом)
HECTOR — Transformer, який замість незалежних міток декодує шлях від кореня до листка в заданому дереві міток, «exploiting the sequential structure of taxonomy paths» (index.abstract). За chen2025hmg: «HECTOR, a method for extreme multi-label classification that uses Transformer architecture to predict paths within a label hierarchy» (chen2025hmg §2, p. 2); критика — «may suffer from error propagation during path prediction» і залежність від ієрархічної структури (там само); «This method could not precisely control the output of the model, such as the level and the count of the model output label» (chen2025hmg §3.1, p. 3); шляхові («hard constraint») методи вимагають, щоб кожна наступна мітка була нащадком попередньої (chen2025hmg §6.6, p. 7). Деталі архітектури (енкодер, beam, спосіб факторизації по дереву, як обробляються DAG/кілька батьків) — невідомі без повного тексту. Гібридизація (умовно): нейронний Transformer-енкодер + задане дерево міток як структура декодування — інстанція «структура + нейронний енкодер» (index.description_uk).

## 3. Кодування ⟨P, G, R, W, M⟩ — попереднє (без повного тексту)
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | given-taxonomy | 4 | none | text | inferred (анотація + вторинне джерело) |
- **P=disjoint** — задане дерево міток розбиває простір за батьківськими вузлами; у дереві кожна мітка має один шлях (index hint). Якщо MAG насправді DAG із кількома батьками — стане overlapping; не перевірено.
- **G=given-taxonomy** — «in a given label tree» (index.abstract); MAG-таксономія (chen2025hmg §5, p. 4: «the same dataset as that in [Ostapuk et al., 2024]»).
- **R=4** — вивід сам є структурною сутністю: модель генерує шлях root→leaf (index.abstract; chen2025hmg §2, p. 2). Вторинно R=2: декодування, обмежене деревом (path-consistency: наступна мітка — нащадок попередньої, chen2025hmg §6.6, p. 7). Індекс позначив «R=4, arguably also R=1 — phase-2 arbitration» — R=1 (лише індекс швидкості) відкидаю: шлях є ціллю виводу, а не звуженням кандидатів.
- **W=none** — механізму хвоста в анотації немає; невідомо.
- **M=text** — семантичне тегування текстів (назва; MAG-статті/патенти за chen2025hmg).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| три реальні набори (за анотацією), серед них MAG-CS (105 CS-конференцій, 1990–2020) | не надруковано в анотації | не надруковано | index.abstract; chen2025hmg §5.1, p. 4 |
**max_L:** null (в анотації відсутнє; за вторинним джерелом рівні 2–5 повного MAG містять «almost 700 thousand labels», chen2025hmg §6, p. 5 — але це набір chen, не обов'язково зріз HECTOR).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Приріст над XML-completion бейзлайнами (заявка анотації) | «over 10 %» на кількох метриках, 3 набори | — | index.abstract; facts:r2-add-missing (#5), confidence medium |
| HECTOR (як бейзлайн): P@1 / µF1 / MF1 на L=5 (OURS chen: 0.9125 / 0.8305 / 0.6707; AttentionXML 0.8612 / 0.7530 / 0.5096) | 0.8946 / 0.7848 / 0.6516 | MAG-CS | chen2025hmg Table 1, p. 5 (вторинне джерело) |
| HECTOR: P@1 / µF1 на L=2 (OURS chen 0.9021 / 0.7622; AttentionXML 0.8665 / 0.7522) | 0.8917 / 0.7416 | MAG-CS | chen2025hmg Table 1, p. 5 |
| HECTOR: N@5 на L=5 (chen 0.9557) | 0.9370 | MAG-CS | chen2025hmg Table 1, p. 5 |
| HECTOR: середня кількість згенерованих міток Lv0/Lv1/Lv2 (істина MAG 0.80/1.59/3.64) | 2.10 / 3.33 / 5.01 | MAG-Paper | chen2025hmg Table 4, p. 6 |
Усі числа — з чужих експериментів (chen2025hmg перезапускав HECTOR); власні таблиці HECTOR не бачено. Складність — невідома.

## 6. Що бере огляд
- §7.7 / §8.3 (core): рідкісний випадок G=given у XMC-масштабі з нейронним енкодером, де задане дерево — ціль виводу (шляхи), а не індекс; пара до chen2025hmg (рівневі маски замість шляхів) і XLGen (навчені кластери як префікс). Теза для §8.1: три ролі однієї й тієї ж ідеї «структура у виході» — шлях (R=4, HECTOR), рівень-маска (R=2, chen), кластер-префікс (R=4, XLGen).
- §6 / T6: ⟨disjoint, given-taxonomy, 4, none, text⟩ — попередньо; hybrid=true (Transformer + задане дерево як трелліс декодування); uses_given_taxonomy=true; max L = null.
- §7.3: «дерева/гібриди» — дерево не навчається, а береться з таксономії; споріднена TAMLEC тієї ж групи (index.description_uk).
- §13: помилки в самій таксономії (MAG) роблять шляхове обмеження шкідливим — аргумент chen2025hmg (§3.1, p. 3; Fig. 2) і надгенерація міток HECTOR (Table 4) — відкрита проблема «структура як обмеження при недосконалій таксономії» (прямо релевантно CPV/ДК 021).
- §11 / T10: MAG-CS — глибина 6 рівнів за chen2025hmg (§3.2, p. 3); L/N/частка рідкісних — невідомі.
- §12: сценарій completion/refinement потребує метрик, що враховують уже відомі мітки — не стандартні P@k (T12, застереження).

## 7. Цитати ≤15 слів
- «uses Transformer architecture to predict paths within a label hierarchy» (chen2025hmg §2, p. 2 — про HECTOR)
- «may suffer from error propagation during path prediction» (chen2025hmg §2, p. 2 — про HECTOR)
- «could not precisely control the output of the model» (chen2025hmg §3.1, p. 3 — про HECTOR)
- «the same dataset as that in [Ostapuk et al., 2024]» (chen2025hmg §5, p. 4)
- Власних цитат HECTOR немає — повний текст недоступний.

## 8. Розбіжності, застереження, зв'язки
- Повний текст відсутній: усе кодування — inferred з анотації індексу та вторинного джерела; ПОТРІБНА перевірка за PDF (ACM) до фіналізації T6/T9: (i) дерево чи DAG (P disjoint/overlapping); (ii) чи є явна ієрархічна втрата (R=3) понад шляхове декодування; (iii) L, N, глибина трьох наборів; (iv) чи є код.
- Індекс: taxonomy hint R=4 «arguably also R=1» — арбітраж: R=4 головне, R=2 вторинне, R=1 ні.
- Розбіжність claim vs незалежний перезапуск: анотація заявляє >10 % над XML-completion бейзлайнами (facts:r2-add-missing #5, confidence medium); у chen2025hmg (Table 1, p. 5) HECTOR лише на 0.3–3.3 п.п. кращий за AttentionXML за P@1 і навіть гірший за µF1 на L=2 (0.7416 vs 0.7522) — інша задача (класифікація, не completion), інші бейзлайни; не зводити (T13).
- MAG-CS у chen2025hmg — «той самий набір», але без L/N; чи тотожний зріз — непідтверджено.
- Зв'язки: chen2025hmg (пряма критика й бейзлайн), TAMLEC (та сама група, index), XLGen, C-HMCNN/HMCN (класифікаційні шляхові обмеження).
- Код: невідомо (null).
