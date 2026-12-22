# jiang2024xmred — XMRED: дизамбігуація сутностей як extreme multi-label ranking — багатомасштабне дерево кластерів сутностей + лінійні ретривери над деревом + глибокий cross-encoder re-ranker

**Бібл.:** Jiang J.-Y., Chang W.-C., Zhang J., Hsieh C.-J., Yu H.-F. Entity Disambiguation with Extreme Multi-label Ranking. The Web Conference (WWW) 2024, Oral. OpenReview BZeQmMsYLg (venueid ACM.org/TheWebConf/2024/Conference, venue «TheWebConf24 Oral»); ACM DOI не встановлено; arXiv-препринту немає · статус: verified (publisher page / OpenReview API; facts:r2-sweep-2024-2026)
**Повний текст:** недоступний (lit/text/jiang2024xmred.txt відсутній; PDF лише на OpenReview, не завантажено; dl.acm.org 403). Картка — ЛИШЕ з індексу (анотація OpenReview, description_uk, notes) і facts:r2-sweep-2024-2026. Кодування — inferred; числа — з анотації, без адрес таблиць.

## 1. Проблема, яку розв'язує
Дизамбігуація сутностей (entity disambiguation, ED): зіставити неоднозначну поверхневу згадку в тексті з сутністю бази знань (мільйони кандидатів) — включно з zero-shot сутностями, для яких немає навчальних згадок. Двоенкодерні ретривери дають високий recall лише при дорогих енкодерах; cross-encoder точний, але не масштабується на весь KB. Автори (команда PECOS/XR-Transformer, Amazon) зводять етап відбору кандидатів до задачі XMR: сутності = мітки.

## 2. Метод (за анотацією)
(1) «An efficient zero-shot entity retriever with auxiliary data is first pre-trained to recall relevant entities based on linear models» — тобто ретривер PECOS/XR-Linear-типу; (2) «Entities are first clustered at different scales to form a label tree, thereby learning multi-scale entity retrievers over the label tree with high recall» — ієрархічна кластеризація простору сутностей (навчене дерево міток) і лінійні ранжувальники на кожному рівні; (3) «XMRED applies deep cross-encoder as a re-ranker to achieve high precision based on high-quality candidates». Результати: AIDA-CoNLL і п'ять zero-shot тестових наборів — «98% and over 95% recall scores for in-domain and zero-shot datasets with top-10 retrieved entities» (анотація, індекс). Гібридизація (явна, за рубрикою): дерево міток (побудоване кластеризацією) + лінійні ретривери + глибокий нейронний cross-encoder.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| disjoint | learned | 2 | augmentation (умовно) | text | inferred (анотація) |
- **P=disjoint** — «clustered at different scales to form a label tree»: ієрархічна кластеризація сутностей у дерево (PECOS-стиль, XR-Linear) → кожна сутність у одному кластері на кожному рівні. Підказка індексу P=learned-index — переглянуто: за рубрикою навчене дерево кластерів = disjoint (Parabel/Bonsai/XR-Linear), а learned-index зарезервовано для ELIAS/Slice-HNSW/ASTRA-подібних індексів; без тексту — низька впевненість (якщо дерево використано лише як ANN-шортлист, learned-index ближче).
- **G=learned** — дерево будується кластеризацією сутностей, а не з онтології KB (Wikipedia-категорії не згадуються).
- **R=2** — «multi-scale entity retrievers over the label tree»: ранжувальники навчаються порівнево над деревом (top-down/XR-Linear-факторизація) — жорстке структурне обмеження; підказка індексу R=2 збігається. Cross-encoder на етапі re-ranking структури не використовує.
- **W=augmentation (умовно)** — єдина згадка механізму для рідкісних/zero-shot сутностей — «zero-shot entity retriever with auxiliary data» (допоміжні дані для попереднього навчання); найближче — augmentation; альтернатива — none. Частотного зважування, propensity, ознак міток у анотації немає.
- **M=text** — текстові згадки й описи сутностей.

## 4. Датасети й масштаб
| Колекція | L (сутності KB) | N | Джерело |
|---|---|---|---|
| AIDA-CoNLL (in-domain) | не вказано (KB — Wikipedia-масштаб) | не вказано | анотація (індекс) |
| п'ять zero-shot тестових наборів (назви не наведено) | не вказано | не вказано | анотація (індекс) |
**max_L:** null (не надруковано в доступних джерелах). Для ED L = розмір KB (мільйони сутностей) — потребує тексту.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Recall@10 (in-domain) | 98 % | AIDA-CoNLL | анотація (індекс) |
| Recall@10 (zero-shot) | > 95 % | 5 zero-shot наборів | анотація (індекс) |
Точність після re-ranking, час, пам'ять — недоступні.

## 6. Що бере огляд
- §7.3 (дерева/гібриди) / §7.2: перенесення конвеєра PECOS (дерево кластерів + лінійні ранжувальники) у ED з нейронним cross-encoder-реранкером — приклад гібриду «дерево + лінійні моделі + глибокий енкодер» (2024, Oral WWW).
- §8.3 / §8.5 / T9: навчене багатомасштабне дерево над сутностями; параметри (k, глибина, баланс, диз'юнктність, вартість) — недоступні без тексту; у T9 — лише як «PECOS-style, деталі н/д».
- §3.4 / §12: recall@10 як метрика етапу відбору кандидатів (98 % / >95 %).
- §9: хвіст = zero-shot сутності; механізм — допоміжні дані для попереднього навчання ретривера, не структурна відстань і не частота → узгоджується з тезою §9, але як периферійний (ED, не XMTC) приклад.
- T6: ⟨disjoint?, learned, 2, augmentation?, text⟩; hybrid=true; partition_pipeline=true; multilabel=false (одна сутність на згадку, задача зведена до ранжування); max L=null.

## 7. Цитати ≤15 слів
- «the retrieval process can be considered as an extreme multi-label ranking (XMR) task» (анотація, індекс)
- «Entities are first clustered at different scales to form a label tree» (анотація, індекс)
- «98% and over 95% recall scores for in-domain and zero-shot datasets» (анотація, індекс)

## 8. Розбіжності, застереження, зв'язки
- Повний текст не читано; P (disjoint vs learned-index) і W (augmentation vs none) — низька впевненість; R=2 спирається на формулювання «multi-scale … retrievers over the label tree».
- Індекс: P=learned-index, G=learned, R=2 — розбіжність лише по P (обґрунтування вище); description_uk каже «R≈2».
- Бібліографія: ACM DOI не встановлено (dl.acm.org блокує, за правилами не форсується); знайдено лише через OpenReview API (facts:r2-sweep-2024-2026); _status в індексі «agent-only».
- multilabel=false: ED — одна правильна сутність на згадку; XMR тут — ранжування великого простору міток, не мультимітковість.
- Зв'язки: PECOS/XR-Linear (Yu, Chang, Zhang — ті самі автори), XR-Transformer, BLINK-подібні bi-/cross-encoder ED-конвеєри (як бейзлайни, імовірно), yadav2024emmett (zero-shot мітки через індекс сусідів — інший механізм).
