# ted2026tenderselectronicdaily — Tenders Electronic Daily (TED): багатомовний корпус оголошень ЄС із CPV-кодами; сторінка SIMAP/CPV та CSV-набір

**Бібл.:** Publications Office of the European Union. Tenders Electronic Daily (TED) — Supplement to the Official Journal of the European Union; TED CPV reference page and TED CSV open dataset. Online resource, accessed 2026-09-07. https://ted.europa.eu/ ; CPV page https://ted.europa.eu/en/simap/cpv ; CSV subset on data.europa.eu («Tenders Electronic Daily (TED) (csv subset)») · статус: verified (publisher-page: ted.europa.eu HTTP 200, title «TED - EU Tenders, the Supplement to the Official Journal»; SIMAP zip завантажено — facts:r2-applied-cpv).
**Повний текст:** недоступний у lit/text (онлайн-ресурс); картка з індексу (abstract, description_uk, notes/_corrections) та facts:r2-applied-cpv (факти «TED/SIMAP CPV page…», «CPV 2008 main vocabulary…», «Commission Regulation (EC) No 213/2008…», «Kayte & Schneider-Kamp 2019…»); обсяги корпусів — з індексних записів ahmia2018tedcorpora, potin2023foppa, kayte2019tender (адреси вказано).

## 1. Проблема, яку розв'язує (роль у огляді)
TED — офіційне джерело оголошень про закупівлі ЄС понад пороги; кожне оголошення має головний CPV-код і необов'язкові додаткові, публікується всіма офіційними мовами ЄС; масове вивантаження XML і CSV-підмножина роблять його **стандартним багатомовним розміченим корпусом для CPV-класифікації** (index: abstract). Для огляду — основний корпус осі «модальність/мова» (текст ↔ 24 мови однієї таксономії) і європейський аналог Prozorro (index: description_uk).

## 2. Опис ресурсу
- **Розмітка:** головний CPV-код + додаткові коди на кожне оголошення (index: abstract); мітки — CPV 2008 (9454 коди основного словника; див. minekonomrozvytku2015dk021 для ДК-варіанта 9458).
- **Мови:** сторінка SIMAP/CPV — 24 мовні версії CPV (index notes); у XML cpv_2008.xml — TEXT-елементи 23 мовами на код (facts:r2-applied-cpv «TED/SIMAP CPV page…»; файл датовано 2008-08-14). Розбіжність 24 vs 23 зафіксовано (§8).
- **Довідкові файли CPV на SIMAP** (перевірено 2026-09-07): XML https://ted.europa.eu/documents/d/ted/cpv_2008_xml (zip 2 501 504 Б: cpv_2008.xml — 9454 коди; code_cpv_suppl_2008.xml — додатковий словник), ODS …/cpv_2008_ods, XLS …/cpv_2008_xls, guide …/cpv_2008_guide_en, explanatory notes …/cpv_2008_explanatory_notes_en; речення сторінки: «The CPV, adopted by Regulation (EC) No. 213/2008 is in use since 17/09/2008»; **кількість кодів на сторінці не подано** (facts:r2-applied-cpv; index _corrections). XML — авторитетний machine-readable основний словник, з яким звірено ДК 021:2015 (9458 = 9454 + 4).
- **Нормативна база:** Reg. (EC) 2195/2002 (OJ L 340, 16.12.2002, pp. 1–562; чинний) і Commission Reg. (EC) 213/2008 (OJ L 74, 15.3.2008, pp. 1–375; застосовується з 2008-09-15; TED каже «in use since 17/09/2008»; коригенди OJ L 198/74 (2008), L 256/34, L 322/50 (2010)) (facts:r2-applied-cpv, два факти про регламенти).
- **Обсяг потоку (вторинне, Ahmia et al. 2018, Sec. 1):** ≈1700 оголошень п'ять разів на тиждень; ≈460 000 оголошень про контракти на рік (index notes ted key: «Volume figures … are from Ahmia et al. 2018, Sec. 1»).
- **Похідні корпуси з TED:** fd-TED — «roughly 3 million notices aligned across 24 languages» для класифікації + par-TED (паралельний текст) із Python-API (index: ahmia2018tedcorpora, abstract; LREC 2018, DOI 10.63317/53r8rnqbanag, ретро-реєстрація ELRA 2026-05-05 — facts:r2-normative-metrics); FOPPA — 1 380 965 французьких лотів award-notices 2010–2020 (index: potin2023foppa, abstract; чи несуть лоти CPV — «follows from the TED data model, not from this abstract» — index notes); Kayte & Schneider-Kamp 2019 — TED XML із SIMAP → CSV, «approx. 40,000 texts for each year from 2015 to 2019» (Sect. 4, p. 142), кількість класів CPV не вказана, 95 % — training accuracy (facts:r2-applied-cpv «Kayte & Schneider-Kamp 2019…»).
- **CSV-набір data.europa.eu:** сторінка — JS-оболонка для curl; заголовок підтверджено лише через пошукову видачу (index notes) — структуру/обсяг не верифіковано.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | не метод (джерело даних / довідник номенклатури) |
Для методів на TED: G=given-taxonomy (CPV 2008), M=text, багатомовність (24 мови однієї таксономії — «cross-lingual, in-domain»; у рубриці M ближче до text із поміткою multilingual), головний код — single-label, з додатковими — multi-label.

## 4. Датасети й масштаб (T10)
| Колекція | L | N | Глибина | Частка рідкісних | Мови | Джерело |
|---|---|---|---|---|---|---|
| TED потік (оголошення) | 9454 (CPV 2008; L_unit: all-nodes) | ≈460 000 / рік (Ahmia 2018, Sec. 1 — вторинне) | 5 рівнів / дерево 7 | не надруковано | 24 | index notes (ted); facts:r2-applied-cpv (L) |
| fd-TED (Ahmia et al. 2018) | 9454 (CPV) | ≈3 000 000 оголошень, вирівняних 24 мовами | 5 / 7 | — | 24 | index: ahmia2018tedcorpora abstract |
| FOPPA (Potin et al. 2023), FR award-notices 2010–2020 | (CPV — за моделлю TED, не з анотації) | 1 380 965 лотів | — | — | fr | index: potin2023foppa abstract/notes |
| Kayte & Schneider-Kamp 2019 (TED via SIMAP) | не вказано | ≈40 000 текстів/рік, 2015–2019 | — | — | — | facts:r2-applied-cpv (Sect. 4, p. 142) |
**max_L:** null у індексі (сам ресурс не друкує L); простір міток — 9454 CPV 2008 (facts:r2-applied-cpv, підрахунок у cpv_2008.xml і CELLAR-тексті акта) → у сайдкарі label_space=9454, max_L=null.

## 5. Метрики та ключові числа
Не застосовно (джерело даних). Ключові числа: 9454 кодів × 23 мови у XML; ≈460 000 оголошень/рік; fd-TED ≈3 млн; FOPPA 1 380 965; CPV у вжитку з 17/09/2008.

## 6. Що бере огляд
- §10 (мультимодальність/мова) / **T10**: єдиний корпус, де одна таксономія (CPV) розмічає тексти 24 мовами — природний полігон cross-lingual переносу для прикладної інстанції (uk ↔ CPV через ДК 021); стовпці: L=9454, N≈3 млн (fd-TED), depth 7, tail_share — не надруковано.
- §11 / **T11**: SIMAP XML як еталон machine-readable CPV 2008 (9454), базис звіряння з ДК 021:2015 (9458) — рядок T11 «CPV 2008 ↔ ДК 021:2015».
- §1 / §11: CPV-класифікаційні роботи на TED (Kayte 2019 — без числа класів, training accuracy) та на національних порталах (Siciliani 2023 IT, Navas-Loro 2022 ES — 45 розділів; Moiraghi 2024 IT — повна таксономія 9454) — контекст, у якому україномовний Prozorro-корпус не досліджено.
- **T13**: 9454 = основний словник CPV 2008 (підтверджено двома незалежними підрахунками: SIMAP XML і CELLAR-текст Annex I — facts:r2-applied-cpv).

## 7. Цитати ≤15 слів
- «The CPV, adopted by Regulation (EC) No. 213/2008 is in use since 17/09/2008» (SIMAP CPV page; facts:r2-applied-cpv)
- «roughly 3 million notices aligned across 24 languages» (index: ahmia2018tedcorpora, abstract — переказ, не пряма цитата з PDF)
- «approx. 40,000 texts for each year from 2015 to 2019» (Kayte & Schneider-Kamp 2019, Sect. 4, p. 142; facts:r2-applied-cpv)

## 8. Розбіжності, застереження, зв'язки
- 24 мовні версії CPV на сторінці SIMAP (index notes) vs 23 TEXT-елементи на код у cpv_2008.xml від 2008-08-14 (facts) — файл старіший за розширення мовного режиму; не згладжую, фіксую.
- Обсяги потоку (1700 × 5/тиждень; 460 000/рік) — з Ahmia 2018, Sec. 1, а не з TED; TED власних лічильників на прочитаних сторінках не дає.
- CSV-підмножина data.europa.eu — не верифіковано (JS-оболонка); структура полів (чи є головний/додаткові CPV у CSV) не перевірена.
- FOPPA: наявність CPV у лотах випливає з моделі даних TED, не з анотації (index notes potin2023foppa) — перевірити схему перед цитуванням як CPV-розміченого корпусу.
- Kayte 2019: число класів не вказано; 95 % — training accuracy без held-out (facts) — у T13/T12 як приклад ненадійного протоколу.
- Старий URL simap.ted.europa.eu → 301 на ted.europa.eu/en/simap/cpv (index notes).
- Пов'язані: eu2002cpvregulation, eu2008cpvregulation, minekonomrozvytku2015dk021, prozorro2026openprocurementapi, ahmia2018tedcorpora, potin2023foppa, kayte2019tender, siciliani2023cpv, navasloro2022spanish, moiraghi2024zeroshot.
