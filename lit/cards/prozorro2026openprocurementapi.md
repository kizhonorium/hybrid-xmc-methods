# prozorro2026openprocurementapi — Prozorro: відкриті дані закупівель через OpenProcurement API 2.5 (public.api.openprocurement.org / public-api.prozorro.gov.ua)

**Бібл.:** ДП «Прозорро»; OpenProcurement. Prozorro public procurement open data: OpenProcurement API 2.5 (public.api.openprocurement.org) and API documentation. Online resource, accessed 2026-09-07. https://public.api.openprocurement.org/api/2.5/tenders ; docs: https://prozorro-api-docs.readthedocs.io/en/latest/ · статус: verified (publisher-page; live GET HTTP 200, header «server: Prozorro», 2026-09-07 — facts:r2-applied-cpv).
**Повний текст:** недоступний у lit/text (онлайн-API/документація); картка побудована з індексу (abstract, description_uk, notes/_corrections) та facts:r2-applied-cpv (два факти про API) і facts:r2-ukrainian-deep (три факти про практику й літературу). Числа лише з адресами facts/index.

## 1. Проблема, яку розв'язує (роль у огляді)
Єдине відкрите джерело **україномовного корпусу закупівель із заданою ієрархією міток ДК 021:2015**: кожен тендер із 2015 р. віддається як JSON, кожна позиція (item) має обов'язкове поле класифікації (index: abstract/description_uk). Для T10 — корпус прикладної інстанції дисертації (текст предмета закупівлі → код ДК 021); для §1 — прогалина: у літературі 2020–2026 не знайдено рецензованої роботи, що використала б Prozorro для XMC-класифікації (index notes; facts:r2-ukrainian-deep «No Ukrainian peer-reviewed publication on automatic assignment of ДК 021:2015 / CPV codes … was found in Crossref, DOAJ, or journal-level searches» — 30 Crossref і 47 DOAJ хітів за «Prozorro», жоден не про класифікацію).

## 2. Опис ресурсу (модель даних)
- **Список:** `GET /api/2.5/tenders?limit=…` → `{data:[{dateModified,id}], next_page:{offset,path,uri}}`, курсор — числовий offset (напр. `1424685600.75601.1.42dbe9e1…`); перший тендер стрічки — UA-2015-02-16-000001 (dateModified 2015-02-23) (facts:r2-applied-cpv «Prozorro public API 2.5…»; index _corrections).
- **Тендер:** `GET /api/2.5/tenders/{id}` → `data.items[]`; поля item: `id, description, classification, additionalClassifications, unit, quantity, deliveryDate, deliveryAddress, deliveryLocation, relatedLot` (+ `category` на сучасних тендерах); **`classification = {scheme, id, description}`** (документація допускає й `uri`); `additionalClassifications[]` — ті самі три поля (facts:r2-applied-cpv; docs https://prozorro-api-docs.readthedocs.io/en/latest/standard/item.html).
- **Правило документації:** «It is mandatory for classification.scheme to be CPV or ДК021. The classification.id should be valid CPV or ДК021 code.» (docs Item; facts:r2-applied-cpv). Також: щонайменше одна додаткова класифікація зі схемою ДКПП (для ранніх тендерів) та INN для позицій 336* (facts, evidence).
- **Значення scheme у часі:** «CPV» на всіх тендерах до 2017-05-19 (2015–2016 — з additionalClassifications ДКПП, напр. UA-2015-02-16-000001: `{"scheme":"CPV","id":"14410000-8","description":"Сіль кам'яна "}` + ДКПП 08.93.1; початок 2017 — scheme «NONE»); перший «ДК021» — UA-2017-05-22-002056-b; обидва значення співіснують до ≈2017-06-02; від ≈2017-06-06 і в усіх квартальних вибірках 2018–2021 та у вибірці 2026 — лише «ДК021» (напр. UA-2026-07-21-011712-a: `{"scheme":"ДК021","id":"34223100-7","description":"Напівпричепи"}`); **самі коди — завжди 8 цифр + дефіс + контрольна, тобто ДК 021:2015/CPV, упродовж усього періоду** (facts:r2-applied-cpv «The value of items[].classification.scheme … switched…», confidence medium — вибіркове, не суцільне). 10 найновіших тендерів на 2026-09-07: 20 позицій, усі scheme «ДК021», усі id по 10 символів (facts).
- **Практика присвоєння коду (ручна):** три способи — вебпошук «назва + ДК 021», KSE CPVtool (cpvtool.kse.ua), пошук у завантаженому класифікаторі (Prozorro infobox, Лілія Кулик, 10.04.2020; facts:r2-ukrainian-deep). Водночас OECD 2025 (p. 205, Box 5.23 не деталізує) і Open Contracting Partnership (липень 2026) стверджують, що Prozorro «uses a ML solution to predict the correct Common Procurement Vocabulary (CPV) code» (facts:r2-applied-cpv «OECD (2025)…»; facts:r2-ukrainian-deep) — публічного опису моделі чи оцінки немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | не метод (API / джерело даних) |
Для методів на цьому корпусі: G=given-taxonomy (ДК 021:2015, 9458 кодів — див. minekonomrozvytku2015dk021), M=text (uk), мітка на позицію одна (classification) + необов'язкові додаткові класифікації інших схем (ДКПП, INN) → single-label щодо ДК 021 на рівні item; multi-label на рівні тендера (кілька items).

## 4. Датасети й масштаб (T10)
| Колекція | L (простір міток) | N | Глибина | Частка рідкісних | Мова | Джерело |
|---|---|---|---|---|---|---|
| Prozorro tenders via OpenProcurement API 2.5, 2015-02 → 2026 | 9458 (ДК 021:2015; L_unit: all-nodes) | **не пораховано** (index: «масштабу мільйонів документів» — оцінка, не підрахунок; стрічка з 2015-02-16) | 5 іменованих рівнів; дерево глибини 7 | 5434 з 9458 кодів використано на 17.06.2017 → 42,5 % кодів без прикладів (index: memetova2017cpv; обчислено) | uk | facts:r2-applied-cpv; index notes; minekonomrozvytku2015dk021 |
**max_L:** null у індексі; простір міток = 9458 (за номенклатурою, не за цим джерелом) — у сайдкарі max_L=null, label_space=9458 з адресою facts.

## 5. Метрики та ключові числа
Не застосовно (джерело даних). Ключові числа: дата початку стрічки 2015-02-16; перемикання scheme CPV→ДК021 22.05–06.06.2017; 20/20 позицій «ДК021» у вибірці 2026-09-07 (facts:r2-applied-cpv).

## 6. Що бере огляд
- §1 / §11 / **T10**: корпус прикладної інстанції — україномовний, з 2015 р., мітки з заданої 5-рівневої таксономії (9458 кодів), поле `items[].classification.{scheme,id,description}`; N не підраховано (застереження); tail_share із memetova2017cpv (42,5 % кодів без прикладів у 2017).
- §1 (мотивація): відсутність рецензованих XMC-робіт на Prozorro (facts:r2-ukrainian-deep) при наявності неопублікованої ML-моделі CPV у Prozorro за OECD 2025/OCP 2026 — прогалина, яку закриває дисертація.
- §11.3 / **T11**: зв'язок «scheme CPV vs ДК021» — один і той самий 9-значний простір кодів; для побудови датасету фільтрувати за форматом id, а не за scheme (facts: коди ідентичні впродовж усього періоду).
- §12 / **T12**: мітки Prozorro присвоюють замовники вручну (infobox 10.04.2020) → шум міток і систематичне «зупинення на 4-му знаку» (hrybanovskyi2020cpv4, index) — припущення про повноту золотої розмітки не виконується.

## 7. Цитати ≤15 слів
- «It is mandatory for classification.scheme to be CPV or ДК021.» (docs Item page; facts:r2-applied-cpv)
- «The classification.id should be valid CPV or ДК021 code.» (там само)
- «uses a ML solution to predict the correct Common Procurement Vocabulary (CPV) code» (OECD 2025, p. 205; facts:r2-applied-cpv «OECD (2025)…»)

## 8. Розбіжності, застереження, зв'язки
- Індексна теза «масштабу мільйонів документів» — оцінка без підрахунку; жоден факт не містить N тендерів/позицій → N=null; підрахунок за стрічкою — окрема задача.
- Перемикання CPV→ДК021: вибірка 2–3 тендери на зріз (facts, confidence medium); точне правило перемикання (за procurementMethodType чи релізом платформи) не перевірено.
- Хост: індексний URL public.api.openprocurement.org; фактичні виклики 2026-09-07 — на alias-хост public-api.prozorro.gov.ua (facts) — обидва відповідають «server: Prozorro».
- Претензія OECD 2025 про ML-модель CPV підтверджена лише реченням на p. 205; Box 5.23 сам CPV/ML не згадує (facts:r2-applied-cpv, box_caveat). OCP (липень 2026) повторює тезу (facts:r2-ukrainian-deep). Жодної публікації з описом/оцінкою моделі — тому в T4/T13 не входить.
- DOZORRO AI (TI Ukraine, 2018) — бінарний ризик-класифікатор на ≈3500 тендерах, не класифікатор CPV (facts:r2-ukrainian-deep).
- Пов'язані: minekonomrozvytku2015dk021 (простір міток), prozorroukr2024standardsdk021 (валідаційний словник openprocurement.api), memetova2017cpv / hrybanovskyi2020cpv4 (використання кодів), oecd2025governing, ted2026tenderselectronicdaily (європейський аналог, багатомовний).
