# naik2018largescale — Large Scale Hierarchical Classification: State of the Art (SpringerBrief-огляд LSHC: ієрархія × масштаб)

**Бібл.:** Naik A., Rangwala H. Large Scale Hierarchical Classification: State of the Art. SpringerBriefs in Computer Science, Springer International Publishing, 2018. DOI: 10.1007/978-3-030-01620-3; ISBN 978-3-030-01619-7 / 978-3-030-01620-3 · статус: verified (Crossref: type book)
**Повний текст:** недоступний (lit/text/naik2018largescale.txt відсутній; Springer bot wall — індексна нотатка; фактів у lit/facts немає). Картка — ЛИШЕ з індексного запису; індексний abstract — «descriptive paraphrase… not copied text — verify chapter list at final citation».

## 1. Проблема, яку розв'язує
Монографія-огляд, не метод. За індексом: великомасштабна ієрархічна класифікація (LSHC) — «flat vs. top-down vs. global formulations, the problems of inconsistent hierarchies, rare categories and error propagation, scalability strategies, and evaluation on LSHTC-style benchmarks» (index: abstract).

## 2. Метод (структура огляду)
Невідома детально (текст не читано). За індексом — розділи про: постановки (плоска / низхідна / глобальна), невідповідність заданої ієрархії даним (inconsistent hierarchies — тема власних робіт авторів про hierarchy modification/flattening), рідкісні категорії, поширення помилок у top-down, стратегії масштабованості, експериментальне тло LSHTC (index: abstract, description_uk).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false) |
Для §6: осі власної таксономії — ймовірно flat / top-down / global (за Silla–Freitas) — НЕ ПІДТВЕРДЖЕНО.

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| LSHTC-подібні бенчмарки (DMOZ/Wikipedia; конкретні не прочитані) | — | — | index: abstract |
**max_L:** null (не надруковано в індексі; очікувано порядку 10⁴–10⁵ для LSHTC, але без адреси не фіксую).

## 5. Метрики та ключові числа
| Метрика | Значення | Адреса |
|---|---|---|
| Кількість джерел / найпізніший рік | невідомо | — |
| Кількісні таблиці порівняння | невідомо (ймовірно є, «experimental background LSHTC» — index: description_uk) | — |

## 6. Що бере огляд
- **§4 / T4:** «найближчий попередній огляд на перетині ієрархія × масштаб» (index: description_uk): ієрархія ✔, масштаб ✔ (LSHTC), довгий хвіст — частково (тема «rare categories» в abstract — це індексний переказ, не звірено), модальність ✘; «без сучасних гібридних XMC-архітектур, двоенкодерів і мультимодальності» (index: description_uk) — гіпотеза, потребує звірки; XMC/PLT (FastXML 2014, PLT 2016, Parabel 2018 — усі до дати книги) — чи згадані, НЕВІДОМО.
- **§8.1 / §8.2:** джерело для «інконсистентних ієрархій» (задана таксономія ≠ структура даних) — місток до нашої осі G (given vs learned) і до схем модифікації ієрархії (hierarchy flattening/restructuring), релевантно для §8.5 (розбиття) і §13 (відкриті проблеми CPV).
- **§6 / T5:** осі власної таксономії — не прочитані; у T5 позначити «?».

## 7. Цитати ≤15 слів
- Немає (текст недоступний).

## 8. Розбіжності, застереження, зв'язки
- Індексний abstract — переказ за структурою розділів і за статтями авторів про LSHC, а не текст книги (index: notes) ⇒ усі змістові твердження — «unverified»; при фінальному цитуванні звірити перелік розділів.
- Для T4 бракує: кількість джерел, найпізніший рік, наявність таблиць, чи згадано XMC/PLT/ANN, точна трактовка «rare categories».
- Зв'язки: silla2011survey (термінологія flat/local/global — попередник), kosmopoulos2015evaluation і partalas2015lshtc (LSHTC-бенчмарки й метрики), zangari2024hierarchical (наступник на осі ієрархії для тексту), власні статті Naik & Rangwala про hierarchy inconsistency (у бібліотеці — перевірити наявність ключів).
- Дія: отримати PDF/розділи (Springer) і перебудувати картку; до того — full_text="unavailable".
