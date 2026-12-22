# xu2022threestage — A Three-Stage Curriculum Learning Framework with Hierarchical Label Smoothing for Fine-Grained Entity Typing

**Бібл.:** Xu B., Zhang Z., Sha C., Du M., Song H., Wang H. A Three-Stage Curriculum Learning Framework with Hierarchical Label Smoothing for Fine-Grained Entity Typing. DASFAA 2022, Proceedings Part III, LNCS (Springer), pp. 289–296. DOI: 10.1007/978-3-031-00129-1_23 · arXiv: немає · статус: verified (Crossref chapter record; конференцію підтверджено через Crossref book record ISBN 978-3-031-00129-1; r2-venue-checks 2026-09-07)
**Повний текст:** недоступний (Springer paywall; `lit/text/xu2022threestage.txt` відсутній; жоден файл `lit/facts/*.json` ключ не згадує — перевірено grep за ключем і за фрагментами назви). Картка побудована ЛИШЕ з індексного запису (`abstract`, `description_uk`, `notes`); усі твердження нижче — на рівні анотації.

## 1. Проблема, яку розв'язує
Тонкозернисте типування сутностей (FET) з дистантною (зашумленою) розміткою: цільові типи утворюють ієрархію, а стандартне label smoothing розподіляє масу рівномірно, ігноруючи структуру типів (індекс: abstract).

## 2. Метод (за анотацією індексу)
Тристадійний навчальний план (curriculum) над зашумленими дистантно розміченими даними у поєднанні з **ієрархічним label smoothing**: цільовий розподіл для тонкого типу згладжується в бік його предків/споріднених типів у ієрархії, а не рівномірно (індекс: abstract, description_uk). Деталі стадій, форма згладжування (ваги за глибиною/відстанню), енкодер, датасети й кількості типів — не верифіковані (індекс: notes — «datasets and type counts not verified»).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | inferred (лише з анотації; підказка індексу) |
- **P=none** — FET-моделі класифікують у плоский набір типів; ознак розбиття простору міток в анотації немає (inferred).
- **G=given-taxonomy** — ієрархія типів FET-бенчмарків задана зовні (anotація: «type hierarchy»).
- **R=3** — ієрархічне label smoothing = структуровані м'які цілі (лінія Bertinetto soft-labels / Gandalf) — явний структурно-зважений доданок понад CE; curriculum — не структурний механізм. Чи є d_T у вагах згладжування — невідомо.
- **W=none** — в анотації хвостових механізмів немає; curriculum над шумом — про якість міток, не про рідкісні типи (індекс axes включає longtail лише як гіпотезу).
- **M=text** — типування сутностей у тексті.

## 4. Датасети й масштаб
Не надруковано в доступних джерелах. Типові FET-бенчмарки (FIGER 113 типів / OntoNotes 89 / BBN 47) — НЕ підтверджено для цієї статті. **max_L:** null.

## 5. Метрики та ключові числа
Немає (повний текст недоступний). Очікувані для FET — strict accuracy / macro-F1 / micro-F1 — не підтверджено.

## 6. Що бере огляд
- §8.4 / T8: підтримувальний рядок «ієрархічне label smoothing у мультимітковому текстовому FET» (2022): джерело штрафу — м'які цілі, зміщені до предків; d_T — невідомо; n_l — невідомо; multi-label (FET — багатомітковий за визначенням задачі, як у murty2018hierarchical); max L — null; partition — ні (за типом задачі); текст; метрика приросту — невідома. У T8 позначати як «abstract-only».
- §8.4: доказ, що лінія «predкове/ієрархічне згладжування цілей» (chan2026whenlabels для зображень) існує і в текстовому FET; пара до murty2018hierarchical (той самий тип задачі, інший механізм — KG-втрата + транзитивне замикання).
- §14 (обмеження огляду): приклад джерела, включеного лише на рівні анотації.

## 7. Цитати ≤15 слів
Немає (текст недоступний; цитати з індексної анотації не є оригінальним текстом статті).

## 8. Розбіжності, застереження, зв'язки
- Усі поля P..M — inferred з анотації індексу та підказки `taxonomy_hints` ⟨none, given-taxonomy, 3, none, text⟩; прийнято без змін, бо тексту для перевірки немає.
- Індексна примітка: «Full text paywalled (Springer); mechanism summarised from title/abstract-level information, datasets and type counts not verified». Серія — LNCS 13247 лише на рівні каталогу (індекс: r2-venue-checks) — у бібліографію не додано.
- Пошук у `lit/facts/*.json` за ключем, за «three-stage», «hierarchical label smoothing», «Xu, Bo» — 0 збігів.
- Зв'язки: murty2018hierarchical (FET, TypeNet, ієрархічна втрата), chan2026whenlabels (ancestral label smoothing — зоровий аналог), bertinetto2020making (soft labels з LCA), xu2021 curriculum-FET-лінія (не в індексі).
- code_available: невідомо → null.
