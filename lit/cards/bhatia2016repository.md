# bhatia2016repository — The Extreme Classification Repository: Multi-label Datasets and Code (manikvarma.org/downloads/XC/XMLRepository.html)

**Бібл.:** Bhatia K., Dahiya K., Jain H., Kar P., Mittal A., Prabhu Y., Varma M. The extreme classification repository: Multi-label datasets and code. Online, 2016 (рік — з рекомендованого на сторінці BibTeX @Misc{Bhatia16}; сторінка постійно оновлюється — цитувати з датою доступу, accessed 2026-09-07). http://manikvarma.org/downloads/XC/XMLRepository.html · статус: verified (publisher-page, HTTP 200, title «The Extreme Classification Repository», 2026-09-07 — index notes).
**Повний текст:** **недоступний** — файл /lit/text/bhatia2016repository.txt (296 220 Б) містить НЕ сторінку репозиторію, а посібник «An Introduction to R» (Venables, Smith & R Core Team, Version 4.6.1, 2026-06-24); grep за «extreme classification|Amazon-3M|Wiki10|Bibtex|EURLex|propensity|manikvarma» дає 0 збігів; альтернативного файлу (bhatia2016xcrepo.txt) немає. Картка побудована з індексу (abstract, description_uk, notes, max_L/max_L_source) та **вторинних** цифр із уже написаних карток методів (кожен рядок — з адресою картки й таблиці). Файл треба перегенерувати з правильного джерела.

## 1. Проблема, яку розв'язує (роль у огляді)
Де-факто стандартний хаб бенчмарків XMC: набори даних із фіксованими train/test-розбиттями та файлами пропенсіті, референсні реалізації провідних методів, код метрик P@k, nDCG@k та їх пропенсіті-зважених варіантів PSP@k, PSnDCG@k, таблиці результатів (index: abstract). Для огляду — основне онлайн-джерело секцій 11 і 12; його протокол (плоскі метрики при k, без ієрархії) пояснює, чому ієрархічні та макро-метрики рідко звітуються в XMC (index: description_uk).

## 2. Опис ресурсу
За індексом: (а) колекції з фіксованими розбиттями; (б) файли пропенсіті (модель Jain et al. 2016 — див. картку jain2016extreme); (в) код оцінювання P@k/nDCG@k/PSP@k/PSnDCG@k; (г) лідерборди. Найбільша стандартна колекція за таблицею сторінки — Amazon-3M, 2 812 281 мітка (index max_L_source: «XC repository datasets table, Amazon-3M row … read from the fetched page on 2026-09-07»; інші рядки не порівнювалися вичерпно). Файлів ієрархії репозиторій, за картками методів, не розповсюджує — усі колекції подаються плоскими списками міток (див. §8; не верифіковано за сторінкою).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | не метод (репозиторій даних/коду) |
Для методів на цих колекціях: G=none (немає заданої таксономії в розповсюджуваних файлах — inferred), M=text (BoW/TF-IDF або сирий текст; MM-AmazonTitles-300K — text+image), W-протокол — propensity (PSP@k).

## 4. Датасети й масштаб (T10 — **вторинні** цифри; адреса = картка методу, таблиця)
| Колекція | L | N train | N test | сер. міток/точку | сер. точок/мітку | Ієрархія (inferred) | Джерело (картка) |
|---|---|---|---|---|---|---|---|
| Bibtex | 159 | 4 880 | 2 515 | 2,40 | 111,71 | немає (теги) | prabhu2014fastxml, Table 1, p. 7 |
| Delicious | 983 | 12 920 | 3 185 | 19,02 | 311,61 | немає (теги) | prabhu2014fastxml, Table 1, p. 7 |
| Mediamill | 101 | 30 993 | 12 914 | 4,38 | 1 902,16 | немає (концепти відео) | prabhu2014fastxml, Table 1, p. 7 |
| EURLex-4K (BoW) | 3 993 | 15 539 | 3 809 | 5,31 | — | EuroVoc-дескриптори: тезаурус ієрархічний у джерелі, у репозиторії — плоско | jasinskakobus2020plt, Table 4, p. 35; prabhu2018parabel, Table 1, p. 7 |
| Eurlex-4K (raw text) | 3 956 | 15 449 | 3 865 | 5,30 | 20,79 | те саме | chang2020xtransformer, Table 2, p. 7; gupta2024dexml, Table 6 |
| Wiki10-31K | 30 938 | 14 146 | 6 616 | 18,64 | 8,52 | немає (соціальні теги Wikipedia) | jasinska2016plt, Table 1, p. 8 |
| AmazonCat-13K | 13 330 | 1 186 239 | 306 782 | 5,04 | 448,57 | категорії Amazon: дерево є у джерелі, у репозиторії — плоско | jasinska2016plt, Table 1, p. 8 |
| AmazonCat-14K | 14 588 | 4 398 050 | — | — | — | те саме | babbar2017dismec, Table 1 |
| Delicious-200K | 205 443 | 196 606 | 100 095 | 75,54 | 72,29 | немає (теги) | jasinska2016plt, Table 1, p. 8 |
| WikiLSHTC-325K | 325 056 | 1 778 351 | 587 084 | 3,19 | 17,46 | **є у джерелі** (LSHTC Large DBpedia: граф із циклами, глибина 14 — partalas2015lshtc, Table 3, p. 5); у репозиторії — плоско, інше розбиття (LSHTC train 2 365 436) | jasinska2016plt, Table 1, p. 8 |
| Wiki-500K / Wikipedia-500K | 501 070 | 1 813 391 **або** 1 779 881 | 783 743 / 769 421 | 4,74 | 17,15 | категорії Wikipedia: граф є у джерелі, у репозиторії — плоско | prabhu2018parabel, Table 1, p. 7 (1 813 391); chang2020xtransformer, Table 2, p. 7 (1 779 881); wang2025raexmc, Table 6 |
| Amazon-670K | 670 091 | 490 449 | 153 025 | 5,45 | — | немає (товар→товар) | jain2016extreme, Table 2; bertalis2024xmc, Table 2, p. 5 |
| Amazon-3M | 2 812 281 | 1 717 899 | 742 507 | 36,17 | — | немає (товар→товар) | jasinskakobus2020plt, Table 4, p. 35; index max_L_source |
| LF-AmazonTitles-131K | 131 073 | 294 805 | 134 835 | 2,29 | 5,15 | немає; ознаки міток = заголовки | dahiya2023ngame, Table 1 |
| LF-Amazon-131K | 131 073 | 294 805 | 134 835 | — | — | немає | dahiya2023ngame, Table 1 |
| LF-WikiSeeAlsoTitles-320K | 312 330 | 693 082 | 177 515 | 2,11 | 4,67 | немає (see-also-посилання) | kharbanda2024gandalf, Table 1, p. 2 |
| LF-WikiTitles-500K | 501 070 | 1 813 391 | — | 4,74 | 17,15 | категорії Wikipedia (граф у джерелі, плоско в репозиторії) | kharbanda2024gandalf, Table 1, p. 2 |
| LF-Wikipedia-500K | 501 070 | 1 813 391 (або 1 779 881) | 783 743 (769 421) | 4,74 | 17,15 | те саме | wang2025raexmc, Table 6; gupta2024dexml, Table 6 |
| LF-AmazonTitles-1.3M | 1 305 265 | 2 248 619 | 970 237 | 22,20 | 38,24 | немає | dahiya2023ngame, Table 1 |
| MM-AmazonTitles-300K (text+image) | 303 296 | 586 781 | 260 536 | 8,13 (4,91 зобр./точку) | — | немає | mittal2022mufin, Table 1 |
| LF-ORCAS-800K (запит→URL) | ≈797 000 | ≈7 400 000 | — | — | 1,75 | немає | mohan2024oak, Table 2, p. 6 (округлено) |
**max_L:** 2 812 281 (index max_L_source — рядок Amazon-3M таблиці сторінки, 2026-09-07; збігається з jasinskakobus2020plt Table 4 p. 35 та ще 5 картками). **L_unit:** плоскі мітки (листки за побудовою; ієрархії немає).
**Частка рідкісних (вторинне):** Wiki-500K — лише 2,1 % міток мають >100 навчальних прикладів (chang2020xtransformer, Fig. 1, p. 2); LF-WikiSeeAlsoTitles-320K — 60–80 % міток мають <5 навчальних точок (mittal2021eclare, Fig. 1, p. 1); Pos-80 % (частка прикладів, що припадає на 80 % найрідкісніших міток): Eurlex-4K 19,9; Delicious-200K 4,0 (schultheis2022missing, Table 1).

## 5. Метрики та ключові числа
Результатів лідербордів у картці немає (сторінка не прочитана). Протокол (index: abstract): P@k, nDCG@k, PSP@k, PSnDCG@k при k=1,3,5; пропенсіті за Jain et al. 2016 (картка jain2016extreme).

## 6. Що бере огляд
- §11 / §11.1 / **T10**: канонічний список колекцій XMC із L/N/avg — усі рядки вторинні (з карток), кожен з адресою; стовпець «ієрархія»: жодна колекція репозиторію не постачається з файлом ієрархії (inferred з карток методів: усі кодують G=learned/none); у джерелах ієрархія існує для WikiLSHTC-325K (LSHTC граф, глибина 14), Wiki-500K/LF-WikiTitles (категорії Wikipedia), AmazonCat (дерево категорій), EURLex (EuroVoc) — але не для Wiki10-31K (теги), Delicious, Bibtex, Amazon-670K/3M (товар→товар), LF-AmazonTitles, LF-WikiSeeAlso (посилання).
- §12 / **T12**: протокол P@k/nDCG@k/PSP@k — «плоскі метрики при k, без ієрархії»; пояснення, чому ієрархічні/макро-метрики рідко звітуються в XMC (index: description_uk).
- §3.3 / §9: пропенсіті-файли як стандарт хвостового протоколу (Jain 2016).
- **T13**: дві версії N для Wiki-500K (1 813 391 vs 1 779 881) і EURLex-4K (3 993/15 539 vs 3 956/15 449) — різні релізи/попередня обробка; Amazon-670K N=490 449 (репозиторій) vs 490 499 (DiSMEC Table 1 — друкарська, за карткою babbar2017dismec).

## 7. Цитати ≤15 слів
Немає — сторінку не прочитано (текстовий файл — інший документ).

## 8. Розбіжності, застереження, зв'язки
- **Критично:** lit/text/bhatia2016repository.txt = «An Introduction to R» v4.6.1 (0 збігів XC-термінів) — stale/mislabelled input; картку позначено full_text=unavailable; після заміни файлу переписати §4–5 первинними цифрами (назва, L, N train/test, avg labels/point, avg points/label — саме ті стовпці, що є в таблиці сторінки за індексом).
- Індекс: рік 2016 — умовний (сторінка дати не показує; BibTeX @Misc{Bhatia16}); max_L=2 812 281 — з рядка Amazon-3M, інші рядки «не порівнювалися вичерпно» (index notes) — але LF-AmazonTitles-1.3M (1 305 265) і LF-ORCAS-800K менші, тож 2 812 281 — максимум серед публічних; приватні Bing-колекції (DSA-7M 6 969 674, PR-85M) не в репозиторії.
- Ієрархія: усі твердження стовпця «Ієрархія» — inferred із семантики міток і карток методів, не з тексту репозиторію.
- Дві версії Wiki-500K/N та EURLex-4K/L — фіксувати в T13, не згладжувати.
- Пов'язані: jain2016extreme (пропенсіті), partalas2015lshtc (походження WikiLSHTC-325K), prabhu2014fastxml / jasinska2016plt / prabhu2018parabel / dahiya2023ngame / kharbanda2024gandalf (джерела цифр), schultheis2022missing (Pos-80 %).
