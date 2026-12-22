# wei2019does — Does Tail Label Help for Large-Scale Multi-Label Learning? (внесок хвоста в P@k/nDCG@k ∝ частота ⇒ адаптивне відсікання хвоста ADATTL)

**Бібл.:** Wei T., Li Y.-F. Does Tail Label Help for Large-Scale Multi-Label Learning? IEEE TNNLS, 31(7), pp. 2315–2324, 2020 (early access 2019). DOI: 10.1109/TNNLS.2019.2935143. Конференційний попередник: IJCAI-18, pp. 2847–2853, DOI 10.24963/ijcai.2018/395 · статус: verified (Crossref + PubMed 31514160)
**Повний текст:** прочитано повністю, АЛЕ **лише IJCAI-18 версію** (lit/text/wei2019does.txt = ijcai.org/proceedings/2018/0395.pdf, 6 с.); журнальна TNNLS-версія (10 с.) недоступна — усі адреси нижче стосуються сторінок IJCAI 2847–2853. Різниці між версіями (зокрема чи додано аналіз PSP@k) — не перевірено.

## 1. Проблема, яку розв'язує
Контрапункт до консенсусу «хвіст — головне»: «Most approaches usually believe that the final performance would benefit from leveraging tail labels» (§1, p. 2847; Bhatia 2015, Xu 2016, Jain 2016). Автори питають, **скільки** хвостові мітки реально вносять у стандартні метрики. Емпірична основа: «There are more than 70% labels which occur in at most 15 examples on each dataset» (§1, p. 2847; Fig. 1 — Wiki10, EUR-Lex, p. 2848).

## 2. Метод
(1) **Аналіз внеску.** За припущення, що кожен приклад має c релевантних міток і мітки випадково пропущені (ймов. ε, Proposition 1, §3.3, p. 2849) або випадково хибно класифіковані (Proposition 2, §3.4, p. 2849), очікуване число разів, коли мітка j потрапляє в top-k, дорівнює (1−ε)·u_j (eq. 3) чи Nε + (1−2ε)·u_j (eq. 5), де u_j — число позитивних прикладів мітки. Сумарний внесок хвоста TP@k = b·Σ_{j≤L_t} u_j проти голови CP@k = b·Σ_{j>L_t} u_j, отже CP@k/TP@k = Σ_head u_j / Σ_tail u_j (eq. 4, p. 2849) — тобто **внесок мітки в P@k пропорційний її частоті**; для nDCG@k те саме, бо «every observed label has the same rank» (p. 2849). Висновок: «simply optimizing the Top-k precision and nDCG@k … does not need to take tail labels into account» (§1, p. 2847). (2) **ADATTL** (Adaptively Trimming off Tail Labels, §4, pp. 2849–2850): обгортка над будь-яким XMC-методом; T разів випадково відсікає частку λ хвоста й підвибірку прикладів, навчає базову модель, вимірює perf/time/size; апроксимує три залежності квартичними поліномами f, g, h від (N_tr, λ) і максимізує f − αg − βh (eq. 7) методом золотого перетину + параболічної інтерполяції (Algorithm 1, p. 2850). Це **прунінг міток** — механізм, обернений до посилення хвоста. Структура міток не використовується; єдина «структура» — сортування міток за частотою.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | reweighting | text | stated (P, G, M) / inferred (R, W) |
- **P=none** — ADATTL не розбиває простір міток, а відсікає його підмножину; базові моделі — LEML (вбудовування) і FastXML (дерево над прикладами, «instance-partition», не мітками) (§5, p. 2850).
- **G=none** — жодної таксономії; мітки ранжуються лише за кількістю позитивів (Table 1 нотація, p. 2848).
- **R=0** — **структура міток не використовується** ні в аналізі, ні в ADATTL; FastXML-дерева — над прикладами, і їхня глибина лише скорочується внаслідок меншого L (§5.2, p. 2851).
- **W=reweighting** (найближче, з інверсією знаку) — механізм стосується частотного зважування міток: ваги хвоста = 0 (trimming), тобто крайня форма перезважування за частотою, спрямована ПРОТИ хвоста заради компактності; підказки індексу — «none (pruning)» vs «reweighting (tail-label trimming)», див. §8.
- **M=text** — Bibtex, Delicious, EUR-Lex, Wiki10 (§5, p. 2850).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Bibtex | 159 | не надруковано | §5, p. 2850 |
| Delicious | 983 | не надруковано | §5, p. 2850 |
| EUR-Lex | 3 993 | не надруковано | §5, p. 2850 |
| Wiki10 | «30K» (репозиторійне 30 938 у тексті не надруковано) | не надруковано | §5, p. 2850 |
**max_L:** 30 000 як надруковано («Wiki10 (30K labels)», §5, p. 2850); L_unit: плоскі мітки. Хвіст: «>70% labels occur in at most 15 examples on each dataset» (§1, p. 2847; Fig. 1, p. 2848) — для T10 як частка міток ≤15 прикладів (не ≤5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / nDCG@1 LEML після відсікання 50 % хвоста — без погіршення | ≈67–68 % (з графіка) | Wiki10 | Fig. 2(a), p. 2848 |
| Model size LEML: повний vs 50 % хвоста | 507 MB vs 455 MB | Wiki10 | Fig. 2(a), p. 2848 |
| Prediction time LEML vs ADATTL (зменшення) | 3.67 s vs 0.29 s (92.10 %) | Wiki10 | Table 2, p. 2851 |
| Model size LEML vs ADATTL (зменшення) | 506.88 MB vs 405.52 MB (20.00 %) | Wiki10 | Table 2, p. 2851 |
| Prediction time LEML vs ADATTL | 3.85 s vs 1.85 s (51.92 %) | EUR-Lex | Table 2, p. 2851 |
| Model size LEML vs ADATTL | 34.31 MB vs 24.22 MB (29.41 %) | EUR-Lex | Table 2, p. 2851 |
| Prediction time FastXML vs ADATTL | 45.74 s vs 25.10 s (45.12 %) | Wiki10 | Table 3, p. 2851 |
| Model size FastXML vs ADATTL | 501.47 MB vs 301.42 MB (39.89 %) | Wiki10 | Table 3, p. 2851 |
| Model size FastXML vs ADATTL | 194.40 MB vs 130.09 MB (33.08 %) | EUR-Lex | Table 3, p. 2851 |
| P@k, nDCG@k (k=1,3,5) при відсіканні 10–90 % хвоста | графіки; «do not result in performance deterioration» в адаптивній точці | 4 колекції | Fig. 3–4, pp. 2851–2852; §5.1, p. 2850 |
| Частка хвостових міток (≤15 прикладів) | >70 % | Wiki10, EUR-Lex | §1, p. 2847; Fig. 1, p. 2848 |
PSP@k **не вимірювалась**: у IJCAI-версії PS-метрики лише обговорено (§6, p. 2852) як альтернативу, ваги якої «were set in an ad hoc fashion».

## 6. Що бере огляд
- §12.2 / T12 (метрика визначає видимість хвоста): формальний результат «внесок мітки в P@k і nDCG@k ∝ u_j» (eq. 4, 6, p. 2849) — головний аргумент, чому vanilla-метрики сліпі до хвоста; звідси потреба PSP@k / macro@k (schultheis2024consistent) як цільових метрик. Припущення виводу для T12: сталa кількість міток c на приклад, випадковий вибір k із релевантних (без моделі ранжування) — сильно спрощена модель.
- §9 (ціна хвоста): негативний результат — відсікання ≥50 % хвоста майже не змінює P@k/nDCG@k, але скорочує вивід на 45–92 % і модель на 20–40 % (Tables 2–3); аргумент, що «підтримка хвоста» — це витрата ресурсів, виправдана лише за хвостовою метрикою чи бізнес-вимогою (пор. babbar2019data: рекомендації, де хвіст і є ціллю).
- §3.3: емпірична частка хвоста «>70 % міток ≤15 прикладів».
- §7.2 / §7.3 (побічно): чутливість LEML до хвоста — «low-rank assumption … tends to be violated due to the presence of tail labels» (§5.1, p. 2850) — узгоджується з аргументом babbar2019data про низьку зв'язність графа міток.
- T6: ⟨none, none, 0, reweighting(trimming), text⟩; hybrid=false (обгортка).

## 7. Цитати ≤15 слів
- «tail labels impact much less than common labels» (Abstract, p. 2847)
- «There are more than 70% labels which occur in at most 15 examples» (§1, p. 2847)
- «does not need to take tail labels into account» (§1, p. 2847)
- «low-rank assumption, which tends to be violated due to the presence of tail labels» (§5.1, p. 2850)
- «the weights for labels were set in an ad hoc fashion» (про PSP; §6, p. 2852)
- «significant attention should be paid to the design of performance metrics» (§7, p. 2852)

## 8. Розбіжності, застереження, зв'язки
- **Версія тексту**: картка побудована з IJCAI-18 (6 с.), тоді як бібліографічний запис — TNNLS 2020 (10 с.). Індексна анотація (OpenAlex) говорить про внесок у «propensity-scored metrics» і «product of label weight and label frequency» — у IJCAI-тексті аналіз ведеться лише для P@k/nDCG@k без ваг; ймовірно, TNNLS-версія узагальнює на зважені метрики (внесок ∝ w_j·u_j). Не перевірено — числа TNNLS-версії в картці відсутні.
- **Конфлікт підказок індексу** (W): longtail → «none (tail-label pruning)», xmc-classic → «reweighting (trimming, inverse of tail promotion)». Розв'язано як W=reweighting: механізм — частотно-залежна зміна ваг міток (нульова вага для хвоста), і саме так його треба ставити в T6 поруч із propensity-зважуванням як **протилежний напрям** того самого важеля; у notes зафіксовано «pruning / negative reweighting».
- Заява §1 про Fig. 2: «P@1 and nDCG@1 do not deteriorate» після відсікання 50 % — на графіку різниця ≈1 п.п. (67→68 у осях), точні числа не надруковано.
- Пропозиції 1–2 доводяться за спрощень (c const; випадковий вибір k із v релевантних) — це модель «випадкового класифікатора», а не навченого; для огляду вказати як обмеження.
- Table 2/3 «Reduction over LEML/FastXML» для Bibtex у pdftotext перемішано з осями Fig. 3/4 — читати обережно (значення 16.13 %/19.74 % Bibtex-time/size — з рядків таблиці).
- Структура міток не використовується (жодної таксономії, d_T, кластеризації міток). Код не анонсовано → code_available=null.
- Зв'язки: Jain et al. 2016 (PSP — обговорено як відповідь на проблему), babbar2019data (протилежна позиція: хвіст ≈ ціль), schultheis2024consistent (macro@k — формально «видима для хвоста» метрика), qaraei2021convex (ваги хвоста > незміщених).
