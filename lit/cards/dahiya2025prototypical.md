# dahiya2025prototypical — Prototypical Extreme Multi-label Classification with a Dynamic Margin Loss (PRIME)

**Бібл.:** Dahiya K., Ortego D., Jiménez D. (Crossref: Jimenez-Cabello D.). Prototypical Extreme Multi-label Classification with a Dynamic Margin Loss. NAACL 2025 (Long Papers), pp. 10709–10727. DOI 10.18653/v1/2025.naacl-long.537; arXiv 2410.20401v1 (27 Oct 2024) · статус: verified (Crossref; текст картки — arXiv v1, двоколонковий ACL-макет)
**Повний текст:** прочитано повністю (lit/text/dahiya2025prototypical.txt, 89 294 байт, з додатками A–I)

## 1. Проблема, яку розв'язує
Енкодерні XMC-методи змушені обирати між брутфорсом (DEXML, Renée: повний пул міток у втраті, до 16×A100) і ефективним семплюванням негативів (NGAME, DEXA) з нижчою точністю (Fig. 1). Додатково: triplet-втрати з фіксованим відступом «lack flexibility» для високої гранулярності й неоднозначності екстремального простору міток (§1, §3.1).

## 2. Метод (механізм)
- **Data-to-prototype.** «We frame XMC as a data-to-prototype prediction task» (Abstract): Label Prototype Network g_φ (неглибокий трансформер) агрегує mean-pooling'ом три подання мітки — текстове вбудовування h_l, центроїд c_l (momentum-усереднення вбудовувань пов'язаних запитів) і навчаний вільний вектор v_l — у прототип z_l (§3.2, Fig. 2). Вільні вектори — банк B, «shared across multiple semantically similar labels, i.e. clusters of labels computed before training» (за DEXA), але вбудовані в мережу, а не додані лінійно.
- **Динамічний відступ (§3.1).** Замість фіксованого m у triplet-втраті — m(s_ap, s_an) = |s_ap − s_an| (кліпований варіант L^cd_T): відступ адаптується до різниці подібностей позитив/негатив; вирази й пропозиції в Appendix A.
- **Багатоцільове навчання (§3.3, Eq. 5–6).** Спільно енкодер + LPN: динамічно-відступні втрати на парах запит–прототип (вивідна подібність), запит–мітка, мітка–запит + регуляризатор R, що вимагає «запит–прототип > запит–мітка + m′» (Eq. 6). Негативи — ефективна NGAME-схема (батч-кластеризація запитів); позитиви семплюються ∝ обернений propensity (Appendix I, Table 11); два позитиви на запит; уся конфігурація «to fit in a single 80 GB A100 GPU» (§4.2). PRIME-lite = один позитив, половина батчу.
- **Вивід:** подібність запит–прототип (ANN над L прототипами, як у інших XMC, Appendix H/E); опційно OvA-класифікатори поверх (PRIME (W), Table 4).
- **Складність (Appendix E):** O(BK + B²d) на батч проти O(KL + BdL) у брутфорсі (S ≈ B замість S = L).
- **Гібридизація:** глибокий енкодер + окрема мережа над мітками з непараметричною пам'яттю (центроїди) і вільними параметрами (кластерні вектори) — DE-лінія 7.5/7.6 без структури індексу.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 0 | label-features (вторинна: propensity) | text | stated (G, W), inferred (P, R) |
- **P = none:** простір міток не розбивається для пошуку; вивід — ANN над усіма прототипами; кластери міток слугують лише спільному використанню вільних векторів.
- **G = learned:** кластери семантично близьких міток «computed before training» (DEXA-стиль, §3.2) — навчена структура; зовнішньої таксономії немає.
- **R = 0:** ця структура не є ні індексом, ні обмеженням, ні доданком втрат, ні ціллю — лише зв'язування параметрів (вільний вектор на кластер); тож роль «0» з приміткою «parameter tying».
- **W = label-features:** прототип = текст + центроїд запитів + вільний вектор — інформативне подання навіть за 1–2 прикладів (індексний опис підтверджено); вторинно **propensity**: позитиви ∝ 1/p_l, «the gains are more significant in the propensity score metrics (PSP@k)» (Appendix I; Table 11: PSP@1 29.65 → 31.68).
- **M = text.**

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131K | 294.8K | Table 7 (Appendix B; округлено) |
| LF-Amazon-131K | 131K | 294.8K | Table 7 |
| LF-AmazonTitles-1.3M | 1.3M | 2.2M | Table 7 |
| LF-Wikipedia-500K | 0.5M | 1.8M | Table 7 |
| LF-WikiTitles-500K | 0.5M | 1.8M | Table 7 |
| LF-WikiSeeAlso-320K | 312.3K | 693.1K | Table 7 |
**max_L:** 1.3M (Table 7 друкує округлено; точне 1,305,265 у статті не надруковано).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@3 / P@5 / PSP@5 (PRIME, без класифікаторів) | 58.58 / 50.83 / 45.44 / 39.07 (DEXML✦ 58.40 / – / 45.46 / 36.58; DEXA 51.92 / 44.01 / 38.86 / 37.31) | LF-AmazonTitles-1.3M | Table 2 |
| P@1 / PSP@5 (PRIME) | 44.87 / 49.73 (DEXA 44.76 / 49.50; DEXML 42.52 / 47.40) | LF-AmazonTitles-131K | Table 2 |
| P@1 / PSP@5 (PRIME) | 48.09 / 53.43 (DEXA 46.64 / 50.38) | LF-Amazon-131K | Table 2 |
| P@1 / P@5 / PSP@5 (PRIME) | 85.37 / 50.92 / 57.74 (DEXML✦ 85.78 / 50.53 / 58.97; DEXA 79.99 / 42.52 / 57.68) | LF-Wikipedia-500K | Table 3 |
| P@1 / PSP@5 (PRIME) | 46.33 / 24.03 (DEXA 34.76 / 23.83) | LF-WikiTitles-500K | Table 3 |
| P@1 / PSP@5 (PRIME) | 48.00 / 40.20 (DEXA 46.57 / 38.27) | LF-WikiSeeAlso-320K | Table 3 |
| P@1 / P@5 / PSP@1 / PSP@5 з OvA (PRIME (W)) | 59.62 / 46.75 / 31.20 / 38.64 (PRIME (θ) 58.58 / 45.44 / 32.14 / 39.07; Renée✦ 56.04 / 45.32 / 28.54 / 36.14) | LF-AmazonTitles-1.3M | Table 4 |
| P@1 / PSP@1 з OvA (PRIME (W)) | 85.75 / 40.29 (OAK (θ,W) 85.23 / 45.28; DEXA (W) 84.92 / 42.59) | LF-Wikipedia-500K | Table 4 |
| Батч / пул негативів → P@1 | PRIME 3200 / ≈6.4K → 58.58 vs DEXML 8192 / ≈1.3M → 58.40; 8192 / ≈90K → 54.01 | LF-AmazonTitles-1.3M | Table 5 |
| Батч / пул негативів → P@1 | PRIME 512 / ≈1K → 85.37 vs DEXML 2048 / ≈501K → 85.78; 2048 / ≈22K → 84.77 | LF-Wikipedia-500K | Table 5 |
| Абляція (PRIME-lite) P@1 / PSP@1 / R@100 | повна 58.10 / 31.68 / 63.45; без усіх компонентів 51.71 / 26.27 / 57.02; PRIME 58.58 / 32.14 / 63.56 | LF-AmazonTitles-1.3M | Table 6 |
| Семплювання позитивів uniform → propensity: P@1 / PSP@1 / PSP@5 | 57.48 → 58.10 / 29.65 → 31.68 / 36.86 → 38.55 | LF-AmazonTitles-1.3M (PRIME-lite) | Table 11 (Appendix I) |
| Збіжність | досягає фінальної якості DEXA у 5× менше епох | LF-AmazonTitles-1.3M | §4.3, Fig. 3 |

## 6. Що бере огляд
- §7.5 (ознаки міток): прототип як агрегат тексту, центроїда і вільного вектора — «збагачена ознака мітки»; §7.6: динамічний відступ у triplet-лосі; Table 5 як аргумент «малий пул негативів ≈ брутфорс».
- §9 (хвіст): ТАК, PRIME заявляє приріст на PSP@k — 39.07 vs 36.58 (DEXML) і 37.31 (DEXA) на 1.3M (Table 2); 53.43 vs 50.38 на LF-Amazon-131K; 40.20 vs 38.27 на LF-WikiSeeAlso-320K (Table 3); явно — Appendix I «more benefits are found on the tail labels» (Table 11). Виняток: LF-Wikipedia-500K PSP@5 57.74 < DEXML 58.97 (Table 3).
- §7.8 / T7: O(BK + B²d) (Appendix E); 1×A100 80 GB проти 16×A100 (§1, §4.2).
- T6 (G=learned/R=0 як окремий випадок «parameter tying»), T7, T10, T13 (звіряння «5× швидше», «6 пунктів P@1 на WikiTitles»).

## 7. Цитати ≤15 слів
- «reconcile efficiency and performance surpassing brute-force approaches» — Abstract.
- «We frame XMC as a data-to-prototype prediction task» — Abstract.
- «shared across multiple semantically similar labels, i.e. clusters of labels computed before training» — §3.2.
- «to fit in a single 80 GB A100 GPU» — §4.2.
- «the gains are more significant in the propensity score metrics (PSP@k)» — Appendix I.
- «more benefits are found on the tail labels» — Appendix I.

## 8. Розбіжності, застереження, зв'язки
- Підказки індексу дають G=none; текст (§3.2) фіксує навчену кластеризацію міток для спільних вільних векторів ⇒ G=learned з R=0 (parameter tying, не індекс/обмеження/втрата) — виняток для T6, пояснено в justification.
- W: обидві підказки — label-features; текст додає propensity-семплювання позитивів (Appendix I) — кодовано як вторинний механізм.
- Індексна нотатка «abstract does not explicitly claim tail-label gains» — знято: Appendix I і PSP@5 у Tables 2–3 (з винятком LF-Wikipedia-500K).
- Table 7 друкує округлені L (1.3M, 0.5M, 131K) — точних чисел у статті немає; для T10 брати 1,305,265 з інших джерел (NGAME/DEXML/RAEXMC Table 1/6) із поміткою.
- DEXML✦ у Tables 2–3 — брутфорс з повним пулом; DEXML-рядки Table 5 з обмеженим пулом (90K/16K) — не офіційна конфігурація.
- PRIME (W) на 500K PSP@1 (40.29) нижчий за OAK (45.28) і DEXA (W) (42.59) — приріст хвоста з класифікаторами не універсальний.
- Код: URL у тексті не знайдено (code_available = null). Третій автор: arXiv «David Jiménez», Crossref «Jimenez-Cabello, David».
- Зв'язки: DEXA (вільні вектори/кластери міток), NGAME (негативи), DEXML/Renée (брутфорс-межі), OAK (метадані), prototypical networks (Snell et al.).
