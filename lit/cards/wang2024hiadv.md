# wang2024hiadv — HiAdv: локальна ієрархія (підструктура істинних міток документа) як допоміжний сигнал через адверсарне навчання

**Бібл.:** Wang Z., Wang P., Wang H. Utilizing Local Hierarchy with Adversarial Training for Hierarchical Text Classification. LREC-COLING 2024, pp. 17326–17336. DOI: 10.63317/2g7y5mbmfwfk · arXiv: 2402.18825 · статус: verified (Crossref, новий префікс ELRA/ICCL)
**Повний текст:** прочитано повністю (arXiv v2, 29 Mar 2024; посилання — на таблиці/секції/рівняння).

## 1. Проблема, яку розв'язує
«Nearly all recent HTC works focus on how the labels are structured but ignore the sub-structure of ground-truth labels according to each input text» (Abstract) — тобто **локальну ієрархію** Y⊆𝒴 конкретного документа, яка «contains fruitful label co-occurrence information». Попередні спроби її використати (HGCLR — як плоску множину для вибору токенів; HBGL — як послідовність із teacher forcing) втрачають структуру на глибоких таксономіях і мають розрив train/test (§5.2.2).

## 2. Метод
Абстрактна HTC-модель = текстовий енкодер + структурний енкодер над ГЛОБАЛЬНОЮ ієрархією + змішування → h_mix → класифікатор (eq. 5–6, §3). HiAdv (§4, Fig. 3, Algorithm 1): (1) **генератор** = базова модель (HiBERT: BERT+GAT; або HPT), дає h_mix із класифікаційною втратою L_C; (2) **енкодер** = той самий текстовий енкодер + незалежний структурний енкодер, у якому вкладення міток L̂ доповнені навчуваними e₀/e₁ («чи належить мітка до Y»), дає «oracle»-представлення ĥ_mix, що навчається реконструювати Y (автоенкодерна L̂_C, §4.2); (3) **дискримінатор** D (двошаровий MLP, BCE) відрізняє h_mix від ĥ_mix (§4.3); генератор отримує адверсарну втрату L_adv = −(1−I)·log p (eq. 15), щоб «fool the discriminator», і після навчання h_mix «з ефектом» локальної ієрархії. На виводі — лише генератор (локальна ієрархія не потрібна). Оптимізований варіант ділить BERT-прохід між генератором і енкодером — +7 % часу для HiBERT (§5.3.4, Table 5). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | augmentation | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — плоска сигмоїдна голова над |Y| (eq. 3); розбиття немає.
- **G=given-taxonomy** — глобальна ієрархія H задана (WOS/RCV1-V2/NYT, Table 1); локальна ієрархія — її підграф, що визначається істинними мітками, не навчається.
- **R=3** (проти підказки індексу R=1) — структура входить як ЯВНИЙ доданок втрат понад плоску BCE: адверсарна втрата L_adv (eq. 15) + автоенкодерна L̂_C на oracle-представленні, побудованому з локальної ієрархії; жодної факторизації (R=2), індексу (R=1) чи структурного виводу (R=4). Абляція «w/o adversarial loss» (Table 3) ізолює саме цей доданок.
- **W=augmentation** (найближче; підказка індексу «local-hierarchy auxiliary signal + adversarial training» нестандартна) — oracle-представлення з істинною ко-появою міток = додатковий «вид» навчального прикладу; автори самі: без адверсарної втрати метод «degrades into a data augmentation method» (§5.3.1). Частота міток не використовується; вплив на хвіст — емпіричне спостереження, не механізм.
- **M=text**.

## 4. Датасети й масштаб
| Колекція | |Y| | Глибина | Avg |yᵢ| | Train / Dev / Test | Джерело |
|---|---|---|---|---|---|
| WOS | 141 | 2 | 2.0 | 30 070 / 7 518 / 9 397 | Table 1, §5.1 |
| NYT | 166 | 8 | 7.6 | 23 345 / 5 834 / 7 292 | Table 1, §5.1 |
| RCV1-V2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1, §5.1 |
**max_L:** 166 (NYT, Table 1; L_unit: усі вузли). NYT по рівнях: 4 / 27 / 51 / 47 / 37 міток (Fig. 4b, рівні 1–5 з 8).

## 5. Метрики та ключові числа (найкращий із 5 прогонів, §5.1; † p<0.05)
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro / Macro-F1, HiBERT → +HiAdv | 85.77 / 80.10 → 86.38 / 80.78 | WOS | Table 2 |
| Micro / Macro-F1, HiBERT → +HiAdv | 86.49 / 68.82 → 86.74 / 69.43 | RCV1-V2 | Table 2 |
| Micro / Macro-F1, HiBERT → +HiAdv | 79.49 / 68.40 → 79.56 / 69.30 | NYT | Table 2 |
| Micro / Macro-F1, HPT* → +HiAdv | 87.08 / 81.59 → 87.20 / 81.62 | WOS | Table 2 |
| Micro / Macro-F1, HPT* → +HiAdv | 86.96 / 69.25 → 87.36 / 69.62 | RCV1-V2 | Table 2 |
| Micro / Macro-F1, HPT* → +HiAdv (HBGL 80.47 / 70.19; HPT orig. 80.42 / 70.42) | 80.21 / 70.14 → 80.83 / 70.78 | NYT | Table 2 |
| Абляція (dev WOS): HiBERT / +HiAdv / w/o adv. loss / +contrastive | 86.90/80.82 · 87.10/81.36 · 86.57/80.61 · 86.49/79.46 | WOS dev | Table 3 |
| Абляція (dev WOS): HPT / +HiAdv / w/o adv. loss / +contrastive | 87.68/81.72 · 87.84/82.07 · 87.40/81.61 · 87.74/81.91 | WOS dev | Table 3 |
| Розріз за частотою (5 кластерів, dev NYT): | HiAdv «effective to all clusters and can promote rare classes such as “<20%” cluster for HPT and “20%-40%” cluster for HiBERT» | NYT dev | Fig. 4a, §5.3.3 (без чисел) |
| Розріз за глибиною: | «HiAdv mainly acts on deep layers (layers ≥ 4)» | NYT dev | Fig. 4b, §5.3.3 |
| Час/епоха, с: w/o HiAdv / w/ (наївно) / w/ (оптимізовано) | 560 / 1020 / 600 (HiBERT); 690 / 1380 / 810 (HPT) | NYT | Table 5, §5.3.4 |
| Зміна локальної ієрархії на dev NYT (часткова / порожня / хибна) | HPT «drops dramatically» без/з хибною ієрархією | NYT dev | Table 4, §5.3.2 |

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **адверсарна (BCE дискримінатора + L_adv генератора) + автоенкодерна реконструкція локальної ієрархії**, поверх плоскої BCE; джерело штрафу — **локальна ієрархія** (підграф істинних міток, ко-поява), не рівень/шлях/d_T; nₗ — ні; multi-label; max L = 166; partition — ні; текст; метрика приросту — Micro/Macro-F1 + кластери за частотою.
- §9 («задана таксономія як механізм хвоста при L≤10⁴»): прямий, але **якісний** доказ — Macro-F1 зростає більше за Micro-F1; на NYT найбільший ефект у кластерах <20 % (HPT) і 20–40 % (HiBERT) та на рівнях ≥4; числових значень по кластерах немає (лише Fig. 4); приріст Macro-F1 +0.03…+0.9 п.; «найкращий із 5 прогонів» — без std (T13).
- §8.1 (ролі): нове поняття «локальна vs глобальна ієрархія» — корисне для рубрики: глобальна → G, локальна → джерело сигналу для R=3.
- §7.8: адверсарний контур подвоює back-propagation; оптимізація до +7 % (HiBERT) / +17 % (HPT) часу (Table 5).
- §11 / T10: ті самі WOS/NYT/RCV1-V2, що у wang2022incorporating (Table 1).

## 7. Цитати ≤15 слів
- «ignore the sub-structure of ground-truth labels according to each input text» (Abstract)
- «the local hierarchy is beneficial for rare classes which have insufficient training data» (Abstract)
- «the promotion of our HiAdv has a positive correlation to the complexity of hierarchy» (§5.2.2)
- «HiAdv mainly acts on deep layers (layers ≥ 4)» (§5.3.3)

## 8. Розбіжності, застереження, зв'язки
- **R (конфлікт з індексом R=1):** «індекс швидкості» не відповідає тексту — структура не звужує кандидатів, а формує явні доданки втрат (адверсарний + реконструкція). Кодую R=3.
- **W:** підказка нестандартна; зведено до augmentation з поясненням; альтернатива — «none» (механізм не націлений на частоту).
- Прирости малі й нерівномірні: на WOS «nearly no improvement» (§5.2.2), на NYT (глибина 8) найбільші; HPT* — модифікована стратегія передбачення, «slightly lower» за оригінал (підпис Table 2), тому HPT*+HiAdv (70.78 Macro NYT) лише зрівнюється з оригінальним HPT (70.42) і HBGL (70.19).
- Статистика: «best results among 5 individual runs» (§5.1) — оптимістичний протокол; значущість p<0.05 заявлена без опису тесту.
- Fig. 4 — лише графік; кількісний приріст на хвості не відтворюваний з тексту.
- Код: https://github.com/wzh9969/HiAdv (§1) → code_available=true.
- Зв'язки: ті самі автори, що wang2022incorporating (HGCLR — тут бейзлайн і «local hierarchy as flat»); HBGL (Jiang 2022) — локальна ієрархія як послідовність; HPT (Wang 2022b) — базова модель.
