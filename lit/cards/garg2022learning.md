# garg2022learning — HAF: Learning Hierarchy Aware Features for Reducing Mistake Severity (порівневі голови + JSD-узгодженість + геометрична узгодженість ваг)

**Бібл.:** Garg A., Sani D., Anand S. Learning Hierarchy Aware Features for Reducing Mistake Severity. ECCV 2022 (LNCS), pp. 252–267. DOI: 10.1007/978-3-031-20053-3_15 · arXiv:2207.12646 · статус: verified (arxiv-api; DOI Crossref)
**Повний текст:** прочитано повністю (arXiv v1: анотація, §1–6, Табл. 1–6, Рис. 1–3)

## 1. Проблема, яку розв'язує
Крос-ентропія «treat all misclassifications equally» (§1, p. 1), тоді як таксономія (WordNet, біологічна ієрархія iNaturalist) задає різну важкість помилок через LCA. Попередні ієрархічно-чутливі втрати Bertinetto et al. — HXE та soft-labels — знижують важкість помилки ціною зростання top-1 error (§1, p. 2); CRM (Karthik et al.) виправляє це post-hoc на виводі, але не змінює представлення (§1, p. 2–3); Chang et al. розбивають вектор ознак по рівнях, що «limits its scalability to larger hierarchies» (§1, p. 3). Мета: знизити mistake severity, зберігши top-1 error, навчальним (training-time) способом.

## 2. Метод
Дерево міток із H+1 рівнями, корінь ігнорується; спільний енкодер f_φ і окремий лінійний класифікатор g^h на кожному рівні h∈[1,H] (§3, p. 5). Чотири доданки, L_total = L_CEfine + L_shc + L_m + L_gc (§3.4, p. 7):
1. **L_CEfine** — звичайна CE лише на найтоншому рівні H (eq. 1, p. 5); ground truth використовується ЛИШЕ на листках.
2. **L_shc (Soft Hierarchical Consistency)** — для кожного грубого класу A∈C^{h−1} ціль = сума передбачених імовірностей його підкласів на рівні h (eq. 2, p. 6, маргіналізація через задане дерево); грубий класифікатор g^{h−1} навчається мінімізацією JSD між своїм передбаченням і цією м'якою ціллю, підсумованою по всіх парах сусідніх рівнів (eq. 3, p. 6). Автори прямо протиставляють це soft-labels Bertinetto, які «are designed using the LCA-based distance» (p. 6), — тут м'яка ціль випливає з передбачень тонкого класифікатора, а не з числової відстані в дереві.
3. **L_m** — парний margin-loss над JSD між передбаченнями зразків із різними мітками на грубих рівнях (eq. 4, p. 7), лише на рівнях h∈[k,H−1].
4. **L_gc (Geometric Consistency)** — ваги нормовані; вага суперкласу підтягується косинусом до нормованої суми ваг його підкласів (eq. 5, p. 7).
Вивід — argmax тонкого класифікатора (додатково перевіряється з CRM). Гібридизації в сенсі рубрики немає: одна нейромережа, без індексу/дерева як обчислювальної структури.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | stated (G, M) / inferred (P, R, W) |
- **P=none** — простір міток не розбивається; повний softmax над усіма листками (eq. 1) плюс softmax на кожному рівні; жодного кандидатного звуження.
- **G=given-taxonomy** — «Label hierarchies are often available apriori» (Abstract); таксономії взято з [16] для CIFAR-100 і з Bertinetto [4] для iNaturalist-19 / tieredImageNet-H (§4.1, p. 8; WordNet для tiered).
- **R=3** — структура входить як явні додаткові доданки втрат (L_shc, L_m, L_gc), зважені структурою (батьківсько-дочірні відношення визначають маргіналізацію eq. 2 та цільові ваги eq. 5) понад стандартну CE на листках. Елемент R=2 (жорстке обмеження) відсутній: маргіналізація eq. 2 — це м'яка ціль для допоміжних голів, тонкий класифікатор нею не обмежується, а вивід — плоский argmax.
- **W=none** — жодних механізмів для рідкісних класів; iNaturalist-19 і tieredImageNet-H використовуються як у [4], без reweighting/propensity.
- **M=image** — CIFAR-100, iNaturalist-19, tieredImageNet-H (Table 1, p. 8); backbone WideResNet-28-2 / ResNet-18 (§4.2, p. 8).

## 4. Датасети й масштаб
| Колекція | L (класів-листків) | N (train / val / test) | Рівнів | Джерело |
|---|---|---|---|---|
| CIFAR-100 | 100 | 45 000 / 5 000 / 10 000 | 6 | Table 1, p. 8 |
| iNaturalist-19 | 1 010 | 187 385 / 40 121 / 40 737 | 8 | Table 1, p. 8 |
| tieredImageNet-H | 608 | 425 600 / 15 200 / 15 200 | 13 | Table 1, p. 8 |
**max_L:** 1 010 (Table 1, p. 8; L_unit: leaves — «#Classes» = найтонший рівень, за яким рахують top-1). Однобіткова (single-label) постановка.

## 5. Метрики та ключові числа
Метрики — як у Bertinetto [4] і Karthik [14]: top-1 error; average mistake severity (середня LCA-відстань між істинним і передбаченим класом лише на помилкових зразках); hierarchical distance @k (§4.1, p. 8).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top-1 err / mistake severity / hier-dist@1, HAF (CE: 22.27 / 2.35 / 0.52) | 22.27 / 2.24 / 0.50 | CIFAR-100 | Table 2, p. 10 |
| Hier-dist@5 / @20, HAF (CE: 2.24 / 3.17) | 1.41 / 2.64 | CIFAR-100 | Table 2, p. 10 |
| Top-1 err / mistake severity / hier-dist@1, HAF (CE: 36.44 / 2.39 / 0.87) | 36.40 / 2.28 / 0.83 | iNaturalist-19 | Table 3, p. 10 |
| Hier-dist@5 / @20, HAF (CE: 1.97 / 3.25) | 1.62 / 2.55 | iNaturalist-19 | Table 3, p. 10 |
| Top-1 err, HXE α=0.6 / Soft-labels β=4 (ціна ієрархічних втрат) | 45.45 / 74.70 | iNaturalist-19 | Table 3, p. 10 |
| Top-1 err / mistake severity / hier-dist@1, HAF (CE: 30.60 / 7.05 / 2.16) | 30.50 / 7.03 / 2.14 | tieredImageNet-H | Table 4, p. 11 |
| Top-1 err / mistake severity, HAF + CRM (CE + CRM: 36.51 / 2.33) | 36.48 / 2.25 | iNaturalist-19 | Table 3, p. 10 (нижній блок) |
| Ablation: CE → +L_shc → +L_shc+L_gc → +L_shc+L_m → повний HAF, mistake severity | 2.37 → 2.36 → 2.32 → 2.24 → 2.22 | CIFAR-100 | Table 5, p. 12 |
| Ablation: те саме, mistake severity | 2.39 → 2.34 → 2.32 → 2.31 → 2.27 | iNaturalist-19 | Table 5, p. 12 |

## 6. Що бере огляд
- §8.4 / T8: рядок «HAF»: джерело штрафу — узгодженість грубих голів із маргіналізованими тонкими передбаченнями (JSD) + margin + геометрія ваг; d_T у втраті — НІ (числова LCA-відстань лише в метриках оцінювання, §4.1); n_l — не враховує; single-label; max L = 1 010 (leaves); partition-конвеєр — ні; модальність image; метрика приросту — mistake severity / hier-dist@k при незмінному top-1.
- §8.4: ключове емпіричне спостереження для огляду — HXE/soft-labels купують ієрархічну якість ціною top-1 (Table 3: soft-labels β=4 → 74.70 % error проти 36.44 % у CE); HAF та CRM це усувають; CRM (R=4, post-hoc) «almost always improves the mistake severity» у поєднанні з будь-якою втратою (§1, p. 2) — аргумент, що роль виводу (R=4) щонайменше не менша за роль втрати (R=3).
- §12 / T12: набір метрик mistake severity + hier-dist@k (Bertinetto-лінія) — припущення: одна істинна мітка, дерево із рівномірною глибиною листків (LCA-висота як відстань).
- §8.1: приклад «given-taxonomy + R=3» для зорових задач у T6; аргумент масштабованості — розбиття вектора ознак (Chang et al.) погіршується з ростом кількості рівнів (13 рівнів у tiered), тоді як HAF від кількості рівнів не залежить (§4.3, p. 11).

## 7. Цитати ≤15 слів
- «Conventional classifiers trained with the cross-entropy loss treat all misclassifications equally» (§1, p. 1)
- «HAF is a training time approach that improves the mistakes while maintaining top-1 error» (Abstract, p. 1)
- «the feature vector partitioning limits its scalability to larger hierarchies» (§1, p. 3; про Chang et al.)
- «We use the ground truth labels only at the finest level of the hierarchy» (§3.1, p. 5)
- «HAF scales well with large label hierarchies» (§1, contributions, p. 3)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ — підтверджена текстом; конфлікту немає.
- max_L: індекс 1010 = текст (Table 1, p. 8). Одиниця — листки; загальна кількість вузлів дерева в статті не надрукована.
- uses_tree_distance=false: LCA-відстань фігурує ТІЛЬКИ в метриках оцінювання (§4.1); всі три структурні доданки втрат (eq. 2–5) використовують лише відношення батько–діти, без числової d_T. Автори явно відмежовуються від LCA-зважених soft-labels [4] (p. 6).
- partition_pipeline=false: усі класифікатори — повні softmax на своєму рівні; немає ані звуження кандидатів, ані навчання індексу.
- Дрібна розбіжність: HAF на CIFAR-100 у Table 2 (p. 10) — 22.27 top-1 / 2.24 severity, у Table 5 (p. 12) — 22.25 / 2.22; CE — 22.27 vs 22.11. Схоже, різні прогони; не згладжую.
- «Мistake severity» HAF на tieredImageNet-H (7.03) практично не відрізняється від CE (7.05, Table 4, p. 11) — приріст на найглибшій (13 рівнів) ієрархії мінімальний; хвостових метрик немає.
- Зв'язки: пряме порівняння з HXE, soft-labels (bertinetto2020making), CRM (karthik2021), Chang et al. (feature partition) на тих самих датасетах; liang2023inducing (HAFrame) пізніше переймає ті ж три датасети і той самий протокол метрик.
- Код: https://github.com/07Agarg/HAF (Abstract) → code_available=true.
