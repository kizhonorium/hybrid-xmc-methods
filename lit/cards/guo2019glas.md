# guo2019glas — GLaS: Breaking the Glass Ceiling for Embedding-Based Classifiers (низьковимірне вбудовування + регуляризатор «граф Лапласа + spread-out» над матрицею вбудовувань міток за ко-окурентністю)

**Бібл.:** Guo C., Mousavi A., Wu X., Holtmann-Rice D. N., Kale S., Reddi S. J., Kumar S. Breaking the Glass Ceiling for Embedding-Based Classifiers for Large Output Spaces. NeurIPS 2019, pp. 4944–4954 · статус: verified (NeurIPS page + DBLP; DOI відсутній)
**Повний текст:** прочитано повністю (основний текст 9 с.: анотація, §1–5, Алгоритми 1–2, Табл. 1–4, Fig. 1–2; додаток із Табл. 5 (статистика колекцій) і доведеннями — НЕ входить до текстового файлу)

## 1. Проблема, яку розв'язує
Вбудовувальні нейронні класифікатори «are currently not competitive with sparse linear and tree-based methods» у XMC; поширене пояснення — «low-dimensional bottleneck» (Abstract, p. 1). Автори спростовують це: Theorem 2.1 (p. 5) — при ≤ s релевантних мітках на приклад існує вбудовування розмірності d = O(min{s log(K|S|), s² log K}) з ідеальною точністю на S; емпірично (Fig. 1, p. 4) базова модель на AmazonCat-13K досягає майже 100 % точності навчання, але «has severely overfitted to the training set» (p. 4). Отже, причина — перенавчання, а ліки — регуляризація/аугментація.

## 2. Метод
Модель (§2, p. 4): нелінійна (ReLU) функція вбудовування φ_w: R^D → R^d і лінійний класифікатор V ∈ R^{d×K} (стовпці — вбудовування міток v_y); оцінка h(x) = φ_w(x)ᵀV; маржинальна втрата (eq. 1) зі стохастичним підсемплюванням міток. Регуляризація (§3): (a) нормування ваг і вбудовувань на сферу (§3.1, p. 6); (b) **GLaS** (§3.2, p. 6): з матриці міток Y будується ко-окурентність A = YᵀY, Z = diag(A); умовні частоти AZ⁻¹ = F(y|y′); регуляризатор ℓ_GLaS = (1/K²)‖VᵀV − ½(AZ⁻¹ + Z⁻¹A)‖²_F (eq. 3, p. 6) — «we would like their embeddings v_y and v_y′ to reflect this co-occurrence pattern»; при нульових кореляціях зводиться до spread-out; доведено (p. 7), що ℓ_GLaS = ℓ_Laplacian + ℓ_spreadout: графовий Лаплас над двочастковим графом приклад–мітка (Fig. 2, p. 7) зближує вбудовування міток, що часто зустрічаються разом, а spread-out розштовхує решту (інакше Лаплас має тривіальний розв'язок «усі мітки в одну точку», p. 7); O(K²) обчислюється стохастично на B×B підматриці пакета (Algorithm 2, рядки 15–18, p. 7); (c) input dropout ρ (§3.3, p. 7) — «can be interpreted as data augmentation». Вивід — MIPS (кластерні деревні індекси, апаратне прискорення), <10 мс до кількох мільйонів міток (p. 9). Гібридизації немає — чиста вбудовувальна модель; структура над мітками — лише у ВТРАТІ.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | learned | 3 | none | text | stated (P, G, R, M) / inferred (W) |
- **P=none** — усі K міток оцінюються одним добутком φ(x)ᵀV; жодного розбиття; MIPS — лише прискорення виводу (p. 9).
- **G=learned** — граф міток = ко-окурентність A = YᵀY, «estimate the degree of occurrence between labels from training data» (§3.2, p. 6); двочастковий граф приклад–мітка (Fig. 2, p. 7). Задана таксономія не використовується (Wikipedia/Amazon-категорії — як плоскі мітки).
- **R=3** — явний доданок втрат λ·ℓ_GLaS (Algorithm 2, рядок 18: L ← L + ℓ_GLaS(VᵀV, U), p. 7), зважений структурою (U — B×B підматриця ко-окурентності), додається до структурно-сліпої маржинальної втрати; жодної факторизації чи індексу. Обидві підказки індексу — R=3; узгоджено.
- **W=none** — тіл хвоста прямо не адресовано: «without any adjustment of our training loss or procedure» (§4, p. 9); PSP@k — лише метрика; input dropout — загальна аугментація проти перенавчання, не хвостовий механізм. Неявний перенос статистичної сили від частих до рідкісних ко-окурентних міток — властивість R=3-доданка.
- **M=text** — розріджені BoW-ознаки AmazonCat-13K, Amazon-670K, WikiLSHTC-325K, Delicious-200K, EURLex-4K, Wikipedia-500K (§4, p. 8).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| AmazonCat-13K, WikiLSHTC-325K, Amazon-670K, Delicious-200K, EURLex-4K, Wikipedia-500K | не надруковано (Table 5 у додатку, відсутньому в тексті) | — | §4, p. 8; Table 3, p. 9 |
**max_L:** Amazon-670K — «the dataset with the largest number of labels» (§4, p. 9); точне L у доступному тексті не надруковано; за репозиторієм XMC (як у prabhu2018parabel Table 1 / mittal2021decaf Table 7) Amazon-670K = 670 091, Wikipedia-500K = 501 070 — крос-джерельно, позначити в T13. Індекс — null («hundreds of thousands of labels», Abstract). Хвіст: частки не надруковано; «tail labels … make up the majority of the whole label set» (p. 9).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 за регуляризатором: None / GLaS / Spread-out / Gravity | 92.34 / 94.21 / 93.34 / 93.42 | AmazonCat-13K | Table 1, p. 8 |
| P@1: лінійне vs нелінійне (ReLU) вбудовування; d = 256 / 512 / 1024 | 91.77 vs 94.21; 93.24 / 93.82 / 94.21 | AmazonCat-13K | Table 1, p. 8 |
| Розрив узагальнення (train − test): без / з GLaS | 6.89 → 4.56 (99.23/92.34 → 98.77/94.21) | AmazonCat-13K | Table 2, p. 8 |
| Розрив узагальнення: без / з GLaS | 53.68 → 49.78 (test 44.53 → 46.32) | Amazon-670K | Table 2, p. 8 |
| P@1 / P@3 / P@5 (SLEEC 54.83 / 33.42 / 23.85; PfastreXML 56.05) | 65.46 / 45.44 / 34.51 | WikiLSHTC-325K | Table 3, p. 9 |
| P@1 / P@3 / P@5 (SLEEC 35.05; XML-CNN 35.39; PfastreXML 39.46) | 46.38 / 42.09 / 38.56 | Amazon-670K | Table 3, p. 9 |
| P@1 / P@3 / P@5 (SLEEC 48.2; XML-CNN 59.85; PfastreXML 59.52) | 69.91 / 49.08 / 38.35 | Wikipedia-500K | Table 3, p. 9 |
| P@1 (SLEEC 47.85 — краще; softmax-CE замість маржі) | 46.4 | Delicious-200K | Table 3, p. 9; §4, p. 8 |
| P@1 (SLEEC 79.26 — краще) | 77.5 | EURLex-4K | Table 3, p. 9 |
| PSP@1 / PSP@3 / PSP@5 (Parabel 25.43 / 29.43 / 32.85; PfastreXML 29.30; SLEEC 20.62) | 38.94 / 39.72 / 41.24 | Amazon-670K | Table 4, p. 9 |
| PSP@1 / PSP@3 / PSP@5 (Parabel 26.76 / 33.27 / 37.36; PfastreXML 30.66) | 46.22 / 46.15 / 47.28 | WikiLSHTC-325K | Table 4, p. 9 |
| PSP@1 (PfastreXML 69.52; Parabel 50.93 — обидва краще) | 47.53 | AmazonCat-13K | Table 4, p. 9 |
| PSP@1 (PfastreXML 43.86; Parabel 36.36) | 49.77 | EURLex-4K | Table 4, p. 9 |
| Абсолютний приріст PSP@1 над найкращим попереднім | +9.6 п. | Amazon-670K | §4, p. 9 |
| Складність навчання / виводу | O(d Σ_x nnz(x)); MIPS <10 мс до кількох млн міток, <1 мс при <100K | — | §4, p. 9 |
| Розмірність (теорія) | d = O(min{s log(K|S|), s² log K}) | — | Theorem 2.1, p. 5 |

## 6. Що бере огляд
- §7.2 (вбудовування): ключовий «ревізіоністський» результат — вузьке горло розмірності не є обмеженням (Theorem 2.1), проблема — перенавчання; GLaS повертає вбудовувальні методи в число конкурентних на 325K–670K міток.
- §7.5 / §8.4 / §8.6 / T8: канонічний приклад ІМПЛІЦИТНОЇ структури міток як доданка втрат без дерева: джерело штрафу — ко-окурентність A = YᵀY (умовні частоти, арифметичне середнє F(y|y′), F(y′|y)); метрика d_T — ні (граф, не дерево); n_l враховано неявно через нормування Z⁻¹; мультиміткова; max L — Amazon-670K; не в partition-конвеєрі; модальність — текст; приріст — Table 1 (p. 8): +1.87 п. P@1 над відсутністю регуляризації, +0.87 над spread-out; Table 4 — +9.6 п. PSP@1 на Amazon-670K.
- §7.3 / T6: ⟨none, learned, 3, none, text⟩; hybrid=false (чиста вбудовувальна модель; MIPS лише на виводі); partition_pipeline=false.
- §9: хвостова перевага (PSP@1 38.94 vs 25.43 Parabel на Amazon-670K) досягнута «without any adjustment of our training loss» (p. 9) — але на AmazonCat-13K PSP@1 GLaS (47.53) поступається PfastreXML (69.52) і Parabel (50.93) — Table 4; фіксувати обидва.
- §12 / T12: P@k, PSP@k (визначення у виносках 3–4, p. 8–9); Delicious-200K навчали з softmax-CE замість маржинальної втрати (p. 8) — метрична неоднорідність.
- §14 (обмеження огляду): статистика колекцій — у недоступному додатку; код не був публічним станом на 2021 (DECAF, §4, p. 5).

## 7. Цитати ≤15 слів
- «overfitting is the root cause of the poor performance of embedding-based methods» (Abstract, p. 1)
- «It is a natural generalization from the graph Laplacian and spread-out regularizers» (Abstract, p. 1)
- «estimate the degree of occurrence between labels from training data and explicitly model it» (§3.2, p. 6)
- «makes the label embeddings consistent with the connectivity pattern of label nodes» (§3.2, p. 7)
- «without any adjustment of our training loss or procedure» (§4, p. 9)
- «On the dataset with the largest number of labels Amazon-670K» (§4, p. 9)

## 8. Розбіжності, застереження, зв'язки
- Кодування повністю збігається з обома підказками індексу (xmc-classic, xmc-tree-hybrid): ⟨none, learned, 3, none, text⟩.
- Індекс axes=hybrid; за рубрикою — не гібрид (одна вбудовувальна модель, індексу/дерева як компонента методу немає) → hybrid=false; description_uk індексу («місток між 7.2 і гібридами») — коректна роль.
- max_L: точні L не надруковані (Table 5 у додатку відсутня у lit/text); Amazon-670K названо найбільшою (p. 9); 670 091 — крос-джерельне число з репозиторію XMC (prabhu2018parabel Table 1). Для T13 — позначка.
- Table 3/4 у текстовому файлі обрізані праворуч (колонки DiSMEC/Parabel/PD-Sparse у Table 3 не видно); твердження «matches or outperforms all previous work … except Delicious-200K and EURLex-4K» — з тексту (§4, p. 8), не перевірено по всіх колонках.
- Delicious-200K навчено з іншою втратою (softmax-CE), ніж решта (маржинальна, eq. 1) — p. 8.
- Наступники: ECLARE (2021) переносить ідею графу ко-окурентності в архітектуру (GALE), DEXA (2023) — у жорстке зв'язування параметрів; GLaS лишається єдиним у пакеті, де структура живе виключно у ВТРАТІ.
- Код: у тексті посилання немає; DECAF (2021): «their code was not publicly available» → code_available=false.
