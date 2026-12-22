# gupta2022elias — ELIAS: End-to-End Learning to Index and Search in Large Output Spaces

**Бібл.:** Gupta N., Chen P. H., Yu H.-F., Hsieh C.-J., Dhillon I. S. ELIAS: End-to-End Learning to Index and Search in Large Output Spaces. NeurIPS 2022. arXiv: 2210.08410 · статус: verified (DBLP)
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–3, Додаток: Табл. 4–9, Fig. 5, 7)

## 1. Проблема, яку розв'язує
У партиційних XMC-методах індекс (мілке збалансоване дерево над мітками) ініціалізують кластеризацією за наперед заданими ознаками й **фіксують на весь час навчання** — «sub-optimal indexing structure» і межа якості пошуку (анотація). Мітка належить рівно одному кластеру, що погано для міток з мультимодальним розподілом входів (§1).

## 2. Метод
ELIAS замінює дерево на **зважений розріджений граф** «корінь → C кластерів → L міток» із навчаною матрицею суміжності A=[a_{c,ℓ}]∈ℝ^{C×L} (§3.2). Пошук: релевантність кластера ŝ_c=min(1, α·softmax(Ŵ_C φ(x))) (Eq. 1), top-b кластерів (beam; на навчанні до них додають кластер із найсильнішим ребром до кожної позитивної мітки), для всіх ребер обраних кластерів — оцінка шляху ŝ_{∅,c,ℓ}=ŝ_c·ŝ_{c,ℓ}, де ŝ_{c,ℓ}=min(1, β·softmax_ℓ(a_{c,·})) (Eq. 5); top-K шляхів → шортлист ŷ; фінальна оцінка p_ℓ=σ(w_ℓᵀφ(x))·ŷ_ℓ (§3.2). Втрати: L=L_c+λL_s — BCE по шортлисту + −Σ_{y_ℓ=1} log ŷ_ℓ (Eq. 7–8), тобто **параметри індексу входять у функцію втрат**. Двоетапне навчання (§3.4): етап 1 — звичайні взаємно виключні кластери balanced k-means за ознаками міток, A фіксована; ініціалізація розрідженої A — з матриці матчів M кластер×точка обчислюють A₀ і беруть top-κ міток на кластер (Eq. 9); етап 2 — спільне навчання енкодера BERT-base, Ŵ_C, A і W_L. Гібридизовано: навчений графовий індекс + трансформерний енкодер + OvA-класифікатори; ELIAS++ додає розріджені TF-IDF ознаки (Table 1).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| learned-index | learned | 3 | none | text | stated |
- **P=learned-index** — «index which is learned end-to-end with the final task objective»; мітка може мати ребра до кількох кластерів (перекриття як побічний наслідок).
- **G=learned** — ініціалізація balanced k-means за ознаками міток, далі навчання; зовнішня таксономія не використовується («we don't utilize these additional label features», Appendix, LF-AmazonTitles-131K).
- **R=3** — індексні параметри A, Ŵ_C стоять у втраті L_s (Eq. 8) і множником у p_ℓ (Eq. 7); одночасно індекс скорочує кандидатів (R=1 вторинно). Індекс-підказки конфліктували (1 vs 3) — див. §8.
- **W=none** — механізму хвоста немає; децильний аналіз показує найбільший приріст на головних мітках (Fig. 5).
- **M=text** — текстові бенчмарки (Table 5).

## 4. Датасети й масштаб
| Колекція | L | N (train) | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K | 131,073 | 294,805 | Table 5 (Appendix) |
| Amazon-670K | 670,091 | 490,449 | Table 5 |
| Wikipedia-500K | 501,070 | 1,779,881 | Table 5 |
| Amazon-3M | 2,812,281 | 1,717,899 | Table 5 |
**max_L:** 2,812,281 (Amazon-3M, Table 5, Appendix).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 ELIAS++ / ELIAS(d) / XR-Transformer | 53.02 / 50.63 / 50.11 | Amazon-670K | Table 1, §4 |
| P@1 ELIAS++ / ELIAS(d) / XR-Transformer | 81.26 / 79.00 / 79.40 | Wikipedia-500K | Table 1 |
| P@1 ELIAS++ / ELIAS(d) / XR-Transformer | 54.28 / 51.72 / 54.20 | Amazon-3M | Table 1 |
| P@1 ELIAS++ / ELIAS(d) | 40.13 / 39.14 | LF-AmazonTitles-131K | Table 1 |
| PSP@1 ELIAS++ vs XR-Transformer | 34.32 vs 36.16 | Amazon-670K | Table 1 |
| R@100 | «up to 4% better» than next best | Amazon-670K | §4, Fig. 5 |
| Training (1 GPU) / prediction / model | 37.6 h / 0.67 ms/pt / 5.9 GB | Amazon-3M | Table 6 (Appendix) |
| Гіперпараметри: C, κ, b | 8192, 1000, 20 (670K); 32768, 1000, 20 (3M) | — | Table 4 (Appendix) |

## 6. Що бере огляд
- §8.5 (T9): еталон **learned-index**: диз'юнктність — на етапі 1 так, на етапі 2 ні (розріджена A: кожен кластер обирає до κ міток; мітка може мати ребра до кількох кластерів); джерело подібності — ознаки міток (ініціалізація) → навчені ваги ребер; задана таксономія — ні; баланс — balanced k-means на етапі 1, на етапі 2 м'яка нормалізація ребер (softmax по рядку A з обрізанням β) «allows clusters to learn balanced label assignments» (§3.2); m — середня кількість кластерів на мітку показана лише графічно за децилями (Fig. 7b, число не надруковано); вартість — два етапи навчання, 10.1–37.6 h на 1 GPU (Table 6); хвіст — приріст R@100 у кожному децилі, найбільший на топ-2 децилях (головні мітки), гіпотеза: мультимодальність голови (§4).
- §5, §6 (T6): ⟨learned-index, learned, 3, none, text⟩, hybrid; теза «межа між деревом і пошуком стирається».
- §8.3: індекс як частина моделі; §13: критика Liu 2021 (не наскрізно; фіксоване λ і дублювання) — §2.

## 7. Цитати ≤15 слів
- «keep it fixed throughout the training procedure» (Abstract)
- «soft learnable parameters that are learned jointly with the rest of the ML model» (Abstract)
- «a label can potentially be assigned to multiple relevant clusters» (§1)
- «the most improvement come from the top 2 deciles representing the most popular labels» (§4)

## 8. Розбіжності, застереження, зв'язки
- Індекс-підказки: partition-ann та xmc-dense-llm R=1, xmc-tree-hybrid R=3. За текстом індексні параметри стоять у втраті (Eq. 7–8) і навчаються з нею → R=3 (головна), R=1 — вторинна роль на виводі.
- PSP@k ELIAS часто нижчі за XR-Transformer (Amazon-670K 34.32 vs 36.16; Amazon-3M 15.85 vs 20.52, Table 1) — приріст ELIAS зосереджено в голові, що узгоджується з Fig. 5.
- Мітки-ознаки (label features) LF-датасету не використовуються (Appendix) — тому ELIAS не є label-features методом.
- Код: https://github.com/nilesh2797/ELIAS (анотація).
