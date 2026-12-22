# chan2026whenlabels — HACE: When Labels Have Structure — Hierarchy-Aware Cross-Entropy (агрегація передбачень угору по дереву + предкове label smoothing)

**Бібл.:** Chan A., D'Ascenzo D., Cultrera di Montesano S. When Labels Have Structure: Improving Image Classification with Hierarchy-Aware Cross-Entropy. arXiv:2605.06274v1, 7 May 2026 (preprint). DOI: 10.48550/arxiv.2605.06274 · статус: verified (DataCite; конференційної версії не знайдено)
**Повний текст:** прочитано повністю (v1: анотація, §1–6, Табл. 1–6, дод. A.1–A.3; дод. A.4–A.8 — за посиланнями)

## 1. Проблема, яку розв'язує
Стандартна крос-ентропія (SCE) «treats all misclassifications equally, ignoring the semantic distances that a class hierarchy encodes» (Abstract, p. 1); прогрес у класифікації зображень ішов через архітектури/оптимізацію/дані, а «The classification objective itself has received far less attention» (§1, p. 1). У зорових задачах розмітка існує ЛИШЕ на листках, тому агрегація передбачень (HCE Cultrera di Montesano для клітинних онтологій з мітками на кількох рівнях) сама по собі не дає градієнта на внутрішніх вузлах, а структуровані м'які мітки (Bertinetto) залишаються розподілом лише над листками (§2, p. 3; §3.1–3.2, p. 4–5).

## 2. Метод
Та сама CE L = −Σ_i p(i) log q(i) (eq. 1, §3, p. 3), але обидві сторони розширено з n листків на всі N вузлів дерева. **(a) Prediction aggregation (q):** вихідний шар має N одиниць; q̂ = softmax(z) ∈ R^N; q*(i) = q̂(i) + Σ_{j∈D(i)} q̂(j) — імовірність вузла = маса всього піддерева (eq. 2, §3.1, p. 4); реалізовано як q* = R q̂ з матрицею досяжності R∈{0,1}^{N×N} (дод. A.2, eq. 6–7, p. 12), що гарантує ієрархічну узгодженість q*(i) ≥ q*(j) для нащадка j. **(b) Ancestral label smoothing (p):** крок 1 — необов'язкове звичайне (горизонтальне) label smoothing з ε (eq. 3, p. 5; можна замінити LCA-м'якими мітками Bertinetto); крок 2 — вертикальне: маса листка c передається вгору шляхом b_0=c,…,b_k=root як p*(b_j) += d(1−d)^j p̃(c), залишок — кореню (eq. 4, §3.2, p. 5); параметр «розведення» d∈(0,1], d=1 → без поширення; «decay is geometric with depth rather than LCA-based» (§2, p. 3). Автори наголошують, що кожен компонент окремо не дає «proper hierarchical loss» у режимі листкової розмітки (§3.1–3.2, p. 4–5). Вивід: top-1 «over leaf-level predictions» для порівнянності HACE (N виходів) із SCE (§4.4, p. 6). Два режими: end-to-end (6 архітектур: ResNet-18/34/50, ConvNeXt-T, ViT-B/16, Swin-T) і лінійне зондування над замороженими DINOv2-Large (§4.1, §4.3, p. 6). Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 (вторинно 2) | none | image | inferred (P, R, W) / stated (G, M) |
- **P=none** — один softmax над усіма N вузлами (максимум 1 011), без звуження кандидатів.
- **G=given-taxonomy** — «HACE requires a known class hierarchy» (§6, p. 10); таксономії датасетів: CIFAR-100 (20 суперкласів), FGVC (manufacturer→family→variant), NABirds (Table 1, p. 6; дод. A.3).
- **R=3 (головне)** — предкове label smoothing є явним структурно-зваженим доданком: ціль p* розподіляє масу d(1−d)^j по шляху предків (eq. 4) — це лінія «Gandalf soft targets / structured soft labels», яку рубрика відносить до R=3; саме воно створює градієнт на внутрішніх вузлах. **Вторинно R=2** — агрегація q* = R q̂ вбудовує path-consistency у параметризацію передбачення (жорстке обмеження q*(parent) ≥ q*(child), дод. A.2). Підказка індексу R=3 збережена.
- **W=none** — жодних механізмів хвоста; NABirds (555 листків, 23 929 train ≈ 43/клас) використовується без зважування.
- **M=image** — CIFAR-100, FGVC Aircraft, NABirds (Table 1, p. 6).

## 4. Датасети й масштаб
| Колекція | L (листків) | N вузлів усього | N (train / test) | Глибина (рівнів нижче кореня) | Джерело |
|---|---|---|---|---|---|
| CIFAR-100 | 100 | 120 | 50 000 / 10 000 | 2 | Table 1, p. 6 |
| FGVC Aircraft | 102 | 201 | 6 800 / 3 400 | 3 | Table 1, p. 6 |
| NABirds | 555 | 1 011 | 23 929 / 24 633 | 3 або 4 | Table 1, p. 6 |
**max_L:** 555 (Table 1, p. 6; L_unit: leaves; вихідний шар HACE має N=1 011 одиниць = all-nodes). Single-label (листкова розмітка).

## 5. Метрики та ключові числа
Метрики: top-1 accuracy над листковими передбаченнями (§4.4, p. 6); top-5 — дод. A.7; ієрархічної метрики важкості помилок НЕМАЄ — замість неї per-class accuracy на рівні family/manufacturer (§5.1.2, p. 8).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Top-1 end-to-end, HACE vs SCE, ResNet-50 | 80.62 vs 69.88 | FGVC | Table 2, p. 7 |
| Top-1 end-to-end, HACE vs SCE, ResNet-50 | 67.90 vs 59.07 | NABirds | Table 2, p. 7 |
| Top-1 end-to-end, HACE vs SCE, ConvNeXt-T | 50.74 vs 30.35 | NABirds | Table 2, p. 7 |
| Top-1 end-to-end, HACE vs SCE, ResNet-34 (один із 3 програшів) | 69.44 vs 71.01 | NABirds | Table 2, p. 7 |
| Перемог HACE над SCE / середній приріст / макс. спад (end-to-end) | 15 з 18 / +4.66 % / −1.57 % | 3 датасети × 6 архітектур | §5.1, p. 7 |
| Family-level per-class accuracy, HACE ≥ SCE (ResNet-50) | 59 із 70 родин, середній приріст +7.21 % | FGVC | §5.1.2, p. 8 |
| Top-1, ResNet-50: HACE / HACE+LS / SCE / SCE+LS / Soft label β=10 / β=30 / HXE α=0.2 / α=0.5 | 67.90 / 73.15 / 59.07 / 71.47 / 70.41 / 59.98 / 63.06 / 69.57 | NABirds (end-to-end) | Table 4, p. 9 |
| Top-1, ViT-B/16: HACE / HACE+LS / SCE (єдина архітектура, де LS шкодить HACE) | 29.16 / 17.53 / 27.44 | NABirds | Table 4, p. 9 |
| Linear probing DINOv2-L: HACE vs SCE vs HXE α=0.2 | 84.96 vs 83.50 vs 79.09 | NABirds | Table 5, p. 9 |
| Linear probing DINOv2-L: HACE vs SCE vs HXE α=0.2 | 58.97 vs 53.91 vs 49.81 | FGVC | Table 5, p. 9 |
| Linear probing DINOv2-L: HACE vs SCE | 96.90 vs 96.62 | CIFAR-100 | Table 5, p. 9 |
| Linear probing: перемог HACE над SCE по (датасет × d) / середній приріст | 17 із 18 / +1.59 % | 3 датасети × d∈{0.2,0.5,0.7} | §5.2.1, p. 9 |

## 6. Що бере огляд
- §8.4 / T8: рядок «HACE»: джерело штрафу — предкова м'яка ціль d(1−d)^j уздовж шляху листок→корінь + агрегація передбачень по піддеревах (обидві сторони CE); d_T у втраті — НІ (спад геометричний за глибиною на шляху, не міжкласова відстань/LCA; автори явно протиставляють себе LCA-м'яким міткам, §2, p. 3); n_l — ні; single-label; max L = 555 листків / 1 011 вузлів; partition — ні; image; метрика приросту — top-1 accuracy (НЕ mistake severity!) — 15/18 виграшів, +4.66 % (Table 2), лінійне зондування +2.18 % над найкращою базою (Table 5).
- §8.4 (лінія HXE/soft labels, найновіша, 2026): пряме порівняння з HXE (α=0.2/0.5) і LCA-soft-labels (β=10/30) у однакових умовах (Table 4, p. 9; Table 5) — HXE програє навіть SCE при лінійному зондуванні (79.09 vs 83.50 на NABirds), soft labels β=30 нестабільні (59.98 при SCE 59.07).
- §7.4 / §7.6: режим «заморожений енкодер DINOv2-L + лінійна голова» (Table 5) — найближчий до XMC-конвеєрів «щільний енкодер + лінійні OvA-класифікатори»; там приріст стабільний, але скромний (+1.59 % середньо).
- §8.6 (імпліцитна структура): агрегація q* = R q̂ — легка форма path-consistency без окремих голів на рівень (контраст із garg2022learning, де голова на кожному рівні).
- §12 / T12: застереження — оцінювання лише top-1; ієрархічні метрики (severity, HierDist@k) не наводяться, тож рядок HACE у T8 не має «приросту за ієрархічною метрикою», лише за точністю листків і family-level accuracy.
- §13: обмеження авторів — потрібна відома ієрархія; d — додатковий гіперпараметр; теорія оптимального предкового згладжування відкрита (§6, p. 10).

## 7. Цитати ≤15 слів
- «The classification objective itself has received far less attention» (§1, p. 1)
- «the decay is geometric with depth rather than LCA-based» (§2, p. 3)
- «neither is sufficient on its own in the leaf-only supervision regime» (§3, p. 4)
- «gains that grow with the depth and irregularity of the class hierarchy» (§6, p. 9)
- «HACE requires a known class hierarchy, which may not always be available» (§6, p. 10)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ підтверджена; R=2-елемент (агрегація = path-consistency) зафіксовано як вторинний. max_L: індекс 555 = Table 1, p. 6 (leaves); all-nodes = 1 011.
- uses_tree_distance=false: у втраті немає d_T між класами — лише глибина j на власному шляху предків; це відрізняє HACE від liang2023/garnot2021/ge2021 (числова d_T) і зближує з garg2022 (лише відношення батько–дитина).
- Кілька результатів у Table 4 (p. 9) для ConvNeXt-T — 0.94/1.00/0.59/0.47 (soft label, HXE) — фактично колапс навчання; три прогони SCE на FGVC дали near-zero accuracy через «adjusted» learning rate (§5.1.1, p. 7–8). Порівняння «best across d and LR pairings» (Table 2, 5) обирає максимум по 6 конфігураціях HACE проти 4 SCE — асиметрія відбору, авторами не обговорена.
- Приріст залежить від архітектури: ViT-B/16 на NABirds/FGVC має 20–29 % top-1 в end-to-end (Table 2) — режим недонавчання; висновки про «gains grow with hierarchy depth» спираються на 3 датасети з глибиною ≤4.
- Індекс каже «FGVC-Aircraft: 201 nodes» — Table 1: 102 листки / 201 вузол; узгоджено.
- Зв'язки: cultrera2025hce (агрегація для клітинних онтологій — джерело компонента (a)); bertinetto2020making (HXE, soft labels — базові лінії); szegedy2016 label smoothing; muller2019 (коли LS допомагає); kobs2020 SimLoss; garg2022learning / liang2023inducing (та сама мета, але з ієрархічними метриками, яких тут немає).
- Код: не згадано в тексті (github/URL відсутні) → code_available=false.
