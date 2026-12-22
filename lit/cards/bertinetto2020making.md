# bertinetto2020making — Making Better Mistakes: Leveraging Class Hierarchies with Deep Networks

**Бібл.:** Bertinetto L., Mueller R., Tertikas K., Samangooei S., Lord N. A. Making Better Mistakes: Leveraging Class Hierarchies with Deep Networks. CVPR 2020, pp. 12503–12512. DOI: 10.1109/cvpr42600.2020.01252 · arXiv:1912.09393 · статус: verified
**Повний текст:** прочитано повністю (локальний pdftotext -layout, arXiv v2; вибірково: анотація, §2–§4, Table 1, висновки; сторінки — за розбиттям arXiv-версії)

## 1. Проблема, яку розв'язує
Стандартні top-k метрики та крос-ентропія трактують усі хибні класи як однаково погані. «Тяжкість помилки» (mistake severity) — висота найменшого спільного предка (lowest common ancestor, LCA) між передбаченим та істинним класом у таксономії — за 2012–2017 майже не змінилась, хоча top-1 помилка різко впала (Fig. 1, p. 1). Задача: змусити глибоку мережу «робити кращі помилки», спираючись на задане дерево класів, і повернути в обіг ієрархічні метрики оцінювання.

## 2. Метод (механізм)
Дві прості модифікації крос-ентропії для single-label класифікації зображень (§3, p. 4), архітектура не змінюється (ResNet-18, один softmax над усіма класами, §4.2, p. 6):
1. **Ієрархічна крос-ентропія (hierarchical cross-entropy, HXE), §3.1.** Імовірність листка факторизується вздовж шляху лист→корінь у добуток умовних імовірностей p(C^(l) | C^(l+1)) (Eq. 2–3), а втрата — зважена сума −Σ_l λ(C^(l))·log p(C^(l) | C^(l+1)) (Eq. 4). Вага ребра λ(C) = exp(−α·h(C)) експоненційно спадає з глибиною h(C) вузла (Eq. 5): помилки глибше в дереві караються слабше; α задає перевагу «загальної» інформації над «дрібнозернистою». Автори зазначають, що це НЕ еквівалентно перезважуванню крос-ентропії за класами (p. 4).
2. **М'які мітки (soft labels), §3.2.** One-hot ціль замінюється розподілом y^soft_A(C) ∝ exp(−β·d(A,C)) (Eq. 7), де d(A,C) — висота LCA(A,C), поділена на висоту дерева; втрата — звичайна крос-ентропія з м'якою ціллю (Eq. 6). β→∞ повертає one-hot.
Штраф у HXE походить від шляху/глибини; у soft labels — від відстані LCA у дереві. Жодного розбиття простору міток, жодного індексу — «чиста» роль R=3. Не гібрид.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | stated |
- **P=none:** один softmax над усіма 608/1010 класами, кандидатів ніхто не скорочує (§4.2, p. 6).
- **G=given-taxonomy:** WordNet-ієрархія (tieredImageNet-H, підправлена до дерева висотою 13) та біологічна таксономія iNaturalist'19 (§4.1, p. 5).
- **R=3:** ієрархія входить у функцію втрат — як ваги ребер уздовж шляху (HXE) або як відстань LCA у м'яких цілях; стаття сама відносить це до «hierarchical losses» (§2.2, p. 3; §3, p. 4).
- **W=none:** частота класів n_l ніде не фігурує; довгий хвіст не обговорюється.
- **M=image:** класифікація зображень.
Додатково: hybrid=false; uses_tree_distance=true (LCA-висота у soft labels та в усіх ієрархічних метриках); uses_given_taxonomy=true; multilabel=false; partition_pipeline=false.

## 4. Датасети й масштаб
| Колекція | L | N | Джерело (таблиця/сторінка) |
|---|---|---|---|
| tieredImageNet-H | 608 | — | §4.1, p. 5 («a tree of height 13 covering 608 classes») |
| iNaturalist'19 | 1010 | — | §4.1, p. 5 («8-level complete tree spanning 1010 classes») |
**max_L:** 1010 (§4.1, p. 5). Кількість зображень N у прочитаних фрагментах не надрукована.

## 5. Метрики та ключові числа
Три сімейства метрик (§4.2, p. 6): top-1 error; *hierarchical distance of a mistake* (середня висота LCA між істиною та передбаченням лише на помилках); *average hierarchical distance of top-k* (середня висота LCA до кожного з k найімовірніших класів, k∈{1,5,20}).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Hier. dist. mistake / Top-1 error, CE | 6.97 / 31.58 | tieredImageNet-H | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, HXE α=0.5 | 6.58 / 37.24 | tieredImageNet-H | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, soft labels β=5 | 6.62 / 37.29 | tieredImageNet-H | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, soft labels β=30 | 6.98 / 31.72 | tieredImageNet-H | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, CE | 2.43 / 44.04 | iNaturalist-19 | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, HXE α=0.5 | 2.16 / 52.06 | iNaturalist-19 | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, soft labels β=10 | 2.10 / 55.54 | iNaturalist-19 | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, soft labels β=30 | 2.35 / 44.00 | iNaturalist-19 | Table 1, p. 8 |
| Hier. dist. mistake / Top-1 error, Barz & Denzler | 2.11 / 60.11 | iNaturalist-19 | Table 1, p. 8 |
Приріст міряли зниженням середньої висоти LCA при контрольованій top-1 помилці (криві компромісу, Fig. 3–4, pp. 6–7). Видно ціну: найбільше зниження тяжкості (HXE α=0.5, soft labels β=5/10) коштує +5–11 п.п. top-1 помилки.

## 6. Що бере огляд
- **§3.4, §8.4 (T8):** канонічні форми R=3 для single-label — втрата вздовж шляху з експоненційним спадом за глибиною (HXE) і м'яка ціль за відстанню LCA. Стовпці T8: джерело штрафу = шлях/глибина (HXE) або LCA-відстань (soft labels); d_T — так; n_l — ні; single-label; max L = 1010; partition-конвеєр — ні; модальність — image; колекції — tieredImageNet-H, iNaturalist'19; метрика приросту — LCA-height severity (hier. dist. of mistake, avg hier. dist.@k).
- **§12 (T12):** висота LCA як метрика тяжкості помилки — бачить відстань у дереві, але сліпа до рідкісності (n_l).
- **§10:** симетрія «зображення ↔ текст» у механізмах R=3; головне джерело з боку зображень.
- **§6 (T6):** ⟨none, given-taxonomy, 3, none, image⟩, не гібрид.
- **§11.2 (T10):** tieredImageNet-H (608, дерево h=13) та iNaturalist'19 (1010, 8 рівнів) як ієрархічні image-колекції.
- **§13:** масштаб L≤10^3, single-label, поза partition-конвеєром — підтверджує прогалину «структурно-зважена втрата при L≥10^5».

## 7. Цитати ≤15 слів
- "two simple modifications of the cross-entropy loss which outperform the prior art" — Abstract, p. 1.
- "an inherent tension between performance in the top-1 sense and in the hierarchical sense" — §4.3, p. 7.
- "it appears that it is possible to make better mistakes" — §5 Conclusion, p. 8.

## 8. Розбіжності, застереження, зв'язки
- Три підказки індексу (hier-losses, metrics-eval, multimodal) збігаються за P/G/R/W/M; «конфлікт» лише в написанні G (WordNet vs таксономія iNat) — обидві задані ззовні → given-taxonomy.
- Експеримент з рандомізованою ієрархією (Fig. 5, §4.3, p. 8): при випадковій структурі виграш зникає — структура має бути семантично змістовною; аргумент для CPV як «справжньої» таксономії.
- HXE вимагає ДЕРЕВА, не DAG: граф WordNet для tieredImageNet підправляли (§4.1, p. 5) — застереження для GO-подібних DAG (giunchiglia2020coherent, xu2026improving) і плюс для CPV (дерево).
- karthik2021nocost прямо критикує ці результати: виграш у severity досягається переважно за рахунок top-1, і його можна отримати без перенавчання (CRM на виводі, R=4).
- Код: PyTorch, посилання в §1 (p. 2).

---
## Сайдкар: `lit/cards/bertinetto2020making.json`
