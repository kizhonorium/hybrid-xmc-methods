# ge2021embedding — DOT: Embedding Semantic Hierarchy in Discrete Optimal Transport for Risk Minimization (OT-втрата з наземною метрикою = tree induced error)

**Бібл.:** Ge Y., Li S., Li X., Fan F., Xie W., You J., Liu X. Embedding Semantic Hierarchy in Discrete Optimal Transport for Risk Minimization. ICASSP 2021, pp. 2835–2839. DOI: 10.1109/ICASSP39728.2021.9414891 · arXiv:2105.00101v1 · статус: verified (Crossref; r2-venue-checks 2026-09-07)
**Повний текст:** прочитано повністю (arXiv v1, 4 стор. + літ.: анотація, §1–4, Табл. 1–4, Рис. 1–3)

## 1. Проблема, яку розв'язує
CE «can essentially ignore the risk of misclassification which is usually measured by the distance between the prediction and label in a semantic hierarchical tree» (Abstract, p. 1): переплутати півня з совою і з реактивним літаком — одна й та сама помилка (Fig. 1, p. 1). Попередні ієрархічні класифікатори (TSS, DARTS, RMGA — локальний класифікатор у кожному нелистковому вузлі; TDKL, HSRM — спільна оптимізація дерева) вимагають складної архітектури/логіки виводу (§1, p. 1; §3, p. 4).

## 2. Метод
Дискретна OT-відстань між softmax-передбаченням s∈R^N і цільовою гістограмою t з наземною матрицею D∈R^{N×N} (eq. 1, §2, p. 2). Наземна відстань d_ij = **TIE** (tree induced error) = |L_y|+|L_ŷ|−2|L_y∩L_ŷ| — кількість ребер на шляху між вузлами дерева (p. 1–2, Fig. 2), із можливим розширенням D_ij = f(d_ij), f — лінійна/зростаюча (p-й степінь, Huber) (§2.1, p. 3). **Теорема 1:** при one-hot цілі оптимальний план єдиний — уся маса йде в клас j*, і втрата вироджується у зважену суму L = Σ_i s_i f(d_{i,j*}) (eq. 2, p. 3) з точним обчисленням O(N) (p. 3); градієнт Σ_i s'_i f(d_{i,j*}) — «soft attention» по сусідніх класах j* (p. 3). **Багатозадачність (§2.2, p. 3):** спільні згорткові ознаки, окрема FC-гілка на кожен рівень ієрархії з DOT-втратою; сумарна E = Σ_l λ_l L_l, ваги λ_l = log|V^l| − log|V| за «information gain» (eq. 3, p. 3). Вивід — лише листкова гілка з argmax («the same inference speed as the vanilla CE-loss version», p. 4); downpour-MAP по дереву згадано як опцію. Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | inferred (P, R, W) / stated (G, M) |
- **P=none** — повний softmax над N класами на кожному рівні; вивід — листкова гілка без звуження кандидатів.
- **G=given-taxonomy** — «The ground distance matrix can be pre-defined following a priori of hierarchical semantic risk» (Abstract); семантичні дерева датасетів (WordNet-ImageNet із 19 рівнями, Stanford Cars Make→Model→Year) (§3, p. 3).
- **R=3** — структура входить у втрату як числова наземна метрика OT (TIE, d_T), тобто явний структурно-зважений штраф понад плоский softmax (eq. 2); порівневі гілки з інформаційними вагами λ_l — додатковий R=3-доданок; факторизації/обмеженого декодування немає (вивід — плоский argmax листків), тож не R=2/R=4.
- **W=none** — жодних механізмів хвоста; випадкові розбиття 50/30/20 (p. 4).
- **M=image** — PASCAL VOC, Stanford Cars, Caltech256, ImageNet 1k/10k (§3, p. 3).

## 4. Датасети й масштаб
| Колекція | L (листків) | N (зразків) | Рівнів |V| | Джерело |
|---|---|---|---|---|
| PASCAL VOC | 20 | 34 828 | 5 | §3 Datasets, p. 3 |
| Stanford Cars | 196 | 16 185 | 3 | §3, p. 3 |
| Caltech256 | 256 | 30 607 | 3 | §3, p. 3 |
| ImageNet 1k | 1 000 | 1 321 167 | 19 | §3, p. 3 |
| ImageNet 10K (протокол LMM [5]) | не надруковано | не надруковано | не надруковано | Table 4, p. 4 |
**max_L:** 1 000 (§3, p. 3; L_unit: leaves). ImageNet 10K використано (Table 4), але кількість класів у статті не надрукована. Single-label.

## 5. Метрики та ключові числа
Метрики: TIE (tree induced error, ↓) як ієрархічна метрика; top-1 accuracy; top-k error на ImageNet 10K; середнє по 10 випадкових розбиттях (§3, p. 4).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| TIE, L_dij (HSRM: 2.798; TSS: 3.287) | 2.710 | ImageNet 1k | Table 1, p. 3 |
| TIE, L_dij (HSRM: 1.840; CSMSE: 1.826) | 1.722 | PASCAL VOC | Table 1, p. 3 |
| TIE, L_dij (HSRM: 2.732) | 2.637 | Stanford Cars | Table 1, p. 3 |
| TIE, L_dij (HSRM: 1.498) | 1.365 | Caltech256 | Table 1, p. 3 |
| TIE, Softmax+CE vs L_dij | 3.522±0.016 vs 2.710±0.009 | ImageNet 1k | Table 2, p. 3 |
| TIE, Softmax+CE vs L_dij | 2.358±0.013 vs 1.722±0.009 | PASCAL VOC | Table 2, p. 3 |
| TIE, L_dij leaf-only / equal / info-gain | 2.735 / 2.729 / 2.710 | ImageNet 1k | Table 1, p. 3 |
| Top-1, L_dij (HSRM: 57.85 %; RMGA: 57.38 %) | 58.83 % | ImageNet 1k | Table 3, p. 4 |
| Top-1, L_dij (HSRM: 84.01 %) | 85.32 % | Caltech256 | Table 3, p. 4 |
| Top-1 / top-5 / top-10 error, L_dij (Vanilla CE: 70.30 / 47.99 / 39.20; LMM: 69.50 / 46.88 / 38.07) | 68.22 / 45.65 / 37.10 % | ImageNet 10K | Table 4, p. 4 |
| Складність точного розв'язку OT при one-hot цілі | O(N) | — | §2.1, p. 3 |

## 6. Що бере огляд
- §8.4 / T8: рядок «DOT (OT + TIE)»: джерело штрафу — наземна метрика оптимального транспорту = відстань у дереві (TIE), плюс порівневі гілки з інформаційними вагами; d_T у втраті — ТАК (пряма числова d_T як вартість перенесення маси, eq. 2); n_l — ні; single-label; max L = 1 000 (ImageNet 10K без надрукованого L); partition — ні; image; метрика приросту — TIE (2.710 vs 3.522 CE на ImageNet 1k, Table 2) при кращому top-1 (58.83 vs 57.85 HSRM, Table 3).
- §8.4: «транспортна» альтернатива HXE/soft-labels: при one-hot цілі OT-втрата зводиться до лінійної згортки softmax із вектором відстаней до істини (eq. 2) — по суті, це втрата «очікувана відстань в дереві», еквівалентна за формою CRM-ризику Karthik et al., але застосована в навчанні, а не на виводі (моє спостереження). Пряме продовження Wasserstein-loss Frogner et al. 2015 [18] для таксономій.
- §12 / T12: TIE (Dekel et al.) як метрика — шлях у дереві між передбаченням і істиною; припущення — єдина мітка, задане дерево; альтернатива LCA-висоті Bertinetto-лінії.
- §7.8 / T7: O(N) на приклад — така сама вартість, як CE; вивід без додаткової структури.
- §11 / T10: ImageNet 1k як 19-рівнева WordNet-ієрархія; ImageNet 10K (протокол LMM).

## 7. Цитати ≤15 слів
- «the CE loss can essentially ignore the risk of misclassification» (Abstract, p. 1)
- «The ground distance matrix can be pre-defined following a priori of hierarchical semantic risk» (Abstract, p. 1)
- «The exact solution of Eq. (2) can be computed with a complexity of O(N)» (§2.1, p. 3)
- «our DOT only uses the leaf level branch in the testing stage» (§3, p. 4)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ підтверджена; max_L: індекс 1000 = §3, p. 3 (ImageNet 10K — L не надруковано; індексна примітка про це збігається).
- Внутрішня неузгодженість: метод описано як заздалегідь задану матрицю D з TIE, але тричі сказано, що матриця «is adaptively learned» / «adaptively learn the ground metric» на навчальній вибірці (§2.1, p. 2; §3, p. 4) — механізм адаптації не описаний. Фіксую; кодую G=given-taxonomy за описаним механізмом (TIE із семантичного дерева).
- Формула ваг λ_l = log|V^l| − log|V| з |V^l| = |V| − l (eq. 3, p. 3) дає від'ємні значення при друкованому визначенні — ймовірна помилка запису; сенс («information gain» — важливіші верхні рівні) зрозумілий із тексту.
- Розбиття 50/30/20 випадкові (p. 4) — результати ImageNet 1k непорівнянні зі стандартними val-протоколами; ImageNet 10K — «the same protocol and backbone network in LMM» (Table 4 caption, p. 4), backbone не названо в тексті.
- Розширення: Xie et al., Neurocomputing 2023 (DOI 10.1016/j.neucom.2023.01.093) — інший перший автор/назва, не злито (індексна примітка r2-venue-checks).
- Зв'язки: frogner2015wasserstein (OT-втрата з наземною метрикою над мітками — прямий попередник), dekel2004 (TIE), karthik2021crm (той самий ризик E[d_T] — але на виводі), bertinetto2020making (альтернативна HXE/soft-labels; не порівнюються), liang2023inducing цитує цю роботу як [18] серед hierarchy-aware losses; HSRM/RMGA/TDKL/TSS/DARTS — базові лінії «локальних класифікаторів».
- Код: не згадано → code_available=false.
