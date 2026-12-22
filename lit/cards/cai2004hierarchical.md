# cai2004hierarchical — Hierarchical Document Categorization with Support Vector Machines (структурований SVM з таксономічною вартістю помилки)

**Бібл.:** Cai L., Hofmann T. Hierarchical document categorization with support vector machines. CIKM 2004, pp. 78–87. DOI: 10.1145/1031171.1031186 · статус: verified (Crossref).
**Повний текст:** недоступний (ACM 403; `lit/text/cai2004hierarchical.txt` відсутній; фактів у `lit/facts/` немає). Картка — з анотації індексу (`index.json`: abstract, description_uk, notes) і з характеристик у ПОВНИХ текстах gopal2013recursive (як [6]) та mao2019hilap. Усі твердження нижче — вторинні; числа з первинного джерела відсутні.

## 1. Проблема, яку розв'язує
Плоска категоризація ігнорує таксономію: помилка між далекими категоріями карається так само, як між сиблінгами. Стаття вводить формулювання HTC як навчання зі структурованим виходом: великомаржинний (SVM) класифікатор, чий дискримінант розкладається за шляхом у таксономії, а маржа/втрата масштабується таксономічною вартістю помилки (index.json: abstract). Домен — «categories of laws and patents» (mao2019hilap, §5, p. 9, цитує Cai & Hofmann 2004 серед робіт про патенти) — узгоджується з приміткою індексу про WIPO-alpha (неперевірено).

## 2. Метод (за вторинними джерелами)
Належить до сімейства глобальних структурованих моделей: «the discriminant functions take the contributions from all nodes along the path to the root, and the model parameters are jointly learned to minimize a global loss over the hierarchy» (gopal2013recursive, §1, p. 2, про [31],[6],[26],[9],[7]); «Hierarchical-SVM (Cai and Hofmann, 2004; Qiu et al., 2009) generalizes Support Vector Machine (SVM) learning based on discriminant functions that are structured in a way that mirrors the label hierarchy» (mao2019hilap, §5, p. 9). Втрата — cost-sensitive: вартість помилки виводиться з таксономії, тож «errors between distant categories are penalised more than errors between siblings» (index.json: abstract). Обмеження, названі наступниками: «Hierarchical-SVM only supports balanced tree» (mao2019hilap, §5, p. 9); маржинні обмеження між правильним і неправильним передбаченням ускладнюють паралелізацію — HR-SVM відмовляється від них саме заради масштабу (gopal2013recursive, §2, p. 3); «unrealistic assumptions» щодо структури ієрархії й міток об'єктів (mao2019hilap, §1, p. 2). Гібридизації немає (лінійний структурований SVM).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | text | inferred (анотація + вторинні тексти) |
- **P=none** — один спільний структурований класифікатор над усією таксономією; розбиття простору міток немає (index.json: abstract; gopal2013recursive §1, p. 2 — «global loss over the hierarchy»).
- **G=given-taxonomy** — задана таксономія документів (патентна за index.json: notes, неперевірено; mao2019hilap §5, p. 9 — «laws and patents»).
- **R=3** — явний структурно-зважений доданок: втрата/маржа масштабується таксономічною вартістю помилки (index.json: abstract) — «taxonomy margin» є взірцем R=3 у рубриці. Вторинно R=2: дискримінант факторизується за шляхом («contributions from all nodes along the path to the root», gopal2013recursive §1, p. 2).
- **W=none** — жодних свідчень про перезважування чи роботу з хвостом.
- **M=text** — документи (патенти) (index.json: abstract, notes).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| WIPO-alpha (патентна таксономія) — неперевірено | null | null | index.json: notes («commonly reported as WIPO-alpha … unverified here») |
**max_L:** null — не надруковано в доступних джерелах. Постановка — multi-class, single-path (index.json: notes).

## 5. Метрики та ключові числа
Первинних чисел немає. Вторинні свідчення про масштабованість сімейства: HSVM (Tsochantaridis et al. 2006 — сусідня структурована модель, [31]) у Gopal & Yang 2013 навчається лише на CLEF (87 класів) і LSHTC-small (1 563), «about 86x slower» за HR-SVM на LSHTC-small і «could not even be trained successfully» на решті (gopal2013recursive, §5.2, p. 7; Table 3–4, pp. 8–9). Це характеризує клас структурованих SVM, до якого належить Cai & Hofmann 2004, а не саму статтю.

## 6. Що бере огляд
- §5 (еволюція): генеалогічна точка «структуровані SVM» (2004) для ієрархічно-обізнаних втрат у текстовій класифікації; наступники — HR-SVM (регуляризатор замість маржинних обмежень, 2013), HiMatch (ярусна маржа, 2021).
- §8.4 / T8: джерело штрафу — таксономічна вартість помилки, що масштабує маржу (cost-sensitive margin); d_T — так, за анотацією («distant > siblings»; неперевірено в тексті); n_l — ні; single-label; max L — null; partition-конвеєр — ні; текст; метрика приросту — невідома.
- §7.1 / T6: ⟨none, given-taxonomy, 3, none, text⟩; hybrid=false.
- §8.2 (межа масштабу): аргумент «структуровані SVM не масштабуються» — лише через вторинне свідчення Gopal & Yang 2013 (HSVM/OT до 1 563 класів).
- T13: WIPO-alpha і L — позначити як «неперевірено».

## 7. Цитати ≤15 слів (усі — з вторинних джерел)
- «the discriminant functions take the contributions from all nodes along the path to the root» (gopal2013recursive, §1, p. 2, про [6] та ін.)
- «discriminant functions that are structured in a way that mirrors the label hierarchy» (mao2019hilap, §5, p. 9)
- «Hierarchical-SVM only supports balanced tree» (mao2019hilap, §5, p. 9)
- «often make unrealistic assumptions (Cai and Hofmann, 2004)» (mao2019hilap, §1, p. 2)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 3, none, text⟩ прийнята без змін; coding_source=inferred, бо первинного тексту немає.
- uses_tree_distance=true — ЛИШЕ за анотацією індексу; підлягає перевірці за оригіналом (форма вартості: відстань у дереві чи глибина спільного предка).
- Датасет і L не підтверджені; будь-яке число для T8/T10 з цієї статті потребує первинного джерела.
- Gopal & Yang 2013 (§2, p. 3) протиставляють HR-SVM моделям [31],[6],[4],[40]: «there are no constraints that maximizes the margin between correct and incorrect predictions» — ключ до того, чому лінія R=3 після 2013 переходить від структурованої маржі до регуляризатора.
- Mao 2019 (§1, p. 2) ставить HiLAP як модель «no constraints on the structure of the hierarchy or the labels of the objects (Cai and Hofmann, 2004)» — тобто Cai & Hofmann обмежені збалансованим деревом і single-path.
