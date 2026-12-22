# yan2023text2tree — Text2Tree: вирівнювання текстових представлень до дерева міток ICD для незбалансованої медичної класифікації (сурогатна схожість SSL + mixup за несхожістю DML)

**Бібл.:** Yan J., Gao H., Zhang K., Liu W., Chen D. Z., Wu J., Chen J. Text2Tree: Aligning Text Representation to the Label Tree Hierarchy for Imbalanced Medical Classification. Findings of EMNLP 2023, pp. 7705–7720. DOI: 10.18653/v1/2023.findings-emnlp.517 · arXiv: 2311.16650 · статус: verified (Crossref; авторство «Kai Zhang» підтверджено заголовком PDF)
**Повний текст:** прочитано повністю (arXiv v1, 28 Nov 2023; посилання — на таблиці/рівняння/секції).

## 1. Проблема, яку розв'язує
Медичні тексти «are often extremely imbalanced and scarce» (Abstract): у PubMed-100 «the top-10 labels account for 40.2% of the total label amount, while the rarest 50 labels occupy only 23.8%» (§3.2); у MIMIC-III 4 115 із 8 692 кодів ICD-9 трапляються <6 разів (§3.2, за Yang 2022). Класичні методи дисбалансу (ре-семплінг, ре-зважування, focal, mixup) «overly focused on data in rare categories» (§1) і не використовують внутрішньої структури міток; для рідкісної мітки |P(i)| у SupCon «tends to be zero» — контрастивного сигналу немає (§3.2). Ідея: дерево кодів ICD «contains prior knowledge on disease label similarity that can guide data reuse from other labels» (Fig. 1).

## 2. Метод
Framework-agnostic навчальний алгоритм над BERT (flat-класифікація на найнижчому рівні ICD/MeSH; ієрархія — ЛИШЕ в навчанні). (1) **HLR** (§3.1, Fig. 2): каскадні шари уваги з масками з дерева кодів — код i збирає представлення hᵢ від батька p і сиблінгів; лише суміжні рівні (0–1, 1–2, 2–3) взаємодіють; вкладення кодів ініціалізуються випадково й навчаються. (2) **SSL** (§3.2): схожість зразків Sim(i,j) = cos(h_{yᵢ}, h_{yⱼ}) (eq. 7; для мультимітки — середнє по кодах); контрастивна втрата, де КОЖЕН інший зразок батчу — «potentially positive surrogate anchor» з вагою Sim (eq. 8); доведено, що L_ssl = L_scl + L_right (eq. 9): SupCon + додатковий член від зразків з ІНШИМИ, але близькими в дереві мітками — «relief the data scarcity issue on rare disease labels». (3) **DML** (§3.3): mixup, де λ = 0.5(1+Sim(i,j)) (eq. 10) замість Beta — більша частка несхожого зразка, без гіперпараметрів. Загальна втрата L = (1−λ)L_ce + λL_ssl (eq. 11); градієнт через eq. 10 відрізано. Гібридизації в сенсі рубрики немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | augmentation | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — плоский класифікатор над листковими кодами; розбиття немає.
- **G=given-taxonomy** — дерево кодів ICD-10 (in-house, MIMIC-III після конвертації ICD-9→ICD-10) і 3-рівнева MeSH (PubMed) (§4.1); маски каскадної уваги задаються деревом.
- **R=3** (проти підказки індексу R=1) — структура входить як явний множник у втрату: Sim(i,j) з ієрархічно-обізнаних представлень міток зважує сурогатні позитиви у контрастивному члені (eq. 8) і задає λ у mixup (eq. 10); ані звуження кандидатів (R=1), ані факторизації (R=2), ані структурного виводу (R=4).
- **W=augmentation** (найближче; підказка індексу «hierarchy-guided sample reuse/mixup for rare labels» нестандартна) — DML — інтерполяційна аугментація; SSL — «data reuse from other labels» через зважування пар (можна читати як reweighting контрастивних пар). Частота nₗ у втрату не входить.
- **M=text** (клінічні записи, анотації PubMed).

## 4. Датасети й масштаб
| Колекція | N | |Y| | Avg токенів | Avg міток | Режим | Джерело |
|---|---|---|---|---|---|---|
| MIMIC-III (ICD-9→ICD-10, підмножина) | 11.4K | 33 | 450.61 | 4.01 | multi-label | Table 1, §4.1 |
| PubMed (top-100 3-рівневих MeSH) | 50.0K | 100 | 122.88 | 8.52 | multi-label | Table 1, §4.1 |
| Dermatology (in-house, ICD-10) | 20.5K | 59 | 44.97 | – | multi-class | Table 1 |
| Gastroenterology (in-house, ICD-10) | 35.0K | 35 | 58.31 | – | multi-class | Table 1 |
| Inpatient (in-house, ICD-10) | 2.6K | 98 | 69.22 | – | multi-class | Table 1 |
**max_L:** 100 (PubMed, Table 1; L_unit: листкові мітки класифікації; вузли дерева вищих рівнів у |Y| не входять). Глибина використовуваного дерева — 3 рівні під коренем (Fig. 2; «3-level MeSH»). **Хвіст:** PubMed — top-10 міток = 40.2 % маси, 50 найрідкісніших = 23.8 % (§3.2); Inpatient — «most diseases have less than 30 records» (Appendix A); частка міток <5 прикладів не надрукована.

## 5. Метрики та ключові числа (Macro-F1 / Micro-F1, Table 2, §4.2)
| Метод | MIMIC-III | PubMed | Dermato. | Gastro. | Inpatient |
|---|---|---|---|---|---|
| Finetune | 42.22 / 51.65 | 57.17 / 65.30 | 53.93 / 56.31 | 47.64 / 50.52 | 71.22 / 71.12 |
| Найкращий бейзлайн (Macro) | DBLoss 44.27 / 53.69 | MixUp 58.29 / 65.82 | SupCon 54.69 / 56.83 | HGCLR 48.53 / 51.70 | SupCon 73.44 / 73.43 |
| HGCLR / HPT (HTC-методи) | 41.59 / 41.32 Macro | 55.77 / 57.64 | 53.34 / 53.82 | 48.53 / 47.58 | 71.07 / 73.08 |
| **Text2Tree** | **44.75 / 53.60** | **58.70 / 66.10** | **55.23 / 57.27** | **48.88 / 51.26** | 73.01 / 72.77 |
- Приріст Macro-F1 над Finetune (обчислено): +2.53 / +1.53 / +1.30 / +1.24 / +1.79; найкращий Macro-F1 на 4 з 5 наборів, топ-3 за обома метриками на всіх (§4.2).
- Абляція (Table 3, Macro/Micro): MIMIC-III 44.75/53.60 → w/o SSL 43.63/52.90 → w/o DML 43.64/51.99 → w/o HLR (=SupCon+MixUp) 43.07/52.47; PubMed 58.70/66.10 → 57.15/65.27 → 57.25/65.53 → 57.90/65.57.
- **Рідкісні мітки (Fig. 4, §4.5, PubMed, групи міток за зростанням частоти; лише графік):** усі методи покращують найрідкіснішу групу (мітки 1–10), але DBLoss/FocalLoss «sacrificing generalization ability on more frequent labels»; SupCon — «conservative improvement on rare labels (labels 1~50)»; Text2Tree — «the best choice for the rarest labels» зі стабільним приростом на всіх групах.

## 6. Що бере огляд
- §8.4 / T8: форма втрати — **контрастивна з м'якими сурогатними позитивами (SupCon-узагальнення) + mixup**; джерело штрафу — косинусна схожість ІЄРАРХІЧНО-ОБІЗНАНИХ представлень міток (каскадна увага по дереву ICD), не рівень/шлях; d_T у втраті — ні (схожість навчена, data-driven — «surrogate anchor selection is data-driven», §3.2); nₗ — ні; mixed multi-label / multi-class; max L = 100; partition — ні; текст; метрика приросту — Macro/Micro-F1 + групи міток за частотою.
- §9 (ключове свідчення «задана таксономія як механізм хвоста при L≤10⁴»): єдина робота пакета, де таксономія прямо використовується як апарат ПЕРЕНЕСЕННЯ ДАНИХ між сусідніми мітками (сурогатні позитиви, mixup), а не як обмеження узгодженості; приріст Macro-F1 +1.2…+2.5 п. і найкраща поведінка на найрідкісніших мітках (Fig. 4, якісно). Масштаб L≤100 — нижня межа осі «масштаб».
- §8.1 (ролі): контрприклад до HTC-моделей — HGCLR/HPT на тих самих даних не кращі за finetune (Table 2): «extra higher level labels in HGCLR training loss» (§4.1) не допомагають листковій класифікації.
- §11 / T10: три in-house EMR-набори (недоступні) + MIMIC-III (33) + PubMed-100; PubMed: top-10 = 40.2 % маси міток.
- Для CPV: пряма аналогія — коди ICD-10 ↔ коди ДК 021:2015 (сусіди по дереву як донори прикладів для рідкісних класів).

## 7. Цитати ≤15 слів
- «only utilizes internal label hierarchy in training deep learning models» (Abstract)
- «contains prior knowledge on disease label similarity that can guide data reuse» (Fig. 1)
- «treats any other sample in a batch as a potentially positive surrogate anchor» (§3.2)
- «Text2Tree … is the best choice for the rarest labels» (§4.5)

## 8. Розбіжності, застереження, зв'язки
- **R (конфлікт з індексом R=1):** «індекс швидкості» не відповідає тексту — структура зважує члени втрати (eq. 8, 10); кодую R=3.
- **W:** підказка нестандартна; зведено до augmentation (DML) з приміткою про reweighting пар (SSL).
- **uses_tree_distance=false строго:** на відміну від peng2021hierarchical (вкладення з блукань ЛИШЕ по таксономії), тут представлення міток навчаються end-to-end з класифікаційним сигналом, тож Sim — не функція дерева.
- **Авторство:** заголовок PDF — «Kai Zhang» (Zhejiang University, School of Medicine) — знімає сумнів індексу щодо порядку імені/прізвища.
- Три з п'яти наборів — приватні EMR; MIMIC-III використано як підмножину з 33 класами (спосіб відбору — Appendix A, не читано); L_unit ≠ повний простір ICD.
- Числа без std/кількості прогонів у Table 2 (гіперпараметри — grid search, §4.1) — T13.
- Код: https://github.com/jyansir/Text2Tree (Abstract) → code_available=true.
- Зв'язки: SupCon (Khosla 2020) — окремий випадок SSL; HGCLR (wang2022incorporating) і HPT — бейзлайни; DBLoss (Huang 2021) — довгохвоста мультиміткова втрата.
