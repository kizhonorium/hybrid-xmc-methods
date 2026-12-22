# ramzi2022hierarchical — HAPPIER: Hierarchical Average Precision Training for Pertinent Image Retrieval (H-AP: AP з релевантністю за рівнем спільного предка + гладкий сурогат + кластерна втрата)

**Бібл.:** Ramzi E., Audebert N., Thome N., Rambour C., Bitot X. Hierarchical Average Precision Training for Pertinent Image Retrieval. ECCV 2022 (LNCS), pp. 250–266. DOI: 10.1007/978-3-031-19781-9_15 · arXiv:2207.04873v2 · статус: verified (arxiv-api; DOI Crossref)
**Повний текст:** прочитано повністю (arXiv v2 з додатком: анотація, §1–5, Табл. 1–6, дод. A–B, Табл. 7–9)

## 1. Проблема, яку розв'язує
Пошук зображень оцінюють AP / Recall@k, що «are limited to binary labels and do not take into account errors' severity» (Abstract, p. 1): для запиту «Brown Bear» «Polar bear» релевантніший за «Butterfly», але AP обох ранжувань однаковий (0.9) (§1, p. 1–2, Fig. 1). NDCG-сурогати (LambdaRank, SoftRank, ApproxNDCG) — без гарантій, не є нижніми/верхніми межами, і NDCG «does not relate easily» до AP (§2.2, p. 4); ієрархічна втрата CSL (Sun et al.) — ad hoc проксі-метод, не оптимізує метрику (p. 4).

## 2. Метод
Задане дерево концептів з L рівнями розбиває множину знайдених екземплярів на L+1 диз'юнктних підмножин Ω^(l) за рівнем найближчого спільного предка з запитом (§3, p. 4–5). **Релевантність:** rel(k) = (l/L)^α / |Ω^(l)| для k∈Ω^(l) (eq. 4, p. 7) — монотонно спадає при підйомі по дереву; α=1 для метрики, α>1 (5 на SOP, 3 на iNat) — варіант HAPPIER_F із наголосом на тонкому рівні (p. 7, p. 11). **H-rank** (eq. 2, p. 6): H-rank(k)=rel(k)+Σ_j min(rel(k),rel(j))·H(s_j−s_k) — «min(rel(k), rel(j)) corresponds to seeking the closest ancestor shared by instance k and j with the query» (p. 6). **H-AP** (eq. 3, p. 6) = Σ_k H-rank(k)/rank(k), нормована на Σ rel(k); при L=1 збігається з AP (p. 7); зважена сума AP по рівнях — окремий випадок (p. 7). **Навчання (§3.2, p. 7–8):** L_H-AP=1−H-AP переписується через H-rank_> та rank_<; сурогат L^s_H-AP — кусково-лінійна апроксимація H-rank_> і сигмоїдна rank_< — доведена верхня межа L_H-AP (p. 8, дод. A.3); плюс **кластерна втрата** L_clust (eq. 6, p. 8) — proxy-NCA по тонкому класу, що фіксує спільний референс між батчами; L_HAPPIER=(1−λ)L^s_H-AP+λL_clust (p. 8). Модель — ResNet-50/34, ранжування за косинусом вкладень (§4.1, p. 9). Гібридизації в сенсі рубрики немає (один енкодер + проксі); індексу/дерева як обчислювальної структури немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | none | image | inferred (P, R, W) / stated (G, M) |
- **P=none** — ранжування всієї бази за косинусом, без звуження кандидатів; єдине «розбиття» — на класи релевантності Ω^(l) відносно запиту, не розбиття простору міток.
- **G=given-taxonomy** — «we assume that we have access to a hierarchical tree defining semantic similarities» (§3, p. 4): SOP (2 рівні), біологічна таксономія iNat-2018 (7 рівнів), DyML (3 рівні) (§4.1, p. 9).
- **R=3** — структура входить у ВТРАТУ як числове градуювання релевантності за рівнем LCA ((l/L)^α, eq. 4) усередині H-rank/H-AP-сурогату; це явний структурно-зважений доданок понад бінарне ранжування (варіант «taxonomy margin/зважений ранжувальний штраф»). Не R=2 (немає факторизації/жорсткого обмеження) і не R=4 (вивід — плоске ранжування за косинусом).
- **W=none** — жодних propensity/reweighting; клас-збалансоване семплювання батчів (4 екземпляри на клас, дод. B, p. 30) — стандартна практика metric learning, не механізм хвоста.
- **M=image** — SOP, iNaturalist-2018, DyML-Vehicle/Animal/Product (§4.1, p. 9).

## 4. Датасети й масштаб
| Колекція | L (тонких міток) | N (зображень) | Глибина | Джерело |
|---|---|---|---|---|
| Stanford Online Products (SOP) | 22 634 object-Id / 12 coarse | 120 053 | 2 | дод. B.1, p. 28 |
| iNaturalist-2018 (iNat-base / iNat-full) | 8 142 видів | 461 939 | 2 / 7 | дод. B.1, p. 29; §4.1, p. 9 |
| DyML-Vehicle (train / test) | 36 301 / 8 183 fine; 89/127 middle; 5/6 coarse | 343.1K / 63.5K | 3 | Table 8, p. 30 |
| DyML-Animal (train / test) | 495 / 162 fine; 28/17; 5/5 | 407.8K / 11.3K | 3 | Table 8, p. 30 |
| DyML-Product (train / test) | 1 609 / 315 fine; 169/37; 36/6 | 747.1K / 1.5K | 3 | Table 8, p. 30 |
**max_L:** 36 301 (Table 8, p. 30; DyML-Vehicle, тонкі класи train). L_unit: fine-grained retrieval labels (ідентифікатори екземплярів, як SOP «objects (Id)»), НЕ семантичні класи; найбільша семантична таксономія — iNat-full: 8 142 листки, 7 рівнів (дод. B.1, p. 29). Single-label (один тонкий клас на зображення), релевантність багаторівнева.

## 5. Метрики та ключові числа
Метрики (§4.1, p. 9): H-AP (eq. 3), ASI (Average Set Intersection), NDCG — на SOP/iNat; AP на кожному рівні; на DyML — mAP, ASI, R@1 по рівнях з усередненням (H-AP/NDCG на DyML неможливі: «the hierarchical tree is not available on the test set», p. 9).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| H-AP / ASI / NDCG, HAPPIER (найкращий fine-only ROADMAP: 43.3 / 19.1 / 77.9; CSL: 52.8 / 57.9 / 88.1) | 59.4 / 65.9 / 91.5 | SOP | Table 1, p. 10 |
| H-AP / ASI / NDCG, HAPPIER (Smooth-AP: 41.3 / 64.2 / 91.9; CSL: 50.1 / 89.3 / 96.7) | 54.3 / 89.3 / 96.9 | iNat-base | Table 1, p. 10 |
| H-AP / ASI / NDCG, HAPPIER (Smooth-AP: 37.2 / 60.1 / 90.1; ΣNSM: 46.9 / 74.2 / 93.8) | 47.9 / 87.2 / 93.8 | iNat-full | Table 1, p. 10 |
| mAP / ASI / R@1, HAPPIER (ΣNSM: 32.0 / 45.7 / 89.4) | 37.0 / 49.8 / 89.1 | DyML-Vehicle | Table 2, p. 10 |
| mAP / ASI / R@1, HAPPIER (ΣNSM: 36.8 / 46.9 / 60.8) | 38.0 / 47.9 / 63.7 | DyML-Product | Table 2, p. 10 |
| R@1 / AP_fine / AP_coarse, HAPPIER vs HAPPIER_F vs ROADMAP | 81.0/60.4/58.4 vs 81.8/62.2/36.0 vs 82.2/62.5/12.9 | SOP | Table 3, p. 11 |
| R@1 / AP_fine / AP_coarse, HAPPIER vs HAPPIER_F vs NSM | 70.7/36.7/88.6 vs 71.0/37.8/78.8 vs 70.2/37.6/38.8 | iNat-base | Table 3, p. 11 |
| AP по 7 рівнях (Species…Kingdom), HAPPIER (NSM fine-only: 37.6 … 63.0) | 36.0 / 37.0 / 38.0 / 51.9 / 81.3 / 89.1 / 94.4 | iNat-full | Table 4, p. 12 |
| Ablation H-AP: без обох втрат → L^s_H-AP → + L_clust | 52.3 → 53.1 → 54.3 | iNat-base | Table 5, p. 12 |
| Навчання на H-AP vs ΣwAP: H-AP на тесті | 53.1 vs 52.0 | iNat-base | Table 6, p. 12 |

## 6. Що бере огляд
- §8.4 / T8: рядок «HAPPIER (H-AP)»: джерело штрафу — градуйована релевантність (l/L)^α за рівнем LCA у ранжувальній AP-подібній втраті; d_T у втраті — ТАК (глибина спільного предка як монотонна функція відстані в дереві, eq. 4 — «tree-distance surrogate»); n_l — ні; single-label з багаторівневою релевантністю; max L = 36 301 (instance-IDs) / 8 142 (семантичних, 7 рівнів); partition — ні; image; метрика приросту — H-AP (+6.3 п. над CSL на SOP, Table 1), AP_coarse (+43.9 п. над TLSH на SOP, §4.2, p. 11) при рівному R@1/AP_fine.
- §12 / T12: H-AP як ієрархічне узагальнення AP (збігається з AP при L=1, p. 7; ΣwAP — окремий випадок) — найближчий аналог для ієрархічно-зваженого P@k/nDCG в XMC; припущення — задане дерево над мітками, одна тонка мітка на елемент, релевантність спадає з рівнем; ASI та NDCG як альтернативи (дод. B.3). Table 6 — «кожна метрика краща, коли на неї навчаєшся» (+1.1 п. H-AP) — застереження для звірянь T13.
- §7.2 / §7.6: ранжувальна ієрархічна втрата над вкладеннями з проксі на клас (L_clust) — місток до двоенкодерних XMC-втрат (SiameseXML/NGAME) з міжбатчевою узгодженістю.
- §11 / T10: SOP (22 634 Id, 12 категорій), iNat-2018 retrieval-split (8 142 листки, 7 рівнів, 461 939 зображень), DyML×3 (Table 8, p. 30; дерево недоступне на тесті).
- §13: аргумент авторів, що таксономію легко отримати, бо «the tree complexity depends only on the number of classes» (дод., p. 28) — для XMC з L≈10^6 це саме не так; корисний контраст.

## 7. Цитати ≤15 слів
- «those metrics, are limited to binary labels and do not take into account errors' severity» (Abstract, p. 1)
- «min(rel(k), rel(j)) corresponds to seeking the closest ancestor shared by instance k and j» (§3.1, p. 6)
- «H-AP is equal to the AP in the binary setting (L = 1)» (§3.1, p. 7)
- «the hierarchical tree is not available on the test set» (§4.1, p. 9; про DyML)
- «the tree complexity depends only on the number of classes and not of examples» (дод., p. 28)

## 8. Розбіжності, застереження, зв'язки
- **max_L — конфлікт з індексом:** індекс дає 8 142 (iNat-2018, «supplementary»); у тому ж додатку Table 8 (p. 30) — DyML-Vehicle 36 301 тонких класів (train), а SOP — 22 634 Id (p. 28). Беру 36 301 із застереженням про одиницю (instance-ID-мітки retrieval, не семантичні класи); для T8/T10 як «семантичний» масштаб доцільно наводити 8 142 (7 рівнів). Не згладжую — обидва числа в json.
- Підказка індексу ⟨none, given-taxonomy, 3, none, image⟩ підтверджена.
- uses_tree_distance=true: релевантність eq. 4 — функція рівня LCA (глибини спільного предка), тобто монотонне перетворення відстані в дереві, і вона стоїть у самій втраті (через H-rank), а не лише в метриці/семплінгу. Це числова d_T-подібна величина, хоч і не «довжина шляху» напряму (при рівномірних глибинах листків рівень LCA ⇔ d_T).
- Розбіжність усередині статті: HAPPIER на SOP трохи гірший за ROADMAP на R@1 (81.0 vs 82.2) і AP_fine (60.4 vs 62.5), HAPPIER_F закриває розрив ціною AP_coarse (58.4 → 36.0) (Table 3, p. 11) — компроміс «тонкий/грубий» аналогічний top-1 vs severity у класифікації.
- Виноска 2 (p. 10): результати CSL на DyML вищі за опубліковані в [47]; підтверджено авторами CSL (дод. B.5, Table 9).
- Зв'язки: bertinetto2020making (лінія «mistake severity», але для класифікації); sun2021dyml (CSL, DyML — прямий конкурент); brown2020smoothap / ramzi2021roadmap (бінарні AP-сурогати — базові лінії); NDCG-сурогати (LambdaRank/SoftRank/ApproxNDCG) — контраст без гарантій; для XMC — місток до PSP@k/nDCG@k у секції 12.
- Код: github.com/elias-ramzi/HAPPIER (Abstract) → code_available=true.
