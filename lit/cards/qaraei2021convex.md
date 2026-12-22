# qaraei2021convex — Convex Surrogates for Unbiased Loss Functions in XMC with Missing Labels (propensity-зважені OvA-втрати: PW-DiSMEC)

**Бібл.:** Qaraei M., Schultheis E., Gupta P., Babbar R. Convex Surrogates for Unbiased Loss Functions in Extreme Classification With Missing Labels. WWW 2021, pp. 3711–3720. DOI: 10.1145/3442381.3450139 · статус: verified (Crossref)
**Повний текст:** прочитано повністю, АЛЕ **arXiv v1 (2007.00237v1, 1 Jul 2020)** під назвою «Unbiased Loss Functions for Extreme Classification With Missing Labels» з іншим порядком авторів (Schultheis, Qaraei, Gupta, Babbar); адреси нижче — сторінки arXiv-версії (12 с.). Відмінності від WWW-версії не перевірено.

## 1. Проблема, яку розв'язує
Два статистичні виклики XMC: (i) хвостові мітки — у WikiLSHTC-325K «More than half of the labels have fewer than 10 training instances» (Fig. 1 caption, p. 2); (ii) **пропущені мітки** — анотатор фізично не може перевірити всі L міток, і «the chance for a label to be missing is higher for tail labels» (§1.2, p. 2). Propensity-модель Jain et al. 2016 використовувалась лише для **оцінювання** (PSP@k); тут її переносять у **навчання**: як зробити оцінку втрати незміщеною за пропусків.

## 2. Метод
Модель пропусків: спостережувана мітка Y = Y*·B, де P(B=1)=p_ℓ (propensity) (§2, p. 3). Theorem 1 (p. 3): для будь-якої втрати, що розкладається по мітках, l₊(ŷ) := p⁻¹·l₊*(ŷ) + (1 − p⁻¹)·l₋*(ŷ), l₋ = l₋* дає незміщену оцінку E[l*(Y*,ŷ)] = E[l(Y,ŷ)] (eq. 4, p. 3; Corollary для мульти-мітки, p. 4). Виведено форми для hinge (eq. 32, стає **неопуклою**), squared hinge (eq. 34–35, p. 4–5) і BCE (eq. 44–45, p. 6). Альтернатива: замість незміщеної оцінки опуклої верхньої межі — опукла верхня межа незміщеної оцінки 0-1 втрати (eq. 36–42, p. 4–5): для squared hinge коефіцієнт позитивної частини α = 2/p − 1 (eq. 42, p. 5). Практика: **PW-DiSMEC** — OvA ℓ2-регуляризований squared-hinge SVM (LibLinear, другого порядку) із вагами C_pℓ на FN і C_nℓ на FP (eq. 51, p. 6); теоретично C_pℓ = 2/p_ℓ − 1, C_nℓ = 1 (p. 6). Емпірично краще працює **сильніше** зважування хвоста — за верствою pdftotext C_pℓ = 1/p_ℓ − 1 (p. 6; форма читається з розбитого дробу, див. §8); пояснення: «most contribution to the loss will be from negatives, and recall might be bad for tail labels» (p. 6) — дисбаланс, «not explicitly addressed by our theoretically derived estimator» (Abstract, p. 1). Синтетична перевірка на MNIST-як-мультимітка з відомими p (Fig. 3, §3.1, p. 5–6). Структура міток не використовується: чистий OvA.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | propensity | text | stated |
- **P=none** — «We apply the weighting scheme as part of a one-vs-rest» (§3.2, p. 6); L незалежних бінарних SVM.
- **G=none** — жодної таксономії; propensity p_ℓ — функція лише частоти N_ℓ за емпіричною моделлю Jain et al. (A, B у Table 1, p. 7).
- **R=0** — **структура міток не використовується** ні в навчанні, ні у виводі; дерева згадано лише як бейзлайни (PfastreXML, Parabel) і в огляді (§4, p. 9–10).
- **W=propensity** — per-label ваги з propensity-моделі, виведені як незміщена оцінка втрати за пропусків (Theorem 1); емпіричний варіант — посилене зважування хвоста (де-факто reweighting понад незміщеність).
- **M=text** — EURLex-4K, AmazonCat-13K, Wikipedia-31K, WikiLSHTC-325K, Wikipedia-500K, Amazon-670K (Table 1, p. 7).

## 4. Датасети й масштаб
| Колекція | L | N (train) | N (test) | D | APpL / ALpP | A / B | Джерело |
|---|---|---|---|---|---|---|---|
| EURLex-4K | 3 993 | 15 539 | 3 809 | 5 000 | 25.7 / 5.3 | 0.55 / 1.5 | Table 1, p. 7 |
| AmazonCat-13K | 13 330 | 1 186 239 | 306 782 | 203 882 | 448.5 / 5.04 | 0.55 / 1.5 | Table 1, p. 7 |
| Wikipedia-31K | 30 938 | 14 146 | 6 616 | 101 938 | 8.5 / 18.6 | 0.55 / 1.5 | Table 1, p. 7 |
| WikiLSHTC-325K | 325 056 | 1 778 351 | 587 084 | 1 617 899 | 17.4 / 3.2 | 0.5 / 0.4 | Table 1, p. 7 |
| Wikipedia-500K | 501 070 | 1 813 391 | 783 743 | 2 381 304 | 24.7 / 4.7 | 0.5 / 0.4 | Table 1, p. 7 |
| Amazon-670K | 670 091 | 490 499 | 153 025 | 135 909 | 3.9 / 5.4 | 0.6 / 2.6 | Table 1, p. 7 |
**max_L:** 670 091 (Table 1, p. 7; L_unit: плоскі мітки). Хвіст: WikiLSHTC-325K — «More than half of the labels have fewer than 10 training instances» (Fig. 1, p. 2).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| PSP@5 PW-DiSMEC / DiSMEC / ProXML / Parabel / PfastXML / SLEEC | 41.7 / 39.4 / 41.0 / 38.6 / 28.3 / 25.2 | WikiLSHTC-325K | Table 2, p. 8 |
| PSP@1 PW-DiSMEC / DiSMEC / ProXML / Parabel | 35.3 / 29.1 / 34.8 / 28.7 | WikiLSHTC-325K | Table 2, p. 8 |
| PSnDCG@5 PW-DiSMEC / DiSMEC / ProXML | 42.6 / 39.4 / 41.5 | WikiLSHTC-325K | Table 2, p. 8 |
| PSP@5 PW-DiSMEC / DiSMEC / ProXML / Parabel / PfastXML | 39.9 / 37.0 / 39.4 / 34.6 / 21.6 | Wikipedia-500K | Table 2, p. 8 |
| PSP@5 PW-DiSMEC / DiSMEC / ProXML / Parabel / (P)PD-Sparse | 35.2 / 34.2 / 35.1 / 34.1 / 34.7 | Amazon-670K | Table 2, p. 8 |
| PSP@1 PW-DiSMEC / DiSMEC / ProXML | 30.9 / 27.8 / 30.8 | Amazon-670K | Table 2, p. 8 |
| PSP@5 PW-DiSMEC / DiSMEC / ProXML / Parabel | 52.2 / 49.3 / 51.0 / 48.8 | EURLex-4K | Table 2, p. 8 |
| PSP@5 PW-DiSMEC / PfastXML (дерево виграє) / DiSMEC | 73.2 / 74.6 / 66.2 | AmazonCat-13K | Table 2, p. 8 |
| P@5 (рядки Wikipedia-31K позначено P@k, не PSP@k) PW-DiSMEC / DiSMEC / ProXML | 17.3 / 13.6 / 13.2 | Wikipedia-31K | Table 2, p. 8 |
| Приріст PSP@k над PfastXML | «about 10% in absolute terms» | WikiLSHTC-325K, Wikipedia-500K | §3.3, p. 9 |
| Відносний приріст над Parabel | «almost 20-30% on most datasets» | — | §3.3, p. 9 |
| Час навчання vs ProXML | «almost two orders of magnitude faster» | — | §3.3, p. 9 |
| Vanilla P@k / nDCG@k — «at par or even better in most cases» | графік | 4 колекції | Fig. 4, p. 9 |

## 6. Що бере огляд
- §3.3 (постановка хвоста + пропуски): формалізація пропусків через propensity Y = Y*·B і твердження, що пропуски й дисбаланс — **різні** дефекти, що потребують різних коригувань (Abstract; §3.2, p. 6) — ключ до розмежування W=propensity vs W=reweighting у T6.
- §3.4 / T8-суміжне: сімейство незміщених per-label втрат (hinge — неопукла; squared hinge, BCE — eq. 34–35, 44–45); опукла верхня межа незміщеної 0-1 (eq. 42) з вагою 2/p − 1; ілюструє, що propensity-корекція зводиться до **вагових множників**, сумісних із будь-яким OvA-/PLT-листковим класифікатором (без структурного члена).
- §9: механізм W=propensity на рівні навчання; емпіричне спостереження «теоретично незміщена вага < емпірично посиленої» — для §13 (відкрите питання: одночасна корекція пропусків і дисбалансу).
- §7.1 / T6: ⟨none, none, 0, propensity, text⟩, hybrid=false; продовження лінії DiSMEC→PRoXML→PW-DiSMEC.
- §12 / T12: PSP@k і PSnDCG@k (eq. 55–56, p. 7) як головні метрики; для Wikipedia-31K у Table 2 рядки підписано P@k (ймовірно, друкарська помилка — див. §8).
- §11 / T10: Table 1 з параметрами A, B propensity-моделі для 6 колекцій.
- §14: результат для лінійних OvA 2020 р.; на AmazonCat-13K дерево PfastXML краще (74.6 vs 73.2 PSP@5).

## 7. Цитати ≤15 слів
- «More than half of the labels have fewer than 10 training instances» (Fig. 1 caption, p. 2)
- «the chance for a label to be missing is higher for tail labels» (§1.2, p. 2)
- «a convex upper-bound of an unbiased estimate of the 0-1 loss» (§2.3, p. 4)
- «gives more relative weight to tail labels to perform even better» (Abstract, p. 1)
- «not explicitly addressed by our theoretically derived estimator» (Abstract, p. 1)
- «tree-based methods suffer from error propagation in the tree cascade» (§4, p. 9)

## 8. Розбіжності, застереження, зв'язки
- **Версія**: текст — arXiv v1 (2020) з іншою назвою й порядком авторів; бібліографія — WWW 2021 «Convex Surrogates…». Назва WWW-версії підкреслює саме опуклі сурогати (eq. 36–42), тобто основний внесок міг бути переакцентований; числа Table 2 можуть відрізнятись. Підказка індексу ⟨none, none, 0, propensity, text⟩ — без конфлікту.
- **Емпірична вага**: у pdftotext формула на p. 6 розбита («1» над «p − 1»); прочитано як C_pℓ = 1/p_ℓ − 1 (порівняно з теоретичним 2/p_ℓ − 1 з eq. 42); при p_ℓ→1 вага позитивів голови → 0, що узгоджується з «more relative weight to tail labels», але потребує звірки з WWW-версією/кодом.
- Table 2, блок Wikipedia-31K: рядки підписано «P@1/P@3/P@5» замість «PSP@k» при заголовку «Comparison of PSP@k and PSnDCG@k» — ймовірна помилка підпису; числа (15.6/16.2/17.3) явно propensity-масштабу.
- Колонка ProXML у Table 2 (p. 8) відтворює Table 4 babbar2019data (напр. 41.0 / 41.5 на WikiLSHTC-325K) — консистентно між джерелами; N(Amazon-670K)=490 499 у обох (vs 490 449 у Parabel).
- Структура міток не використовується; d_T відсутня; uses_given_taxonomy=false.
- Код: у arXiv v1 не анонсовано → code_available=null (WWW-версія не перевірена).
- Зв'язки: Jain et al. 2016 (джерело propensity-моделі та PSP@k); babbar2019data (PRoXML — найсильніший бейзлайн, той самий автор); schultheis2024consistent (продовження: macro@k як «видима для хвоста» метрика замість PSP); wei2019does (протилежне: внесок хвоста в vanilla-метрики малий).
