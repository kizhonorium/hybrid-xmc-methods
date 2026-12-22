# karthik2021nocost — No Cost Likelihood Manipulation at Test Time for Making Better Mistakes in Deep Networks

**Бібл.:** Karthik S., Prabhu A., Dokania P. K., Gandhi V. No Cost Likelihood Manipulation at Test Time for Making Better Mistakes in Deep Networks. ICLR 2021 (OpenReview 193sEnKY1ij). arXiv:2104.00795 · статус: verified
**Повний текст:** прочитано повністю (локальний pdftotext -layout, arXiv v1; вибірково: анотація, §1, §3, §4 (setup, metrics, §4.1–4.3), Table 1, §5; сторінки — за розбиттям arXiv-версії)

## 1. Проблема, яку розв'язує
Ієрархічно-обізнані класифікатори (HXE, soft labels у bertinetto2020making; Barz & Denzler; DeViSE) обіцяють «кращі помилки» — меншу висоту LCA між передбаченням і істиною. Автори показують, що (i) на top-1 ці методи здебільшого НЕ роблять кращих помилок, а додають нові низькотяжкі помилки, що й пояснює падіння точності (Abstract, p. 1; §4.1, p. 6); (ii) метрика «average mistake severity» (усереднення лише по помилках) винагороджує це: якщо тяжкі помилки d_h на m прикладах незмінні, а додано n легких із сумарною тяжкістю d_l, то d_h/m ≥ (d_h + d_l)/(m + n) щойно d_h/m ≥ d_l/n (§4.1, p. 6); (iii) чим сильніше модель «тисне» на ієрархію під час навчання, тим гірша її калібрація (§4.3, p. 8). Задача: отримати ієрархічно-обізнані передбачення без перенавчання і без гіперпараметрів.

## 2. Метод (механізм)
Класична мінімізація умовного ризику (CRM, Duda & Hart 1973), перенесена на глибокі мережі ВИКЛЮЧНО на етапі виводу (§3, p. 4):
1. Модель — звичайний ResNet-18 із softmax над K класами, навчений крос-ентропією (жодної ієрархії у навчанні).
2. Із заданого дерева (WordNet або прикладна таксономія) будується симетрична матриця вартостей C ∈ R^{K×K}: C_ij = висота найменшого спільного предка LCA(y_i, y_j) (висота вузла = число ребер до найдальшого листка), C_ii = 0, C_ij ≤ висота дерева (§3, p. 4).
3. Правило рішення замінюється на argmin_k R(y=k|x) = argmin_k Σ_j C_kj · p(y=j|x) (Eq. 1, p. 4) — байєсівсько-оптимальне за очікуваною вартістю; для ранжування top-k класи впорядковуються за ризиком.
4. Теорема 1 (p. 4): якщо max p(y|x) > 0.5, то argmin ризику збігається з argmax p(y|x) незалежно від структури дерева — тож для впевнених глибоких мереж top-1 майже не змінюється, а CRM переранжовує решту класів (доведення через піддерево T_ij під LCA, p. 5).
«Кілька рядків коду» поверх базової моделі; жодних гіперпараметрів; підходить до будь-якої моделі з надійними правдоподібностями (Abstract, p. 1). Не гібрид: один нейронний енкодер + матрична поправка.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 4 | none | image | stated |
- **P=none:** один softmax над усіма K класами, кандидатів не скорочують (§3, p. 4).
- **G=given-taxonomy:** WordNet-ієрархія tieredImageNet-H і біологічна таксономія iNaturalist19; «можна брати з WordNet або прикладної таксономії» (§3, p. 4).
- **R=4:** структура використовується лише як ціль виводу — матриця вартостей у правилі рішення (Eq. 1, p. 4); під час навчання роль ієрархії = 0 («hierarchy-agnostic cross-entropy baseline», §3, p. 4); автори самі відмежовуються від трьох парадигм — hierarchy-aware losses, architectures, label embeddings (§5, p. 8).
- **W=none:** частоти класів не фігурують; хвіст не обговорюється.
- **M=image:** класифікація зображень (ResNet-18, §4, p. 5).
Додатково: hybrid=false; uses_tree_distance=true (висота LCA у матриці C та в усіх метриках); uses_given_taxonomy=true; multilabel=false; partition_pipeline=false.

## 4. Датасети й масштаб
| Колекція | L | N | Джерело (таблиця/сторінка) |
|---|---|---|---|
| tieredImageNet-H | — (не надруковано) | — | §4, p. 5 |
| iNaturalist-H (iNaturalist19) | — (не надруковано) | — | §4, p. 5 |
**max_L:** null — кількість класів у тексті статті не надрукована; протокол «closely follow Bertinetto et al. (2020)» (§4, p. 5), звідки в bertinetto2020making 608 / 1010 класів, але це число ЧУЖОЇ статті.

## 5. Метрики та ключові числа
Метрики (§4, p. 5): top-1 error; average hierarchical distance@k — середня висота LCA між істиною і кожним із k найімовірніших класів (k = 1, 5, 20); hierarchical distance@1 по ВСІХ тестових прикладах (Russakovsky et al. 2015) замість «average mistake severity» лише по помилках; ECE/MCE для калібрації (§4.3, p. 8). Основні результати — у Fig. 2–3 (pp. 6–7); числові — лише в Table 1 (калібрація).
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| ECE pre-T / post-T, Cross-Entropy (= CRM likelihoods) | 1.61% / 1.61% | tieredImageNet-H | Table 1, p. 8 |
| MCE pre-T / post-T, Cross-Entropy | 4.27% / 4.27% | tieredImageNet-H | Table 1, p. 8 |
| ECE pre-T / post-T, HXE (α=0.6) | 6.25% / 3.28% | tieredImageNet-H | Table 1, p. 8 |
| ECE pre-T / post-T, Soft-labels (β=4) | 57.16% / 11.12% | tieredImageNet-H | Table 1, p. 8 |
| ECE pre-T / post-T, Cross-Entropy | 4.32% / 1.42% | iNaturalist19 | Table 1, p. 8 |
| ECE pre-T / post-T, Soft-labels (β=5) | 24.53% / 17.20 | iNaturalist19 | Table 1, p. 8 |
| ECE pre-T / post-T, HXE (α=0.6) | 5.24% / 5.24% | iNaturalist19 | Table 1, p. 8 |
Якісні висновки: CRM «significantly outperforms all the competing methods» за distance@k і покращує ранжування «with almost no loss in top-1 performance» (§4.2, p. 7); при випадково перетасованих листках дерева CRM усе одно різко знижує distance@k, тоді як методи, що вбудовують ієрархію у навчання, підганяються під ненадійну структуру (§4.2, p. 8); soft labels і HXE демонструють «increasing degradation in calibration on better class ranking» (§4.3, p. 8).

## 6. Що бере огляд
- **§8.4 / §3.4 (T8):** контрапункт до R=3: форма «втрати» — ЖОДНОЇ у навчанні; штраф з'являється лише на виводі як матриця вартостей C_ij = висота LCA (Eq. 1, p. 4); d_T — так; n_l — ні; single-label; max L — не надруковано (null); partition-конвеєр — ні (один softmax, §3, p. 4); модальність — image; колекції — tieredImageNet-H, iNaturalist19; метрика приросту — average hierarchical distance@k і distance@1 по всіх прикладах (Fig. 2–3, pp. 6–7). Стовпець T8 «джерело штрафу» = post-hoc cost matrix.
- **§12 (T12):** методологічна поправка — «average mistake severity» (усереднення по помилках) гейміться додаванням легких помилок (§4.1, p. 6); слід звітувати distance@1 по всіх прикладах і калібрацію (ECE/MCE, Table 1, p. 8).
- **§6 (T6):** ⟨none, given-taxonomy, 4, none, image⟩ — чистий випадок R=4; протиставлення R=3 (bertinetto2020making) у тій самій експериментальній рамці.
- **§8.1:** роль ієрархії як «ціль виводу»: та сама таксономія дає різні ролі залежно від того, куди її підключити — у втрату чи в правило рішення.
- **§10:** зображення; механізм модальнісно-агностичний (потрібні лише калібровані p(y|x) і матриця відстаней).
- **§13:** відкрите питання — перенесення CRM на мульти-міткову XMC (матриця K×K при K ≥ 10^5 непрактична; потрібна розріджена/факторизована вартість), і чи взагалі потрібно навчати ієрархію, коли post-hoc поправка дає те саме.

## 7. Цитати ≤15 слів
- "CRM simply amends mistakes at inference time; it needs no extra hyperparameters" — Abstract, p. 1.
- "they mostly make additional low-severity mistakes" — §4.1, p. 6.
- "CRM improves ranking with almost no loss in top-1 performance" — §4.2, p. 7.
- "the more they attempt to adhere to the hierarchy, the less reliable their probability estimates" — §4.3, p. 8.

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, given-taxonomy, 4, none, image⟩ підтверджена текстом без конфліктів; правка індексу «Karthik CRM — R=4» збігається.
- Цілі числові результати за distance@k — лише у графіках (Fig. 2–3, pp. 6–7); у картці наведено тільки Table 1 (калібрація). max_L=null — кількість класів у цій статті не надрукована (див. bertinetto2020making: 608 / 1010).
- Теорема 1 — гарантія збереження top-1 лише при max p > 0.5; на невпевнених прикладах CRM може змінювати top-1 (§3, p. 4).
- Прямий критик bertinetto2020making (HXE, soft labels): та сама пара датасетів, той самий ResNet-18, але без даунсемплінгу до 224×224 — «stronger baselines» (§4, p. 5); повторює експеримент із випадковою ієрархією.
- Код: у тексті посилання на репозиторій не знайдено (лише «few lines of code», Abstract, p. 1; §1, p. 2) → code_available=false за текстом.
- Вартість виводу — множення K×K матриці на вектор p(y|x) для кожного прикладу (Eq. 1) — у статті не формалізована (inferred).

---
## Сайдкар: `lit/cards/karthik2021nocost.json`
