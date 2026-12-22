# kiritchenko2006learning — Learning and Evaluation in the Presence of Class Hierarchies (глобальний ієрархічний AdaBoost з розширенням предками + канонічні hP/hR/hF)

**Бібл.:** Kiritchenko S., Matwin S., Nock R., Famili A. F. Learning and Evaluation in the Presence of Class Hierarchies: Application to Text Categorization. Canadian AI 2006 (19th Canadian Conference on AI, Québec City, 7–9 June 2006), LNCS 4013, pp. 395–406. DOI: 10.1007/11766247_34; NRC 48737 · статус: verified (Crossref; NRC Publications Archive)
**Повний текст:** прочитано повністю (NRC-копія, 12 с.: анотація, §1–8, Fig. 1, Table 1)

## 1. Проблема, яку розв'язує
Категоризація, де класи частково впорядковані в ієрархію (дерево або DAG; §3, p. 397). Дві проблеми: (1) «плоскі» й локальні top-down підходи або ігнорують ієрархію, або не гарантують **консистентності** — Definition 3/4 (p. 398): множина міток консистентна, якщо містить повні множини предків кожної мітки (корінь виключено); (2) стандартні міри «do not differentiate among different kinds of misclassification errors» (§6, p. 402), а відстанні міри «not easily extendable to DAG hierarchies… and multi-label tasks» і «does not change with depth» (p. 403).

## 2. Метод
**Глобальний ієрархічний алгоритм** (§5, p. 399): три кроки — (1) трансформація навчальних даних: кожен приклад (d_i, C_i) → (d_i, Ĉ_i), Ĉ_i = ∪ Ancestors(c_k), тобто мітки замикаються вгору («expanding intermediate classes with examples from their offspring nodes»); (2) звичайний мультимітковий учень на трансформованих даних — AdaBoost.MH (BoosTexter, decision stumps; §5.1, p. 400); (3) пост-обробка неконсистентних прогнозів: якщо клас A перевищив поріг, а його предок — ні, переоцінити A і всіх предків за середньою впевненістю (p. 400). Мотивація: високорівневі категорії отримують багато прикладів; споріднені категорії ділять ознаки (p. 399). **Міра** (§6, pp. 402–404): три вимоги — партнерське зарахування частково правильних прогнозів, сильніший штраф за віддалені помилки (з підпунктами про крок вниз/вгору), сильніший штраф за помилки на високих рівнях; формалізовано через HM(c1|c2). hP = Σ_i|Ĉ_i ∩ Ĉ'_i| / Σ_i|Ĉ'_i|, hR = Σ_i|Ĉ_i ∩ Ĉ'_i| / Σ_i|Ĉ_i| (мікро-усереднення; Ĉ — множини, розширені предками без кореня), hF_β = (β²+1)·hP·hR/(β²·hP+hR). Приклад (Fig. 1, DAG): істина G → Ĉ={B,C,E,G}, прогноз F → Ĉ'={C,F}: hP=1/2, hR=1/4 (p. 404). Гібридизації немає.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | text | stated (G, M) / inferred (P, R, W) |
- **P=none** — простір міток не розбивається; один AdaBoost.MH на всі категорії одночасно («global», §2, p. 397).
- **G=given-taxonomy** — задані ієрархії: 20 Newsgroups (2 рівні, за [8]), RCV1 V2 (103 теми, 4 рівні), Gene Ontology P/F/C як DAG (§7.1, pp. 405–406).
- **R=2** — структура вбудована як **path-consistency**: навчальні цілі замикаються предками (крок 1), а вивід примусово робиться консистентним (крок 3); сама функція втрат AdaBoost.MH — плоска на розширених мітках, без структурно-зваженого доданка (тому не R=3). Індексна підказка R=2 — прийнята. Другорядно: на виводі — корекція консистентності (елемент R=4-подібного пост-процесу, але без генерації шляхів).
- **W=none** — перезважування AdaBoost — це бустинг за складністю прикладів, не механізм хвоста; про рідкісні класи не йдеться.
- **M=text** — Usenet, Reuters, Medline-абстракти (§7.1).

## 4. Датасети й масштаб
| Колекція | L (категорій) | Глибина | Out-degree | N | Джерело |
|---|---|---|---|---|---|
| 20 newsgroups (15 категорій у 5 батьківських) | 20 | 2 | 3 | — | Table 1, p. 407; §7.1, p. 405 |
| RCV1 V2 | 103 | 4 | 4.68 | «over 800,000 documents»; 10 місячних сплітів (Sep 1996–Jun 1997) | Table 1; §7.1, p. 405 |
| Medline P (GO biological process, SGD) | 1025 | 12 | 5.41 | — | Table 1, p. 407 |
| Medline F (GO molecular function) | 1078 | 10 | 10.29 | — | Table 1, p. 407 |
| Medline C (GO cellular component) | 331 | 8 | 6.45 | — | Table 1, p. 407 |
| Synthetic (збалансовані дерева, рівні × out-degree 2–5) | 6–120 | 2–5 | 2–5 | 10 train + 5 test на клас | Table 1; §7.1, p. 405 |
**max_L:** 1078 (Table 1, p. 407, «medline F», колонка «# of categories»; L_unit: усі вузли GO-DAG, включно з внутрішніми, оскільки приклади належать будь-якому вузлу). N для Medline у тексті не надруковано.

## 5. Метрики та ключові числа
| Метрика | Значення (flat / local / global) | Колекція | Адреса |
|---|---|---|---|
| hF1 | 75.51 / 80.01 / 79.26 | 20 newsgroups | Table 1, p. 407 |
| hF1 | 73.10 / 74.03 / 75.86 | RCV1 V2 | Table 1, p. 407 |
| hF1 | 15.32 / 59.27 / 59.25 | Medline P | Table 1, p. 407 |
| hF1 | 8.78 / 43.36 / 38.17 | Medline F | Table 1, p. 407 |
| hF1 | 42.81 / 72.07 / 73.35 | Medline C | Table 1, p. 407 |
| hF1, synthetic 62 класи, 5 рівнів, out-degree 2 (з наслідуванням ознак) | 20.88 / 68.44 / 72.70 | synthetic | Table 1, p. 407 |
| hF1, synthetic 120 класів, 4 рівні, out-degree 3 (без наслідування) | 0.79 / 17.97 / 21.91 | synthetic | Table 1, p. 407 |
| Ітерацій бустингу | 500 (реальні), 200–3500 (синтетика) | — | Table 1 |
Жирні значення — значущо кращі з довірою 99 % (підпис Table 1). Глобальний метод програє локальному на «highly “bushy” medline F», бо out-degree k додає «∼k^(depth−1)» категорій глобальному учню (p. 407).

## 6. Що бере огляд
- **§8.1 / §8.2:** «глобальний» метод через трансформацію цілей (ancestor-closure) + пост-корекцію консистентності — найпростіша реалізація R=2 без факторизації; протиставлення локальному top-down (LCPN у термінах Silla). Масштаб 10³ (GO), глибина до 12.
- **§3.3 / §12 / T12:** канонічне означення hP/hR/hF (мікро-усереднені, предки без кореня); припущення — дерево АБО DAG (визначено через Ancestors у poset, Fig. 1 — DAG), мультимітковість ✔, MLNP не потрібно; metric_sees = tree-distance (через спільних предків) + глибина (вимога 3), рідкісність — НІ (жодного частотного члена; мікро-усереднення додатково приглушує рідкісні класи); **ризик тавтології — високий**: метод навчається саме на Ĉ_i (ancestor-closed цілях), які й підраховує hP/hR ⇒ метрика винагороджує вихід, до якого метод налаштований; Kosmopoulos 2015 додатково показує над-штрафування вузлів з багатьма предками.
- **§8.4 / T8:** не функція втрат (втрата — плоска AdaBoost.MH); заносити як «структура через трансформацію цілей», не як ієрархічно-зважену втрату.
- **§11 / T10:** GO-колекції Medline P/F/C (1025/1078/331; глибина 12/10/8) — ранній приклад DAG-колекцій ~10³.
- **§4 / T4 (як джерело для інших оглядів):** Silla 2011 рекомендує саме ці міри; costa2007review і kosmopoulos2015 — генеалогія.

## 7. Цитати ≤15 слів
- «consistent classification which takes into account the semantics of a class hierarchy» (Abstract, p. 395)
- «discriminates errors by both distance and depth in a class hierarchy» (Abstract, p. 395)
- «each example belongs not only to its class, but also to all ancestors» (§6, p. 404)
- «Second, it does not change with depth» (§6, p. 403, про відстанну міру)
- «an increase in out-degree (k) adds a significant number of categories (∼ k^{depth−1})» (§7.3, p. 407)

## 8. Розбіжності, застереження, зв'язки
- Індекс: max_L=null → з тексту 1078 (Medline F, Table 1, p. 407). Індексна нотатка «metric_sees=tree-distance» — підтверджена й доповнена: міра також чутлива до глибини (вимога 3), але сліпа до рідкісності.
- Індексна підказка ⟨none, given-taxonomy, 2, none, text⟩ — прийнята; уточнення: R=2 через path-consistency цілей/виводу, а не через факторизацію.
- Порядок авторів: NRC-обкладинка — «Kiritchenko, Famili, Matwin, Nock»; титул статті та Crossref — «Kiritchenko, Matwin, Nock, Famili»; цитувати за Crossref/LNCS.
- hP/hR — мікро-усереднені (явно, p. 404); Silla 2011 (p. 27) наводить ті самі формули з посиланням на версію 2005 (kiritchenko2005functional — BioLINK, GO-анотація).
- Silla 2011 (p. 27) приписує цій роботі «difference… in the worst case was of 29.39%» — у Table 1 такої цифри немає; найменша різниця global−flat серед реальних колекцій = 2.76 (RCV1 V2), найбільша = 43.93 (Medline P); джерело числа 29.39 не встановлено — фіксую розбіжність.
- N для RCV1 «over 800,000» — але використано 10 місяців (Sep 1996–Jun 1997), точне N сплітів не надруковано.
- Код — не оприлюднено (використано BoosTexter); code_available=false.
- Зв'язки: kiritchenko2005functional (першоджерело міри), silla2011survey (рекомендація hP/hR/hF), kosmopoulos2015evaluation (критика/узагальнення — LCA-варіанти), costa2007review, cesabianchi2006incremental (альтернативний H-loss, лише дерева).
