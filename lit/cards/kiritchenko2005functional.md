# kiritchenko2005functional — Functional Annotation of Genes Using Hierarchical Text Categorization (першоджерело ієрархічної міри hP/hR/hF; глобальний ієрархічний AdaBoost над Gene Ontology)

**Бібл.:** Kiritchenko S., Matwin S., Famili A. F. Functional Annotation of Genes Using Hierarchical Text Categorization. Proceedings of the BioLINK SIG: Linking Literature, Information and Knowledge for Biology (ISMB 2005 BioLINK SIG + ACL workshop), Detroit, MI, 24 June 2005. NRC 48063; NPARC 5763768. DOI: немає · статус: verified (NRC Publications Archive; OpenAlex W85880394)
**Повний текст:** недоступний (lit/text/kiritchenko2005functional.txt відсутній; фактів у lit/facts немає; індекс каже, що accepted-version PDF (6 с.) завантажувався в іншій сесії, але в lit/pdf його немає). Картка — з індексного запису + звірка з сестринською статтею kiritchenko2006learning (прочитана повністю).

## 1. Проблема, яку розв'язує
Анотування генів функціями Gene Ontology з біомедичної літератури як ієрархічна категоризація текстів: GO — задана DAG-ієрархія класів (index: abstract). Плоский підхід ігнорує структуру; потрібна міра, що зараховує частково правильні прогнози.

## 2. Метод (за індексом і за kiritchenko2006learning)
«Global hierarchical learning approach built on AdaBoost that significantly beats the flat approach» (index: abstract). Судячи з LNCS-версії 2006 (§5, p. 399), це та сама трикрокова схема: (1) замикання навчальних міток предками, (2) AdaBoost.MH (BoosTexter) на трансформованих мультиміткових даних, (3) пост-корекція неконсистентних прогнозів. Міра: «credits partially correct predictions and discriminates errors by distance and depth in the hierarchy» (index: abstract) — hP/hR через розширення предками, формалізовано у 2006. Silla 2011 (p. 18–19) описує «Kiritchenko et al (2005, 2006)» разом як глобальний підхід через зведення до мультиміткової задачі з пост-обробкою.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 2 | none | text | inferred (за сестринською статтею 2006 і індексом; текст не читано) |
- **P=none** — одна глобальна модель на всі GO-терми (index: «global»).
- **G=given-taxonomy** — Gene Ontology (index: abstract).
- **R=2** — структура через path-consistency навчальних цілей і виводу (як у 2006), без структурно-зваженого доданка у втраті AdaBoost.MH. Індексна підказка R=3 — ВІДХИЛЕНА за аналогією з kiritchenko2006learning (та сама схема; підтверджено Silla 2011, p. 19: «cast… as a multi-label classification problem… with post-processing»); позначено для кодувального проходу, оскільки текст 2005 не читано.
- **W=none** — бустинг за складністю прикладів; про рідкісні GO-терми — невідомо.
- **M=text** — біомедичні абстракти (index).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Medline/SGD × GO (ймовірно ті самі P/F/C, що в 2006: 1025/1078/331) | — | — | НЕ ПІДТВЕРДЖЕНО для версії 2005 |
**max_L:** null (індекс: null; числа з 2006 не переносити без адреси у тексті 2005).

## 5. Метрики та ключові числа
Немає з адресою (текст недоступний). Очікувано hP/hR/hF — за індексом («hierarchical evaluation measure»).

## 6. Що бере огляд
- **§12 / T12:** точка відліку генеалогії ієрархічних мір: 2005 (BioLINK, origin) → 2006 (LNCS, формальне hP/hR/hF) → Costa 2007 (огляд; цитує Kiritchenko 2004/2005) → Silla 2011 (рекомендація; формули «proposed by Kiritchenko et al (2005)», p. 27) → Kosmopoulos 2015 (патології, LCA). metric_sees = tree-distance + depth (index: «distance and depth»), рідкісність — ні.
- **§8.2 / §8.4:** ранній «глобальний» HTC-метод над DAG (GO) — той самий, що у 2006; у T8 — не ієрархічна втрата, а трансформація цілей.
- **§4 / T4:** для Silla 2011 і Costa 2007 — одне з джерел, що вони класифікують (GC, DAG).

## 7. Цитати ≤15 слів
- Немає (текст недоступний).

## 8. Розбіжності, застереження, зв'язки
- Індексна підказка ⟨none, given-taxonomy, **3**, none, text⟩ vs моє кодування R=**2**: обґрунтування вище; конфлікт не знято остаточно, бо метод 2005 може відрізнятись від 2006 у деталях (напр., ваги за глибиною) — перевірити за PDF.
- Індекс (kiritchenko2006learning.notes) раніше «згортав» цю роботу в запис 2006; тепер це окремий запис — цитувати 2005 за origin міри, 2006 за означення.
- Costa 2007 приписує ancestor-based hP/hR роботі «Kiritchenko, Matwin & Famili 2004» (EWDMTMB) і дисертації 2005 — тобто генеалогія починається щонайменше з 2004; у T12 вказати «2004/2005».
- Silla 2011 (p. 27) приписує формули hP/hR/hF саме версії 2005.
- Дія: знайти accepted-version PDF (NRC archive, 6 с.), покласти в lit/pdf, зробити pdftotext і перебудувати картку.
