# costa2007review — A Review of Performance Evaluation Measures for Hierarchical Classifiers (ранній огляд мір: distance / depth-dependent / semantics / hierarchy-based; single-label)

**Бібл.:** Costa E. P., Lorena A. C., Carvalho A. C. P. L. F., Freitas A. A. A review of performance evaluation measures for hierarchical classifiers. Evaluation Methods for Machine Learning II: Papers from the AAAI-2007 Workshop, AAAI Technical Report WS-07-05, pp. 1–6, 2007. DOI: немає · статус: verified (Kent Academic Repository; AAAI PDF)
**Повний текст:** прочитано повністю (6 с., двоколонковий макет: анотація, Introduction, Hierarchical Classification, Flat measures, Hierarchical Performance Measures, Conclusions, References)

## 1. Проблема, яку розв'язує
Огляд мір, не метод. Для ієрархічних задач «the evaluation step is more complex» (Abstract, p. 1); більшість мір походять із бінарної класифікації. Мета — систематизувати ієрархічні міри; свідоме обмеження: «this work concentrates on general evaluation techniques for single label hierarchical classification» (p. 1), мультимітковi міри (Wu et al. 2005; Wang, Zhou & He 2001) винесено в «інші», бо «lose their evaluation power when applied to non-multilabel problems, which are the focus of this paper» (p. 5).

## 2. Метод (структура огляду)
Постановка: дерево vs DAG (Fig. 1, p. 2); «the deeper the class in the tree, the lower the classification error tends to be» (p. 2). Плоскі міри: confusion matrix (Table 1), accuracy/error, precision/recall/F (eq. 1–6), ROC/AUC. **Чотири типи ієрархічних мір** (p. 3): «distance-based, depth-dependent, semantics-based and hierarchy-based… classified according to their most prominent characteristic». (1) **Distance-based** (Sun & Lim 2001): відстань Dis(C_p, C_t) у дереві, поріг допустимої відстані Dis_θ, внески FpCon_i/FnCon_i (eq. 7–14) у розширені precision/recall/accuracy/error. (2) **Depth-dependent** (Blockeel et al. 2002; Holden & Freitas 2006): ваги ребер спадають експоненційно з глибиною, «classification error costs at shallower class levels higher than at deeper levels» (p. 4); вади — незбалансовані дерева (обмежена глибина гілки штрафується менше) і неоднозначність «глибини» в DAG. (3) **Semantics-based** (Sun & Lim 2001): Category Similarity CS/ACS з векторів ознак класів (eq. 15–17); вада — біологічні ієрархії вже семантичні (Freitas & Carvalho 2007). (4) **Hierarchy-based**: Ipeirotis et al. 2001 — hP/hR через перетин піддерев НАЩАДКІВ (eq. 18–19; порожній перетин для класів одного рівня); Kiritchenko, Matwin & Famili 2004 — через спільних ПРЕДКІВ: hP = |Anc(C_p) ∩ Anc(C_t)| / |Anc(C_p)|, hR = |Anc(C_p) ∩ Anc(C_t)| / |Anc(C_t)| (eq. 20–21, p. 5) → hierarchical F-measure; аналог — Eisner et al. 2005. **Інші**: Cesa-Bianchi, Gentile & Zaniboni 2006 (ICML «combining Bayes with SVM») і Cai & Hofmann 2004 — «application-specific»; Verspoor et al. 2006 — мультиміткове розширення Kiritchenko; Lord et al. 2003 — семантична подібність GO (не для оцінювання); матриця вартостей помилок (Freitas & Carvalho 2007) — суб'єктивні вартості, і «for a classification problem with a large number of classes… the dimension of the cost matrix becomes too high» (p. 5). Висновки: «there is not yet a consensus concerning which evaluation measure should be used»; «none of them was adopted frequently by the ML community» (p. 6); потрібні емпіричні порівняння мір і мультиміткове узагальнення.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false) |

## 4. Датасети й масштаб
Колекцій немає; **max_L:** null. Єдина згадка масштабу — зауваження про розмірність матриці вартостей при «large number of classes» (p. 5).

## 5. Метрики та ключові числа
| Метрика | Значення | Адреса |
|---|---|---|
| Кількість позицій бібліографії | 22 | References, pp. 5–6 |
| Найпізніший рік у бібліографії | 2007 (Freitas & Carvalho 2007) | References |
| Типів ієрархічних мір | 4 (+ «other») | p. 3 |
| Кількісних таблиць порівняння | 0 (лише Table 1 — confusion matrix) | p. 2 |
Означення в тексті: eq. 7–14 (distance-based), eq. 15–17 (semantics), eq. 18–19 (Ipeirotis, descendants), eq. 20–21 (Kiritchenko, ancestors).

## 6. Що бере огляд
- **§12 / T12:** генеалогічна точка «до Kosmopoulos»: чотири типи мір із припущеннями — distance-based: дерево, single-label, параметр Dis_θ; depth-dependent: дерево (DAG-глибина неоднозначна), single-label, параметр спаду ваг; semantics-based: потрібні вектори ознак класів, суб'єктивно; hierarchy-based (Ipeirotis — нащадки, Kiritchenko — предки): дерево/DAG, single-label у цьому огляді, без параметрів. metric_sees для всіх чотирьох — tree-distance (або семантична подібність), рідкісність — НІ; частотні члени відсутні в усіх еq. 7–21. Тавтологія: distance/depth-міри вимірюють те, що top-down/ієрархічні втрати (Dekel 2004, Blockeel 2002) оптимізують — огляд цього не тематизує.
- **§4 / T4:** покриття осей — ієрархія ✔ (дерево/DAG; single-label), масштаб ✘, хвіст ✘, модальність ✘ (текст/біоінформатика лише як домени джерел); XMC/PLT — 0; без кількісних порівнянь; 22 джерела, найпізніший 2007. Silla 2011 (p. 27): «limited to tree-structured problems with single-label class predictions» — підтверджено текстом щодо single-label; про DAG огляд згадує (Fig. 1) і вказує на проблеми depth-мір у DAG.
- **§8.1:** ранній словник (over/under-класифікація через Descendant/Ancestor), який Kosmopoulos 2015 формалізує як over/under-specialization.

## 7. Цитати ≤15 слів
- «this work concentrates on general evaluation techniques for single label hierarchical classification» (Introduction, p. 1)
- «grouped into four types: distance-based, depth-dependent, semantics-based and hierarchy-based» (p. 3)
- «classification error costs at shallower class levels higher than at deeper levels» (p. 4)
- «there is not yet a consensus concerning which evaluation measure should be used» (Conclusions, p. 6)
- «none of them was adopted frequently by the ML community» (Conclusions, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Індексний абстракт — точний (чотири типи). Кількість джерел (22) і найпізніший рік (2007) — мій підрахунок за списком.
- Посилання «Cesa-Bianchi, Gentile & Zaniboni 2006» у цьому огляді — ICML-стаття «Hierarchical classification: combining Bayes with SVM», НЕ JMLR «Incremental Algorithms» (cesabianchi2006incremental); H-loss тут не описано.
- Джерело hP/hR через предків тут — Kiritchenko, Matwin & Famili 2004 (EWDMTMB workshop) і дисертація Kiritchenko 2005, а не LNCS-2006 (kiritchenko2006learning); формули eq. 20–21 подано без мікро-усереднення по прикладах (single-label, per-instance).
- Silla 2011 характеризує огляд як «tree-structured… single-label» — single-label підтверджено; щодо дерев — огляд обговорює DAG (Fig. 1b) і вади depth-мір у DAG, тож «лише дерева» — спрощення Silla.
- Зв'язки: kiritchenko2005functional/2006learning, kosmopoulos2015evaluation (наступник: pair/set-based уніфікація, мультимітковість, DAG), silla2011survey (цитує як «більш свіжий огляд мір», p. 27), cesabianchi2006incremental (не цитований тут), dekel2004large (distance-based loss).
