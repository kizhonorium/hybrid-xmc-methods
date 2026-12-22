# silla2011survey — A Survey of Hierarchical Classification Across Different Application Domains (канонічний огляд HC: flat/local/global + уніфікована рамка ⟨Υ,Ψ,Φ⟩/⟨Δ,Ξ,Ω,Θ⟩)

**Бібл.:** Silla C. N. Jr., Freitas A. A. A survey of hierarchical classification across different application domains. Data Mining and Knowledge Discovery 22(1–2), pp. 31–72, 2011 (online 2010). DOI: 10.1007/s10618-010-0175-9 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (авторський препринт «Noname manuscript», 35 с.: анотація, §1–9, Табл. 1–7, список джерел)

## 1. Проблема, яку розв'язує
Огляд, а не метод. Мета — «cross-domain critical survey»: література про ієрархічну класифікацію (HC) «scattered across very different application domains» (Abstract, p. 1), немає стандартів оцінювання й постановки експериментів. Внески (§1, p. 2): (а) визначити, що є і що не є HC (відмежувати від BHC/мета-класів, ієрархічної декомпозиції SVM, ієрархічної кластеризації — §2); (б) уніфікована рамка для опису задач і алгоритмів; (в) таксономія методів; (г) рекомендації щодо експериментального протоколу, зокрема застосування ієрархічних мір замість плоских.

## 2. Метод (структура огляду)
Три широкі підходи (§3–5): **flat** (ігнорує ієрархію, лише листки, MLNP); **local** — «local classifier per node» (LCN, §4.1; шість політик вибору позитивних/негативних прикладів: E, LE, LI, I, S, ES — Table 1, p. 11), «per parent node» (LCPN, §4.2), «per level» (LCL, §4.3), плюс NMLNP і blocking problem (§4.4, Sun et al 2004); **global / big-bang** (§5) — одна модель для всієї ієрархії; Table 2 (p. 19) зіставляє глобальні методи з їхніми плоскими прототипами (Clus-HMC, ієрархічний AdaBoost Kiritchenko, ієрархічний kernel machine Rousu, GO-Bayes тощо). Ключове концептуальне розмежування: «top-down» — властивість фази ТЕСТУВАННЯ, незалежна від типу локального тренування (§9, p. 34). §6 — уніфікована рамка: задача = 3-кортеж ⟨Υ (T/D — дерево/DAG), Ψ (SPL/MPL — один/кілька шляхів міток), Φ (FD/PD% — повна/часткова глибина)⟩ (§6.1, pp. 19–20); алгоритм = 4-кортеж ⟨Δ (SPP/MPP), Ξ (MLNP/NMLNP), Ω (T/D), Θ (LCN{E,LE,LI,I,S,ES,D}/LCL/LCPN/GC)⟩ (§6.2, pp. 20–22). §7 — концептуальне порівняння (Table 3), класифікація оглянутих робіт за рамкою (Table 4, 5), зведення емпіричних висновків «ієрархічний vs плоский» (Table 6) і обговорення мір оцінювання; §8 — застосування (текст, білки/GO, музичні жанри, інше — Table 7, pp. 32–33).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| — | — | — | — | — | n/a (is_method=false) |
Не метод. Для §6 нашої статті: рамка Silla–Freitas кодує **форму** задачі/виводу (шляхи, глибина, дерево/DAG) та **місце** класифікаторів (вузол/батько/рівень/глобально), але не кодує роль структури у функції втрат — усі LCN/LCPN — це наш R=2 (top-down/жорстке обмеження), GC розпадається на R=2 (Clus-HMC, hierarchical kernel) і R=3 (hierarchical AdaBoost з post-processing), без розрізнення; осі P (розбиття простору міток) немає взагалі, бо ієрархія завжди ЗАДАНА (G=given-taxonomy імпліцитно для всього огляду).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| (зведеної таблиці колекцій немає) | — | — | — |
**max_L:** null — огляд не подає числа міток; згадує лише «large-scale» через посилання на Xue et al 2008, Liu et al 2005 (SIGKDD Explorations, «very large-scale taxonomy») і датасети Clus-HMC (§9, p. 34: `cs.kuleuven.be/~dtai/clus/hmcdatasets/`).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Приріст hF ієрархічного над плоским «in the worst case» (Kiritchenko et al 2006) | 29.39 % | — | §7, p. 27 |
| Кількість посилань у бібліографії | ≈105 (підрахунок за рядками) | — | References, pp. 35–42 |
| Найпізніший рік у бібліографії | 2010 (1 позиція: Secker et al 2010) | — | References |
| Робіт класифіковано за рамкою | Table 4: ≈61 цитувань; Table 6: 48 порівнянь hier-vs-flat | — | pp. 23–26 |
Рекомендована міра — hP/hR/hF Kiritchenko et al (2005): «hP = Σ|P̂i∩T̂i| / Σ|P̂i|», «hR = Σ|P̂i∩T̂i| / Σ|T̂i|», hF — гармонічне середнє; P̂i/T̂i — найспецифічніші передбачені/істинні класи, розширені ВСІМА предками (§7, p. 27). Аргумент за: застосовні до дерев і DAG, SPL і MPL, MLNP і NMLNP; «do not depend on subjective and user-specific parameters like the distance-based or semantics-based measures» (p. 30); застереження — за NMLNP надто спеціалізований прогноз карається як помилка (p. 30). Відстанні міри в DAG неоднозначні (найкоротший/найдовший/середній шлях; p. 30). H-loss Cesa-Bianchi et al (2006b) — «cannot cope with DAGs» (p. 27); огляд мір Sun et al 2003 — застарілий, Costa et al 2007a — лише дерева + single-label (pp. 26–27).

## 6. Що бере огляд
- **§4 / T4 (матриця покриття):** осі — ієрархія ✔ (повно: дерево/DAG, SPL/MPL, FD/PD, blocking, inconsistency); масштаб 10⁴+ ✘ (лише «need for larger-scale comparisons», §9, p. 34; жодних L); довгий хвіст ✘ («rare» 1 входження, «imbalance» 0); модальність — багатодоменний (текст, білки/GO, музика, мовлення/фонеми, 3D-форми, зображення — §8, Table 7), але без крос-модального переносу. XMC/PLT/ANN-гібриди — 0 (межа 2010, до FastXML/PLT). Кількісних таблиць порівняння методів немає — Table 6 зводить лише якісні висновки авторів (↑/∼) «hierarchical vs flat» за 48 роботами; кількість оглянутих робіт ≈105 позицій.
- **§6 / T5 (порівняння таксономій):** осі власної таксономії — Θ (де класифікатор: LCN/LCPN/LCL/GC) + Δ/Ξ/Ω (форма виводу) + Υ/Ψ/Φ (форма задачі). Критика для §6: (i) відсутня вісь «звідки структура» (у Silla ієрархія завжди задана; навчені дерева XMC — поза рамкою, і навіть BHC/мета-класи автори свідомо виключають з HC, §2, p. 3); (ii) відсутня вісь ролі структури у втраті (наш R) — LCN з top-down і GC-регуляризацією не розрізняються; (iii) немає осей хвоста й масштабу.
- **§8.1 (ролі ієрархії):** «top-down» = стратегія виводу, не навчання (§9, p. 34) — прямий аргумент для розведення R=2 (навчання) і R=4 (вивід); blocking / multiplicative thresholds (Dumais & Chen 2000) — предки beam-порогів у PLT.
- **§12 / T12:** hP/hR/hF як рекомендована міра; metric_sees=tree-distance (через спільних предків), rarity — ні; ризик тавтології: hF рахує саме ті предки, які top-down/ancestor-expansion методи оптимізують; узагальнення — Kosmopoulos 2015.

## 7. Цитати ≤15 слів
- «literature about this field is scattered across very different application domains» (Abstract, p. 1)
- «often use standard flat classification evaluation measures instead of using hierarchical evaluation measures» (§1, p. 2)
- «the crucial distinction between the global (big-bang) and local classifier approaches» (§5, p. 18)
- «we suggest the use of the metrics of hierarchical precision (hP), hierarchical recall (hR)» (§7, p. 27)
- «there is also a need for larger-scale comparisons of different hierarchical classification methods» (§9, p. 34)

## 8. Розбіжності, застереження, зв'язки
- Індекс: «107 посилань; найпізніший цитований рік 2010» — мій підрахунок за рядками бібліографії ≈105 (різниця через переноси рядків), 2010 — підтверджено (Secker et al 2010). Індексна назва рамки «Δ,Ξ,Ω» неповна: алгоритмічний кортеж має ЧОТИРИ компоненти ⟨Δ,Ξ,Ω,Θ⟩, задачний — ⟨Υ,Ψ,Φ⟩ (§6, pp. 19–22).
- Рік: препринт без дати («Received: date»); Crossref issued 2010, том 22(1–2) — 2011; цитувати 2011.
- Автори явно ВИКЛЮЧАЮТЬ з HC методи з автоматично побудованими мета-класами / ієрархічною декомпозицією (BHC, H-SVM; §2, p. 3) — тобто вся гілка «learned label trees» XMC (Parabel, Bonsai) за Silla–Freitas не є HC. Це треба зафіксувати в §6 як межу застосовності їхньої рамки до нашої осі G.
- Число 29.39 % (p. 27) — переказ результату Kiritchenko et al 2006, не власний експеримент.
- Зв'язки: kiritchenko2005functional/2006learning (hP/hR/hF, hierarchical AdaBoost як GC), cesabianchi2006incremental (H-loss; LCN у Table 7), costa2007review (огляд мір, «limited to tree-structured problems with single-label»), kosmopoulos2015evaluation (наступник на осі метрик), naik2018largescale (наступник на осі «ієрархія × масштаб»).
