# zhu2024icxml — ICXML: zero-shot XMC через in-context learning (LLM генерує кандидатів → відображення у простір міток щільним ретривером → LLM-переранжування)

**Бібл.:** Zhu Y., Zamani H. ICXML: An In-Context Learning Framework for Zero-Shot Extreme Multi-Label Classification. Findings of NAACL 2024. DOI: 10.18653/v1/2024.findings-naacl.134 · arXiv: 2311.09649v2 · статус: verified (Crossref)
**Повний текст:** прочитано повністю (анотація, §1–6, Табл. 1–5, Risks and Limitations; сторінки за arXiv v2)

## 1. Проблема, яку розв'язує
Zero-shot XMC: немає пар (x, Y) для навчання — лише тестові входи та заданий простір міток (за потреби — непарний корпус входів); SOTA-ретривери RTS/MACLR страждають від малого лексичного/семантичного перекриття між входом-запитом і мітками-документами (§1, p. 1). LLM «вільна генерація» дає мітки поза допустимою множиною, а «the label set is too large to be given to the LLMs in their prompt», тож «using LLMs for this task is either impractical or extremely expensive» (§1, p. 1; §4, p. 3 — простір «of 10^6 magnitude»).

## 2. Метод
Двостадійний конвеєр generate → rerank (Fig. 1, p. 3). **Стадія 1 (generate):** (a) генерація псевдодемонстрацій — *content-based*: LLM Φ породжує m=5 псевдовходів z_ij з тестового x_i, кожен зв'язується з top-n=5 мітками за zero-shot ретривером θ (eq. 1, §4.1, p. 4); *label-centric*: θ повертає top-n=30 міток для x_i, LLM генерує псевдовхід для кожної, дублікати зливаються (eq. 2, p. 4); (b) ICL-вивід: промпт із D_i → LLM генерує k=10 «сирих» міток (eq. 3, §4.2, p. 4); (c) відображення у простір міток: для кожної згенерованої мітки θ (TAS-B, bi-encoder, MS MARCO) бере top-s=10 найближчих справжніх міток, об'єднання дає shortlist Ȳ_i (eq. 4–5, p. 4). **Стадія 2 (rerank):** увесь shortlist подається LLM, яка обирає фінальну множину Y*_i ⊆ Ȳ_i (eq. 6, §4.3, p. 5) — «recasting the problem into a standard multi-label classification task». §5: за наявності непарного корпусу демонстрації можна не генерувати, а ретривити (top-m сусідів, eq. 7, p. 5). Φ = GPT-3.5 (temperature 0), GPT-4 — лише в абляції на 200 прикладах; θ = TAS-B (§6.3, p. 5–6); відкритий варіант Llama 2 + RankVicuna (Table 5, p. 9). Гібридизація: LLM (генерація + listwise-переранжування) + щільний двоенкодерний ретривер над текстами міток як явний компонент відображення/скорочення пошукового простору.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | transfer | text | stated (P, G, R, M) / inferred (W) |
- **P=none** — простір міток не розбивається; кандидати виникають із генерації LLM і k·s-сусідів у щільному індексі (eq. 4–5, p. 4) — «cuts down the search space by generating a set of candidate labels» (Abstract).
- **G=none** — ані заданої, ані навченої структури над мітками; LF-датасети без таксономії (Table 1, p. 5).
- **R=0** — навчання відсутнє взагалі (zero-shot, «avoids the use of training samples», §5, p. 5); структура не задіяна.
- **W=transfer** (найближче) — усі мітки для моделі «небачені»; покриття хвоста й нових міток забезпечує перенос знань пред-навчених LLM і ретривера TAS-B; вторинно — augmentation (псевдодемонстрації, §4.1) і label-features (тексти міток у θ). Підказка індексу — none; див. §8.
- **M=text** — LF-Amazon-131K (назви товарів), LF-WikiSeeAlso-320K (заголовки Wikipedia) (§6.1, p. 5).

## 4. Датасети й масштаб
| Колекція | L | N train / test | Джерело |
|---|---|---|---|
| LF-Amazon-131K | 131 073 | 294 805 / 134 835 | Table 1, p. 5 |
| LF-WikiSeeAlso-320K | 312 330 | 693 082 / 177 515 | Table 1, p. 5 |
**max_L:** 312 330 (Table 1, p. 5; L_unit: мітки репозиторію). Train використовується лише як непарний корпус у варіанті «retrieval» (§5, p. 5). Абляції — на підвибірках по 200 тестових прикладів (§6.5, p. 6).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / P@5 / R@10, ICXML-label (RTS 0.187 / 0.120 / 0.382; MACLR 0.181 / 0.119 / 0.373) | 0.234 / 0.119 / 0.357 | LF-Amazon-131K | Table 2, p. 6 |
| R@10, ICXML-retrieval (найкраще у стовпці) | 0.404 | LF-Amazon-131K | Table 2, p. 6 |
| P@1 / R@1 / R@10, ICXML-label (TAS-B 0.237 / 0.131 / 0.365; free generation 0.246 / 0.133 / 0.327) | 0.278 / 0.149 / 0.356 | LF-WikiSeeAlso-320K | Table 2, p. 6 |
| Приріст над TAS-B за P@1 / R@1 (текст) | +3.9 % / +1.8 % | LF-WikiSeeAlso-320K | §6.4, p. 6 |
| P@1, абляція переранжування: heuristic / monoT5-3B / LLM (200 прикладів) | 0.160 / 0.180 / 0.220 | LF-Amazon-131K | Table 4, p. 8 |
| P@1, абляція generate: free generation / TAS-B top-100 + rerank / ICL (200 прикладів) | 0.160 / 0.190 / 0.220 | LF-Amazon-131K | Table 3, p. 8 |
| R@10, rerank GPT-3.5 → GPT-4 (200 прикладів) | 0.353 → 0.427 | LF-WikiSeeAlso-320K | Table 5, p. 9 |
| P@1, Llama 2 + RankVicuna (GPT-3.5: 0.220) | 0.225 | LF-Amazon-131K (200) | Table 5, p. 9 |
| Гіперпараметри: m=5, n=5 (content) / n=30 (label-centric), k=10, s=10 | — | — | §6.3, p. 6 |
Метрики — P@k і R@k за протоколом Xiong et al. (MACLR); PSP/nDCG не звітуються (§6.3, p. 6). Обчислювальна вартість ніде не табульована: на тестовий приклад — m+2 LLM-виклики (генерація демонстрацій, ICL, rerank) + n·m і k·s запитів до ретривера.

## 6. Що бере огляд
- §7.7: zero-shot полюс генеративних методів — LLM звужує пошуковий простір генерацією кандидатів, а не індексом; шаблон generate → map-to-label-space → LLM-rerank. Teза: generation сама по собі (free generation) програє щільному ретриверу на 320K (Table 2), виграш дають демонстрації + переранжування (Tables 3–4).
- §6 / T6: ⟨none, none, 0, transfer, text⟩; hybrid=true (LLM + двоенкодерний ретривер над мітками); max L = 312 330.
- §7.6: TAS-B як компонент відображення згенерованого тексту в реальні мітки — «двоенкодер як словник» для генерації.
- §12 / T12: P@k/R@k без propensity; абляції на 200 прикладах (§6.5) — обмежена статистична сила; результати GPT-4 непорівнянні з повними таблицями.
- §13: (i) деградація на довгому списку при L=312K — «might be due to the large label space of 320K» (§6.4, p. 6): масштабна межа ICL-генерації; (ii) вартість виводу — мотивація LMTX (LLM лише вчитель); (iii) залежність від закритих моделей GPT-3.5/4 (§6.5, p. 8; Risks and Limitations, p. 9).
- §10: майбутня робота авторів — «diverse domains and multi-modal data» (§7, p. 9); власне мультимодальних експериментів немає.

## 7. Цитати ≤15 слів
- «cuts down the search space by generating a set of candidate labels through in-context learning» (Abstract, p. 1)
- «using LLMs for this task is either impractical or extremely expensive» (§1, p. 1)
- «the label set is too large to be given to the LLMs in their prompt» (§1, p. 1)
- «recasting the problem into a standard multi-label classification task» (§4.3, p. 5)
- «The underperformance might be due to the large label space of 320K» (§6.4, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, none, 0, none, text⟩; P/G/R/M підтверджено. W перекодовано none → transfer (найближче): у zero-shot усі мітки «хвостові», і єдиний механізм — перенос знань LLM/TAS-B; псевдодемонстрації — augmentation, тексти міток — label-features. Узгоджено з підказкою W=transfer для спорідненого zero-shot LMTX. Альтернатива W=none — на кодувальний прохід.
- Числа в частках [0,1] (Table 2), а не відсотках; у LMTX (zhang2025lmtx, Table 3) ICXML із Llama3-70B на EURLex-4K дає P@1 19.14 при 21.32 год виводу на 4×A100 — незалежна оцінка вартості, якої ця стаття не наводить (T13: різні LLM/датасети — не зводити).
- Претензія «advances the state of the art on two benchmarks» (Abstract) справджується для P@1/R@1; за R@10 на LF-WikiSeeAlso-320K TAS-B (0.365) > ICXML-label (0.356) (Table 2, p. 6) — автори визнають (§6.4, p. 6), «повністю компенсується» лише GPT-4 на 200-прикладній підвибірці (Table 5, p. 9).
- Варіант «retrieval» (з непарним train-корпусом) не перевершує генерацію за P@1, але кращий за R@10 (Table 2; §6.4, p. 6) — генерація демонстрацій ≠ обмеження через відсутність корпусу.
- Зв'язки: MACLR/RTS (щільні zero-shot ретривери, §6.2, p. 5) — попередники; LMTX (zhang2025lmtx) — прямий наступник, що прибирає LLM з виводу; XLGen (jung2023xlgen) — supervised генерація з кластерами; GPT-3 in-context у XLGen A.3 — попередній негативний результат без демонстрацій.
- Код: «publicly available for research purposes» (§1, p. 2) → code_available=true.
