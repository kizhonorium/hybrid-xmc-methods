# zhang2025lmtx — LMTX: LLM як учитель для zero-shot тегування в екстремальному масштабі (ANN-shortlist → yes/no LLM-фільтр → triplet-навчання двоенкодера; LLM відсутня на виводі)

**Бібл.:** Zhang J., Ullah N., Babbar R. Large Language Model as a Teacher for Zero-shot Tagging at Extreme Scales. COLING 2025, pp. 3465–3478 (ACL Anthology 2025.coling-main.233, DOI не присвоєно) · arXiv: 2406.09288v2 · статус: verified (publisher page)
**Повний текст:** прочитано повністю (анотація, §1–5, Табл. 1–6, Алг. 1, додатки A.1, A.3, A.4, A.6; сторінки за arXiv v2)

## 1. Проблема, яку розв'язує
Extreme Zero-shot XMC (EZ-XMC): є лише сирі тексти екземплярів {X_i} і заданий набір міток із текстами {l_k}, жодних анотованих пар (§2, p. 2–3). SOTA-двоенкодери MACLR/RTS вчаться на «suboptimal pseudo labels» — заголовках або сегментах документа, які не відповідають задачі тегування; LLM-підхід ICXML дає кращу відповідність мітка–екземпляр, але «computationally expensive and impractical for real-world EZ-XMC applications due to their heavy inference costs» (Abstract, p. 1). Мета — «inherits the LLM's knowledge while avoiding the inference-time computational burden» (§1, p. 2).

## 2. Метод
Три стадії (Fig. 2, p. 3; Algorithm 1, p. 4). **Stage I:** (пред)навчений двоенкодер E_θ зі спільними вагами (DistilBERT, ініціалізація msmarco-distilbert-base-v4, 768-d; A.1, p. 12) вкладає всі документи і всі L міток; HNSW-ANNS над вкладеннями міток повертає для кожного документа shortlist S_i з top-j міток (§3, p. 3–4; j=10 оптимально, A.4, p. 13). **Stage II (LLM як учитель):** для кожної пари (документ, мітка з shortlist) LLM (WizardLM-13B-V1.0; в абляції Llama2-13B, Vicuna-13B; A.1, p. 12) відповідає на промпт «document = {X_i}, is the tag {l_ik} relevant to the document? answer yes or no»; «yes» → псевдопозитив (§3, p. 4). **Stage III:** двоенкодер донавчається triplet-втратою з косинусною подібністю і маржею γ=0.3 (eq. 1, p. 4; A.1, p. 12); по одному псевдопозитиву на документ (як у NGAME/Dahiya 2023), негативи — in-batch; використання відкинутих LLM міток як hard negatives погіршує результат через false negatives (§5, Fig. 4, p. 7). Курикулум: цикли «переобчислити вкладення → новий shortlist → новий LLM-фільтр → навчання», зупинка, коли P@1 на dev (800 документів із псевдомітками LLM) перестає рости (Algorithm 1, p. 4; A.1, p. 12). **Вивід:** лише двоенкодер + Faiss MIPS над вкладеннями міток, top-m — «ensures a sublinear time complexity for each instance», індекс будується один раз (§3, p. 4–5). Навчання на підвибірках по 30 000 документів для AmazonCat-13K, LF-WikiSeeAlso-320K, LF-Wikipedia-500K (усереднення по 3 випадкових підвибірках), тоді як бейзлайни використовують повні набори (§4, p. 5; A.1, p. 12). Гібридизація: LLM (учитель, лише на навчанні) + двоенкодер + ANN/MIPS-індекс (HNSW/Faiss) — «гібрид поколінь», без будь-якої структури над мітками.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | transfer | text | inferred (P, G, R) / stated (W, M) |
- **P=none** — простір міток не розбивається; кандидати — top-j за ANN над плоскими вкладеннями міток (§3, p. 3–4), тобто «dual-encoder+ANN» за рубрикою.
- **G=none** — ні заданої, ні навченої структури над мітками; HNSW/MIPS — індекс над вкладеннями, а не ієрархія.
- **R=0** — жодна структура міток не входить у ціль (triplet-втрата з in-batch негативами, eq. 1, p. 4). Другорядне прочитання R=1: ANN-shortlist звужує кандидатів для LLM-учителя (майнінг псевдопозитивів), але не задає негативів і не є структурою над мітками.
- **W=transfer** — дистиляція знань LLM у двоенкодер: «inherits the LLM's knowledge» (§1, p. 2); zero-shot — усі мітки небачені; вторинно label-features (тексти міток кодуються E_θ, §2, p. 3).
- **M=text** — п'ять текстових колекцій (Table 1, p. 5).

## 4. Датасети й масштаб
| Колекція | L | N train / test | Середньо прикладів на мітку (LN) | Джерело |
|---|---|---|---|---|
| EURLex-4K | 3 956 | 15 511 / 3 803 | 20.79 | Table 1, p. 5 |
| Wiki10-31K | 30 938 | 14 146 / 6 616 | 8.52 | Table 1, p. 5 |
| AmazonCat-13K | 13 330 | 1 186 239 / 306 782 | 448.57 | Table 1, p. 5 |
| LF-WikiSeeAlso-320K | 312 330 | 693 082 / 177 515 | 4.67 | Table 1, p. 5 |
| LF-Wikipedia-500K | 501 070 | 1 813 391 / 783 743 | 24.75 | Table 1, p. 5 |
**max_L:** 501 070 (Table 1, p. 5; L_unit: мітки репозиторію). LMTX навчається лише на 30K документів для трьох найбільших колекцій (§4, p. 5).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| P@1 / R@10, LMTX (RTS 30.67 / 28.23; MACLR 28.44 / 28.52) | 40.25 / 31.61 | LF-Wikipedia-500K | Table 2, p. 6 |
| P@1 / P@5, LMTX (RTS 30.58 / 17.73) | 47.28 / 21.98 | EURLex-4K | Table 2, p. 6 |
| P@1, LMTX (msmarco-distilbert 54.17; RTS 47.73) | 57.89 | Wiki10-31K | Table 2, p. 6 |
| P@1, LMTX (RTS 18.89) | 25.91 | AmazonCat-13K | Table 2, p. 6 |
| P@1 / R@10, LMTX (RTS 18.64 / 35.47 — RTS кращий за R@10) | 19.11 / 32.44 | LF-WikiSeeAlso-320K | Table 2, p. 6 |
| Приріст P@1 над найкращим бейзлайном (текст) | +31 % / +37 % | LF-Wikipedia-500K / AmazonCat-13K | §4, p. 5 |
| P@1 / час виводу (год) / GPU: ICXML-Llama3-70B vs LMTX-DistilBERT-66M | 19.14 / 21.32 / 4×A100-80GB vs 47.28 / 0.019 / 1×A100-40GB | EURLex-4K | Table 3, p. 7 |
| P@1 / час виводу (год): ICXML-Llama3-70B vs LMTX (два підмножини по 3 500) | 26.13 / 15.53 vs 19.22 / 0.032 | LF-WikiSeeAlso-320K | Table 3, p. 7 |
| P@1 за учителем WizardLM / Vicuna / Llama2 (13B) | 40.25 / 39.37 / 41.67 | LF-Wikipedia-500K | Table 4, p. 7 |
| P@1 за однакової ініціалізації: RTS-SI vs LMTX | 17.87 vs 25.91 | AmazonCat-13K | Table 5, p. 7 |
| Час навчання (год): MACLR / RTS / LMTX-30k | 28.86 (4 A100) / 35.60 (4 A100) / 22.79 (2 A100) | AmazonCat-13K | Table 6, p. 13 |
| Час навчання (год): MACLR / RTS / LMTX-30k | 28.88 / 26.66 / 26.03 | LF-WikiSeeAlso-320K | Table 6, p. 13 |
| Оптимальний розмір shortlist j | 10 (5 шкодить, >10 без виграшу) | EURLex-4K | A.4, Fig. 5, p. 13 |
Метрики — P@k, R@k (за протоколом Reddi 2019 / MACLR / RTS; §4, p. 5); PSP не звітується. Вивід — сублінійний MIPS (§3, p. 4–5).

## 6. Що бере огляд
- §7.7: «гібрид поколінь» — LLM лише як учитель (yes/no-оракул над ANN-shortlist), учень — двоенкодер із сублінійним MIPS; знімає головне заперечення проти ICXML: ~1000× менший час виводу за вищої P@1 на EURLex-4K (Table 3, p. 7). Теза: генеративна/LLM-компонента переноситься в навчання, а сублінійний пошук залишається на виводі.
- §7.6: двоенкодер + ANN як учень; triplet-втрата з одним позитивом і in-batch негативами (як NGAME); hard negatives від LLM шкодять (false negatives).
- §6 / T6: ⟨none, none, 0, transfer, text⟩; hybrid=true (llm + embedding + ann + neural-encoder); partition_pipeline=false; max L = 501 070.
- §7.8 / T7: вартість навчання = цикли × (N_train × j LLM-запитів + перебудова індексу); 30K-підвибірка як інструмент контролю вартості (Fig. 3, p. 6); Table 6 — години навчання проти MACLR/RTS.
- §10 (zero-shot/перенос): усі мітки небачені; LN у Table 1 — щільність прикладів на мітку (4.67 для WikiSeeAlso — найрідший).
- §12 / T12: P@k/R@k, без PSP; Table 3 порівняння ICXML на 3 500-прикладних підмножинах — інша вибірка, ніж Table 2 (T13).
- §13: залежність від якості LLM-фільтра (Fig. 6 overlap псевдоміток з істиною, p. 13); R@10 на LF-WikiSeeAlso-320K нижчий за RTS (Table 2).

## 7. Цитати ≤15 слів
- «LMTX utilizes an LLM to identify high-quality pseudo labels during training» (Abstract, p. 1)
- «This design eliminates the need for LLMs at inference time» (Abstract, p. 1)
- «inherits the LLM's knowledge while avoiding the inference-time computational burden» (§1, p. 2)
- «is the tag {l_ik} relevant to the document? answer yes or no» (§3, p. 4)
- «ensures a sublinear time complexity for each instance» (§3, p. 4–5)

## 8. Розбіжності, застереження, зв'язки
- Підказка індексу ⟨none, none, 0, transfer, text⟩ повністю підтверджена текстом; HNSW-індекс над мітками не трактую як learned-index (P) чи структуру (R=1), бо рубрика прямо відносить «dual-encoder+ANN» до P=none і індекс не входить у втрату.
- max_L: індекс — null; текст — 501 070 (Table 1, p. 5).
- EURLex-4K тут має L=3 956, N=15 511 (репозиторій APLC_XLNet), а не 3 993 / 15 539 як у Parabel (Table 1) — різні версії колекції; для T13 не зводити.
- ICXML у Table 3 (p. 7) — це відкриті Llama3-70B/Vicuna-33B/WizardLM-13B, а не GPT-3.5 з оригінальної статті (zhu2024icxml, P@1 0.278 на LF-WikiSeeAlso-320K); на підмножинах ICXML-Llama3-70B (26.13) > LMTX (19.22) за P@1 — LMTX виграє лише за вартістю там, де LLM 70B; на EURLex-4K LMTX виграє і за точністю.
- Бейзлайни навчаються на повних наборах, LMTX — на 30K документів (§4, p. 5) — асиметрія бюджету на користь LMTX за часом, але не за даними.
- Зв'язки: MACLR/RTS (псевдомітки з заголовків/сегментів) — попередники; ICXML — LLM-конкурент; NGAME (Dahiya 2023) — джерело навчальної процедури; XLGen — supervised генерація.
- Код: https://github.com/xmc-aalto/LMTX (footnote 1, p. 1) → code_available=true.
