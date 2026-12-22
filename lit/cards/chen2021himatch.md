# chen2021himatch — HiMatch: Hierarchy-aware Label Semantics Matching Network (спільне вбудовування текст–мітка + ієрархічно-ярусна margin-втрата)

**Бібл.:** Chen H., Ma Q., Lin Z., Yan J. Hierarchy-aware Label Semantics Matching Network for Hierarchical Text Classification. ACL-IJCNLP 2021, pp. 4370–4379. DOI: 10.18653/v1/2021.acl-long.337 · статус: verified (Crossref). arXiv-версії немає.
**Повний текст:** прочитано повністю (pdftotext -layout; сторінки — друковані ACL 4370–4379).

## 1. Проблема, яку розв'язує
HTC-моделі (HiAGM, KAMG) кодують кореляції міток, але «ignored the interaction between text semantics and label semantics» і зводять задачу до множини незалежних бінарних класифікаторів (§1, p. 4370). Ключові виклики HTC названо «large-scale, imbalanced, and structured label hierarchy» (§1, p. 4370, за Mao 2019). Мета — сформулювати HTC як задачу семантичного зіставлення тексту й міток у спільному просторі, де тонкі цільові мітки ближчі за грубі, а ті — за неправильні (§1, p. 4371).

## 2. Метод
Текстовий енкодер — як у HiAGM (bi-GRU + CNN {2,3,4} + text feature propagation по ієрархії; для EURLEX без CNN і пропагації, §4.1, p. 4375). Енкодер міток — GCN тієї самої структури над ієрархією: вбудовування міток V_l створюються «by averaging of pre-trained label embeddings» (усереднення передтренованих векторів слів назви мітки), далі S_l = σ(E⃗·V_l·W_g3 + E⃖·V_l·W_g4) (eq. 2, §3.2, p. 4373). Обидва проєктуються FFN у спільний простір розмірності 200 (eq. 3–4, p. 4373). Три втрати (eq. 8, §3.4, p. 4374): L = L_cls + λ1·L_joint + λ2·L_match, λ1=λ2=1 (p. 4375). L_joint — MSE між Φ_t і Φ_pl цільових міток (eq. 5, p. 4373). L_match = max(0, D(Φ_t,Φ_pl) − D(Φ_t,Φ_nl) + γ) — triplet-втрата з L2-нормованою евклідовою відстанню (eq. 6, §3.3.2, p. 4374). **Ієрархічно-обізнана маржа:** порядок d1 (тонкі цільові) < d2 (грубі цільові) < d3 (неправильні сусіди-сиблінги) < d4 (інші неправильні) реалізовано ярусними маржами γ2 = αγ, γ3 = βγ, γ4 = γ, 0<α<β<1 (eq. 7, p. 4374); γ=0.2 (RCV1/WOS), 0.5 (EURLEX); α=0.01, β=0.5 (p. 4375). **Ієрархічно-обізнаний семплінг негативів:** «it is time-consuming to calculate every label's matching loss», тому для кожної тонкої мітки беруться всі батьки, один сиблінг, одна випадкова неправильна мітка (§3.3.2, p. 4374). Класифікація — FC над S_t (не в спільному просторі — інакше перенавчання, §3.4, p. 4374); для zero-shot на EURLEX — скалярний добуток текст×мітка (p. 4375). BERT-варіант: BERT замість текстового енкодера, мітки ініціалізовано BERT-вбудовуваннями (p. 4375). Гібридизації в сенсі рубрики немає (нейронний енкодер + GCN міток; без індексу).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | given-taxonomy | 3 | label-features | text | stated (G, R, W, M) / inferred (P) |
- **P=none** — фінальна класифікація — плоский FC/BCE над усім |L| (§3.4, p. 4374); семплінг негативів звужує лише L_match, не простір передбачень.
- **G=given-taxonomy** — ієрархії RCV1-V2, WOS, EURLEX-57K (EUROVOC) (Table 1, p. 4374).
- **R=3** — явний доданок L_match із маржами, що залежать від положення мітки в таксономії (батько/сиблінг/інше) — «taxonomy margin» є взірцем R=3 у рубриці; абляція: α=β=1 («ignores hierarchical structure completely») знижує Macro-F1 з 64.11 до 63.45 (Table 6, p. 4376). Вторинно R=1: ієрархічно-обізнаний семплінг негативів (структура як вибірка кандидатів для втрати) — зняття дає 63.45 (Table 5, p. 4376).
- **W=label-features** — вбудовування міток із передтренованих векторів назв міток (§3.2, p. 4373) і BERT-ініціалізація (p. 4375); саме вони дозволяють few-/zero-shot передбачення на EURLEX через схожість текст–мітка (p. 4375), а звіт розбито на Frequent/Few(≤50)/Zero (Table 4, p. 4376). Конфлікт підказок (hier-htc: label-features; hier-losses: none) розв'язано на користь label-features текстом.
- **M=text** — новини, наукові анотації, законодавство ЄС (Table 1, p. 4374).

## 4. Датасети й масштаб
| Колекція | |L| | Глибина | Avg міток | Train / Val / Test | Джерело |
|---|---|---|---|---|---|
| RCV1-V2 | 103 | 4 | 3.24 | 20 833 / 2 316 / 781 265 | Table 1, p. 4374 |
| WOS | 141 | 2 | 2 | 30 070 / 7 518 / 9 397 | Table 1, p. 4374 |
| EURLEX-57K | 4 271 | 5 | 5 | 45 000 / 6 000 / 6 000 | Table 1, p. 4374 |
EURLEX-57K: «tagged with about 4.3k labels»; мітки поділено на zero-shot / few-shot (частота у train ≤ 50) / frequent; корпус «only tagged with fine-grained labels», батьки не є цілями (§4.1, p. 4374).
**max_L:** 4 271 (Table 1, p. 4374; EURLEX-57K). L_unit: RCV1/WOS — all-nodes (як у HiAGM), EURLEX — лише тонкі цільові мітки (leaves-as-targets), Table 1: «|L|: Number of target classes».

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| Micro-F1 / Macro-F1, HiMatch (HiAGM 83.96 / 63.35; HiLAP-RL 83.30 / 60.10) | 84.73 / 64.11 | RCV1-V2 | Table 2, p. 4375 |
| Micro-F1 / Macro-F1, BERT → BERT+HiMatch | 86.26 / 67.35 → 86.33 / 68.66 | RCV1-V2 | Table 2, p. 4375 |
| Micro-F1 / Macro-F1, HiMatch (HiAGM 85.82 / 80.28) | 86.20 / 80.53 | WOS | Table 3, p. 4375 |
| Micro-F1 / Macro-F1, BERT → BERT+HiMatch | 86.26 / 80.58 → 86.70 / 81.06 | WOS | Table 3, p. 4375 |
| R@5 / nDCG@5, HiMatch — Frequent | 0.769 / 0.830 | EURLEX-57K | Table 4, p. 4376 |
| R@5 / nDCG@5, HiMatch — Few-shot (BIGRU-LWAN 0.661 / 0.618) | 0.697 / 0.648 | EURLEX-57K | Table 4, p. 4376 |
| R@5 / nDCG@5, HiMatch — Zero-shot (AGRU-KAMG 0.528 / 0.414 найкраща) | 0.399 / 0.372 | EURLEX-57K | Table 4, p. 4376 |
| R@5 / nDCG@5, HiMatch — Overall | 0.705 / 0.807 | EURLEX-57K | Table 4, p. 4376 |
| Абляція Macro-F1: w/o L_joint / w/o L_match / w/o hier. sampling | 62.57 / 63.58 / 63.45 (повна 64.11) | RCV1-V2 | Table 5, p. 4376 |
| Гіперпараметри: α=β=1 (ієрархію проігноровано) / α,β переставлені | 63.45 / 63.35 Macro-F1 | RCV1-V2 | Table 6, p. 4376 |
| Час навчання відносно HiAGM (batch 64) | 1.11× | RCV1-V2 | §4.3.5, p. 4378 |
| Параметри HiMatch / HiAGM | 37.4 M / 27.8 M | RCV1-V2 | §4.3.5, p. 4378 |

## 6. Що бере огляд
- §8.2 (межа масштабу HTC): єдиний із HTC-«глобальних» методів цієї лінії, перевірений на L = 4 271 (EURLEX-57K) — уже XMC-ранг 10^3–10^4, але з відмовою від CNN/пропагації й з ранжувальними метриками замість F1 (§4.1, p. 4375); показує, що обчислення L_match по всіх мітках «time-consuming», звідки семплінг (§3.3.2, p. 4374) — це та сама причина, що веде XMC до індексів негативів.
- §7.6 (двоенкодери) / §7.5 (ознаки міток) / T6: ⟨none, given-taxonomy, 3, label-features, text⟩; спільний простір текст–мітка з triplet-втратою — HTC-версія dual-encoder; hybrid=false; partition_pipeline=false.
- §8.4 / T8: джерело штрафу — ярусна маржа за відношенням у дереві (батько/сиблінг/інше) у triplet-втраті над L2-нормованою евклідовою відстанню; d_T — лише грубо (3 яруси, не метрика); n_l — ні; multi-label; max L = 4 271; partition-конвеєр — ні; текст; метрика приросту — Macro-F1 (+0.76 над HiAGM на RCV1-V2) і R@5/nDCG@5 по частотних кошиках.
- §9 (хвіст): рідкісний із HTC-статей звіт за кошиками Frequent/Few/Zero: «The largest improvements come from few-shot labels» (§4.2, p. 4376); zero-shot програє KAMG; порівнево — «some long-tailed labels» на 2–3 рівнях RCV1 (§4.3.4, p. 4378).
- §7.8 / T7: одна з небагатьох HTC-робіт із явним звітом вартості: 1.11× часу HiAGM, 37.4 M параметрів проти 27.8 M, зростання — від енкодера міток (§4.3.5, p. 4378).
- §11 / T10: EURLEX-57K (L=4 271, глибина 5, 45 K train, few-shot ≤50) — зв'язок із EURLex-4K XMC-репозиторію (інша версія колекції).
- §12 / T12: Micro/Macro-F1 для RCV1/WOS; R@5/nDCG@5 для EURLEX, бо «does not introduce a significant bias towards frequent labels» (§4.1, p. 4374).

## 7. Цитати ≤15 слів
- «the semantics relationship should be closer if two labels are closer in the hierarchical structure» (§3.3.2, p. 4374)
- «it is time-consuming to calculate every label's matching loss» (§3.3.2, p. 4374)
- «is tagged with about 4.3k labels» (§4.1, p. 4374, EURLEX-57K)
- «The largest improvements come from few-shot labels» (§4.2, p. 4376)
- «the training time of HiMatch is 1.11 times that of HiAGM with batch size 64» (§4.3.5, p. 4378)

## 8. Розбіжності, застереження, зв'язки
- **max_L:** індекс вважав, що точне 4 271 доступне лише через Im et al. 2023; насправді Table 1 самої статті (p. 4374) друкує 4271 — джерело виправлено на первинне.
- **W:** конфлікт підказок (label-features vs none) розв'язано текстом: V_l — усереднені передтреновані вбудовування назв міток (§3.2, p. 4373), BERT-ініціалізація міток (p. 4375), zero-shot через схожість (p. 4375) → label-features.
- **R:** індекс — R=3 (обидві підказки); підтверджено; вторинно R=1 (ієрархічний семплінг негативів).
- **uses_tree_distance:** маржі — монотонна, але триярусна функція відношення (не повна d_T); у сайдкарі false з приміткою «coarse-tiered».
- Внесок ієрархічної маржі скромний: α=β=1 → −0.66 Macro-F1 (Table 6); зняття всього L_match → −0.53 (Table 5); основний приріст — від L_joint (−1.54 без нього).
- Код: посилання на репозиторій у тексті не знайдено → code_available=false (не заявлено).
- Зв'язки: будує на HiAGM (zhou2020hiagm: той самий текстовий енкодер, ті самі RCV1/WOS); порівнюється з HiLAP (mao2019hilap); HiTIN (zhu2023hitin) використовує HiMatch як базу і критикує пам'ять dual-encoder-моделей.
