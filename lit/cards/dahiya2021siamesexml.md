# dahiya2021siamesexml — SiameseXML: Siamese Networks meet Extreme Classifiers with 100M Labels

**Бібл.:** Dahiya K., Agarwal A., Saini D., K G., Jiao J., Singh A., Agarwal S., Kar P., Varma M. SiameseXML: Siamese Networks meet Extreme Classifiers with 100M Labels. ICML 2021, PMLR 139, pp. 2330–2340. arXiv: — (немає) · статус: verified (PMLR page)
**Повний текст:** прочитано повністю (PMLR PDF, 10 с.: анотація, §1–6, Табл. 1–4; статистики датасетів і виведення складності — у supplementary, який у файлі відсутній). Сторінки — за PDF статті (p. 1 = 2330).

## 1. Проблема, яку розв'язує
Deep XML для short-text задач (product-to-product, query-to-bid-phrase), де мітки мають текстові описи, а більшість міток — рідкісні (часто <5 навчальних точок; §1, p. 1). Сіамські моделі покривають zero-shot, але «neglect opportunities presented by few-shot labels» (§2, p. 2): few-shot мітку можна класифікувати, а не лише шукати. DECAF спирається на L̂ мета-міток і не масштабується (L̂≈130K при L≈1M, §2, p. 2); in-batch негативи при екстремальному L не знаходять корисних негативів (§2, p. 2). Мета — 100M міток із мілісекундним виводом.

## 2. Метод
Ймовірнісна модель (§3, p. 3): точка та мітка з одного простору X; класифікатор мітки w_l* ≈ вбудовування її тексту (постулат self-proximity, параметр ε_l), що мотивує модульність. **Module I** (§4, p. 4–5): сіамський енкодер E_θ (спільний для точок і міток) навчається декомпозованою тріплетною/контрастною втратою над мітко-центричними міні-батчами — мітки семплюють за розподілом частот у степені 0.45 (§4, p. 5), для кожної мітки 1 позитив і κ=1–5 важких негативних *точок* з батчу («mirrored» негативний майнінг, Fig. 2). **Module II** (§4, p. 6): три HNSW-графи — ANNS_z над трансформованими вбудованнями тексту міток z̃_l = Σ_m M_lm f_Ê(z_m) (лінійне вливання кореляцій міток, «mild benefits»), ANNS_μ над центроїдами міток v_l, ANNS_x над точками; запит за O(N D log L) дає ≤500 важких негативних *міток* на точку. **Module III**: OvA-класифікатори ініціалізуються w_l = N(z̃_l + η_l). **Module IV**: спільне донавчання η_l і резидуального шару R (токен-вбудовання заморожені) лише на S_i = P_i ∪ N̂_i, |S_i| ≤ O(log L) → O(N log L) доданків; асинхронне розподілене навчання з окремим R_j на GPU для 100M (§4, p. 7). **Вивід**: шортлист O(log L) через ті самі ANNS-графи, оцінка лише для нього: ŷ_l = α·w_lᵀE(x) + (1−α)(f_Ê(z_l)+v_l), O(D² + D log L), «around 12 milliseconds on a CPU» при 100M (§4, p. 6). Гібридизовано: сіамський енкодер (embedding) + HNSW-індекс (ANN) + OvA-класифікатори (neural-encoder); §5 — межа узагальнення Module I, незалежна від L.

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| learned-index | none | 1 | label-features | text | stated |
- **P=learned-index** — три HNSW-графи над навченими вбудованнями міток/центроїдів — постійний індекс над простором міток, що діє і в навчанні (шортлист негативів, Module II), і на виводі (шортлист кандидатів для OvA); той самий патерн, що Slice-HNSW у рубриці та MUFIN у картках. Дерева/кластерів немає.
- **G=none** — ні заданої таксономії, ні кластеризації: «this paper focuses on label text as a readily available form of label metadata» (§1, p. 1); HNSW — індекс, а не ієрархія міток; матриця M у z̃_l — лінійне змішування, не структура розбиття.
- **R=1** — структура лише скорочує кандидатів (негативи при навчанні, шортлист на виводі); у втраті O(N log L) доданків, але жодного структурного штрафу чи обмеження.
- **W=label-features** — текст мітки через сіамський енкодер задає w_l = N(z̃_l+η_l) і бере участь в оцінці (1−α)(f_Ê(z_l)+v_l); вторинно — «reweighting»-подібне семплювання міток ∝ p^0.45 (§4, p. 5), що «offer healthy representation to both popular and rare labels».
- **M=text** — короткі й повні тексти (Табл. 1–2, p. 8), запити Bing (Табл. 3, p. 9).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| LF-AmazonTitles-131K (short-text) | — (не надруковано в основному тексті) | — | Table 1, p. 8 |
| LF-WikiSeeAlsoTitles-320K (short-text) | — | — | Table 1, p. 8 |
| LF-AmazonTitles-1.3M (short-text) | — | — | Table 1, p. 8 |
| LF-Amazon-131K, LF-WikiSeeAlso-320K (full-text) | — | — | Table 2, p. 8 |
| Q2BP-4M / Q2BP-40M / Q2BP-100M (Bing click logs, proprietary; 4M = 10% міток 40M) | до 100M | — | §6, p. 7; Table 3, p. 9 |
Точні L і N у основному тексті не надруковані («refer to the supplementary material», §6, p. 7); стандартні значення для LF-колекцій див. kharbanda2024gandalf, Table 1.
**max_L:** 100,000,000 (Q2BP-100M: заголовок; «up to 100 million labels», §6, p. 7; Table 3, p. 9) — точне число міток не надруковано.

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| SiameseXML / SiameseXML++: PSP@1 · P@1 · час (h) | 35.44 · 40.98 · 0.94 / 35.8 · 41.42 · 1.13 | LF-AmazonTitles-131K | Table 1, p. 8 |
| ECLARE / DECAF / Astec / X-Transformer / LightXML: P@1 · час (h) | 40.74·2.16 / 38.40·2.16 / 37.12·1.83 / 29.95·64.40 / 35.6·71.4 | LF-AmazonTitles-131K | Table 1, p. 8 |
| SiameseXML / ++: PSP@1 · P@1 · час (h) | 27.05 · 31.3 · 1.59 / 26.82 · 31.97 · 1.87 | LF-WikiSeeAlsoTitles-320K | Table 1, p. 8 |
| ECLARE / DECAF / Astec: PSP@1 · P@1 | 22.01·29.35 / 16.73·25.14 / 13.69·22.72 | LF-WikiSeeAlsoTitles-320K | Table 1, p. 8 |
| SiameseXML / ++: PSP@1 · P@1 · час (h) | 27.93 · 47.22 · 8.6 / 27.12 · 49.02 · 9.89 | LF-AmazonTitles-1.3M | Table 1, p. 8 |
| ECLARE / GalaXC / DECAF: PSP@1 · P@1 · час (h) | 23.43·50.14·70.59 / 25.22·49.81·9.55 / 22.07·50.67·74.47 | LF-AmazonTitles-1.3M | Table 1, p. 8 |
| SiameseXML / ++: PSP@1 · P@1 · час (h) | 37.09 · 44.15 · 0.98 / 37.56 · 44.81 · 1.18 | LF-Amazon-131K (full-text) | Table 2, p. 8 |
| SiameseXML / ++: PSP@1 · P@1 · час (h) | 28.91 · 40.67 · 1.94 / 29.01 · 42.16 · 2.33 | LF-WikiSeeAlso-320K (full-text) | Table 2, p. 8 |
| SiameseXML vs TwinBert: PSP@1 · P@1 | 74.82 · 80.84 vs 60.76 · 61.54 | Q2BP-100M | Table 3, p. 9 |
| SiameseXML: PSP@1 · P@1 | 58.86 · 70.33 | Q2BP-40M | Table 3, p. 9 |
| Абляція: f_Ê(z_l) → +v_l → +класифікатори: P@1 · Recall@500 | 27.6·57.66 → 28.03·63.74 → 31.3·63.74 | LF-WikiSeeAlsoTitles-320K | Table 4, p. 9 |
| Точність відносно лідерів | «2–13% more accurate» | бенчмарки | Abstract, p. 1; §6, p. 8 |
| Затримка виводу | ≈12 ms на CPU | Q2BP-100M | §4, p. 6 |
| Обладнання для часів навчання | 24-core Xeon 2.6 GHz + 1× V100 (Q2BP — кілька GPU) | — | §6, p. 8 |

## 6. Що бере огляд
- **§7.6 (двоенкодери), §5, T6:** ⟨learned-index, none, 1, label-features, text⟩, hybrid=true {embedding, ann, neural-encoder}; теза: роль розбиття виконує не дерево, а «вбудовування + ANN-пошук», і саме ця схема (Module I→IV) стала шаблоном NGAME/DEXA/Renee/MUFIN.
- **§7.3 (межа дерев і гібридів):** SiameseXML як контрприклад до DECAF: без мета-міток/кластерів; шортлист будується індексом над вбудованнями, тому «розбиття» нема, а індекс є.
- **§9 (хвіст), T6/W:** класифікатор few-shot мітки ініціалізується з тексту (w_l = N(z̃_l+η_l)); виграш саме на PSP: на LF-AmazonTitles-1.3M SiameseXML++ веде за PSP@1 (27.12 vs ECLARE 23.43), але програє за P@1 (49.02 vs DECAF 50.67, ECLARE 50.14) — Table 1, p. 8.
- **§7.8, T7:** навчання O(N log L) доданків/епоху; ANNS-запити O(N D log L); вивід O(D² + D log L), ≈12 ms при 100M; пам'ять OvA Ω(LD) → асинхронне розподілення класифікаторів по GPU (§4, p. 7); межа узагальнення Module I не залежить від L (§5).
- **§11, T10:** Q2BP-4M/40M/100M — пропрієтарні, недоступні; LF-колекції — L/N лише в supplementary.
- **T13:** Gandalf (Table 3) цитує «SiameseXML» числами SiameseXML++ (131K: 41.42/35.8; 320K: 31.97; 1.3M: 49.02); ECLARE 131K P@1 у Gandalf 40.46 vs 40.74 тут.

## 7. Цитати ≤15 слів
- «melding Siamese architectures with high-capacity extreme classifiers» (Abstract, p. 1)
- «this paper focuses on label text as a readily available form of label metadata» (§1, p. 1)
- «starved rare labels of gradient updates» (§4, p. 5)
- «evaluate 1-vs-all classifiers for only the shortlisted labels» (§4, p. 6)
- «around 12 milliseconds on a CPU even on the dataset with 100M labels» (§4, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Індексні підказки конфліктували: xmc-dense-llm ⟨none, none, 0, label-features⟩ vs xmc-tree-hybrid ⟨learned-index, none, 1, label-features⟩. За текстом три HNSW-графи над мітками — постійний індекс, що гейтує OvA-стадію і в навчанні, і на виводі (§4, p. 6) → learned-index, R=1; «none» залишаємо для чистого dual-encoder retrieval без класифікаторів (як ViXML). Узгоджено з карткою mittal2022mufin.
- «2–13% more accurate» стосується PSP/сумарно; за P@1 на LF-AmazonTitles-1.3M DECAF, ECLARE і GalaXC вищі (Table 1, p. 8) — перевага SiameseXML саме хвостова.
- Датасетні статистики, визначення метрик і виведення складності — у supplementary, якого немає у файлі; L/N для LF-колекцій у картці не наведено.
- Q2BP — пропрієтарні дані Bing; результати онлайн A/B (CTR, coverage, revenue) — без чисел в анотації.
- Gandalf (kharbanda2024gandalf, §4.1) використовує SiameseXML як приклад двоетапної схеми w_l = Φ(z_l)+η_l, яку замінює аугментацією даних.
- Код: https://github.com/Extreme-classification/siamesexml (Abstract, p. 1).
