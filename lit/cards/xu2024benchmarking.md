# xu2024benchmarking — бенчмарк zero-shot VLM: узгодженість по гранулярності (ImageNet + WordNet) і чутливість до специфічності тексту

**Бібл.:** Xu Z., Zhu Y., Deng S., Mittal A., Chen Y., Wang M., Favaro P., Tighe J., Modolo D. Benchmarking Zero-Shot Recognition with Vision-Language Models: Challenges on Granularity and Specificity. CVPRW 2024 (MMFM workshop), pp. 1827–1836. DOI: 10.1109/CVPRW63382.2024.00189; arXiv:2306.16048v3 (18 Jun 2024) · статус: verified (Crossref, за індексом)
**Повний текст:** прочитано повністю (анотація, §1–7, Табл. 1–4, Fig. 1–5; текст arXiv v3, 13 с.)
**Тип:** не метод — бенчмарк/емпіричне дослідження (is_method=false).

## 1. Проблема, яку розв'язує
Стандартні zero-shot оцінки VLM (ImageNet, Flickr30K, COCO) не мають «notion of granularity of concepts» і не виявляють загальних патернів провалу у відкритому світі (§1, p. 1). Два питання: (1) чи VLM узгоджено розпізнає поняття на різних рівнях гранулярності заданої таксономії («leopard» і «feline»); (2) чи VLM-оцінка відображає *правильність* тексту, а не лише схожість з тренувальними підписами (специфічність).

## 2. Що зроблено (протокол бенчмарку)
**Гранулярність (§4, pp. 3–5):** ImageNet-1K розширено WordNet-ієрархією: до 1 000 листкових міток додано 820 міток-предків (§4, p. 3) → мультимітковий zero-shot протокол (кожне зображення позитивне для листка і всіх його предків), метрика — mAP по листках і по предках. Предки оцінюються трьома способами: сирі оцінки промпту предка (Anc_raw), поширення max від прямих дітей (Anc_child, eq. 2, p. 4) і від листків (Anc_leaf). Ключова метрика — різниця Δ між сирими й поширеними оцінками як міра «як VLM з'єднує грубі й дрібні поняття» (§4, p. 4). Моделі: CLIP (B/L-400M), OpenCLIP (B-400M, B/L/H-2B), UniCL (Swin-B; YFCC / IN21K / YFCC+IN21K / All), K-LITE, BLIP, BLIP-ft-coco, FLAVA (Table 1, p. 3; Table 2, p. 4). **Специфічність (§5, pp. 6–7):** image-to-text retrieval на MS-COCO з 100 випадковими негативами на запит; позитиви різної специфічності — справжній підпис Cap⁺, довгий Localized-narratives Cap⁺_ln, мультимітковий промпт Prompt⁺_m, одномітковий Prompt⁺_s; негативи — підписи випадкових (Cap⁻_rd) і релевантних (Cap⁻_rl) зображень та підписи з підміненою сутністю (Cap⁻_er). **Донавчання (§6, p. 8):** CLIP-B донавчено на важких позитивах/негативах (порівняння з NegCLIP і CLIP-B-ft-coco).

## 3. Кодування ⟨P, G, R, W, M⟩
Не застосовується (бенчмарк): P/G/R/W/M = null. Для T12/T10: таксономія задана (WordNet), модальність — cross-modal-in-domain (зображення + текстові промпти класів), мультимітковість — так (листок + предки).

## 4. Датасети й масштаб
| Колекція | L | N | Глибина | Джерело |
|---|---|---|---|---|
| ImageNet-1K + WordNet-предки | 1 000 листків + 820 предків = 1 820 вузлів | — (ImageNet val; N не надруковано) | рівні 0–17 (Fig. 3, p. 5) | §4, p. 3; Fig. 3, p. 5 |
| MS-COCO 2017 (image-to-text retrieval) | — | 100 негативів на запит | — | §5, p. 6 |
**max_L:** 1 820 (L_unit: all-nodes = 1 000 leaves + 820 ancestors; §4, p. 3).

## 5. Метрики та ключові числа
| Метрика | Значення | Модель / колекція | Адреса |
|---|---|---|---|
| mAP leaves / Anc_raw / Anc_child (Δ) / Anc_leaf (Δ) | 65.06 / 33.64 / 57.72 (+24.08) / 72.25 (+38.61) | CLIP L-400M, ImageNet+WordNet | Table 2, p. 4 |
| mAP leaves / Anc_raw / Anc_child (Δ) / Anc_leaf (Δ) | 68.28 / 32.70 / 58.70 (+26.00) / 74.93 (+42.23) | OpenCLIP H-2B | Table 2, p. 4 |
| mAP leaves / Anc_raw / Anc_child (Δ) / Anc_leaf (Δ) — єдина модель з Anc_raw > leaves | 26.28 / 38.15 / 39.30 (+1.15) / 41.23 (+3.08) | UniCL IN21K | Table 2, p. 4 |
| mAP leaves: UniCL YFCC vs UniCL IN21K | 35.75 vs 26.28 | UniCL, ImageNet | §4, p. 5 |
| Частка предків, для яких поширення від листків покращує mAP | 775 з 820 | усі моделі (Fig. 3-Right) | §4, p. 5 |
| Retrieval mAP: Cap⁺ vs Cap⁻_rd / Cap⁻_rl / Cap⁻_er | 94.78 / 82.77 / 28.10 | CLIP-B, MS-COCO | Table 3, p. 7 |
| Retrieval mAP: Prompt⁺_s vs Cap⁻_rd / Cap⁻_rl / Cap⁻_er | 55.69 / 30.17 / 4.47 | CLIP-B, MS-COCO | Table 3, p. 7 |
| Retrieval mAP: Prompt⁺_m vs Cap⁻_er | 7.19 | CLIP-B | Table 3, p. 7 |
| Після донавчання «Ours»: Cap⁺ vs Cap⁻_er / Prompt⁺_s vs Cap⁻_er / Prompt⁺_m vs Cap⁻_er (NegCLIP: 51.88 / 6.09 / 6.70) | 75.74 / 29.05 / 55.95 | CLIP-B fine-tuned, MS-COCO | Table 4, p. 8 |
| Після донавчання: Cap⁺_ln vs Cap⁻_rl (спад з 60.00) | 55.11 | CLIP-B fine-tuned | Table 4, p. 8 |
| Частота назв класів у підписах LAION-2B зростає з рівнем, крім рівнів ≥ 16 | — | OpenCLIP LAION-2B | Fig. 4, p. 6 |

## 6. Що бере огляд
- §8.6 (імпліцитна ієрархія) — головна теза для секції: ієрархічна узгодженість у CLIP-подібних VLM **не виникає сама собою**: сирі промпти предків дають на 20–42 п.п. mAP менше, ніж агрегація від листків (Table 2), тобто модель «знає» листки, але не грубі поняття; винятком є UniCL, навчений на IN21K з явними грубими класами. Виклики zero-shot з ієрархією: (а) зсув гранулярності в даних претренування (alt-text тяжіє до дрібних понять, Fig. 4); (б) провал на найглибших, рідкісних рівнях (dip на рівні 17, p. 5) — місток до §9 (хвіст); (в) оцінка = схожість, а не правильність (специфічність, Table 3).
- §10 (мультимодальність): емпіричний аргумент, чому HGCLIP/HAPrompts/TARA потрібні явні механізми ієрархії; автори самі радять cross-modal fusion і генеративні LLM/vision-LLM як напрям (§7, p. 8) — прямий місток до tan2026llmbottleneck (де показано, що LLM-бекбон сам є вузьким місцем).
- §12 / T12: метрика «Δ між сирою і поширеною оцінкою предка» як міра ієрархічної узгодженості для мультиміткового zero-shot; припущення — заданий WordNet-DAG, кожне зображення позитивне для всіх предків; порівняння з HCA (TARA/tan) — там single-label шлях, тут mAP по вузлах.
- §14 (обмеження): «fine-tuning ... doesn't fully address these issues» (Abstract) — Table 4: важкі негативи піднімають Cap⁻_er з 28 до 76 mAP, але погіршують Cap⁺_ln/Cap⁻_rl.
- T10: ImageNet-1K + 820 WordNet-предків = 1 820 вузлів, 18 рівнів (0–17).

## 7. Цитати ≤15 слів
- «VLMs favor moderately fine-grained concepts and struggle with specificity» (Abstract, p. 1)
- «adding 820 ancestor labels» (§4, p. 3)
- «This improvement holds for 775 out of the 820 ancestor classes» (§4, p. 5)
- «vision language scores mostly measure similarity rather than correctness» (§7, p. 8)
- «This issue cannot be systematically solved by fine-tuning» (§7, p. 8)

## 8. Розбіжності, застереження, зв'язки
- Глибина ImageNet/WordNet тут — рівні 0–17 (Fig. 3, p. 5); у liang2025haprompts та сама ImageNet-1k має «height 13» (Table 1 там) — різні побудови ієрархії; числа між статтями не порівнянні.
- Рівні 0 і 1 мають 1 і 2 класи (Fig. 3 caption, p. 5) — високий mAP там тривіальний.
- Індекс: третій автор «Siqi Deng» (Crossref) vs «Tiffany Deng» (arXiv) — у тексті arXiv v3: «Siqi Deng».
- Анотація обіцяє «novel benchmarks», але код/датасет-реліз у тексті не заявлено → code_available=false (не встановлено).
- Зв'язки: NegCLIP [34] — попередник донавчання на важких негативах; UniCL/K-LITE — моделі з явними класифікаційними/структурними анотаціями; tan2026llmbottleneck і he2026tara — наступний крок (LMM замість двоенкодера).
