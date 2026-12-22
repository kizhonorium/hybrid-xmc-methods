# onishi2025closedform — A Simple but Effective Closed-Form Solution for Extreme Multi-label Learning

**Бібл.:** Onishi K., Hayashi K. A Simple but Effective Closed-Form Solution for Extreme Multi-label Learning. ECIR 2025 (LNCS). DOI 10.1007/978-3-031-88714-7_25; arXiv: 2501.10179 · статус: verified (crossref)
**Повний текст:** прочитано повністю (arXiv v1, 10 с.: анотація, §1–5, Fig. 1, Table 1). Сторінки — за arXiv-препринтом (LNCS-нумерація в колонтитулах).

## 1. Проблема, яку розв'язує
Сучасні XMC-моделі мають «numerous hyperparameters» і спеціалізовані адаптації, що ускладнює тюнінг і реімплементацію (§1, p. 1–2). Друга ціль — низькочастотні (хвостові) мітки: розподіл міток степеневий (Fig. 1, p. 4), а хвіст «may contain more valuable information» (§1, p. 2). Автори хочуть мінімальну відтворювану базу з одним гіперпараметром, яка не програє важким конвеєрам.

## 2. Метод
XML-ridge: гребенева регресія від матриці ознак X ∈ ℝ^{D×N} до матриці міток Y ∈ {0,1}^{D×L}: Ŵ = argmin ‖Y − XW‖²_F + λ‖W‖²_F (Eq. 1, p. 3) із замкненою формою Ŵ = (XᵀX + λI_N)⁻¹XᵀY або XᵀXXᵀ+λI_D)⁻¹Y — обертання матриці розміру min(D,N) (Eq. 2, p. 4); оцінка s_l = xᵀŴ_{*l} для **всіх** L міток, ранжування за спаданням (§3.1, p. 4). Хвіст (§3.2, p. 4–5): кожну компоненту вектора міток зважують ŷ_l = θ_l·y_l, де θ_l = 1/p_l — обернена схильність Jain et al. 2016: θ_l = 1 + (log N − 1)(B+1)^A (N_l + B)^{−A} (Eq. 3, p. 5), A=0.55, B=1.5 (Table 1 caption, p. 6) — варіант XML-ridge_PS. Ознаки (§4.1, p. 5): BoW/TF-IDF для Bibtex і Delicious200K; для Eurlex-4K, Wiki10-31K, AmazonCat-13K — конкатенація TF-IDF з ембедингами донавчених LM «following the XR-Transformer approach», без ансамблю; Delicious200K — SVD до 3,000 вимірів; AmazonCat-13K — розріджена випадкова проєкція. Аналіз (§4.3, p. 6): порогове розрідження Ŵ. Не гібрид: один лінійний компонент (щільні LM-ознаки запозичені готовими).

## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| none | none | 0 | propensity | text | stated |
- **P=none** — щільна матриця Ŵ, оцінка для всіх міток без шортлиста чи розбиття (§3.1, p. 4).
- **G=none** — жодної структури міток (ні таксономії, ні кластерів).
- **R=0** — структура не використовується.
- **W=propensity** — переваження цілей оберненою схильністю θ_l = 1/p_l (Eq. 3, p. 5) — саме модель схильності Jain et al.; механічно це reweighting компонент Y. Індексна нотатка «frequency weighting не підтверджено» знята текстом: «we employed a simple frequency-based weighting» (Abstract, p. 1).
- **M=text** — п'ять текстових бенчмарків (§4.1, p. 5).

## 4. Датасети й масштаб
| Колекція | L | N | Джерело |
|---|---|---|---|
| Bibtex | — (не надруковано) | — | §4.1, p. 5; Table 1, p. 6 |
| Delicious200K | — (номінально 200K) | — | §4.1, p. 5; Table 1, p. 6 |
| Eurlex-4K | — | — | §4.1, p. 5; Table 1, p. 6 |
| Wiki10-31K | — | — | §4.1, p. 5; Table 1, p. 6 |
| AmazonCat-13K | — | — | §4.1, p. 5; Table 1, p. 6 |
Текст: «hundreds to hundreds of thousands of labels» (§4.1, p. 5); точні L/N не надруковано; валідація — 10% навчальних даних.
**max_L:** null (не надруковано; найбільша колекція — Delicious200K, номінально ≈200K).

## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
|---|---|---|---|
| XML-ridge / XML-ridge_PS: P@1 · PSP@1 · PSP@5 | 63.70·49.32·60.40 / 65.53·52.31·62.20 | Bibtex | Table 1, p. 6 |
| SLEEC / Parabel / PfastreXML: P@1 · PSP@5 | 65.08·59.56 / 64.53·57.36 / 63.46·60.55 | Bibtex | Table 1, p. 6 |
| XML-ridge / XML-ridge_PS: P@1 · PSP@1 · PSP@5 | 46.17·6.98·8.59 / 41.82·6.37·7.87 | Delicious200K | Table 1, p. 6 |
| SLEEC / Parabel: P@1 · PSP@1 · PSP@5 | 47.85·7.17·8.96 / 46.86·7.25·8.54 | Delicious200K | Table 1, p. 6 |
| XML-ridge / XML-ridge_PS: P@1 · PSP@1 · PSP@5 | 87.56·39.13·53.67 / 87.12·47.84·57.28 | Eurlex-4K | Table 1, p. 6 |
| AttentionXML / APLC-XLNet / XR-Transformer: P@1 · PSP@1 · PSP@5 | 87.12·44.97·54.86 / 87.72·42.93·53.07 / 87.73·40.18·54.24 | Eurlex-4K | Table 1, p. 6 |
| XML-ridge / XML-ridge_PS: P@1 · PSP@1 · PSP@5 | 86.34·11.87·15.37 / 90.01·16.39·20.20 | Wiki10-31K | Table 1, p. 6 |
| AttentionXML / APLC-XLNet / XR-Transformer: P@1 · PSP@1 · PSP@5 | 87.47·15.57·17.82 / 89.44·14.84·17.04 / 87.93·12.21·15.28 | Wiki10-31K | Table 1, p. 6 |
| XML-ridge / XML-ridge_PS: P@1 · PSP@1 · PSP@5 | 96.32·50.55·70.62 / 95.21·57.68·75.47 | AmazonCat-13K | Table 1, p. 6 |
| AttentionXML / XR-Transformer: P@1 · PSP@1 · PSP@5 | 95.92·53.76·76.38 / 96.40·50.86·75.12 | AmazonCat-13K | Table 1, p. 6 |
| Відносний приріст PSP@5 над найкращою базою | ≈4% (Eurlex-4K), ≈13% (Wiki10-31K) | — | §4.2, p. 6 |
| Розрідження Ŵ (поріг 0.01, PS): збережено елементів · відносні P@1/PSP@1/P@5/PSP@5 | 1.29% · 99.85/100.02/99.55/99.54% | Eurlex-4K | Table 1 (низ), p. 6 |
| Розрідження Ŵ (поріг 0.01, PS): збережено · відносні метрики | 0.88% · 100.03/99.88/100.00/99.43% | Wiki10-31K | Table 1 (низ), p. 6 |
| Гіперпараметри схильності A, B | 0.55, 1.5 | усі | Table 1 caption, p. 6 |

## 6. Що бере огляд
- **§7.8 (складність), T7:** контрольна точка «мінімальної складності»: замкнена форма, один гіперпараметр λ, обертання min(D,N)-матриці (Eq. 2, p. 4); вивід — xᵀŴ по всіх L, але Ŵ можна розрідити до ~1% елементів майже без втрат (Table 1, p. 6); часи не надруковані.
- **§7.1 (OvA/лінійні), T6:** ⟨none, none, 0, propensity, text⟩, hybrid=false; застереження: на Eurlex/Wiki10/AmazonCat «проста» модель їде на донавчених LM-ембедингах XR-Transformer (§4.1, p. 5) — простота стосується класифікатора, не конвеєра ознак.
- **§9 (хвіст), §3.4 (втрати):** переваження цілей 1/p_l у квадратичній втраті — найдешевший хвостовий механізм; ефект: PSP@1 +8.7 п. на Eurlex-4K, +4.5 на Wiki10-31K, +7.1 на AmazonCat-13K за ціною P@1 (AmazonCat 96.32→95.21; Delicious200K 46.17→41.82, Table 1, p. 6).
- **§12 (метрики):** приклад «узгодження навчання з метрикою»: ваги в навчанні = ваги PSP@k, тому виграш на PSP частково тавтологічний; на Delicious200K після SVD ваги «acting as noise» (§4.2, p. 6) — PSP-переваження не є безкоштовним.
- **T13:** числа баз (Parabel/SLEEC/PfastreXML на Bibtex, Delicious200K; AttentionXML/XR-Transformer на Eurlex-4K, Wiki10-31K, AmazonCat-13K) звіряти з you2019attentionxml, zhang2021xrtransformer.

## 7. Цитати ≤15 слів
- «we employed a simple frequency-based weighting» (Abstract, p. 1)
- «Since there are no precedents on applying ridge regression to XML» (Abstract, p. 1)
- «the inverse of the propensity score not only mitigates the bias caused by missing labels» (§3.2, p. 5)
- «weighting acting as noise, a consequence of losing crucial low-frequency label information during SVD» (§4.2, p. 6)
- «performance remains nearly unchanged even when the elements are reduced to as low as 0.8%» (§4.3, p. 6)

## 8. Розбіжності, застереження, зв'язки
- Індекс: «frequency weighting NOT confirmed from the abstract — W=reweighting provisional». Текст підтверджує: ваги = обернена схильність Jain et al. 2016 (Eq. 3) → W=propensity (механізм — reweighting цілей).
- «matched or surpassed the best-performing models on all datasets» (§4.2, p. 6) — перебільшення: Delicious200K P@1 46.17 < SLEEC 47.85, PSP@1 6.98 < Parabel 7.25; AmazonCat-13K PSP@5 75.47 < AttentionXML 76.38, P@1 96.32 < XR-Transformer 96.40; Eurlex-4K P@1 87.56 < 87.73 (Table 1, p. 6). Виграш — на PSP@k і на Wiki10-31K.
- Порівняння змішує режими ознак: лінійні бази на BoW/TF-IDF, глибокі бази — власні; XML-ridge — TF-IDF + LM-ембединги XR-Transformer без ансамблю (§4.1, p. 5); чи числа баз узято з їхніх статей — не сказано.
- L, N, часи навчання/виводу не надруковано; масштаб обмежено ≤ Delicious200K — жодного мільйонного бенчмарку, тож «XML» тут — до 2·10⁵ міток.
- Код: https://github.com/cars1015/XML-ridge (Abstract, p. 1).
