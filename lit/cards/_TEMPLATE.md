# <key> — <Назва>

**Бібл.:** <автори>. <назва>. <майданчик, рік>. DOI/arXiv: … · статус: verified/unverified
**Повний текст:** прочитано повністю / лише анотація+таблиці / недоступний (причина)

## 1. Проблема, яку розв'язує
## 2. Метод (механізм, 3–6 речень; що саме гібридизовано, якщо гібрид)
## 3. Кодування ⟨P, G, R, W, M⟩
| P | G | R | W | M | coding_source |
|---|---|---|---|---|---|
| … | … | 0–4 | … | … | stated / inferred |
Обґрунтування кожного значення одним реченням.
## 4. Датасети й масштаб
| Колекція | L | N | Джерело (таблиця/сторінка) |
**max_L:** … (адреса)
## 5. Метрики та ключові числа
| Метрика | Значення | Колекція | Адреса |
## 6. Що бере огляд (секції статті, теза, роль у таблицях Т4–Т13)
## 7. Цитати ≤15 слів (з локацією: сторінка/секція)
## 8. Розбіжності, застереження, зв'язки з іншими джерелами

---
## Обов'язковий сайдкар `lit/cards/<key>.json` (для скриптової збірки таблиць)
```json
{"key": "<key>", "full_text": "full|abstract-tables|unavailable",
 "P": "none|disjoint|overlapping|learned-index", "G": "given-taxonomy|learned|none", "R": 0,
 "W": "none|reweighting|propensity|augmentation|label-features|transfer", "M": "text|image|cross-modal-in-domain|cross-domain",
 "coding_source": "stated|inferred", "hybrid": true, "hybrid_components": ["tree","embedding","neural-encoder","ann","llm"],
 "uses_tree_distance": false, "uses_given_taxonomy": false, "multilabel": true, "partition_pipeline": false,
 "max_L": 670091, "max_L_source": "Table 2, p. 7",
 "datasets": [{"name": "Amazon-670K", "L": 670091, "N": 490449, "source": "Table 2"}],
 "metrics": [{"metric": "P@1", "value": 45.7, "dataset": "Amazon-670K", "source": "Table 3"}],
 "sections": ["7.3", "8.3"], "tables": ["T6", "T9"], "year": 2020, "code_available": true}
```
Значення `null`, якщо невідомо. Числа — лише з адресою.
