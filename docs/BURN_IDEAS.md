# Burn: определение степени ожога — идеи, теория и проверки

> Исследовательский прототип, а не медицинский инструмент. Все метрики — совпадение с подписями открытых наборов Kaggle, а не с диагнозом врача.

## Содержание

1. [Как устроен проект сейчас](#1-как-устроен-проект-сейчас)
2. [Алгоритмы из научных работ по ожогам](#2-алгоритмы-из-научных-работ-по-ожогам)
3. [Математика: связь неравенств](#3-математика-связь-неравенств)
4. [Что проверено на наших данных](#4-что-проверено-на-наших-данных)
5. [Moondream 3](#5-moondream-3)
6. [Своя модель](#6-своя-модель)
7. [Что делать дальше](#7-что-делать-дальше)
8. [Файлы в архиве и как запустить](#8-файлы-в-архиве-и-как-запустить)
9. [Источники](#9-источники)

---

## 1. Как устроен проект сейчас

**Задача:** по фотографии определить степень ожога: 1, 2 или 3.

### Данные (`scripts/build_manifest.py`, `burn.py prepare`)

- 4 202 файла из трёх наборов Kaggle: Skin Burn Dataset (степени + рамки YOLO), burn dataset (папки по степеням), Wound dataset (7 видов ран).
- Копии найдены по перцептивному хешу (pHash, расстояние Хэмминга ≤ 4) и объединены через union-find.
- Осталось 1 601 уникальный снимок, из них **1 078 с одной надёжной степенью** (457 / 374 / 247).
- Для разбиения на фолды используется более мягкий порог (Хэмминг ≤ 10), чтобы похожие снимки не попадали по разные стороны.

### Модель (`scripts/finetune.py`)

```
фото 378×378, пиксели в [-1, 1]
  → визуальный энкодер Moondream 2 (ViT, патчи 14×14 → 729 патчей × 1152 числа)
  → среднее по патчам
  → LayerNorm → Dropout(0.3) → Linear → 3 класса (1/2/3 степень)
```

- Дообучаются верхние 4 блока энкодера и новая голова (`top4_blocks`); вариант выбран по внутренней валидации.
- AdamW: скорость обучения головы 1e-3, энкодера 1e-5, weight decay 0.05.
- Взвешенная кросс-энтропия (против дисбаланса классов), label smoothing 0.1.
- Ранняя остановка (6 эпох без улучшения), откат к лучшей эпохе, `ReduceLROnPlateau`.
- Аугментации: поворот, масштаб, сдвиг, отражение, яркость. **Оттенок не меняется**: цвет раны несёт информацию о глубине.
- Проверка: вложенная кросс-валидация `StratifiedGroupKFold` (5 внешних фолдов, внутренняя валидация 1/6).

### Результат

| Шаг | Сбалансированная точность |
|---|---|
| Вопрос Moondream текстом, без обучения | 46.0% |
| ConvNeXt + логистическая регрессия | 72.0% |
| Moondream, замороженный энкодер + регрессия | 77.9% |
| **Дообучение 4 блоков + голова (итог)** | **79.8%**, каппа 0.79 |

- На снимках из другого источника точность около 52%: внешней проверки не было.
- Без удаления копий оценка завысилась бы до 92.4%.

---

## 2. Алгоритмы из научных работ по ожогам

| Группа | Алгоритмы | Типичный результат |
|---|---|---|
| Классическое ML | SVM (цвет L\*u\*v\* + текстура, Acha), kNN, GLCM + SVM | высокие цифры на маленьких выборках |
| Классическая сегментация | k-means, fuzzy c-means + персептрон, выбор цветового пространства (YDbDr, HSI, Lab) | ~72–75% |
| CNN-классификация | ResNet50/152 + SVM, VGG16, EfficientNet-B7, Burn-ResNet51, TL-BSLD | EfficientNet: 85% на 4 классах |
| Трансформеры | Vision Transformer | 79% на 3 классах |
| Детекция и сегментация | Mask R-CNN, U-Net, DeepLabV3+ (площадь ожога %TBSA), YOLOv5/7/8/11 | ABC-YOLO (YOLOv11-seg): F1 0.87 |
| Специальная съёмка | лазерная допплерография (LDI), мультиспектральная съёмка (DeepView), УЗИ + CNN (BurnNet), ОКТ, термография, терагерцы | LDI до 95% |
| Прогноз исхода (клинические данные) | XGBoost, Random Forest, SHAP | ~86% |

**Вывод.** 79.8% на уровне честных работ. Цифры 95–99% обычно получены на маленьких наборах без удаления копий. Метаанализ 2026 года тоже отмечает, что доказательная база недостаточна: мало внешней проверки и нет единого эталона разметки.

---

## 3. Математика: связь неравенств

```
Юнг         ab ≤ aᵖ/p + b^q/q,   1/p + 1/q = 1
  ↓
Гёльдер     Σ|xᵢyᵢ| ≤ ‖x‖ₚ · ‖y‖_q
  ↓
Минковский  ‖x+y‖ₚ ≤ ‖x‖ₚ + ‖y‖ₚ        (‖·‖ₚ — норма)

Йенсен      φ(E X) ≤ E φ(X) для выпуклой φ
  ↓
Степенные средние   Mₚ(x) ≤ M_q(x)  при p ≤ q
```

### Где неравенства применимы в модели

| Место | Неравенство | Смысл |
|---|---|---|
| Ансамбль моделей | Йенсен ($-\log$ выпуклый) | усреднённый прогноз не хуже средней ошибки моделей |
| Пулинг патчей (LSE, GeM) | Йенсен + степенные средние (Гёльдер) | плавный переход от среднего к максимуму |
| Порядковые потери (EMD/Вассерштейн) | Минковский: $W_p = \lVert \mathrm{CDF}_p-\mathrm{CDF}_q\rVert_p$ — метрика | ошибка «1 вместо 3» дороже, чем «1 вместо 2» |
| Кросс-энтропия, sparsemax, entmax | Юнг–Фенхель | потери Фенчеля–Юнга |
| Липшицевы сети, спектральная нормировка | Гёльдер + Минковский по слоям | гарантия устойчивости к шуму, JPEG, освещению |
| VAE, байесовские сети, PAC-Bayes | Йенсен (ELBO) + Юнг (Донскер–Варадан) | неуверенность модели, граница ошибки на новых данных |

**Модель, где работают все четыре неравенства сразу:** липшицева сеть с PAC-Bayes оценкой. Гёльдер и Минковский дают устойчивость по слоям, Юнг и Йенсен — гарантию обобщения. Это даёт гарантии, но обычно не повышает точность.

### Алгоритм 1: LSE-пулинг (Йенсен + Гёльдер)

В `finetune.py` 729 векторов патчей усредняются (`.mean(1)`). Гипотеза: ожог — локальный участок, и среднее «разбавляет» его фоном.

$$\mathrm{LSE}_\beta(x_1,\dots,x_N) = \frac{1}{\beta}\log\Big(\frac{1}{N}\sum_{i=1}^{N} e^{\beta x_i}\Big)$$

**Свойства:**
1. **Йенсен** ($e^t$ выпуклая): $\mathrm{mean}(x) \le \mathrm{LSE}_\beta(x) \le \max(x)$ для любого β > 0.
2. **Степенные средние** (через Гёльдера): $\mathrm{LSE}_\beta$ — логарифм степенного среднего от $e^{x}$, поэтому монотонно растёт по β. При β → 0 получается среднее, при β → ∞ — максимум.
3. **Гёльдер** доказывает выпуклость log-sum-exp: слой гладкий, градиенты устойчивые.
4. **Юнг**: кросс-энтропия $= \mathrm{LSE}(z) - z_y$ — частный случай потерь Фенчеля–Юнга.

β обучается вместе с головой, и модель сама выбирает, где ей быть между средним и максимумом.

```python
class LSEPool(nn.Module):
    def forward(self, x):                       # x: батч × 729 патчей × 1152
        b = F.softplus(self.raw) + 1e-3         # β > 0 всегда
        return (torch.logsumexp(b * x, 1) - math.log(x.shape[1])) / b
```

### Алгоритм 2: EMD / Вассерштейн-потери (Минковский)

Для упорядоченных классов 1 < 2 < 3 расстояние Вассерштейна между прогнозом $p$ и правильным ответом $q$ равно $L_p$-расстоянию между их накопленными распределениями:

$$W_p(p,q) = \lVert \mathrm{CDF}(p) - \mathrm{CDF}(q) \rVert_p, \qquad \mathrm{EMD}^2 = \sum_k \big(\mathrm{CDF}_p[k]-\mathrm{CDF}_q[k]\big)^2$$

Кросс-энтропия считает ошибки «1 вместо 2» и «1 вместо 3» одинаковыми. EMD штрафует дальнюю ошибку сильнее.

### Алгоритм 3: ансамбль (Йенсен)

$$\hat p(x) = \frac{1}{M}\sum_{m=1}^{M} p_m(x)$$

- Дисперсия среднего: $\rho\sigma^2 + \frac{1-\rho}{M}\sigma^2$, где ρ — корреляция ошибок моделей.
- Для логарифмических потерь, по Йенсену, ансамбль не хуже среднего участника.

### Алгоритм 4: конформное предсказание (теорема о покрытии)

$$C(x) = \{k : 1 - p_k(x) \le \hat q\}, \qquad \hat q = \text{квантиль уровня } \tfrac{\lceil (n+1)(1-\alpha)\rceil}{n}$$

Если новые снимки похожи на калибровочные, то $P(y \in C(x)) \ge 1-\alpha$ для любой модели. Ответ становится честным: «уверен» или «колеблюсь между 2 и 3 степенью».

### Алгоритм 5: байесовское решающее правило

$$\hat y = \arg\min_j \sum_i p_i(x)\, C_{ij}$$

$C_{ij}$ — цена ответа $j$, когда верно $i$. Позволяет сделать занижение тяжести дороже завышения.

---

## 4. Что проверено на наших данных

Все цифры — на 1 078 снимках вне обучения, с бутстрепом по группам похожих снимков.

| Идея | Математика | Результат | Угадано из 1078 | Значимо? |
|---|---|---|---|---|
| **Ансамбль 3 дообученных моделей** | Йенсен | **82.0%** (+2.2, ДИ [+0.5; +3.9]) | **885** вместо 860 | ✅ **да** |
| LSE-пулинг с обучаемым β | Йенсен + Гёльдер | 77.6% против 77.4% (+0.2, ДИ [−0.6; +1.1]) | 834 вместо 828 | нет |
| EMD²-потери | Минковский | 77.6% против 77.2% (+0.5, ДИ [−0.3; +1.3]) | 830 вместо 824 | нет |
| Порядковая регрессия P(y>1), P(y>2) | — | точность та же; занижение 3 ст. 20.6% → 16.2% | — | частично |
| Склейка признаков Moondream + ConvNeXt | — | 75.8% против 76.9% | — | хуже |
| Max-пулинг | граница LSE при β → ∞ | 75.7% (−1.7, ДИ [−3.4; −0.05]) | 811 | ✅ хуже |
| Байесовское решение «занижение ×3 дороже» | min E[стоимость] | занижение 3 ст. 15.4% → **8.5%**, точность 74.9% | 775 | обмен точности на безопасность |
| Конформное предсказание, α = 0.1 | теорема о покрытии | покрытие 91.3% (обещано ≥ 90%); 63.5% снимков с одной степенью, верно 89.3% | — | ✅ гарантия выполнена |
| Конформное предсказание, α = 0.05 | теорема о покрытии | покрытие 96.8% (обещано ≥ 95%); средний размер множества 1.83 | — | ✅ |
| Кривая обучения | $a(n)=a_\infty-bn^{-c}$ | 129 снимков → 70.4%, 862 → 76.7%, прогноз ∞ → **~78%** | — | — |

**Выводы:**
- Единственный значимый прирост дал **ансамбль (Йенсен)**.
- Модель сама выучила β ≈ 0.42–0.58, то есть почти среднее. Сигнал о степени размазан по снимку, а не только в ране; это согласуется с ноутбуком (раздел 14: если закрыть рану, точность всё равно 70%).
- Кривая обучения почти плоская: ещё снимки с такой же разметкой мало что дадут. **Упор в качество подписей, а не в алгоритм.**

---

## 5. Moondream 3

```
Фото
  ↓ мульти-кроп: общий кадр + фрагменты высокого разрешения
  ↓ энкодер SigLIP (фрагменты склеиваются по каналам)
  ↓ проекция в пространство языковой модели (2048)
  ↓ декодер, 24 слоя: 4 обычных + 20 MoE (64 эксперта, 8 на токен),
  │  attention с обучаемой температурой τ
  ↓
Навыки: query, caption, point, detect
```

- 9 млрд параметров (MoE, ~2 млрд активных), контекст 32K, токенизатор SuperBPE.
- **Неравенства внутри:** softmax в attention и роутере — это log-sum-exp (Гёльдер, Йенсен); температура τ — тот же β из LSE-пулинга; LayerNorm опирается на Коши–Буняковского (Гёльдер при p = q = 2).
- **Для ожогов нужен только энкодер SigLIP.** Улучшения версии 3 в основном в языковой части.
- **Ограничения:** лицензия BSL 1.1 (запрет сторонних сервисов), код загрузки (`load_vision`) нужно адаптировать, веса ~18 ГБ (влезают в RTX 4090).
- **Дешёвая проверка:** замороженные признаки энкодера Moondream 3 + логистическая регрессия на тех же фолдах. Переходить имеет смысл, если результат заметно выше 77.0%.

---

## 6. Своя модель

```
[предобученная часть]  энкодер Moondream
[ваша часть]           пулинг → голова → правило решения (стоимость ошибок, конформные множества, ансамбль)
```

- Всё после энкодера можно менять и обучать самостоятельно, как сделано с LSE-пулингом и EMD-потерями.
- Обучать энкодер с нуля на 1 078 снимках не стоит: ожидаемо 60–65%.

---

## 7. Что делать дальше

1. **Ансамбль из 3 моделей** в `predict.py`: +2 пункта, единственный проверенный прирост. Нужно ~10 минут на GPU.
2. **Конформные множества** поверх ансамбля: ответ «уверен / колеблюсь между X и Y» с гарантией покрытия 90%.
3. **Правило решения с ценой ошибок**: снижает занижение 3 степени. Матрицу стоимостей должен выбрать врач.
4. **Клинически подтверждённая разметка (EBIS)**: самый большой потенциальный рост и настоящая внешняя проверка.
5. Сравнить с **YOLOv11-seg** (ABC-YOLO): рамки в наборе Skin Burn Dataset уже есть.
6. Проверить **энкодер Moondream 3** на замороженных признаках.

---

## 8. Файлы в архиве и как запустить

Все скрипты запускаются из корня проекта `Burn/` (рядом с `data/` и `results/`).

| Файл | Что делает | Результат |
|---|---|---|
| `scripts/build_manifest.py` | pHash, поиск копий, сверка классов | `data/files_raw.csv` |
| `scripts/splits.py` | группы похожих снимков для разбиения (нужен остальным скриптам) | — |
| `scripts/finetune.py` | дообучение Moondream 2, вложенная CV, итоговая модель | `results/finetune_metrics.json`, `models/burn_degree.pt` |
| `scripts/probe.py` | логистическая регрессия на замороженных признаках | `results/probe_metrics.json` |
| `scripts/predict.py` | предсказание для новых фото | — |
| `scripts/improve.py` | ансамбль, склейка признаков, порядковая регрессия, байесовское решение, конформное предсказание | `results/improve.log` |
| `scripts/curve.py` | кривая обучения и степенной закон | `results/curve.log` |
| `scripts/pooling.py` | mean, max и LSE-пулинг | `results/pooling_metrics.json`, `results/pooling.log` |
| `scripts/ordinal_loss.py` | кросс-энтропия против EMD² | `results/ordinal_loss_metrics.json`, `results/ordinal_loss.log` |
| `burn_pipeline.ipynb` | весь процесс с графиками и проверками надёжности | — |

```bash
python scripts/improve.py .        # CPU, ~1 мин; нужны results/finetune_seeds/*.npz и features_*.npy
python scripts/curve.py .          # CPU, ~1 мин
python scripts/pooling.py .        # GPU, ~2 мин
python scripts/ordinal_loss.py .   # GPU, ~1 мин
```

Снимки, признаки (`features_*.npy`), предсказания по фолдам (`finetune_seeds/*.npz`) и веса модели в архив не входят: они большие и лежат в проекте.

---

## 9. Источники

**Обзоры**
- [AI for burn depth assessment: PRISMA-DTA meta-analysis (2026)](https://www.sciencedirect.com/science/article/abs/pii/S1386505626001784)
- [CNNs for Burn Segmentation and Classification Using RGB Photographs: Five-Year Systematic Review](https://www.medrxiv.org/content/10.1101/2025.07.08.25331144v1.full)
- [Machine learning and automation in burn wound evaluation: systematic review](https://www.sciencedirect.com/science/article/abs/pii/S0305417921001777)
- [Spectral imaging in burn depth assessment: systematic review](https://www.sciencedirect.com/science/article/abs/pii/S0305417925000300)
- [Imaging Technologies for Clinical Assessment of Burns: systematic review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11958150/)
- [Laser Doppler in Burn Depth Assessment: systematic review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4142313/)
- [ML for optical burn assessment (J Biomed Opt 2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10869118)

**Классическое ML и сегментация**
- [Classification of burn wounds using support vector machines (SPIE)](https://ebooks.spiedigitallibrary.org/conference-proceedings-of-spie/5370/0000/Classification-of-burn-wounds-using-support-vector-machines/10.1117/12.535491.full)
- [Multi-feature representation for burn depth classification](https://www.x-mol.com/paperRedirect/1409434788983263232)
- [Tensor decomposition for colour image segmentation of burn wounds (Sci Rep 2019)](https://www.nature.com/articles/s41598-019-39782-2)
- [Segmentation of Chronic Wound Areas by Clustering Techniques Using Selected Color Space](https://dx.doi.org/10.1166/jmihi.2013.1124)

**Нейросети**
- [Burns Depth Assessment Using Deep Learning Features (Abubakar et al.)](https://link.springer.com/10.1007/s40846-020-00574-z)
- [Burn-ResNet51 (MDPI Electronics 2024)](https://mdpi.com/2079-9292/13/18/3665)
- [AI Guided Image Assessment vs Current Methods of Burn Assessment (EfficientNet)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11023138/)
- [TL-BSLD: transfer learning for burn severity](https://jmai.amegroups.org/article/view/10784/html)
- [Transformer-based framework for automated burn assessment](https://pure.ul.ie/en/publications/a-transformer-based-computational-framework-for-automated-burn-in/)
- [Mask R-CNN vs U-Net for burn wounds (JMIR 2021)](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8686480/)
- [ABC-YOLO: burn depth classification with YOLO (PLOS ONE)](https://ideas.repec.org/a/plo/pone00/0344042.html)
- [YOLO burn detection (E3S Conferences 2023)](https://www.e3s-conferences.org/10.1051/e3sconf/202342601076)
- [AI-Driven 3D Reconstruction for Burn Injury Assessment](https://arxiv.org/pdf/2602.00113)

**Специальная съёмка**
- [Deep learning for burn depth using ultrasound (BurnNet)](https://arxiv.org/pdf/2203.15879)
- [DeepView AI – Burn (Spectral AI)](https://www.spectral-ai.com/uk/resource/unlocking-the-power-of-deepview-ai-burn-for-faster-wound-healing/)

**Прогноз исхода**
- [Ensemble ML for burn mortality, WHO Global Burn Registry](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11958007/)
- [Improvement of Predictive Scores in Burn Medicine through ML](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10487036/)

**Moondream 3**
- [Moondream 3 Preview — model card](https://huggingface.co/moondream/moondream3-preview)
- [Moondream 3 Preview blog](https://moondream.ai/blog/moondream-3-preview)
- [Moondream models page](https://moondream.ai/models)

**Методы**
- Lakshminarayanan et al., 2017 — Deep Ensembles
- Radenović et al., 2018 — GeM pooling
- Hou et al., 2016 — Squared Earth Mover's Distance loss for ordered classes
- Blondel et al., 2020 — Learning with Fenchel-Young Losses
- Angelopoulos & Bates, 2021 — A Gentle Introduction to Conformal Prediction
