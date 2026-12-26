# Registro de Experimentos y Resultados — CreditFlow

Este documento centraliza la evolución empírica del proyecto sobre la misma partición congelada (`data/processed/splits.parquet`, **ADR-001**):

* **Conjunto de desarrollo / CV:** `split == "train"` — **246.008 solicitudes** (80 %), evaluadas en **`StratifiedKFold(n_splits=5, random_state=42)`**.
* **Hold-out Test:** `split == "test"` — **61.503 solicitudes** (20 %), **estrictamente aislado** hasta la evaluación final congelada (`T11` / `T12`).
* **Comparativa ética (ADR-003):** cada experimento se ejecuta en dos variantes —con atributos protegidos (`with_protected`) y excluyendo `CODE_GENDER` y `DAYS_BIRTH` (`without_protected`)— para cuantificar el *trade-off* predictivo y regulatorio.
* **Respaldo auditable:** los resultados detallados por fold se exportan en `models/*_metrics.json` y las predicciones fuera de muestra en `data/processed/oof_*.parquet`.

---

## 1. Tabla comparativa global (CV 5-Fold OOF — `split == "train"`)

| Fase / Tag | Dataset de entrada | Modelo | Variante (ADR-003) | Features | OOF ROC-AUC | Mean ± Std Fold AUC | OOF PR-AUC | OOF Brier | Iter. media | Estado |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T02` Baseline | `application_train.parquet` | `logreg` | `with_protected` | 120 | 0.74426 | 0.74427 ± 0.00327 | 0.21862 | 0.06889 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `logreg` | `without_protected` | 118 | 0.74216 | 0.74217 ± 0.00292 | 0.21730 | 0.06897 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `lgbm` | `with_protected` | 120 | 0.75575 | 0.75577 ± 0.00153 | 0.23792 | 0.06805 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `lgbm` | `without_protected` | 118 | 0.75251 | 0.75256 ± 0.00234 | 0.23318 | 0.06827 | — | Completado |
| Benchmark `rol1` | `features_rol1.parquet` | `lgbm` | `with_protected` | 141 | **0.77065** | **0.77065 ± 0.00094** | **0.25592** | **0.06716** | 586 | Completado |
| Benchmark `rol1` | `features_rol1.parquet` | `lgbm` | `without_protected` | 139 | **0.76755** | **0.76756 ± 0.00135** | **0.25296** | **0.06733** | 609 | Completado |
| `T08` Master V1 | `master_table.parquet` | `lgbm` | `with_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `lgbm` | `without_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `xgb` | `with_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `xgb` | `without_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |

---

## 2. Principales hallazgos cuantitativos (hasta la fecha)

1. **Salto del modelado no lineal (`T02`: LightGBM vs. Regresión Logística sobre tabla cruda):**
   * `with_protected`: **+0.01149** ROC-AUC (`0.74426 → 0.75575`), **+0.01930** PR-AUC y **-0.00084** en Brier Score.
2. **Impacto del *feature engineering* de Rol 1 (`features_rol1.parquet` vs. Baseline LightGBM):**
   * Al limpiar el centinela `DAYS_EMPLOYED == 365243`, añadir ratios financieros/macro (`APP_`) y agregar `previous_application` (`PREV_`, 21 variables nuevas en total):
     * `with_protected`: **+0.01490** ROC-AUC (`0.75575 → 0.77065`), **+0.01800** PR-AUC (`0.23792 → 0.25592`) y **-0.00089** Brier Score (`0.06805 → 0.06716`).
     * `without_protected`: **+0.01504** ROC-AUC (`0.75251 → 0.76755`), **+0.01978** PR-AUC (`0.23318 → 0.25296`) y **-0.00094** Brier Score (`0.06827 → 0.06733`).
   * **Mejora acumulada frente al Baseline lineal (`logreg` crudo):** **+0.02639** ROC-AUC, **+0.03730** PR-AUC y **-0.00173** Brier Score.
   * **Alta estabilidad entre particiones:** la desviación estándar entre los 5 folds cae a **`0.00094`** en `rol1` (`with_protected`).
3. **Coste predictivo de excluir atributos protegidos (ADR-003: `CODE_GENDER` + `DAYS_BIRTH`):**
   * En `T02` LogReg: **-0.00210** ROC-AUC.
   * En `T02` LightGBM: **-0.00324** ROC-AUC.
   * En `rol1` LightGBM: **-0.00310** ROC-AUC, **-0.00296** PR-AUC y **+0.00017** Brier Score.
   * *Conclusión preliminar:* el impacto en capacidad discriminativa es acotado (~0,31 puntos porcentuales de AUC), lo que confirma la viabilidad técnica de evaluar el *trade-off* frente a equidad (EU AI Act) en `T14`.

---

## 3. Detalle por fold de los experimentos ejecutados

### 3.1 `T02` — Baseline sobre `data/interim/application_train.parquet`

* **Comando reproducible:**
  ```bash
  python -m src.baseline --model all --variant both
  ```
* **Artefactos generados:** `models/baseline_metrics.json` y `data/processed/oof_baseline_{logreg,lgbm}_{with,without}_protected.parquet`.

| Fold | `logreg` (with) AUC | `logreg` (without) AUC | `lgbm` (with) AUC | `lgbm` (without) AUC |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0.74275 | 0.74168 | 0.75589 | 0.75136 |
| 1 | 0.74249 | 0.73994 | 0.75550 | 0.75250 |
| 2 | 0.75075 | 0.74788 | 0.75770 | 0.75545 |
| 3 | 0.74200 | 0.74034 | 0.75667 | 0.75458 |
| 4 | 0.74337 | 0.74100 | 0.75310 | 0.74889 |
| **OOF Global** | **0.74426** | **0.74216** | **0.75575** | **0.75251** |

### 3.2 Benchmark incremental — `features_rol1.parquet` (143 columnas)

* **Comando reproducible:**
  ```bash
  python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm --variant both
  ```
* **Artefactos generados:** `models/rol1_metrics.json` y `data/processed/oof_rol1_lgbm_{with,without}_protected.parquet`.

| Fold | `with_protected` (iter) | `with_protected` AUC | `with_protected` PR-AUC | `with_protected` Brier | `without_protected` (iter) | `without_protected` AUC | `without_protected` PR-AUC | `without_protected` Brier |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 552 | 0.76955 | 0.25497 | 0.06716 | 621 | 0.76793 | 0.25060 | 0.06740 |
| 1 | 515 | 0.77021 | 0.25051 | 0.06738 | 632 | 0.76591 | 0.24784 | 0.06759 |
| 2 | 586 | 0.77185 | 0.26321 | 0.06691 | 498 | 0.76832 | 0.25867 | 0.06711 |
| 3 | 549 | 0.77170 | 0.26232 | 0.06689 | 601 | 0.76949 | 0.26066 | 0.06697 |
| 4 | 728 | 0.76994 | 0.25082 | 0.06745 | 693 | 0.76616 | 0.24920 | 0.06759 |
| **OOF Global** | **586 (media)** | **0.77065** | **0.25592** | **0.06716** | **609 (media)** | **0.76755** | **0.25296** | **0.06733** |

---

## 4. Verificación automática y cobertura de tests (`pytest` / CI)

Última ejecución validada en local (Python 3.14, `pytest 9.2.0`): **`48 passed, 2 skipped, 0 warnings`** (CI activo en `.github/workflows/ci.yml`).

| Módulo de tests | Tests | Qué valida | Estado actual |
| :--- | :---: | :--- | :--- |
| `tests/test_contracts.py` | 11 | Clave primaria, cardinalidad, prefijos ASCII, `float32`, cero `±inf`, centinela `365243` y validación real de `features_rol1/2/3.parquet` | 9 passed, 2 skipped *(pendientes `rol2` y `rol3`)* |
| `tests/test_merge_master.py` | 5 | `LEFT JOIN` `one_to_one`, colisiones de columnas, aborto ante violación de contrato y *downcast* automático `float64 → float32` | 5 passed |
| `tests/test_splits.py` | 8 | Determinismo independiente del orden, proporciones 80/20, cero solapamiento, estratificación, claves `Int64` y validación de `splits.parquet` real | 8 passed |
| `tests/test_baseline.py` | 13 | Exclusión ADR-003, prueba anti-leakage corrompiendo Hold-out 20 %, categorías no vistas en validación, claves `Int64` y flujo end-to-end | 13 passed |
| `tests/test_train.py` | 13 | Anti-leakage con `--fit-final` en LightGBM y XGBoost, bloqueo de `--evaluate-holdout`, serialización `.joblib` e inferencia con categorías desconocidas/`NaN` | 13 passed |

---

## 5. Evaluación Hold-out Test 20 % (intocable hasta `T11` / `T12`)

> **Regla ADR-001:** esta tabla permanece vacía hasta congelar el modelo definitivo post-tutor (`T11`) y la calibración/umbral óptimo en euros (`T12`).

| Modelo final | Variante | Calibración | Hold-out ROC-AUC | Hold-out PR-AUC | Hold-out Brier | Umbral óptimo (€) | Ahorro neto (€) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Pendiente `T11`* | — | — | — | — | — | — | — |
