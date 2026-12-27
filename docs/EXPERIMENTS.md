# Registro de Experimentos y Resultados — CreditFlow

Este documento centraliza la evolución empírica del proyecto sobre la misma partición congelada (`data/processed/splits.parquet`, **ADR-001**):

* **Conjunto de desarrollo / CV:** `split == "train"` — **246.008 solicitudes** (80 %), evaluadas en **`StratifiedKFold(n_splits=5, random_state=42)`**.
* **Hold-out Test:** `split == "test"` — **61.503 solicitudes** (20 %), **estrictamente aislado** hasta la evaluación final congelada (`T11` / `T12`).
* **Comparativa ética (ADR-003):** cada experimento se ejecuta en dos variantes —con atributos protegidos (`with_protected`) y excluyendo `PROTECTED_MODEL_EXCLUSION_COLS` (`CODE_GENDER`, `DAYS_BIRTH`, `APP_AGE_YEARS` y la derivada `APP_DAYS_EMPLOYED_PERC`, variante `without_protected`)— para cuantificar el *trade-off* predictivo y regulatorio sin reconstrucción indirecta de la edad.
* **Respaldo auditable:** los resultados detallados por fold se exportan en `models/*_metrics.json` (con *upsert* por `(model, variant)` y rutas relativas POSIX portables) y las predicciones fuera de muestra en `data/processed/oof_*.parquet`.

---

## 1. Tabla comparativa global (CV 5-Fold OOF — `split == "train"`)

| Fase / Tag | Dataset de entrada | Modelo | Variante (ADR-003) | Features | OOF ROC-AUC | Mean ± Std Fold AUC | OOF PR-AUC | OOF Brier | Iter. media | Estado |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `T02` Baseline | `application_train.parquet` | `logreg` | `with_protected` | 120 | 0.74410 | 0.74410 ± 0.00311 | 0.21850 | 0.06890 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `logreg` | `without_protected` | 118 | 0.74208 | 0.74209 ± 0.00290 | 0.21720 | 0.06898 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `lgbm` | `with_protected` | 120 | 0.75575 | 0.75577 ± 0.00153 | 0.23792 | 0.06805 | 258 | Completado |
| `T02` Baseline | `application_train.parquet` | `lgbm` | `without_protected` | 118 | 0.75251 | 0.75256 ± 0.00234 | 0.23318 | 0.06827 | 224 | Completado |
| Control `raw_control` | `application_train.parquet` | `lgbm` | `with_protected` | 120 | 0.75821 | 0.75822 ± 0.00119 | 0.24038 | 0.06793 | 478 | Completado |
| Control `raw_control` | `application_train.parquet` | `lgbm` | `without_protected` | 118 | 0.75404 | 0.75408 ± 0.00121 | 0.23621 | 0.06815 | 386 | Completado |
| Benchmark `rol1` | `features_rol1.parquet` | `lgbm` | `with_protected` | 141 | **0.77065** | **0.77065 ± 0.00094** | **0.25592** | **0.06716** | 586 | Completado |
| Benchmark `rol1` | `features_rol1.parquet` | `lgbm` | `without_protected` | 138 | **0.76698** | **0.76700 ± 0.00142** | **0.25162** | **0.06738** | 564 | Completado |
| `T08` Master V1 | `master_table.parquet` | `lgbm` | `with_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `lgbm` | `without_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `xgb` | `with_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `xgb` | `without_protected` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |

> **Notas metodológicas:** (1) El *early stopping* de LightGBM y XGBoost se evalúa sobre el fold de validación OOF (`stopping_rounds=50`); la estimación final completamente libre de sesgo queda reservada al Hold-out Test 20 % congelado (`T11`). (2) LightGBM y XGBoost comparten el preprocesador vectorizado `NativeTreePreprocessor` (`float32` + `category` nativo encapsulado en el `Pipeline` serializado, preservando nombres exactos de variables para SHAP/DiCE y clonación limpia en `CalibratedClassifierCV`) e importancia de variables unificada en `gain` normalizado.

---

## 2. Principales hallazgos cuantitativos (hasta la fecha)

1. **Salto del modelado no lineal (`T02`: LightGBM vs. Regresión Logística sobre tabla cruda):**
   * `with_protected`: **+0.01165** ROC-AUC (`0.74410 → 0.75575`), **+0.01942** PR-AUC y **-0.00085** en Brier Score.
2. **Ablación controlada — Regularización (`raw_control`) vs. *Feature Engineering* de Rol 1 (`rol1`):**
   * Al evaluar `application_train.parquet` con el mismo motor regularizado de `src/train.py` (`learning_rate=0.03`, `min_child_samples=50`, `colsample_bytree=0.7`, `reg_alpha=1.0`, `reg_lambda=5.0`) se descompone limpiamente el salto total de **+0.01490** ROC-AUC (`with_protected`) y **+0.01447** (`without_protected`):
     * **Efecto puro de regularización (`T02` LightGBM → `raw_control`, mismas 120/118 columnas crudas):**
       * `with_protected`: **+0.00246** ROC-AUC (`0.75575 → 0.75821`), **+0.00246** PR-AUC (`0.23792 → 0.24038`), **-0.00012** Brier (`0.06805 → 0.06793`) y menor dispersión entre folds (`±0.00153 → ±0.00119`).
       * `without_protected`: **+0.00153** ROC-AUC (`0.75251 → 0.75404`), **+0.00303** PR-AUC (`0.23318 → 0.23621`) y **-0.00012** Brier (`0.06827 → 0.06815`).
     * **Efecto puro del *feature engineering* de Rol 1 (`raw_control` → `rol1`, mismo motor e hiperparámetros idénticos):**
       * Al limpiar el centinela `DAYS_EMPLOYED == 365243`, añadir ratios financieros/sectoriales (`APP_`) y agregar `previous_application` (`PREV_`, 21 variables nuevas en total; 20 en `without_protected` tras excluir `APP_DAYS_EMPLOYED_PERC`):
       * `with_protected`: **+0.01244** ROC-AUC (`0.75821 → 0.77065`, **83,5 %** de la ganancia total), **+0.01554** PR-AUC (`0.24038 → 0.25592`) y **-0.00077** Brier (`0.06793 → 0.06716`).
       * `without_protected`: **+0.01294** ROC-AUC (`0.75404 → 0.76698`, **89,4 %** de la ganancia total), **+0.01541** PR-AUC (`0.23621 → 0.25162`) y **-0.00077** Brier (`0.06815 → 0.06738`).
   * **Mejora acumulada frente al Baseline lineal (`logreg` crudo):** **+0.02655** ROC-AUC, **+0.03742** PR-AUC y **-0.00174** Brier Score.
   * **Alta estabilidad entre particiones:** la desviación estándar entre los 5 folds cae progresivamente de **`0.00311`** (`logreg`) y **`0.00153`** (`lgbm` base) a **`0.00119`** (`raw_control`) y **`0.00094`** en `rol1` (`with_protected`).
3. **Coste predictivo de excluir atributos protegidos y derivadas (ADR-003: `PROTECTED_MODEL_EXCLUSION_COLS`):**
   * En `T02` LogReg (`CODE_GENDER`, `DAYS_BIRTH`): **-0.00202** ROC-AUC.
   * En `T02` LightGBM (`CODE_GENDER`, `DAYS_BIRTH`): **-0.00324** ROC-AUC.
   * En `raw_control` LightGBM (`CODE_GENDER`, `DAYS_BIRTH`): **-0.00417** ROC-AUC, **-0.00417** PR-AUC y **+0.00022** Brier Score.
   * En `rol1` LightGBM (`CODE_GENDER`, `DAYS_BIRTH`, `APP_DAYS_EMPLOYED_PERC`): **-0.00367** ROC-AUC, **-0.00430** PR-AUC y **+0.00022** Brier Score.
   * *Conclusión preliminar:* incluso tras cerrar la reconstrucción indirecta de `DAYS_BIRTH` vía `APP_DAYS_EMPLOYED_PERC`, el impacto en capacidad discriminativa sigue siendo acotado (~0,37 puntos porcentuales de AUC), lo que confirma la viabilidad técnica de evaluar el *trade-off* frente a equidad (EU AI Act) en `T14`.

---

## 3. Detalle por fold de los experimentos ejecutados

### 3.1 `T02` — Baseline sobre `data/interim/application_train.parquet`

* **Comando reproducible:**
  ```bash
  python -m src.baseline --model all --variant both --overwrite-metrics
  ```
* **Artefactos generados:** `models/baseline_metrics.json` y `data/processed/oof_baseline_{logreg,lgbm}_{with,without}_protected.parquet`.

| Fold | `logreg` (with) AUC | `logreg` (without) AUC | `lgbm` (with) AUC | `lgbm` (without) AUC |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 0.74278 | 0.74140 | 0.75589 | 0.75136 |
| 1 | 0.74257 | 0.74021 | 0.75550 | 0.75250 |
| 2 | 0.75028 | 0.74782 | 0.75770 | 0.75545 |
| 3 | 0.74186 | 0.74019 | 0.75667 | 0.75458 |
| 4 | 0.74303 | 0.74082 | 0.75310 | 0.74889 |
| **OOF Global** | **0.74410** | **0.74208** | **0.75575** | **0.75251** |

### 3.2 Control de ablación — `application_train.parquet` con motor `src/train.py` (`raw_control`)

* **Comando reproducible:**
  ```bash
  python -m src.train --input data/interim/application_train.parquet --tag raw_control --model lgbm --variant both --overwrite-metrics
  ```
* **Artefactos generados:** `models/raw_control_metrics.json` y `data/processed/oof_raw_control_lgbm_{with,without}_protected.parquet`.

| Fold | `with_protected` (iter) | `with_protected` AUC | `with_protected` PR-AUC | `with_protected` Brier | `without_protected` (iter) | `without_protected` AUC | `without_protected` PR-AUC | `without_protected` Brier |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 456 | 0.75695 | 0.24079 | 0.06790 | 421 | 0.75357 | 0.23748 | 0.06810 |
| 1 | 470 | 0.75779 | 0.23514 | 0.06813 | 346 | 0.75397 | 0.23197 | 0.06832 |
| 2 | 449 | 0.75965 | 0.24629 | 0.06772 | 289 | 0.75537 | 0.24128 | 0.06795 |
| 3 | 440 | 0.75964 | 0.24575 | 0.06771 | 373 | 0.75535 | 0.23897 | 0.06801 |
| 4 | 575 | 0.75709 | 0.23647 | 0.06817 | 503 | 0.75215 | 0.23319 | 0.06836 |
| **OOF Global** | **478 (media)** | **0.75821** | **0.24038** | **0.06793** | **386 (media)** | **0.75404** | **0.23621** | **0.06815** |

### 3.3 Benchmark incremental — `features_rol1.parquet` (143 columnas)

* **Comando reproducible:**
  ```bash
  python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm --variant both --overwrite-metrics
  ```
* **Artefactos generados:** `models/rol1_metrics.json` y `data/processed/oof_rol1_lgbm_{with,without}_protected.parquet`.

| Fold | `with_protected` (iter) | `with_protected` AUC | `with_protected` PR-AUC | `with_protected` Brier | `without_protected` (iter) | `without_protected` AUC | `without_protected` PR-AUC | `without_protected` Brier |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 552 | 0.76955 | 0.25497 | 0.06716 | 657 | 0.76767 | 0.25133 | 0.06734 |
| 1 | 515 | 0.77021 | 0.25051 | 0.06738 | 626 | 0.76609 | 0.24480 | 0.06768 |
| 2 | 586 | 0.77185 | 0.26321 | 0.06691 | 470 | 0.76805 | 0.25780 | 0.06713 |
| 3 | 549 | 0.77170 | 0.26232 | 0.06689 | 461 | 0.76851 | 0.25736 | 0.06714 |
| 4 | 728 | 0.76994 | 0.25082 | 0.06745 | 605 | 0.76467 | 0.24885 | 0.06763 |
| **OOF Global** | **586 (media)** | **0.77065** | **0.25592** | **0.06716** | **564 (media)** | **0.76698** | **0.25162** | **0.06738** |

### 3.4 Reproducción limpia desde cero (opcional)

Para verificar la reproducibilidad completa de las tablas anteriores en local sin tocar `data/raw/` ni los ficheros `.gitkeep`:

> **Precaución:** antes de borrar `data/processed/features_rol*.parquet`, asegúrate de poder regenerarlos desde sus notebooks correspondientes (`notebooks/01_`–`03_`) o de conservar una copia. Si solo quieres regenerar los artefactos de modelado (Rol 4), omite el borrado de `data/interim/` y de `features_rol*.parquet`.

```bash
# 1. Limpiar artefactos generados (respeta data/raw/ y los .gitkeep)
rm -f data/interim/*.parquet
rm -f data/processed/splits.parquet data/processed/oof_*.parquet
rm -f models/baseline_metrics.json models/raw_control_metrics.json models/rol1_metrics.json

# 2. Regenerar ingesta y particiones congeladas (ADR-001)
python scripts/convert_csv_to_parquet.py
python -m src.splits

# 3. (Si también se regenera Rol 1) Ejecutar completo notebooks/01_rol1_solicitudes_y_macro.ipynb

# 4. Reejecutar experimentos y validar contratos/tests
python -m src.baseline --model all --variant both --overwrite-metrics
python -m src.train --input data/interim/application_train.parquet --tag raw_control --model lgbm --variant both --overwrite-metrics
python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm --variant both --overwrite-metrics
pytest
```

---

## 4. Verificación automática y cobertura de tests (`pytest` / CI)

Última ejecución validada en local (Python 3.14, `pytest 9.2.0`): **`87 passed, 3 skipped, 0 warnings`** (CI activo en `.github/workflows/ci.yml`).

| Módulo de tests | Tests | Qué valida | Estado actual |
| :--- | :---: | :--- | :--- |
| `tests/test_baseline.py` | 23 | Exclusión ADR-003 (`PROTECTED_MODEL_EXCLUSION_COLS`), anti-leakage corrompiendo Hold-out 20 %, unión 1:1 con splits, `NativeTreePreprocessor` (`float32` + `category` vectorizado), `pl.Enum`, matrices solo numéricas con columnas 100 % `NaN`, rutas relativas POSIX, *upsert* de métricas y CLI | 23 passed |
| `tests/test_contracts.py` | 17 | Clave primaria y `TARGET` enteros, columnas duplicadas, dtypes nullables (`pd.NA`), lista blanca de dtypes soportados por ML, prefijos estrictos también en `rol1`, auditoría ADR-003, `float32`, cero `±inf`, centinela `365243` y validación real de `features_rol1/2/3.parquet` | 15 passed, 2 skipped *(pendientes `rol2` y `rol3`)* |
| `tests/test_convert_csv_to_parquet.py` | 4 | Downcast de esquema `Int64 → Int32` / `Float64 → Float32`, exclusión de `SKIP_FILES`, conversión streaming y resolución de directorio local | 4 passed |
| `tests/test_merge_master.py` | 10 | `LEFT JOIN` `one_to_one`, colisiones de columnas, aborto ante violación de contrato, llaves `int64`, dtypes nullables (`Int32`/`Float32`/`boolean`), protección de `bool` en `LEFT JOIN` y *downcast* automático `float64 → float32` | 9 passed, 1 skipped |
| `tests/test_splits.py` | 9 | Determinismo independiente del orden, proporciones 80/20 y balance de tamaño entre folds, cero solapamiento, estratificación, claves `Int64` y validación de `splits.parquet` real | 9 passed |
| `tests/test_train.py` | 27 | Anti-leakage con `--fit-final` en LightGBM y XGBoost, bloqueo de `--evaluate-holdout`, `NativeTreePreprocessor` y clonación limpia sin `fit_kwargs` (Fase 2), `params_by_model`, `gain` normalizado, respeto de `mean_best_iteration`, cero *training-serving skew* en `.joblib`, rutas relativas POSIX (`tag="v1"`), matrices solo numéricas + 100 % `NaN`, CLI e *upsert* de métricas | 27 passed |

---

## 5. Evaluación Hold-out Test 20 % (intocable hasta `T11` / `T12`)

> **Regla ADR-001:** esta tabla permanece vacía hasta congelar el modelo definitivo post-tutor (`T11`) y la calibración/umbral óptimo en euros (`T12`).

| Modelo final | Variante | Calibración | Hold-out ROC-AUC | Hold-out PR-AUC | Hold-out Brier | Umbral óptimo (€) | Ahorro neto (€) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| *Pendiente `T11`* | — | — | — | — | — | — | — |
