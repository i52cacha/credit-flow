# Registro de Experimentos y Resultados — CreditFlow

Este documento centraliza la evolución empírica del proyecto sobre la misma partición congelada (`data/processed/splits.parquet`, **ADR-001**):

* **Conjunto de desarrollo / CV:** `split == "train"` — **246.008 solicitudes** (80 %), evaluadas en **`StratifiedKFold(n_splits=5, random_state=42)`**.
* **Hold-out Test:** `split == "test"` — **61.503 solicitudes** (20 %), **estrictamente aislado** hasta la evaluación final congelada (`T11` / `T12`).
* **Política sobre atributos sensibles (`ADR-003`, pendiente de consenso):** todos los experimentos registrados hasta la fecha se ejecutan en configuración base sin exclusión de columnas (`with_protected`). La decisión sobre exclusión directa, posibles *proxies* o comparativa controlada queda abierta hasta consensuar **ADR-003** con el equipo y **Rol 3 (`T14`)**.
* **Respaldo auditable:** los resultados detallados por fold, los hiperparámetros efectivos (`params`, `random_state`, `early_stopping_rounds`, `eval_metric`) y el control de consistencia de `input_path` se exportan en `models/*_metrics.json` (con *upsert* por `(model, variant)` y rutas relativas POSIX portables), junto a las predicciones fuera de muestra en `data/processed/oof_*.parquet`.

---

## 1. Tabla comparativa global (CV 5-Fold OOF — `split == "train"`)

| Fase / Tag | Dataset de entrada | Modelo | Features | OOF ROC-AUC | Mean ± Std Fold AUC | OOF PR-AUC | OOF Brier | Iter. media | Estado |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `T02` Baseline | `application_train.parquet` | `logreg` | 120 | 0.74410 | 0.74410 ± 0.00311 | 0.21850 | 0.06890 | — | Completado |
| `T02` Baseline | `application_train.parquet` | `lgbm` | 120 | 0.75575 | 0.75577 ± 0.00153 | 0.23792 | 0.06805 | 258 | Completado |
| Control `raw_control` | `application_train.parquet` | `lgbm` | 120 | 0.75821 | 0.75822 ± 0.00119 | 0.24038 | 0.06793 | 478 | Completado |
| Benchmark `rol1` | `features_rol1.parquet` | `lgbm` | 141 | **0.77065** | **0.77065 ± 0.00094** | **0.25592** | **0.06716** | 586 | Completado |
| `T08` Master V1 | `master_table.parquet` | `lgbm` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |
| `T08` Master V1 | `master_table.parquet` | `xgb` | — | *Pendiente* | *Pendiente* | *Pendiente* | *Pendiente* | — | Pendiente `T07` |

> **Notas metodológicas:** (1) El *early stopping* de LightGBM y XGBoost se evalúa sobre el fold de validación OOF (`stopping_rounds=50`, `eval_metric="auc"` por defecto, con soporte `--eval-metric logloss` si Rol 1 y Rol 4 acuerdan auditarlo en `T08`/`T11`); la estimación final completamente libre de sesgo queda reservada al Hold-out Test 20 % congelado (`T11`). (2) LightGBM y XGBoost comparten el preprocesador vectorizado `NativeTreePreprocessor` (`float32` + `category` nativo encapsulado en el `Pipeline` serializado, con soporte `DataFrame`/`ndarray` y nombres exactos de variables) e importancia de variables unificada en `gain` normalizado.

---

## 2. Principales hallazgos cuantitativos (hasta la fecha)

1. **Salto del modelado no lineal (`T02`: LightGBM vs. Regresión Logística sobre tabla cruda):**
   * **+0.01165** ROC-AUC (`0.74410 → 0.75575`), **+0.01942** PR-AUC (`0.21850 → 0.23792`) y **-0.00085** en Brier Score (`0.06890 → 0.06805`).
2. **Ablación controlada — Regularización (`raw_control`) vs. *Feature Engineering* de Rol 1 (`rol1`):**
   * Al evaluar `application_train.parquet` con el mismo motor regularizado de `src/train.py` (`learning_rate=0.03`, `min_child_samples=50`, `colsample_bytree=0.7`, `reg_alpha=1.0`, `reg_lambda=5.0`) se descompone limpiamente el salto total de **+0.01490** ROC-AUC respecto a `T02` LightGBM:
     * **Efecto conjunto de hiperparámetros, regularización y preprocesamiento (`T02` LightGBM → `raw_control`, mismas 120 columnas crudas):** el cambio frente a `baseline_metrics.json` agrupa `learning_rate`, `n_estimators`, `colsample_bytree`, `min_child_samples`/`reg_*` y el preprocesador (`NativeTreePreprocessor`), por lo que no aísla el efecto de la regularización por sí sola. **+0.00246** ROC-AUC (`0.75575 → 0.75821`), **+0.00246** PR-AUC (`0.23792 → 0.24038`), **-0.00012** Brier (`0.06805 → 0.06793`) y menor dispersión entre folds (`±0.00153 → ±0.00119`).
     * **Efecto puro del *feature engineering* de Rol 1 (`raw_control` → `rol1`, mismo motor e hiperparámetros idénticos):** al limpiar el centinela `DAYS_EMPLOYED == 365243`, añadir ratios financieros/sectoriales (`APP_`) y agregar `previous_application` (`PREV_`, 21 variables nuevas (`APP_` + macro + `PREV_`) en total), el rendimiento sube **+0.01244** ROC-AUC (`0.75821 → 0.77065`, **83,5 %** de la ganancia total), **+0.01554** PR-AUC (`0.24038 → 0.25592`) y **-0.00077** Brier (`0.06793 → 0.06716`).
   * **Mejora acumulada frente al Baseline lineal (`logreg` crudo):** **+0.02655** ROC-AUC, **+0.03742** PR-AUC y **-0.00174** Brier Score.
   * **Alta estabilidad entre particiones:** la desviación estándar entre los 5 folds cae progresivamente de **`0.00311`** (`logreg`) y **`0.00153`** (`lgbm` base) a **`0.00119`** (`raw_control`) y **`0.00094`** en `rol1`.

---

## 3. Detalle por fold de los experimentos ejecutados

### 3.1 `T02` — Baseline sobre `data/interim/application_train.parquet`

* **Comando reproducible:**
  ```bash
  python -m src.baseline --model all --overwrite-metrics
  ```
* **Artefactos generados:** `models/baseline_metrics.json` y `data/processed/oof_baseline_{logreg,lgbm}_with_protected.parquet`.

| Fold | `logreg` AUC | `logreg` PR-AUC | `logreg` Brier | `lgbm` (iter) | `lgbm` AUC | `lgbm` PR-AUC | `lgbm` Brier |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 0.74278 | 0.21635 | 0.06898 | 277 | 0.75589 | 0.23804 | 0.06801 |
| 1 | 0.74257 | 0.21259 | 0.06922 | 224 | 0.75550 | 0.23389 | 0.06819 |
| 2 | 0.75028 | 0.22672 | 0.06848 | 314 | 0.75770 | 0.24457 | 0.06781 |
| 3 | 0.74186 | 0.22008 | 0.06887 | 212 | 0.75667 | 0.24270 | 0.06788 |
| 4 | 0.74303 | 0.21899 | 0.06895 | 261 | 0.75310 | 0.23260 | 0.06837 |
| **OOF Global** | **0.74410** | **0.21850** | **0.06890** | **258 (media)** | **0.75575** | **0.23792** | **0.06805** |

### 3.2 Control de ablación — `application_train.parquet` con motor `src/train.py` (`raw_control`)

* **Comando reproducible:**
  ```bash
  python -m src.train --input data/interim/application_train.parquet --tag raw_control --model lgbm --overwrite-metrics
  ```
* **Artefactos generados:** `models/raw_control_metrics.json` y `data/processed/oof_raw_control_lgbm_with_protected.parquet`.

| Fold | Iter. | ROC-AUC | PR-AUC | Brier |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 456 | 0.75695 | 0.24079 | 0.06790 |
| 1 | 470 | 0.75779 | 0.23514 | 0.06813 |
| 2 | 449 | 0.75965 | 0.24629 | 0.06772 |
| 3 | 440 | 0.75964 | 0.24575 | 0.06771 |
| 4 | 575 | 0.75709 | 0.23647 | 0.06817 |
| **OOF Global** | **478 (media)** | **0.75821** | **0.24038** | **0.06793** |

### 3.3 Benchmark incremental — `features_rol1.parquet` (141 features (143 columnas))

* **Comando reproducible:**
  ```bash
  python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm --overwrite-metrics
  ```
* **Artefactos generados:** `models/rol1_metrics.json` y `data/processed/oof_rol1_lgbm_with_protected.parquet`.

| Fold | Iter. | ROC-AUC | PR-AUC | Brier |
| :---: | :---: | :---: | :---: | :---: |
| 0 | 552 | 0.76955 | 0.25497 | 0.06716 |
| 1 | 515 | 0.77021 | 0.25051 | 0.06738 |
| 2 | 586 | 0.77185 | 0.26321 | 0.06691 |
| 3 | 549 | 0.77170 | 0.26232 | 0.06689 |
| 4 | 728 | 0.76994 | 0.25082 | 0.06745 |
| **OOF Global** | **586 (media)** | **0.77065** | **0.25592** | **0.06716** |

### 3.4 Reproducción limpia desde cero (opcional)

Para verificar la reproducibilidad completa de las tablas anteriores en local sin tocar `data/raw/` ni los ficheros `.gitkeep`:

> **Precaución:** el bloque siguiente borra `data/interim/*.parquet` (regenerable con `scripts/convert_csv_to_parquet.py`), `data/processed/splits.parquet`, `data/processed/oof_*.parquet` y `models/{baseline,raw_control,rol1}_metrics.json`. **No** borra `data/processed/features_rol*.parquet`. Si solo quieres regenerar los artefactos de modelado (Rol 4), omite el borrado de `data/interim/`.

```bash
# 1. Limpiar artefactos generados (respeta data/raw/ y los .gitkeep)
rm -f data/interim/*.parquet
rm -f data/processed/splits.parquet data/processed/oof_*.parquet
rm -f models/baseline_metrics.json models/raw_control_metrics.json models/rol1_metrics.json
# Equivalente en PowerShell:
# Remove-Item -Force -ErrorAction SilentlyContinue data\interim\*.parquet, data\processed\splits.parquet, data\processed\oof_*.parquet, models\baseline_metrics.json, models\raw_control_metrics.json, models\rol1_metrics.json

# 2. Regenerar ingesta y particiones congeladas (ADR-001)
python scripts/convert_csv_to_parquet.py
python -m src.splits

# 3. (Si también se regenera Rol 1) Ejecutar completo notebooks/01_rol1_solicitudes_y_macro.ipynb

# 4. Reejecutar experimentos y validar contratos/tests
python -m src.baseline --model all --overwrite-metrics
python -m src.train --input data/interim/application_train.parquet --tag raw_control --model lgbm --overwrite-metrics
python -m src.train --input data/processed/features_rol1.parquet --tag rol1 --model lgbm --overwrite-metrics
pytest
```

---

## 4. Verificación automática y cobertura de tests (`pytest` / CI)

Última ejecución validada en local (Python 3.14, `pytest 9.2.0`): `pytest` pasa en verde, sin *warnings* (los tests de integración de Parquet aún no disponibles se omiten como `SKIPPED`; CI activo en `.github/workflows/ci.yml`).

| Módulo de tests | Tests | Qué valida | Estado actual |
| :--- | :---: | :--- | :--- |
| `tests/test_baseline.py` | 28 | Exclusión opcional de atributos sensibles (`REQUIRED_AUDIT_COLS_ROL1` y lista explícita), anti-leakage corrompiendo Hold-out 20 %, unión 1:1 con splits (incl. `k != 5` y clave entera), `NativeTreePreprocessor` (`float32` + `category` vectorizado + soporte `ndarray`/reordenamiento/faltantes), sanitizers con `pd.NA`, `pl.Enum`, matrices solo numéricas + 100 % `NaN`, trazabilidad (`params`, `mean_best_iteration`), rutas relativas POSIX, *upsert* con control de `input_path` y CLI (`--variant with_protected` por defecto) | 28 passed |
| `tests/test_contracts.py` | 20 | Clave primaria y `TARGET` enteros, columnas duplicadas, dtypes nullables (`pd.NA`) y PyArrow, lista blanca de dtypes soportados por ML, exceso de filas en satélites, prefijos estrictos también en `rol1`, auditoría ADR-003, `float32`, cero `±inf`, centinela `365243` (incl. `DAYS_EMPLOYED` no numérico sin crash) y validación real de `features_rol1/2/3.parquet` | 18 passed, 2 skipped *(pendientes `rol2` y `rol3`)* |
| `tests/test_convert_csv_to_parquet.py` | 4 | Downcast de esquema `Int64 → Int32` / `Float64 → Float32`, exclusión de `SKIP_FILES`, conversión streaming y resolución de directorio local | 4 passed |
| `tests/test_merge_master.py` | 12 | `LEFT JOIN` `one_to_one`, colisiones de columnas, aborto ante violación de contrato, llaves `int64`, dtypes nullables (`Int32`/`Float32`/`boolean`), protección de `bool` en `LEFT JOIN`, *downcast* automático `float64 → float32` e invariantes post-merge (`REQUIRED_AUDIT_COLS_ROL1`, dtypes enteros de PK/`TARGET` y `VALID_COL_REGEX`) | 11 passed, 1 skipped *(pendiente `master_table.parquet`)* |
| `tests/test_splits.py` | 11 | Determinismo independiente del orden, validación de entradas y dtypes enteros de PK/`TARGET`, proporciones 80/20, balance de tamaño entre folds, validación dinámica `n_splits=None`, cero solapamiento, estratificación, claves `Int64` y validación de `splits.parquet` real | 11 passed |
| `tests/test_train.py` | 35 | Anti-leakage con `--fit-final` en LightGBM y XGBoost, bloqueo de `--evaluate-holdout`, soporte `--eval-metric logloss`, `NativeTreePreprocessor` y clonación limpia sin `fit_kwargs`, *smoke test* de compatibilidad de interfaz del `.joblib` (`CalibratedClassifierCV` + `shap.TreeExplainer`), `params_by_model`, `gain` normalizado, respeto de `mean_best_iteration`, cero *training-serving skew* en `.joblib`, trazabilidad de hiperparámetros, rutas relativas POSIX (`tag="v1"`), matrices solo numéricas + 100 % `NaN`, CLI (`--variant with_protected` por defecto) e *upsert* de métricas | 35 passed |

---

## 5. Evaluación Hold-out Test 20 % (intocable hasta `T11` / `T12`)

> **Regla ADR-001 y reparto de autoría:** esta tabla permanece vacía hasta congelar el modelo definitivo post-tutor. **Rol 4 (`T11`)** completará las métricas predictivas base sobre Hold-out (`ROC-AUC`, `PR-AUC`, `Brier` crudo) y **Rol 1 (`T12`)** completará la calibración final, el umbral óptimo y el ahorro neto en euros (€).

| Modelo final | Variante | Hold-out ROC-AUC *(Rol 4 — T11)* | Hold-out PR-AUC *(Rol 4 — T11)* | Hold-out Brier *(Rol 4 — T11)* | Calibración *(Rol 1 — T12)* | Umbral óptimo € *(Rol 1 — T12)* | Ahorro neto € *(Rol 1 — T12)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pendiente `T11` / `T12`* | — | — | — | — | — | — | — |
