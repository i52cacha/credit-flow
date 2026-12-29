# Registro de Decisiones de Arquitectura — CreditFlow

Este documento recoge las decisiones técnicas y metodológicas clave acordadas por el equipo. Cada punto comienza en estado **Pendiente** para su cierre en reunión y pasa a **Aprobada** una vez consensuado e implementado.

| ID | Decisión | Fase | Estado |
| :--- | :--- | :---: | :--- |
| **ADR-001** | Estrategia de partición sobre `application_train` (Hold-out 20 % + CV 5-Fold) | T01 / Fase 1 | Aprobada |
| **ADR-002** | Libertad de motor de procesamiento en Fase 1 (Polars / pandas) bajo contrato | T01 / Fase 1 | Aprobada |
| **ADR-003** | Política de atributos protegidos y derivadas (`REQUIRED_AUDIT_COLS_ROL1` y exclusión en entrenamiento) | T01 / Fase 2 | Pendiente (Propuesta) |

---

## ADR-001 — Partición de datos solo sobre `application_train.csv`

* **Estado:** Aprobada (implementada en `src/splits.py` y validada en `tests/test_splits.py`)
* **Contexto:** En el dataset de Kaggle, `application_test.csv` (48.744 filas) no incluye la columna `TARGET`, por lo que no permite evaluar métricas supervisadas, calibración de probabilidades (*Brier Score*), matriz de costes asimétricos (€) ni auditoría de *Fairness*.
* **Propuesta recomendada:**
  1. Trabajar exclusivamente sobre los **307.511 registros etiquetados** de `application_train.csv`.
  2. Congelar desde el día 1 un **Hold-out Test estratificado del 20 %** (**61.503 filas**), intocable hasta la evaluación final del modelo (`T11` / `T12`).
  3. Aplicar **`StratifiedKFold(n_splits=5)`** sobre el **80 % restante** (**246.008 filas**) para selección de variables, ajuste de hiperparámetros, calibración y optimización de umbral.
  4. Materializar la partición mediante un script determinista (`random_state=42`) que genere un índice fijo en `data/processed/splits.parquet` (`SK_ID_CURR`, `split`, `fold`) para que todo el equipo evalúe exactamente sobre las mismas particiones.
* **Opciones evaluadas:**
  - [x] **Opción A:** Aprobar 80/20 estratificado + `StratifiedKFold(5)` con índice fijo en `data/processed/splits.parquet` (`random_state=42`).
  - [ ] **Opción B:** Ajustar porcentaje de hold-out.
* **Decisión final:** Aprobada la **Opción A**. El índice `data/processed/splits.parquet` se genera de forma determinista con `python -m src.splits` (`random_state=42`). El aislamiento estricto del Hold-out Test está garantizado en `src/baseline.py` y `src/train.py` (donde `--evaluate-holdout` exige `--fit-final` y permanece reservado para `T11`) y verificado mediante pruebas automáticas de corrupción del Hold-out en `tests/test_baseline.py` y `tests/test_train.py`.

---

## ADR-002 — Motor libre de procesamiento en Fase 1

* **Estado:** Aprobada (implementada en `src/contracts.py`, `src/merge_master.py` y CI en GitHub Actions)
* **Contexto:** Las tablas satélites asignadas al Integrante 2 (`bureau_balance`, ~27,3M filas) y al Integrante 3 (`installments_payments`, `POS_CASH_balance`, `credit_card_balance`, ~27,4M filas) exigen eficiencia en memoria y velocidad de agregación.
* **Propuesta recomendada:**
  1. **Desacoplar el motor interno de la interfaz de entrega:** cada integrante puede procesar sus tablas con **Polars** o **pandas**, según le resulte más ágil y eficiente en su equipo.
  2. **Interfaz única obligatoria:** toda entrega se exporta a `data/processed/features_rolX.parquet` (compresión `zstd`) y debe superar `validate_role_dataframe()` en `src/contracts.py` y la suite `pytest`.
  3. Si algún integrante incorpora una dependencia opcional (p. ej. `duckdb`), debe declararla en `requirements.txt` para mantener la reproducibilidad del pipeline.
* **Opciones evaluadas:**
  - [x] **Opción A:** Aprobar motor libre (**Polars / pandas**) bajo contrato estricto `.parquet` + `pytest`.
  - [ ] **Opción B:** Estandarizar en **Polars** para todo el equipo, admitiendo excepciones justificadas.
  - *Nota — ¿Qué significa "bajo contrato estricto" en Opción A?* Significa que, independientemente del motor elegido, cada entrega debe guardarse como `data/processed/features_rolX.parquet` (compresión `zstd`) y cumplir al 100 % las reglas de `docs/DATA_CONTRACT.md` validadas automáticamente por `validate_role_dataframe()` (`src/contracts.py`) y `pytest`: clave `SK_ID_CURR` entera, única y sin nulos; prefijos permitidos por rol (validando en `rol1` la lista blanca de columnas crudas de `application_train` + prefijos `APP_`/`PREV_`); nombres `UPPER_SNAKE_CASE` ASCII sin duplicados; flotantes en `float32`; cero infinitos/constantes; `TARGET` entero binario sin nulos solo en `rol1` (prohibido en `rol2`/`rol3`); presencia obligatoria de `CODE_GENDER` y `DAYS_BIRTH` y ausencia del centinela `DAYS_EMPLOYED == 365243` en `rol1`; y código reproducible con dependencias declaradas en `requirements.txt`.
* **Decisión final:** Aprobada la **Opción A**. Cada rol trabaja con **Polars** o **pandas** a su elección, con validación automática de contratos en `tests/test_contracts.py`, ensamblaje controlado con *downcast* automático `float64 → float32` en `src/merge_master.py` y verificación continua en `.github/workflows/ci.yml`.

---

## ADR-003 — Política sobre atributos protegidos y derivadas

* **Estado:** Pendiente (Propuesta abierta a consenso en reunión con Rol 3 y Rol 2; sin exclusiones ni *proxies* fijados en el código)
* **Contexto:** Bajo criterios éticos y el marco regulatorio del **EU AI Act** para scoring crediticio (sistema de alto riesgo), debemos acordar con **Rol 3 (`T14`)** y **Rol 2 (`T13`)** cómo tratar atributos sensibles como el sexo (`CODE_GENDER`) y la edad (`DAYS_BIRTH`) tanto en entrenamiento como en auditoría de sesgo, incluyendo si conviene identificar y excluir variables derivadas o *proxies* (p. ej., ratios o variables de empleo/edad) tras auditar el Tablón Maestro.
* **Invariante común a ambas opciones:**
  * `CODE_GENDER` y `DAYS_BIRTH` (`REQUIRED_AUDIT_COLS_ROL1` en `src/contracts.py`) **se conservan siempre en `features_rol1.parquet`** como metadatos necesarios para que Rol 3 ejecute la auditoría *Fairness* en `T14`.
  * La definición de columnas a excluir en entrenamiento (y de posibles *proxies* a auditar) **no está cerrada ni hardcodeada en `src/contracts.py`**; corresponde consensuarla con Rol 3 (`T14`).
* **Opciones a consensuar en reunión:**
  - [ ] **Opción A (Exclusión directa + auditoría de proxies):** Excluir las columnas sensibles acordadas de `X_train`, usando los atributos sensibles exclusivamente en `T14` para auditar sesgo indirecto (*proxy discrimination*).
  - [ ] **Opción B (Experimento comparativo para el tribunal):** Entrenar dos variantes controladas sobre el mismo `splits.parquet` —**con** (`with_protected`) y **sin** (`without_protected`) las columnas acordadas— para que Rol 3 (`T14`) y Rol 1 (`T12`) cuantifiquen el *trade-off* entre rendimiento/impacto en € y métricas de equidad (*Demographic Parity*, *Equalized Odds*, *Disparate Impact*).
* **Estado actual y próximos pasos:** `src/baseline.py` y `src/train.py` ya disponen del flag opcional `--variant {with_protected,without_protected,both}` (por defecto `with_protected`) para soportar cualquiera de las dos opciones sin reescribir código. La opción definitiva, la lista de columnas/proxies a excluir (si aplica) y la variante candidata a producción se cerrarán conjuntamente con Rol 3 (`T14`) y Rol 1 (`T12`).

---

## Notas técnicas abiertas para Fase 2 (sin cerrar — a consensuar con cada rol)

* **Coherencia de ratios derivados en contrafactuales DiCE (para Rol 2 — `T13` / `T15`):** las variables candidatas habituales de la solicitud actual (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `NAME_CONTRACT_TYPE`) intervienen en ratios precalculados de `rol1` (`APP_INCOME_CREDIT_PERC`, `APP_ANNUITY_INCOME_PERC`, `APP_PAYMENT_RATE`). Si Rol 2 decide perturbar alguna de estas columnas en `T13`, conviene valorar un *wrapper* determinista que recalcule esos ratios antes de invocar `pipeline.predict_proba()` para evitar contrafactuales matemáticamente inconsistentes. La selección de variables accionables y el diseño de DiCE corresponden íntegramente a Rol 2.
* **Estrategia de desbalanceo y calibración cruda (para confirmar con Rol 1 — `T09` / `T12`):** `src/train.py` entrena por defecto sin SMOTE ni `scale_pos_weight` (y soporta `--eval-metric logloss`) para preservar probabilidades crudas bien ordenadas antes de calibrar. Conviene ratificar este punto con Rol 1 antes de congelar `T08`/`T11`.
