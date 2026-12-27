# Registro de Decisiones de Arquitectura — CreditFlow

Este documento recoge las decisiones técnicas y metodológicas clave acordadas por el equipo. Cada punto comienza en estado **Pendiente** para su cierre en reunión y pasa a **Aprobada** una vez consensuado e implementado.

| ID | Decisión | Fase | Estado |
| :--- | :--- | :---: | :---: |
| **ADR-001** | Estrategia de partición sobre `application_train` (Hold-out 20 % + CV 5-Fold) | T01 / Fase 1 | Aprobada |
| **ADR-002** | Libertad de motor de procesamiento en Fase 1 (Polars / pandas) bajo contrato | T01 / Fase 1 | Aprobada |
| **ADR-003** | Política de atributos protegidos y derivadas (`PROTECTED_AUDIT_COLS` / `PROTECTED_MODEL_EXCLUSION_COLS`) | T01 / Fase 2 | Aprobada |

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

## ADR-003 — Política sobre atributos protegidos y derivadas (`PROTECTED_AUDIT_COLS` y `PROTECTED_MODEL_EXCLUSION_COLS`)

* **Estado:** Aprobada (implementada en `src/contracts.py`, `src/baseline.py` y `src/train.py`)
* **Contexto:** Bajo criterios éticos y el marco regulatorio del **EU AI Act** para scoring crediticio (sistema de alto riesgo), debemos definir explícitamente cómo tratar atributos sensibles como el sexo (`CODE_GENDER`) y la edad (`DAYS_BIRTH` y su derivada `APP_AGE_YEARS`) tanto en entrenamiento como en auditoría de sesgo (`T14`), evitando además fugas matemáticas que permitan reconstruir un atributo protegido a partir de ratios derivados (p. ej., `APP_DAYS_EMPLOYED_PERC = DAYS_EMPLOYED / DAYS_BIRTH`).
* **Invariante común a ambas opciones:**
  * `PROTECTED_AUDIT_COLS` (`CODE_GENDER`, `DAYS_BIRTH`, `APP_AGE_YEARS`) **se conservan siempre en `features_rol1.parquet`** (con `CODE_GENDER` y `DAYS_BIRTH` exigidos obligatoriamente por contrato en `REQUIRED_AUDIT_COLS_ROL1`) como metadatos necesarios para ejecutar la auditoría *Fairness* en `T14`.
  * La exclusión en entrenamiento se centraliza exclusivamente en `PROTECTED_MODEL_EXCLUSION_COLS = PROTECTED_AUDIT_COLS + PROTECTED_DERIVED_COLS` en `src/contracts.py`, incorporando `APP_DAYS_EMPLOYED_PERC` (y cualquier futuro ratio derivado de atributos protegidos) para que la ablación `without_protected` sea metodológicamente limpia.
* **Opciones evaluadas:**
  - [ ] **Opción A (Exclusión directa + auditoría de proxies):** Excluir `PROTECTED_MODEL_EXCLUSION_COLS` de `X_train`, usando `PROTECTED_AUDIT_COLS` exclusivamente en `T14` para auditar sesgo indirecto (*proxy discrimination*).
  - [x] **Opción B (Experimento comparativo para el tribunal):** Entrenar dos variantes controladas sobre el mismo `splits.parquet` —**con** (`with_protected`) y **sin** (`without_protected`) `PROTECTED_MODEL_EXCLUSION_COLS`— para cuantificar ante el tribunal el *trade-off* real entre rendimiento predictivo / impacto en € y métricas de equidad (*Demographic Parity*, *Equalized Odds*, *Disparate Impact*).
* **Decisión final:** Aprobada la **Opción B**. `PROTECTED_MODEL_EXCLUSION_COLS` en `src/contracts.py` actúa como única fuente de verdad consumida por `src/baseline.py` y `src/train.py` (`--variant both`), excluyendo automáticamente todas las columnas protegidas y sus derivadas presentes en el dataset de entrada (`CODE_GENDER` y `DAYS_BIRTH` en `application_train.parquet`; y adicionalmente `APP_DAYS_EMPLOYED_PERC` en `features_rol1.parquet` y `master_table.parquet`, así como `APP_AGE_YEARS` si se incorpora). Los resultados preliminares en `docs/EXPERIMENTS.md` muestran un coste predictivo acotado al excluirlos (**-0.00367 ROC-AUC**, **-0.00430 PR-AUC** y **+0.00022 Brier** en `rol1` LightGBM); la selección definitiva de la variante a producción se cerrará tras la auditoría *Fairness* (`T14`) y la evaluación de impacto económico (`T12`).
* **Nota de coherencia para Fase 2 (DiCE — `T13` / `T15`):** las variables accionables definidas en `DICE_ACTIONABLE_COLS` (`AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`, `NAME_CONTRACT_TYPE`) intervienen en ratios precalculados de `rol1` (`APP_INCOME_CREDIT_PERC`, `APP_ANNUITY_INCOME_PERC`, `APP_PAYMENT_RATE`). Para evitar contrafactuales matemáticamente inconsistentes, el *wrapper* de inferencia de DiCE/Streamlit deberá recalcular de forma determinista estos tres ratios cada vez que se perturben `AMT_CREDIT` o `AMT_ANNUITY` antes de invocar `pipeline.predict_proba()`.
