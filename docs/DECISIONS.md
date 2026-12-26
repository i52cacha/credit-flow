# Registro de Decisiones de Arquitectura — CreditFlow

Este documento recoge las decisiones técnicas y metodológicas clave acordadas por el equipo. Cada punto comienza en estado **Pendiente** para su cierre en reunión y pasa a **Aprobada** una vez consensuado.

| ID | Decisión | Fase | Estado |
| :--- | :--- | :---: | :---: |
| **ADR-001** | Estrategia de partición sobre `application_train` (Hold-out + CV) | T01 / Fase 1 | Pendiente |
| **ADR-002** | Libertad de motor de procesamiento en Fase 1 (Polars / pandas) | T01 / Fase 1 | Pendiente |
| **ADR-003** | Política de tratamiento de atributos protegidos (`CODE_GENDER`, `DAYS_BIRTH`) | T01 / Fase 2 | Pendiente |

---

## ADR-001 — Partición de datos solo sobre `application_train.csv`

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** En el dataset de Kaggle, `application_test.csv` (48.744 filas) no incluye la columna `TARGET`, por lo que no permite evaluar métricas supervisadas, calibración de probabilidades (*Brier Score*), matriz de costes asimétricos (€) ni auditoría de *Fairness*.
* **Propuesta recomendada:**
  1. Trabajar exclusivamente sobre los **307.511 registros etiquetados** de `application_train.csv`.
  2. Congelar desde el día 1 un **Hold-out Test estratificado del 20 %** (~61.503 filas), intocable hasta la evaluación final del modelo.
  3. Aplicar **`StratifiedKFold(n_splits=5)`** sobre el **80 % restante** (~246.008 filas) para selección de variables, ajuste de hiperparámetros, calibración y optimización de umbral.
  4. Materializar la partición mediante un script determinista (`random_state=42`) que genere un índice fijo en `data/processed/splits.parquet` (`SK_ID_CURR`, `split`, `fold`) para que todo el equipo evalúe exactamente sobre las mismas particiones.
* **Opciones a confirmar:**
  - [ ] **Opción A:** Aprobar 80/20 estratificado + `StratifiedKFold(5)` con índice fijo en `data/processed/splits.parquet` (`random_state=42`).
  - [ ] **Opción B:** Ajustar porcentaje de hold-out (especificar: `____ %`).
* **Decisión final:** *(Pendiente de completar tras T01)*

---

## ADR-002 — Motor libre de procesamiento en Fase 1

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** Las tablas satélites asignadas al Integrante 2 (`bureau_balance`, ~27,3M filas) y al Integrante 3 (`installments_payments`, `POS_CASH_balance`, `credit_card_balance`, ~27,4M filas) exigen eficiencia en memoria y velocidad de agregación.
* **Propuesta recomendada:**
  1. **Desacoplar el motor interno de la interfaz de entrega:** cada integrante puede procesar sus tablas con **Polars** o **pandas**, según le resulte más ágil y eficiente en su equipo.
  2. **Interfaz única obligatoria:** toda entrega se exporta a `data/processed/features_rolX.parquet` (compresión `zstd`) y debe superar `validate_role_dataframe()` en `src/contracts.py` y la suite `pytest`.
  3. Si algún integrante incorpora una dependencia opcional (p. ej. `duckdb`), debe declararla en `requirements.txt` para mantener la reproducibilidad del pipeline.
* **Opciones a confirmar:**
  - [ ] **Opción A:** Aprobar motor libre (**Polars / pandas**) bajo contrato estricto `.parquet` + `pytest`.
  - [ ] **Opción B:** Estandarizar en **Polars** para todo el equipo (unifica el código y optimiza RAM en tablas de ~27M filas), admitiendo excepciones justificadas.
  - *Nota — ¿Qué significa "bajo contrato estricto" en Opción A?* Significa que, independientemente del motor elegido, cada entrega debe guardarse como `data/processed/features_rolX.parquet` (compresión `zstd`) y cumplir al 100 % las reglas de `docs/DATA_CONTRACT.md` validadas automáticamente por `validate_role_dataframe()` (`src/contracts.py`) y `pytest`: clave `SK_ID_CURR` única y sin nulos, prefijos permitidos por rol, nombres `UPPER_SNAKE_CASE` ASCII, flotantes en `float32`, cero infinitos/constantes, ausencia de `TARGET` en `rol2`/`rol3` y código reproducible con dependencias declaradas en `requirements.txt`.
* **Decisión final:** *(Pendiente de completar tras T01)*

---

## ADR-003 — Política sobre atributos protegidos (`CODE_GENDER`, `DAYS_BIRTH` y `APP_AGE_YEARS`)

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** Bajo criterios éticos y el marco regulatorio del **EU AI Act** para scoring crediticio (sistema de alto riesgo), debemos definir explícitamente cómo tratar atributos sensibles como el sexo (`CODE_GENDER`) y la edad (`DAYS_BIRTH` y su derivada `APP_AGE_YEARS`, definidos conjuntamente en `PROTECTED_AUDIT_COLS` en `src/contracts.py`) tanto en entrenamiento como en auditoría de sesgo (T14).
* **Invariante común a ambas opciones:** `CODE_GENDER`, `DAYS_BIRTH` y `APP_AGE_YEARS` **se conservan siempre en `features_rol1.parquet`** como metadatos necesarios para ejecutar la auditoría *Fairness*; su inclusión o exclusión en el entrenamiento se controla únicamente en el pipeline de modelado (`src/`).
* **Opciones a votar en T01:**
  - [ ] **Opción A (Exclusión directa + auditoría de proxies):** Excluir `CODE_GENDER` (y evaluar exclusión de `DAYS_BIRTH` / `APP_AGE_YEARS`) de `X_train`, usando todos estos atributos exclusivamente en T14 para auditar sesgo indirecto (*proxy discrimination*).
  - [ ] **Opción B (Experimento comparativo para el tribunal):** Entrenar dos variantes controladas sobre el mismo `splits.parquet` —**con** y **sin** `PROTECTED_AUDIT_COLS` (`CODE_GENDER`, `DAYS_BIRTH`, `APP_AGE_YEARS`)— para cuantificar ante el tribunal el *trade-off* real entre rendimiento predictivo / impacto en € y métricas de equidad (*Demographic Parity*, *Equalized Odds*, *Disparate Impact*).
* **Decisión final:** *(Pendiente de completar tras T01)*
