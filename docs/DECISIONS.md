# Registro de Decisiones de Arquitectura — CreditFlow

Este documento recoge las decisiones técnicas y metodológicas clave acordadas por el equipo. Cada punto comienza en estado **Pendiente** para su cierre en reunión y pasa a **Aprobada** una vez consensuado.

| ID | Decisión | Fase | Estado |
| :--- | :--- | :---: | :---: |
| **ADR-001** | Estrategia de partición sobre `application_train` (Hold-out + CV) | T01 / Fase 1 | Pendiente |
| **ADR-002** | Libertad de motor de procesamiento en Fase 1 (Polars / DuckDB / pandas) | T01 / Fase 1 | Pendiente |
| **ADR-003** | Política de tratamiento de atributos protegidos (`CODE_GENDER`, `DAYS_BIRTH`) | T01 / Fase 2 | Pendiente |

---

## ADR-001 — Partición de datos solo sobre `application_train.csv`

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** En el dataset de Kaggle, `application_test.csv` (48.744 filas) no incluye la columna `TARGET`, por lo que no permite evaluar métricas supervisadas, calibración de probabilidades (*Brier Score*), matriz de costes asimétricos (€) ni auditoría de *Fairness*.
* **Propuesta recomendada:**
  1. Trabajar exclusivamente sobre los **307.511 registros etiquetados** de `application_train.csv`.
  2. Congelar desde el día 1 un **Hold-out Test estratificado del 20 %** (~61.502 filas), intocable hasta la evaluación final del modelo.
  3. Aplicar **`StratifiedKFold(n_splits=5)`** sobre el **80 % restante** (~246.009 filas) para selección de variables, ajuste de hiperparámetros, calibración y optimización de umbral.
  4. Materializar la partición mediante un script determinista (`random_state=42`) que genere un índice fijo en `data/processed/splits.parquet` (`SK_ID_CURR`, `split`, `fold`) para que todo el equipo evalúe exactamente sobre las mismas particiones.
* **Opciones a confirmar:**
  - [ ] Aprobar 80/20 estratificado + `StratifiedKFold(5)` con índice fijo en `data/processed/splits.parquet`.
  - [ ] Ajustar porcentaje de hold-out (especificar: `____ %`).
* **Decisión final:** *(Pendiente de completar tras T01)*

---

## ADR-002 — Motor libre de procesamiento en Fase 1

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** Las tablas satélites asignadas al Integrante 2 (`bureau_balance`, ~27,3M filas) y al Integrante 3 (`installments_payments`, `POS_CASH_balance`, `credit_card_balance`, ~27,4M filas) exigen eficiencia en memoria y velocidad de agregación.
* **Propuesta recomendada:**
  1. **Desacoplar el motor interno de la interfaz de entrega:** cada integrante puede procesar sus tablas con **Polars**, **DuckDB** o **pandas**, según le resulte más ágil y eficiente en su equipo.
  2. **Interfaz única obligatoria:** toda entrega se exporta a `data/processed/features_rolX.parquet` (compresión `zstd`) y debe superar `validate_role_dataframe()` en `src/contracts.py` y la suite `pytest`.
  3. Si algún integrante incorpora una dependencia opcional (p. ej. `duckdb`), debe declararla en `requirements.txt` para mantener la reproducibilidad del pipeline.
* **Opciones a confirmar:**
  - [ ] Aprobar motor libre (Polars / DuckDB / pandas) bajo contrato estricto `.parquet` + `pytest`.
* **Decisión final:** *(Pendiente de completar tras T01)*

---

## ADR-003 — Política sobre atributos protegidos (`CODE_GENDER` y `DAYS_BIRTH`)

* **Estado:** Pendiente de cierre en reunión T01
* **Contexto:** Bajo criterios éticos y el marco regulatorio del **EU AI Act** para scoring crediticio (sistema de alto riesgo), debemos definir explícitamente cómo tratar atributos sensibles como el sexo (`CODE_GENDER`) y la edad (`DAYS_BIRTH`) tanto en entrenamiento como en auditoría de sesgo (T14).
* **Invariante común a ambas opciones:** `CODE_GENDER` y `DAYS_BIRTH` **se conservan siempre en `features_rol1.parquet`** como metadatos necesarios para ejecutar la auditoría *Fairness*; su inclusión o exclusión en el entrenamiento se controla únicamente en el pipeline de modelado (`src/`).
* **Opciones a votar en T01:**
  - [ ] **Opción A (Exclusión directa + auditoría de proxies):** Excluir `CODE_GENDER` (y evaluar exclusión de `DAYS_BIRTH`) de `X_train`, usando ambos atributos exclusivamente en T14 para auditar sesgo indirecto (*proxy discrimination*).
  - [ ] **Opción B (Experimento comparativo para el tribunal):** Entrenar dos variantes controladas sobre el mismo `splits.parquet` —**con** y **sin** atributos protegidos— para cuantificar ante el tribunal el *trade-off* real entre rendimiento predictivo / impacto en € y métricas de equidad (*Demographic Parity*, *Equalized Odds*, *Disparate Impact*).
* **Decisión final:** *(Pendiente de completar tras T01)*
