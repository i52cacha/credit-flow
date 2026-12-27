# CreditFlow — Credit Risk Scoring, Explicabilidad y Auditoría EU AI Act

![CI](https://github.com/i52cacha/credit-flow/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.14-blue)

Sistema end-to-end de evaluación de riesgo crediticio construido sobre el dataset **Home Credit Default Risk** (>61 millones de registros distribuidos en 7 tablas relacionales). El proyecto combina ingeniería de características (`feature engineering`) modular sin fuga de datos (`data leakage`), modelado con Gradient Boosting, calibración de probabilidades, optimización de umbral por costes asimétricos (€), explicabilidad local/contrafactual (**SHAP + DiCE**), auditoría de equidad (**EU AI Act**) y despliegue de app interactiva en **Streamlit**.

---

## Estructura del repositorio

```text
credit-flow/
├── .github/workflows/
│   └── ci.yml                          # CI en GitHub Actions (pytest en Python 3.14)
├── app/
│   └── streamlit_app.py                # App interactiva (Scoring, SHAP, DiCE, Fairness)
├── data/                               # Ignorado en Git (salvo .gitkeep y demo/)
│   ├── demo/                           # Mini-muestra anonimizada para Streamlit Cloud
│   ├── interim/                        # Tablas originales convertidas a Parquet (zstd)
│   ├── processed/                      # splits, features_rol1/2/3.parquet, oof_*.parquet y master_table.parquet
│   └── raw/                            # CSV originales descargados de Kaggle
├── docs/                               # Documentación y metadatos de referencia
│   ├── DATA_CONTRACT.md                # Reglas técnicas del esquema de datos
│   ├── DECISIONS.md                    # Registro de decisiones (ADR-001 a ADR-003)
│   ├── EXPERIMENTS.md                  # Registro de métricas CV OOF, deltas y cobertura
│   ├── HomeCredit_columns_description.md  # Diccionario original de variables
│   └── ROADMAP.md                      # Plan de trabajo, dependencias y guion (8 semanas)
├── models/                             # .joblib locales (ignorados); *_metrics.json versionados (baseline, raw_control, rol1...)
├── notebooks/                                   # Plantillas por rol (Fase 1: 01–04 | Fase 2: 05–08)
│   ├── 01_rol1_solicitudes_y_macro.ipynb        # Rol 1 — Limpieza, prev_app y macro (T03)
│   ├── 02_rol2_buro_externo.ipynb               # Rol 2 — Agregaciones bureau/balance (T04)
│   ├── 03_rol3_pagos_y_tarjetas.ipynb           # Rol 3 — Cuotas, POS y tarjetas (T05)
│   ├── 04_rol4_modelado_core.ipynb              # Rol 4 — Splits, Baseline y V1 (T02, T07, T08)
│   ├── 05_rol1_calibracion_y_costes.ipynb       # Rol 1 — Calibración y matriz en € (T09, T12)
│   ├── 06_rol2_shap_y_dice.ipynb                # Rol 2 — SHAP y contrafactuales DiCE (T13)
│   ├── 07_rol3_auditoria_fairness.ipynb         # Rol 3 — Auditoría Fairness EU AI Act (T14)
│   └── 08_rol4_tuning_y_evaluacion_final.ipynb  # Rol 4 — Tuning, hold-out y demo (T11, T15)
├── scripts/                            # Utilidades CLI puntuales (ingesta y conversión)
│   └── convert_csv_to_parquet.py       # Conversión única CSV -> Parquet (Polars)
├── src/                                # Módulos importables del pipeline
│   ├── baseline.py                     # Modelo Baseline CV sin leakage (LogReg y LightGBM) (T02 / ADR-003)
│   ├── contracts.py                    # Contrato de columnas y validadores de esquema
│   ├── merge_master.py                 # Ensamblaje del Tablón Maestro (307.511 filas)
│   ├── splits.py                       # Partición determinista Hold-out 20% + StratifiedKFold(5) (CV 5-fold)
│   ├── train.py                        # Entrenamiento LightGBM / XGBoost y .joblib
│   └── ...                             # Calibración, costes (€), XAI y fairness
├── tests/                              # Suite pytest (contratos, integridad, anti-leakage)
│   ├── test_baseline.py                # Anti-leakage de hold-out y atributos protegidos, comparativa ADR-003 del baseline
│   ├── test_contracts.py               # Validación de contratos por rol
│   ├── test_convert_csv_to_parquet.py  # Conversión streaming CSV -> Parquet y downcast Int32/Float32
│   ├── test_merge_master.py            # Validación del ensamblaje y downcast float32
│   ├── test_splits.py                  # Determinismo, no solapamiento y estratificación (ADR-001)
│   └── test_train.py                   # Anti-leakage, .joblib e inferencia (LGBM/XGB)
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## Puesta en marcha (Onboarding del equipo)

### 1. Clonar el repositorio y crear el entorno

Requisitos: **Python 3.14** (recomendado mediante `venv` o `conda create -n entorno_creditflow python=3.14`).

```bash
git clone [https://github.com/i52cacha/credit-flow.git](https://github.com/i52cacha/credit-flow.git)
cd credit-flow
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

> **Nota para macOS (Apple Silicon / Intel):** `lightgbm` requiere la librería del sistema OpenMP (`libomp.dylib`). Si al importarlo aparece un error de carga, instálala con uno de estos dos comandos (en Windows y Linux no es necesario):
> ```bash
> brew install libomp
> # Alternativa si usas Conda:
> # conda install -c conda-forge llvm-openmp -y
> ```

Comprueba que todas las librerías del entorno cargan correctamente:

```bash
python -c "import polars, pyarrow, pandas, numpy, sklearn, lightgbm, xgboost, scipy, joblib, shap, dice_ml, fairlearn, streamlit, plotly, matplotlib, seaborn, pytest; print('OK')"
```

> **Nota para ejecutar notebooks en local (JupyterLab / VS Code):** si vas a trabajar con los archivos de `notebooks/`, instala `ipykernel` con el entorno activado y registra el kernel una única vez:
> ```bash
> pip install ipykernel
> python -m ipykernel install --user --name=credit-flow --display-name="Python 3.14 (credit-flow)"
> ```
> Después selecciona **Python 3.14 (credit-flow)** como kernel en tu editor.

### 2. Preparar los datos en local

Los archivos de datos **no se suben a GitHub** (están en `.gitignore`). Cada integrante debe disponer de ellos en local siguiendo estos tres pasos:

1. **Descargar los archivos `.csv` en `data/raw/`** mediante una de estas opciones:
   * **Opción A (desde Kaggle):** Descarga el dataset de [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data).
   * **Opción B (desde Drive del equipo):** Descárgalos desde [la carpeta compartida](https://drive.google.com/drive/folders/190-qNoYHs_QwKGxDIRTfCYLtZM6sLzXm).

2. **Convertir los CSV a Parquet** (una única vez, desde la raíz del repositorio):

   ```bash
   python scripts/convert_csv_to_parquet.py
   ```

3. **Generar el índice fijo de particiones (ADR-001)** (determinista, `random_state=42`):

   ```bash
   python -m src.splits
   ```

---

## División de roles y contrato de datos (Fase 1)

Consulta el contrato técnico (especificaciones completas y ejemplos de exportación) en [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) y el registro de decisiones del equipo en [`docs/DECISIONS.md`](docs/DECISIONS.md).

Cada integrante trabaja en paralelo sobre sus tablas y exporta su entrega en `data/processed/` respetando las reglas definidas en `src/contracts.py`:

| Rol | Tablas origen | Fichero de salida | Prefijos obligatorios | Fase 2 (Sem. 3–5) |
| :--- | :--- | :--- | :--- | :--- |
| **Int. 1 — Solicitudes & Negocio** | `application_train`, `previous_application` | `features_rol1.parquet` | `APP_`, `PREV_` | Calibración (Brier) y matriz de costes (€) |
| **Int. 2 — Buró & Contrafactuales** | `bureau`, `bureau_balance` | `features_rol2.parquet` | `BUR_`, `BUR_BAL_` | Explicabilidad SHAP, DiCE y demo Streamlit |
| **Int. 3 — Interno & Ética** | `installments_payments`, `POS_CASH_balance`, `credit_card_balance` | `features_rol3.parquet` | `INS_`, `POS_`, `CC_` | Auditoría Fairness (EU AI Act) y visuales |
| **Int. 4 — Arquitectura & Core ML** | Ensamblaje `rol1 + rol2 + rol3` | `master_table.parquet` | Todos | Baseline, `pytest`, LightGBM/XGBoost y CI/CD |

### Invariantes obligatorios antes de entregar

1. **Clave primaria:** `SK_ID_CURR` presente, sin nulos y estrictamente único (1 fila por solicitud).
2. **Cardinalidad:** `features_rol1.parquet` y `master_table.parquet` deben tener exactamente **307.511 filas**. Solo `rol1` puede incluir `TARGET`.
3. **Nombres:** `UPPER_SNAKE_CASE` ASCII (`^[A-Z0-9_]+$`), sin duplicados y con el prefijo asignado al rol.
4. **Tipos y limpieza:** flotantes en `float32`, cero infinitos (`±inf → NaN`), sin columnas constantes y sin imputación global (los `NaN` se gestionan en pipeline por fold para evitar *data leakage*).
5. **Anti-leakage y centinelas:** filtros temporales estrictos (`DAYS_CREDIT <= 0`, `MONTHS_BALANCE <= 0`, `DAYS_INSTALMENT <= 0`) y sustitución de `DAYS_EMPLOYED == 365243` por `NaN` + flag `APP_DAYS_EMPLOYED_ANOM`.

---

## Resultados experimentales (CV 5-Fold OOF)

Métricas evaluadas exclusivamente sobre `split == "train"` (246.008 filas; Hold-out Test 20 % aislado conforme a ADR-001). Consulta el detalle por fold, deltas y cobertura de tests en [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

| Experimento | Dataset | Modelo | Variante (ADR-003) | OOF ROC-AUC | OOF PR-AUC | OOF Brier |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `T02` Baseline | `application_train` (120 vars) | `logreg` | `with_protected` | 0.74410 | 0.21850 | 0.06890 |
| `T02` Baseline | `application_train` (118 vars) | `logreg` | `without_protected` | 0.74208 | 0.21720 | 0.06898 |
| `T02` Baseline | `application_train` (120 vars) | `lgbm` | `with_protected` | 0.75575 | 0.23792 | 0.06805 |
| `T02` Baseline | `application_train` (118 vars) | `lgbm` | `without_protected` | 0.75251 | 0.23318 | 0.06827 |
| Control `raw_control` | `application_train` (120 vars) | `lgbm` | `with_protected` | 0.75821 | 0.24038 | 0.06793 |
| Control `raw_control` | `application_train` (118 vars) | `lgbm` | `without_protected` | 0.75404 | 0.23621 | 0.06815 |
| Benchmark `rol1` | `features_rol1` (141 vars) | `lgbm` | `with_protected` | **0.77065** | **0.25592** | **0.06716** |
| Benchmark `rol1` | `features_rol1` (138 vars) | `lgbm` | `without_protected` | **0.76698** | **0.25162** | **0.06738** |

---

## Tests, flujo de trabajo en Git y ejecución

### Ejecutar validación automática

```bash
pytest
```

### Flujo de ramas recomendado

1. **Parte siempre de `main` actualizado:**
   ```bash
   git checkout main
   git pull origin main
   ```

2. **Crea una rama propia para tu tarea** (en minúsculas, con guiones y sin tildes ni espacios):
   ```bash
   git checkout -b feature/<rol>-<actividad>
   ```
   *Ejemplo:* `git checkout -b feature/rol2-eda-analisis-nulos`

3. **Comprueba que los tests pasan antes de subir nada:**
   ```bash
   pytest
   ```

4. **Guarda y sube tus cambios:**
   ```bash
   git add .
   git commit -m "feat: descripción breve del cambio"
   git push -u origin feature/<rol>-<actividad>
   ```

5. **Abre un Pull Request** hacia `main` para revisión y *merge*. Una vez fusionado, borra la rama en GitHub y vuelve a empezar desde el paso 1 para la siguiente tarea.

> **Importante:** Nunca subas archivos `.csv`, `.zip`, `.parquet` ni modelos grandes a Git (el `.gitignore` debería bloquearlos; no fuerces su subida). Antes de hacer *commit* sobre un notebook en `notebooks/`, limpia las salidas pesadas (*Clear All Outputs*) si contiene tablas largas o gráficos embebidos para mantener limpios los *diffs* en las Pull Requests.

### Comandos principales del pipeline

```bash
# 1. Partición determinista Hold-out 20 % + StratifiedKFold(5) (ADR-001)
python -m src.splits

# 2. Baseline T02 sobre application_train crudo (LogReg y LightGBM, con/sin protegidas)
python -m src.baseline --model all --variant both

# 3. Ensamblaje del Tablón Maestro (cuando existan features_rol1/2/3.parquet)
python -m src.merge_master

# 4. Entrenamiento LightGBM / XGBoost (ejemplo sobre master_table.parquet en T08)
python -m src.train --input data/processed/master_table.parquet --tag v1 --model all --variant both --fit-final

# 5. Lanzar la aplicación Streamlit
streamlit run app/streamlit_app.py
```

---

## Hoja de ruta (8 semanas)

* **Semanas 1–2 (Fase 1):** Setup del repositorio, contratos de datos, Baseline (`StratifiedKFold(5)`) e ingeniería paralela de las 7 tablas.
* **Semana 3:** Ensamblaje del Tablón Maestro (`master_table.parquet`) y entrenamiento de LightGBM / XGBoost V1.
* **Semanas 4–5 (Fase 2 + Checkpoint Tutor):** Calibración de probabilidades, matriz de costes en €, SHAP + contrafactuales DiCE y auditoría Fairness (EU AI Act).
* **Semana 6 (Code Freeze):** Integración final en Streamlit Cloud, CI/CD al 100 % y cierre de repositorio `v1.0`.
* **Semanas 7–8:** Deck ejecutivo, ensayos cronometrados (6 min) y defensa final.

Consulta el desglose completo de tareas (`T01`–`T18`), cronograma y guion de defensa en [`docs/ROADMAP.md`](docs/ROADMAP.md). El seguimiento vivo semanal se mantiene en [`CreditFlow_Flujo_Trabajo_8_Semanas.xlsx`](https://docs.google.com/spreadsheets/d/1uHV2gd5vwQvPowa8gwSGxlXW-KH78DJS/edit?usp=drive_link&ouid=111029263677803246829&rtpof=true&sd=true) en Drive.
