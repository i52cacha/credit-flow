# Hoja de Ruta, Dependencias y Guion de Defensa — CreditFlow

Planificación maestra de **8 semanas** (*working backwards*) organizada en dos fases paralelas con un **Checkpoint con Tutor** en Semana 4–5, **Code Freeze** en Semana 6 y **Defensa Final de 6 minutos** en Semana 8.

> **Seguimiento vivo:** Este documento congela la estructura de tareas (`T01`–`T18`), dependencias, hitos y guion de defensa. El estado semanal actualizado (*Pendiente / En curso / Completada*) y los posibles bloqueos se gestionan en [`CreditFlow_Flujo_Trabajo_8_Semanas.xlsx`](https://docs.google.com/spreadsheets/d/1uHV2gd5vwQvPowa8gwSGxlXW-KH78DJS/edit?usp=drive_link&ouid=111029263677803246829&rtpof=true&sd=true) en la carpeta compartida de Drive del equipo.

---

## 1. Plan de tareas, dependencias y criterios de aceptación (`T01`–`T18`)

| ID | Semana | Fase | Responsable | Tarea / Entregable clave | Depende de | Desbloquea a | Criterio de aceptación |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **T01** | Sem. 1 | Fase 1: Ingeniería | Equipo completo | Setup repositorio GitHub (`src/`, `tests/`, `app/`), entorno Python y contratos de columnas | Ninguna (Arranque) | T02, T03, T04, T05 | Repo creado y convenciones de prefijos cerradas |
| **T02** | Sem. 1 | Fase 1: Ingeniería | Integrante 4 (Core) | Construcción modelo Baseline (tabla principal cruda) + pipeline `StratifiedKFold(5)` | T01 | T06 | Baseline funcional con AUC/Brier base sin leakage |
| **T03** | Sem. 1–2 | Fase 1: Ingeniería | Integrante 1 (Negocio) | Limpieza `application_train` (centinela `365243`), agregación `previous_application` (1,67M), ratios base y cruce macroeconómico | T01 | T07 | 307.511 filas limpias y variables `APP_`/`PREV_` mapeadas |
| **T04** | Sem. 1–2 | Fase 1: Ingeniería | Integrante 2 (Buró) | Agregaciones `bureau` + `bureau_balance` (27,3M filas) con filtro `DAYS_CREDIT <= 0` | T01 | T07 | 1 fila por `SK_ID_CURR` con prefijos `BUR_` / `BUR_BAL_` sin leakage |
| **T05** | Sem. 1–2 | Fase 1: Ingeniería | Integrante 3 (Interno) | Consolidación cuotas (13,6M), `POS_CASH` (10M) y tarjetas (3,8M) en `float32` | T01 | T07 | 1 fila por `SK_ID_CURR` sin infinitos (`inf -> NaN`) |
| **T06** | Sem. 2 | Fase 1: Ingeniería | Integrante 4 (Core) | Tests automáticos de contratos de datos (`pytest`) y pipeline CI en GitHub Actions | T02 | T07 | `pytest` pasa 100 % en validación de llaves, contratos y filas |
| **T07** | Sem. 3 | Hito Sincronización | Int. 1, 2 y 3 → Int. 4 | **ENTREGA FASE 1:** Exportación de `features_rol1/2/3.parquet` y ensamblaje Tablón Maestro | T03, T04, T05, T06 | T08 | Tablón maestro unido con 307.511 filas exactas |
| **T08** | Sem. 3 | Fase 2: Modelado | Integrante 4 (Core) | Entrenamiento LightGBM / XGBoost V1 sobre Tablón Maestro y exportación predicciones OOF | T07 | T09, T10 | Modelo V1 supera al Baseline en ROC-AUC y PR-AUC |
| **T09** | Sem. 4 | Fase 2: Negocio | Integrante 1 (Negocio) | Calibración preliminar de probabilidades y matriz de costes asimétricos (€) V1 | T08 | T10 | Curva de ahorro neto en € lista para tutor |
| **T10** | Sem. 4–5 | **CHECKPOINT TUTOR** | Equipo completo | **REVISIÓN INTERMEDIA CON TUTOR:** Validación metodología, métricas V1 y enfoque XAI/DiCE | T08, T09 | T11 | Feedback del tutor documentado y aprobado |
| **T11** | Sem. 5 | Fase 2: Modelado | Integrante 4 (Core) | Ajuste post-tutor, tuning de hiperparámetros y exportación modelo definitivo (`.joblib`) | T10 | T12, T13, T14 | Modelo final congelado y serializado sin errores |
| **T12** | Sem. 5 | Fase 2: Negocio | Integrante 1 (Negocio) | Calibración final (*Brier Score*) y optimización definitiva del umbral financiero en euros | T11 | T15 | Resultados económicos auditados en tabla final |
| **T13** | Sem. 5 | Fase 2: XAI / Ética | Integrante 2 (Buró) | Implementación SHAP local/global y motor contrafactual DiCE (restricción edad/género) | T11 | T15 | DiCE genera 2–3 caminos accionables en `<5 seg` |
| **T14** | Sem. 5 | Fase 2: XAI / Ética | Integrante 3 (Interno) | Auditoría *Fairness* (género/edad — EU AI Act) y consolidación de gráficas ejecutivas | T11 | T15 | Certificación de equidad y gráficos exportados |
| **T15** | Sem. 6 | Congelación Técnica | Equipo completo | **CODE FREEZE:** Integración App Streamlit (4 pestañas), `pytest` 100 % en CI y README final | T12, T13, T14 | T16, T17 | App desplegada en Streamlit Cloud y repo `v1.0` cerrado |
| **T16** | Sem. 7 | Presentación Final | Equipo completo | Diseño deck ejecutivo (máx. 6–7 slides) y narrativa de negocio/ética para 6 minutos *(coordinación: Int. 1 & 3 lideran)* | T15 | T18 | Slides cerradas con tiempos asignados (90s/persona) |
| **T17** | Sem. 7 | Presentación Final | Equipo completo | Preparación demo en vivo (caso precargado DiCE + Plan B vídeo) y anexos técnicos *(coordinación: Int. 2 & 4 lideran)* | T15 | T18 | Demo probada sin latencia ni fallos de red |
| **T18** | Sem. 8 | **DEFENSA FINAL** | Equipo completo | Ensayos cronometrados (5:45 min) + Defensa ante Tribunal MIOTI y ronda Q&A | T16, T17 | Cierre TFM | Presentación ejecutada en `<= 6:00 min` |

---

## 2. Cronograma visual (8 semanas) y esfuerzo estimado

Carga total estimada del equipo (con apoyo de IA): **127 h** (~31,8 h de media por integrante).

| ID | Bloque / Actividad | Responsable | Horas est. | S1 | S2 | S3 | S4 *(Tutor)* | S5 *(Tutor)* | S6 *(Freeze)* | S7 *(Slides)* | S8 *(Defensa)* |
| :--- | :--- | :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **T01** | Setup Repo, Contratos y Auditoría Datos | Equipo completo | 4 h | `F1` | | | | | | | |
| **T02** | Baseline + `StratifiedKFold` + Tests `pytest` | Int. 4 (Core) | 10 h | `F1` | `F1` | | | | | | |
| **T03** | Limpieza Principal + `prev_app` (1,67M) + Macro | Int. 1 (Negocio) | 12 h | `F1` | `F1` | | | | | | |
| **T04** | Agregación Buró Externo (27,3M filas) | Int. 2 (Buró) | 14 h | `F1` | `F1` | | | | | | |
| **T05** | Consolidación Pagos, POS y Tarjetas (27,4M) | Int. 3 (Interno) | 14 h | `F1` | `F1` | | | | | | |
| **T07** | Ensamblaje Tablón Maestro (`.parquet`) | Int. 4 (Core) | 4 h | | | `F1` | | | | | |
| **T08** | Entrenamiento LightGBM / XGBoost V1 | Int. 4 (Core) | 8 h | | | `F2` | | | | | |
| **T09** | Calibración V1 + Matriz Costes Euros (€) | Int. 1 (Negocio) | 6 h | | | | `F2` | | | | |
| **T10** | **HITO CHECKPOINT CON TUTOR (Sem. 4 o 5)** | Equipo completo | 3 h | | | | `TUTOR` | `TUTOR` | | | |
| **T11** | Ajuste Post-Tutor y Modelo Final (`.joblib`) | Int. 4 (Core) | 6 h | | | | | `F2` | | | |
| **T12** | Calibración Final + Optimización Umbral (€) | Int. 1 (Negocio) | 6 h | | | | | `F2` | | | |
| **T13** | Explicabilidad SHAP + Simulador DiCE | Int. 2 (Buró) | 10 h | | | | | `F2` | | | |
| **T14** | Auditoría Fairness (EU AI Act) + Gráficos | Int. 3 (Interno) | 8 h | | | | | `F2` | | | |
| **T15** | **CODE FREEZE:** App Streamlit + CI/CD Final | Equipo completo | 8 h | | | | | | `FIN` | | |
| **T16/T17** | Deck Ejecutivo 6 Min + Demo en Vivo DiCE (bloque conjunto `T16`+`T17`) | Equipo completo | 8 h | | | | | | | `FIN` | |
| **T18** | Ensayos Cronometrados y Defensa Tribunal | Equipo completo | 6 h | | | | | | | | `FIN` |
| **TOTAL** | **Carga total estimada del equipo** | **4 integrantes** | **127 h** | *5* | *4* | *2* | *2* | *5* | *1* | *1* | *1* |

*Leyenda:* `F1` = Fase 1 (Ingeniería de datos) · `F2` = Fase 2 (Modelado, Negocio y XAI/Ética) · `TUTOR` = Checkpoint intermedio · `FIN` = Congelación, presentación y defensa. *(En el Gantt, `T06` se integra en `T02` y `T17` en `T16`; las 8 h de la fila `T16/T17` corresponden al bloque conjunto de ambas tareas).*

---

## 3. Matriz de responsabilidades y guion de defensa (6 minutos)

| Integrante | Fase 1 (Sem. 1–2): Datos | Fase 2 (Sem. 3–5): Modelo & Negocio | Stack / Habilidades clave | Horas est.* | Turno defensa | Foco en presentación (90 seg) |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Int. 1 — Solicitudes & Negocio** | Limpia `application_train` (centinela `365243`), agrega `previous_application` (1,67M filas) y cruza datos macro sectoriales. | Calibración de probabilidades (*Brier Score*) y optimización financiera del umbral en euros (€). | `pandas`/Polars (`groupby`), `CalibratedClassifierCV` y modelado financiero. | 31,3 h | **0:00 – 1:30** | Problema asimétrico (impago vs. rechazo), escala >61M registros y curva de ahorro en euros (€) (`T12`). |
| **Int. 4 — Arquitectura & Core ML** | Modelo Baseline Semana 1, `StratifiedKFold(5)` y suite de tests de contratos (`pytest`). | Ensamblaje Tablón Maestro (`.parquet`), entrenamiento final LightGBM / XGBoost y CI/CD. | `scikit-learn`, LightGBM/XGBoost, arquitectura modular (`src/`, `pytest`) y Git. | 35,3 h | **1:30 – 3:00** | Arquitectura anti-leakage y salto de rendimiento Baseline vs. Modelo Maestro. |
| **Int. 3 — Pagos, Tarjetas & Ética** | Consolida cuotas (13,6M), `POS_CASH` (10M) y `credit_card_balance` (3,8M) controlando infinitos/`NaN`. | Auditoría ética *Fairness* (género/edad — EU AI Act) y consolidación de gráficas ejecutivas. | `pandas`/Polars (múltiples tablas, memoria), estadística, ética IA y visualización. | 29,3 h | **3:00 – 4:30** | Auditoría Fairness (`T14`): certificación regulatoria de equidad (EU AI Act) y gráficas ejecutivas. |
| **Int. 2 — Buró & Contrafactuales** | Resume `bureau.csv` y `bureau_balance.csv` (27,3M filas) con filtro `DAYS_CREDIT <= 0` sin leakage. | Explicabilidad SHAP local/global y simulador contrafactual DiCE + interfaz Streamlit. | `pandas`/Polars (`float32`, `groupby` multinivel), `shap`, `dice-ml` y Streamlit. | 31,3 h | **4:30 – 6:00** | Demo en vivo en Streamlit: caso rechazado → SHAP → 2 caminos DiCE para aprobación. |

*\*Las horas por integrante incluyen el prorrateo equitativo de las 29 h de tareas de equipo completo (`T01` 4 h + `T10` 3 h + `T15` 8 h + bloque `T16`/`T17` 8 h + `T18` 6 h = 29 h; 7,25 h/persona), redondeadas a un decimal.*
