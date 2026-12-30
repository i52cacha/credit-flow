# Contrato de Datos — CreditFlow

Este documento define las reglas obligatorias que deben cumplir las tablas intermedias generadas por cada integrante antes de ensamblar el Tablón Maestro (`data/processed/master_table.parquet`).

> **Fuente de verdad técnica:** Las reglas de la sección 2 marcadas como «verificadas automáticamente» están implementadas en [`src/contracts.py`](../src/contracts.py) y probadas en [`tests/test_contracts.py`](../tests/test_contracts.py); las «convenciones de dominio» (sección 3) se revisan en notebooks y Pull Requests. Ninguna entrega se considera válida hasta pasar `pytest` en verde.

---

## 1. Mapa de entradas y entregas por rol

Todos los scripts deben leer las tablas base desde `data/interim/*.parquet` (nunca desde `data/raw/`) y escribir su salida en `data/processed/`.

| Rol | Tablas de entrada (`data/interim/`) | Fichero de salida (`data/processed/`) | Prefijos permitidos | ¿Incluye `TARGET`? | Filas esperadas |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Rol 1** — Solicitudes & Negocio | `application_train.parquet`, `previous_application.parquet` | `features_rol1.parquet` | `APP_`, `PREV_` *(más columnas base de `application_train`)* | **Sí** (obligatorio) | Exactamente **307.511** |
| **Rol 2** — Buró & Contrafactuales | `bureau.parquet`, `bureau_balance.parquet` | `features_rol2.parquet` | `BUR_`, `BUR_BAL_` | **No** (prohibido) | ≤ 307.511 *(sin IDs huérfanos)* |
| **Rol 3** — Interno & Ética | `installments_payments.parquet`, `POS_CASH_balance.parquet`, `credit_card_balance.parquet` | `features_rol3.parquet` | `INS_`, `POS_`, `CC_` | **No** (prohibido) | ≤ 307.511 *(sin IDs huérfanos)* |
| **Rol 4** — Arquitectura & Core ML | `features_rol1/2/3.parquet` | `master_table.parquet` | Todos | **Sí** | Exactamente **307.511** |

*El ensamblaje en `src/merge_master.py` realiza `LEFT JOIN` tomando `features_rol1.parquet` como tabla izquierda. Por eso `rol2` y `rol3` pueden tener menos de 307.511 filas (clientes sin historial en buró o sin tarjetas/cuotas previas), pero nunca IDs que no existan en `rol1`.*

---

## 2. Reglas verificadas automáticamente (`src/contracts.py`)

### 2.1 Clave primaria (`SK_ID_CURR`)
* Presente en todas las entregas.
* Tipo entero (`int32` recomendado), **cero nulos** y **estrictamente única** (granularidad: 1 fila = 1 solicitud).
* En `rol2` y `rol3`, todos los `SK_ID_CURR` deben existir en `features_rol1.parquet` (cero IDs huérfanos). Esta comprobación es condicional: solo se ejecuta si se pasa `valid_ids` a `validate_role_dataframe()`; sin él se emite un `UserWarning` y no se detectan huérfanos.

### 2.2 Variable objetivo (`TARGET`)
* **Exclusiva de `features_rol1.parquet`** (y del `master_table.parquet` resultante).
* Prohibido incluir `TARGET` en `features_rol2.parquet` o `features_rol3.parquet` para evitar colisiones en el merge y fugas accidentales.
* Valores binarios `{0, 1}` en tipo `int8`, sin nulos.

### 2.3 Nomenclatura de columnas
* Formato estricto **`UPPER_SNAKE_CASE` ASCII**: debe cumplir `re.fullmatch(r"[A-Z][A-Z0-9_]*", nombre)` (empieza por letra; rechaza `\n`, `123` o `___`) y ser de tipo `str`.
  * Sin espacios, tildes, `Ñ`, símbolos (`€`, `%`, `/`, `-`, `.`) ni minúsculas.
  * Ejemplo válido: `BUR_AMT_CREDIT_SUM_MEAN`.
  * Ejemplo inválido: `bur_crédito_mean`, `BUR-SUM`, `AMT CREDIT`.
* Sin nombres de columnas duplicados.
* **Prefijo obligatorio por tabla origen:**
  * `APP_` para variables derivadas de `application_train`.
  * `PREV_` para agregaciones de `previous_application`.
  * `BUR_` para agregaciones de `bureau`.
  * `BUR_BAL_` para agregaciones de `bureau_balance`.
  * `INS_` para agregaciones de `installments_payments`.
  * `POS_` para agregaciones de `POS_CASH_balance`.
  * `CC_` para agregaciones de `credit_card_balance`.

### 2.4 Tipos de datos y memoria
* **Prohibido `float64`:** todas las columnas flotantes deben convertirse a **`float32`** antes de exportar.
* Enteros compactos (`int8`, `int16`, `int32`) siempre que el rango lo permita; flags binarios en `int8` (`0`/`1`).
* Categóricas en `string`/`category` limpias (si se conservan en `rol1`); en `rol2` y `rol3` priorizar agregaciones numéricas (conteos, proporciones, máximos, medias).

> **Nota sobre `data/interim/*.parquet`:** `scripts/convert_csv_to_parquet.py` ya aplica *downcast* automático (`Int64 → Int32` y `Float64 → Float32`) en la ingesta inicial. Sin embargo, operaciones posteriores como agregaciones (`mean`, `sum`, ratios) o `LEFT JOIN` con nulos pueden volver a promocionar columnas a `float64`/`int64`, por lo que siempre debe aplicarse el *downcast* antes de exportar `features_rolX.parquet`.

### 2.5 Limpieza numérica
* **Cero valores infinitos:** cualquier `+inf` o `-inf` (habitual al dividir por cero en ratios) debe reemplazarse por `NaN`/`null`.
* **Cero columnas constantes:** no exportar columnas con un único valor único (varianza cero) o 100 % nulas.

### 2.6 Dtypes admitidos y rechazados

`validate_role_dataframe` acepta: enteros, booleanos (NumPy y nullable `boolean`), `float32` (NumPy, `Float32` o Arrow `float32`), `string`/`StringDtype`/Arrow string, `object` solo con strings (o vacío) y `Categorical` con categorías `str`.
Rechaza: `float64` (NumPy, `Float64` o Arrow), cualquier flotante con `±inf`, `object` con tipos mixtos/listas/decimales/booleanos con nulos, fechas y `Categorical` con categorías no `str`.

> **Polars 2.2.0 → `pd.read_parquet()` (pandas 3.1.2):** el dtype que valida el contrato es el que llega a pandas, no el de Polars.
> * `pl.Int32` con nulos llega como `float64` → rechazado.
> * `pl.Boolean` con nulos llega como `object` (`infer=boolean`) → rechazado.
> * `pl.Decimal` y `pl.Null` llegan como `object` → rechazados.
> * `pl.Enum`/`pl.Categorical` de strings llegan como `CategoricalDtype` (`categories_dtype=str`) → admitidos.
>
> Por tanto, en Polars castea los enteros/booleanos con nulos a `pl.Float32`, o elimina los nulos (p. ej. `pl.Int8`), antes de guardar el Parquet.

---

## 3. Convenciones de dominio (a cumplir en notebooks y PRs)

Estas reglas son, en general, convenciones de dominio que **no** se verifican automáticamente y se revisan en notebooks y Pull Requests. Excepciones **verificadas automáticamente en `src/contracts.py`**: el saneamiento del centinela `365243` (punto 3) y la presencia de `CODE_GENDER`/`DAYS_BIRTH` en `rol1` (punto 5).
1. **Sin imputación global:** No rellenar `NaN`/`null` con medias, medianas ni modas calculadas sobre todo el dataset antes del split. Los nulos se conservan tal cual (LightGBM/XGBoost los gestionan de forma nativa y los modelos lineales imputan dentro de cada fold en `Pipeline`).
2. **Sin Target Encoding ni escalado global:** Cualquier transformación supervisada o dependiente de distribución se calcula exclusivamente dentro del bucle de validación cruzada (`StratifiedKFold(5)`).
3. **Centinela `365243` en fechas relativas (Rol 1)** *(verificado automáticamente en `src/contracts.py`)*:
   * En `application_train`, `DAYS_EMPLOYED == 365243` (~1.000 años en el futuro) es un valor centinela para pensionistas/desempleados. Debe sustituirse por `NaN` y crear el indicador binario `APP_DAYS_EMPLOYED_ANOM` (`int8`).
   * En `previous_application`, sustituir igualmente `365243` por `NaN` en las columnas `DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`, `DAYS_LAST_DUE` y `DAYS_TERMINATION`.
4. **Filtros temporales causales:** Antes de agregar historiales, descartar registros inconsistentes posteriores a la solicitud actual:
   * `bureau`: `DAYS_CREDIT <= 0`
   * `bureau_balance`: `MONTHS_BALANCE <= 0`
   * `installments_payments`: `DAYS_INSTALMENT <= 0`
   * `POS_CASH_balance` y `credit_card_balance`: `MONTHS_BALANCE <= 0`
5. **Atributos sensibles (metadatos para auditoría EU AI Act)** *(presencia de `CODE_GENDER`/`DAYS_BIRTH` en `rol1` verificada automáticamente en `src/contracts.py`; la política de exclusión es convención de dominio)*:
   * Columnas como `CODE_GENDER` y `DAYS_BIRTH` (`REQUIRED_AUDIT_COLS_ROL1` en `src/contracts.py`) deben conservarse siempre en `features_rol1.parquet` para no perder los metadatos necesarios en la auditoría *Fairness* de **Rol 3 (`T14`)**.
   * La política sobre qué atributos sensibles o posibles *proxies* excluir o mitigar durante el entrenamiento queda pendiente del cierre de **ADR-003** junto al equipo y **Rol 3 (`T14`)** (el pipeline de modelado soporta su exclusión configurable sin alterar los Parquet de Fase 1).

---

## 4. Formato de exportación recomendado

Guardar siempre en **Parquet con compresión `zstd`** (nivel 3) y nunca subir los ficheros resultantes a Git (`data/processed/` está en `.gitignore`).

### Ejemplo en Polars (recomendado)

```python
import polars as pl

# Downcast automático de Float64 -> Float32 y reemplazo de ±inf -> null
df = df.with_columns(
    pl.col(pl.Float64).cast(pl.Float32)
).with_columns(
    pl.when(pl.col(pl.Float32).is_infinite())
    .then(None)
    .otherwise(pl.col(pl.Float32))
    .name.keep()
)

df.write_parquet(
    "data/processed/features_rol2.parquet",
    compression="zstd",
    compression_level=3,
)
```

### Ejemplo en Pandas

```python
import numpy as np
import pandas as pd

# include=["floating"] cubre tanto float64/float32 NumPy como Float64/Float32 nullables
float_cols = df.select_dtypes(include=["floating"]).columns
for col in float_cols:
    arr = df[col].to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
    arr[np.isinf(arr)] = np.nan
    df[col] = arr

df.to_parquet(
    "data/processed/features_rol2.parquet",
    index=False,
    compression="zstd",
    compression_level=3,
)
```

---

## 5. Validación obligatoria antes de entregar

Antes de compartir tu Parquet con el equipo o abrir una Pull Request con tu script de ingeniería de variables:

1. **Validación rápida desde Python:**
   ```python
   import pandas as pd
   from src.contracts import PRIMARY_KEY, validate_role_dataframe

   valid_ids = pd.read_parquet("data/processed/features_rol1.parquet", columns=[PRIMARY_KEY])[PRIMARY_KEY]
   df = pd.read_parquet("data/processed/features_rol2.parquet")
   errors = validate_role_dataframe(df, role="rol2", valid_ids=valid_ids)
   assert not errors, errors
   ```
   Sin `valid_ids`, `rol2`/`rol3` emiten un `UserWarning` y no se detectan IDs huérfanos.

2. **Validación completa con `pytest`:**
   ```bash
   pytest
   ```
   El test de integración correspondiente (`test_real_role_parquet_matches_contract[rolX]`) pasará automáticamente de `SKIPPED` a `PASSED` en cuanto el archivo exista en `data/processed/`.

---

## 6. Modificaciones al contrato

Si durante el desarrollo se necesita añadir un prefijo nuevo, cambiar un tipo permitido o incorporar una regla de negocio:

1. Abrir una rama y proponer el cambio en **tres archivos a la vez**: `src/contracts.py`, `tests/test_contracts.py` y `docs/DATA_CONTRACT.md`.
2. Avisar al equipo en la Pull Request antes de hacer *merge* a `main`.
