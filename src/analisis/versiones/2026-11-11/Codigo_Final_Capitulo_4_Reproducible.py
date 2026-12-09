# -*- coding: utf-8 -*-
# Código final del Capítulo 4 — ejecución completa
# Todas las fuentes Excel deben estar en esta misma carpeta.
# Ejecutar: python Codigo_Final_Capitulo_4_Reproducible.py
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
import matplotlib
matplotlib.use('Agg')  # Guarda las figuras sin abrir ventanas bloqueantes


# %% [markdown]
# # Capítulo 4 — Código final reproducible (2024–2025)
# 
# **Tesis:** Indicadores financieros asociados a un ROE superior al 10 % en la banca panameña.
# 
# Este notebook reproduce las **12 tablas y 20 gráficas numeradas (1–19 y 7A)** del capítulo 4, más tablas de validación complementarias. Utiliza **2024 para estimación** y **2025 como evaluación temporal**. Incluye tres especificaciones MLE (M1, M2 y M3), diagnóstico de multicolinealidad, LASSO con validación cruzada, estabilidad bootstrap, métricas, calibración y comparación entre M1, M2 y LASSO.
# 
# **Para ejecutarlo:** abre este archivo desde la carpeta que contiene los seis Excel y selecciona **Ejecutar todo / Run All**. Los resultados se guardarán en `resultados_capitulo_4/tablas/` y `resultados_capitulo_4/figuras/`.
# 
# Dependencias: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `statsmodels`, `openpyxl`, `IPython` (ver `requirements.txt`). Mantén los seis Excel originales sin alterar.
# 
# **Precisión metodológica:** La «Liquidez Inmediata» del código corresponde a la *proporción de activos no crediticios*; «Estabilidad de Depósitos» corresponde a los depósitos de particulares sobre activos. Son los nombres usados en los modelos previos y no implican, por sí solos, liquidez regulatoria ni estabilidad histórica.

# %%
# [C01] Configuración general, rutas, parámetros y utilidades de exportación
import os, re, json, textwrap, warnings, difflib, platform, unicodedata, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats, optimize, special
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from sklearn.exceptions import ConvergenceWarning

try:
    display
except NameError:  # ejecución fuera de Jupyter
    def display(obj):
        print(obj.to_string() if hasattr(obj, "to_string") else obj)

# ---------- Rutas ----------
RUTA_ORIGINAL = Path.cwd()
DATA_DIR = Path(os.environ.get("TESIS_DATA_DIR", str(Path.cwd())))
ARCHIVOS = {
    2024: {"estadisticas": "estadisticas diciembre 2024.xlsx",
           "prestamos": "prestamos diciembre 2024.xlsx",
           "balance": "balance de situacion Diciembre 2024.xlsx"},
    2025: {"estadisticas": "estadisticas diciembre 2025.xlsx",
           "prestamos": "prestamos diciembre 2025.xlsx",
           "balance": "balance de situacion Diciembre 2025.xlsx"},
}
OUT = Path(os.environ.get("TESIS_OUT_DIR", str(Path.cwd() / "resultados_capitulo_4")))
TAB, FIG = OUT / "tablas", OUT / "figuras"
for d in (TAB, FIG):
    d.mkdir(parents=True, exist_ok=True)

# ---------- Parámetros metodológicos (fijados antes de mirar 2025) ----------
ANIO_TRAIN, ANIO_TEST = 2024, 2025
UMBRAL_ROE = 10.0              # ROE expresado en %
CRITERIO_EXITO = ">"           # ROE_COD = 1 si ROE > 10 % (decisión de los autores)
UMBRAL_CLASIFICACION = 0.5     # umbral de probabilidad; no se optimiza con 2025
N_BANCOS_ESPERADOS = {2024: 31, 2025: 32}   # anteproyecto, sección 3.5.1
SEMILLA = 2024

ADVERTENCIAS = []   # se imprimen al final (C17)
def advertir(msg):
    ADVERTENCIAS.append(msg)
    print("ADVERTENCIA:", msg)

# ---------- Estilo de figuras ----------
COLOR = {"exito": "#338b85", "no_exito": "#eb6834", "MLE": "#6250d6", "LASSO": "#1baf7a",
         "post": "#eda100", "ref": "#8c8c8c", "texto": "#2b2b2b"}
sns.set_theme(style="whitegrid", context="paper")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": "#e6e6e6", "axes.edgecolor": "#9a9a9a", "legend.frameon": False})

# ---------- Registro de tablas, figuras y resultados clave ----------
REGISTRO, TABLAS, RESULTADOS = [], {}, {}

def guardar_tabla(df, id_, titulo, celda, pregunta, nota="", indice=False):
    archivo = TAB / f"{id_}.csv"
    df.to_csv(archivo, index=indice, encoding="utf-8-sig")
    TABLAS[id_] = (df, indice)
    REGISTRO.append({"id": id_, "tipo": "Tabla", "titulo": titulo, "celda": celda,
                     "archivo": str(archivo), "pregunta": pregunta, "nota": nota})
    print(f"\n[{id_}] {titulo}")
    display(df)

def guardar_figura(fig, id_, titulo, celda, pregunta, nota=""):
    archivo = FIG / f"{id_}.png"
    fig.savefig(archivo, bbox_inches="tight", facecolor="white")
    REGISTRO.append({"id": id_, "tipo": "Figura", "titulo": titulo, "celda": celda,
                     "archivo": str(archivo), "pregunta": pregunta, "nota": nota})
    print(f"[{id_}] {titulo} -> {archivo}")
    plt.show()
    plt.close(fig)

def clave(nombre, valor, celda, descripcion):
    """Resultado cuantitativo citado en el capítulo, con la celda que lo produce."""
    if isinstance(valor, (np.floating, np.integer)):
        valor = valor.item()
    RESULTADOS[nombre] = {"valor": valor, "celda": celda, "descripcion": descripcion}

# ---------- LASSO: especificación de los autores ----------
C_LASSO = 0.5                  # C = 1/λ fijo (especificación de los autores)
SK_VER = tuple(int(x) for x in re.findall(r"\d+", sklearn.__version__)[:2])
def crear_logit_l1(C=C_LASSO):
    """LogisticRegression L1 con solver liblinear, compatible con scikit-learn < 1.8 y ≥ 1.8."""
    kw = dict(C=C, solver="liblinear", random_state=42, max_iter=1000)
    if SK_VER >= (1, 8):
        kw["l1_ratio"] = 1.0       # equivalente a penalty="l1" (penalty está obsoleto desde 1.8)
    else:
        kw["penalty"] = "l1"
    return LogisticRegression(**kw)

print("Python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__,
      "| scikit-learn", sklearn.__version__, "| scipy", __import__("scipy").__version__)
print("Datos:", DATA_DIR.resolve(), "| Resultados:", OUT.resolve())


# %% [markdown]
# ## 4.1 y 4.2 — Integración, descripción y distribución de indicadores
# 
# Se leen los seis archivos oficiales y se construyen las 23 variables. La respuesta vale 1 exclusivamente cuando **ROE > 10 %**. La regla, al igual que las transformaciones, se conserva sin recurrir a 2025 para el entrenamiento.

# %%
# [C02] Carga de los archivos de la SBP y validación de columnas requeridas
COLS_REQ = {
    "estadisticas": ["Banco", "INDICE DE ADECUACION DE CAPITAL", "TOTAL DE ACTIVOS", "TOTAL DE PRESTAMOS SALDO",
                     "DEPOSITOS DE PARTICULARES", "DEPOSITOS DE BANCOS", "DEPOSITOS DE OFICIALES", "LOCALES",
                     "EXTRANJEROS", "DUDOSO", "IRRECUPERABLE",
                     "PROVISIONES PARA PRESTAMOS / PRESTAMOS TOTALES (%)", "PATRIMONIO TOTAL"],
    "balance": ["Banco", "Gastos Administrativos", "Ingresos de Operaciones", "Ingreso Neto de Intereses"],
    "prestamos": ["bancos", "comercio", "hipotecario", "consumo", "industria", "construccion", "agro",
                  "cartera_total_local"],
}

def leer_archivo(anio, tipo):
    ruta = DATA_DIR / ARCHIVOS[anio][tipo]
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontró {ruta}. Coloque los seis archivos Excel de la SBP en {DATA_DIR.resolve()} "
            "o defina la variable de entorno TESIS_DATA_DIR.")
    df = pd.read_excel(ruta)
    df.columns = [str(c).strip() for c in df.columns]
    if df.columns.duplicated().any():
        raise ValueError(f"{ruta.name}: columnas duplicadas {df.columns[df.columns.duplicated()].tolist()}")
    presentes = {c.upper() for c in df.columns}
    faltan = [c for c in COLS_REQ[tipo] if c.upper() not in presentes]
    if faltan:
        raise KeyError(f"{ruta.name}: faltan columnas requeridas {faltan}")
    print(f"{anio} | {tipo:12s} | {df.shape[0]:3d} filas x {df.shape[1]:3d} columnas | {ruta.name}")
    return df

ARCHIVOS_INDI = {2024: "df_indi2024.xlsx", 2025: "df_indi2025.xlsx"}
hay_crudos = all((DATA_DIR / f).exists() for a in ARCHIVOS for f in ARCHIVOS[a].values())
hay_indi = all((DATA_DIR / f).exists() for f in ARCHIVOS_INDI.values())
MODO_ENTRADA = "crudos" if hay_crudos else ("indicadores" if hay_indi else None)
if MODO_ENTRADA is None:
    raise FileNotFoundError(f"En {DATA_DIR.resolve()} no están los seis archivos de la SBP ni df_indi2024/2025.xlsx")
print("Modo de entrada:", MODO_ENTRADA)
CRUDOS = {a: {t: leer_archivo(a, t) for t in ARCHIVOS[a]} for a in ARCHIVOS} if MODO_ENTRADA == "crudos" else None


# %%
# [C03] Integración de las tres fuentes por año (misma lógica para 2024 y 2025)
SECTORES = {"comercio": 0.21, "hipotecario": 0.30, "consumo": 0.23,
            "industria": 0.06, "construccion": 0.07, "agro": 0.03}   # umbrales del código original
TOP_N_SECTOR = 10
ALIAS_PRESTAMOS = {"banco latinoamericano de comercio exterior, s.a.":
                   "banco latinoamericano de comercio exterior, s.a. (bladex)"}

def clave_banco(nombre):
    """Igual que el SQL original: LOWER(TRIM(nombre)), más normalización Unicode."""
    return unicodedata.normalize("NFKC", str(nombre)).strip().lower()

def col_ci(df, nombre):
    """Busca una columna sin distinguir mayúsculas (como DuckDB en el código original)."""
    m = [c for c in df.columns if c.upper() == nombre.upper()]
    return m[0] if m else None

def construir_base(anio):
    est = CRUDOS[anio]["estadisticas"].copy()
    bal = CRUDOS[anio]["balance"].copy()
    pre = CRUDOS[anio]["prestamos"].copy()
    est = est.rename(columns={col_ci(est, "Banco"): "Banco"})
    bal = bal.rename(columns={col_ci(bal, "Banco"): "Banco"})
    pre = pre.rename(columns={col_ci(pre, "bancos"): "bancos"})
    for df, nombre, key in ((est, "estadísticas", "Banco"), (bal, "balance", "Banco"), (pre, "préstamos", "bancos")):
        dup = df[key].map(clave_banco).duplicated(keep=False)
        if dup.any():
            raise ValueError(f"{anio} {nombre}: bancos duplicados {df.loc[dup, key].tolist()}")

    iac = col_ci(est, "INDICE DE ADECUACION DE CAPITAL")
    est[iac] = pd.to_numeric(est[iac], errors="coerce")
    n_total = len(est)
    est = est[est[iac] > 0].copy()           # criterio original: bancos con IAC reportado (> 0)
    print(f"{anio}: {n_total} entidades en estadísticas; {len(est)} con IAC > 0")

    # Balance: emparejamiento exacto por nombre, como en el SQL original (LEFT JOIN a.Banco = b.Banco)
    base = est.merge(bal.add_prefix("BAL__"), left_on="Banco", right_on="BAL__Banco", how="left", validate="1:1")
    sin_bal = base.loc[base["BAL__Banco"].isna(), "Banco"].tolist()

    # Préstamos: posiciones (RANK) sobre todo el archivo y emparejamiento LOWER(TRIM()) + alias Bladex
    for s in SECTORES:
        pre[s] = pd.to_numeric(pre[s], errors="coerce")
        pre[f"rank_{s}"] = pre[s].rank(method="min", ascending=False)
    pre["cartera_total_local"] = pd.to_numeric(pre["cartera_total_local"], errors="coerce")
    pre["clave"] = pre["bancos"].map(clave_banco).replace(ALIAS_PRESTAMOS)
    base["clave"] = base["Banco"].map(clave_banco)
    base = base.merge(pre.add_prefix("PRE__"), left_on="clave", right_on="PRE__clave", how="left", validate="1:1")
    sin_pre = base.loc[base["PRE__bancos"].isna(), "Banco"].tolist()

    claves_pre = pre["clave"].tolist()
    for b in sin_pre:
        sug = difflib.get_close_matches(clave_banco(b), claves_pre, n=1, cutoff=0.8)
        advertir(f"{anio}: '{b}' no se emparejó con el archivo de préstamos y queda EXCLUIDO "
                 f"(criterio original). Coincidencia cercana: {sug or 'ninguna'}")
    base = base[base["PRE__bancos"].notna()].copy()
    for b in sin_bal:
        if b in base["Banco"].values:
            sug = difflib.get_close_matches(b, bal["Banco"].tolist(), n=1, cutoff=0.8)
            advertir(f"{anio}: '{b}' no se emparejó con el balance; sus variables de balance quedan vacías. "
                     f"Coincidencia cercana: {sug or 'ninguna'}")
    base["Anio"] = anio
    return base.reset_index(drop=True)

BASES = {a: construir_base(a) for a in ARCHIVOS} if MODO_ENTRADA == "crudos" else None


# %%
# [C04] Construcción de indicadores (todos los ratios en %, ROE en %)
ETIQUETAS = {  # nombre en el código -> (etiqueta usada en la tesis, unidad)
    "ROE": ("ROE", "%"),
    "IAC": ("IAC", "%"),
    "Liquidez_Inmediata": ("Proporción de Activos No Crediticios", "%"),
    "Estabilidad_Depositos": ("Participación de Depósitos de Particulares", "%"),
    "Fondeo_Interbancario": ("Fondeo Interbancario", "%"),
    "Captacion_Local": ("Ratio de Captación Local", "%"),
    "Cobertura_Morosidad": ("Provisiones sobre Préstamos Totales", "%"),
    "Alerta_Temprana": ("Cartera de Mayor Riesgo", "%"),
    "Eficiencia_Operativa": ("Eficiencia Operativa", "%"),
    "Dependencia_Estatal": ("Dependencia Estatal", "%"),
    "Costo_Credito": ("Costo de Crédito", "%"),
    "Otros_Ingresos_Activos": ("Otros Ingresos / Activos Generadores de Ingresos Promedio", "%"),
    "Liq_Inversiones_Depositos": ("Activos Líquidos e Inversiones / Depósitos", "%"),
    "Liq_Depositos": ("Activos Líquidos y Depósitos", "%"),
    "Morosidad_Vencidos": ("Morosidad (Préstamos Vencidos / Préstamos Totales)", "%"),
    "Provisiones_Vencidos": ("Provisiones / Préstamos Vencidos", "%"),
    "Egresos_Ingresos_Op": ("Ratio Egresos / Ingresos Operativos", "%"),
    "Esp_Comercio": ("Especialización Comercio", "0/1"),
    "Esp_Hipotecario": ("Especialización Hipotecario", "0/1"),
    "Esp_Consumo": ("Especialización Consumo", "0/1"),
    "Esp_Industria": ("Especialización Industria", "0/1"),
    "Esp_Construccion": ("Especialización Construcción", "0/1"),
    "Esp_Agro": ("Especialización Agro", "0/1"),
    "Diversificacion_Ingresos": ("Predominio de Ingresos por Intereses", "0/1"),
}
def etq(v):
    return ETIQUETAS.get(v, (v, ""))[0]

def nombre_corto(nombre):
    """Nombre legible para gráficos: sin razón social (S.A., Inc., Corp.) ni '(Panamá)'."""
    n = re.sub(r"\s+", " ", str(nombre)).strip()
    n = re.sub(r"(,|\s)+(S\.\s?A\.|INC\.|CORPORATION|CORP\.|\(PANAM[ÁA]\)).*$", "", n, flags=re.I)
    n = re.sub(r"\s*\(BLADEX\)", " (Bladex)", n, flags=re.I)
    return n.title().replace("De ", "de ").replace("Del ", "del ").replace(" Y ", " y ")[:46]

def obtener(base, nombre, opcional=False):
    """Columna por nombre (sin distinguir mayúsculas) en estadísticas o balance; avisa si existe en ambas."""
    cands = [c for c in base.columns
             if c.upper() == nombre.upper() or (c.startswith("BAL__") and c[5:].upper() == nombre.upper())]
    if not cands:
        if opcional:
            return pd.Series(np.nan, index=base.index)
        raise KeyError(f"No existe la columna '{nombre}' en estadísticas ni en balance")
    serie = pd.to_numeric(base[cands[0]], errors="coerce")
    nulos_nuevos = serie.isna() & base[cands[0]].notna()
    if nulos_nuevos.any():
        advertir(f"'{nombre}': {int(nulos_nuevos.sum())} valores no numéricos convertidos en faltantes")
    if len(cands) > 1:
        otra = pd.to_numeric(base[cands[1]], errors="coerce")
        if not np.allclose(serie, otra, equal_nan=True):
            advertir(f"'{nombre}' existe en estadísticas y en balance con valores distintos; se usa {cands[0]}")
    return serie

def div(a, b):
    return a / b.where(b != 0)

def construir_indicadores(base):
    g = lambda n, o=False: obtener(base, n, o)
    ind = pd.DataFrame({"Banco": base["Banco"].astype(str).str.strip(), "clave": base["clave"], "Anio": base["Anio"]})
    ta, tps = g("TOTAL DE ACTIVOS"), g("TOTAL DE PRESTAMOS SALDO")
    dp, db, do = g("DEPOSITOS DE PARTICULARES"), g("DEPOSITOS DE BANCOS"), g("DEPOSITOS DE OFICIALES")
    loc, ext = g("LOCALES"), g("EXTRANJEROS")
    ga, io, ini = g("Gastos Administrativos"), g("Ingresos de Operaciones"), g("Ingreso Neto de Intereses")
    utilidad = g("UTILIDAD DEL PERIODO")
    ind["ROE"] = 100 * div(utilidad, g("PATRIMONIO TOTAL"))
    # --- Indicadores (mismas definiciones que el notebook original; ratios expresados en %) ---
    ind["IAC"] = g("INDICE DE ADECUACION DE CAPITAL")
    ind["Liquidez_Inmediata"] = 100 * div(ta - tps, ta)
    ind["Estabilidad_Depositos"] = 100 * div(dp, ta)
    ind["Fondeo_Interbancario"] = 100 * div(db, dp + db)
    ind["Captacion_Local"] = 100 * div(loc, loc + ext)
    ind["Cobertura_Morosidad"] = g("PROVISIONES PARA PRESTAMOS / PRESTAMOS TOTALES (%)")
    ind["Alerta_Temprana"] = 100 * div(g("DUDOSO") + g("IRRECUPERABLE"), tps)
    ind["Eficiencia_Operativa"] = 100 * div(ga, io)
    ind["Dependencia_Estatal"] = 100 * div(do, ta)
    ind["Costo_Credito"] = 100 * div(g("Provisiones por Cuentas Malas", True), g("TOTAL DE PRESTAMOS PROMEDIO", True))
    ind["Otros_Ingresos_Activos"] = g("OTROS INGRESOS / ACTIVOS GENERADORES DE INGRESOS (PROMEDIO) (%)", True)
    ind["Liq_Inversiones_Depositos"] = g("ACTIVOS LIQUIDOS + INVERSIONES / DEPOSITOS TOTALES (%)", True)
    ind["Liq_Depositos"] = g("ACTIVOS LIQUIDOS / TOTAL DE DEPOSITOS (%)", True)
    ind["Morosidad_Vencidos"] = g("PRESTAMOS VENCIDOS / PRESTAMOS TOTALES (%)", True)
    ind["Provisiones_Vencidos"] = g("PROVISIONES / PRESTAMOS VENCIDOS (%)", True)
    ind["Egresos_Ingresos_Op"] = g("EGRESOS GENERALES / INGRESOS DE OPERACIONES (%)", True)
    for s, umbral in SECTORES.items():
        ratio = div(base[f"PRE__{s}"], base["PRE__cartera_total_local"])
        top = base[f"PRE__rank_{s}"] <= TOP_N_SECTOR
        d = ((ratio > umbral) | top).astype(float)
        d[ratio.isna() & ~top] = np.nan
        ind[f"Esp_{s.capitalize()}"] = d
    # Igual que el original: 1 cuando (ingresos de operación − ingreso neto de intereses) < ingreso neto de intereses,
    # es decir, cuando el ingreso por intereses supera a los demás ingresos de operación.
    ind["Diversificacion_Ingresos"] = ((io - ini) < ini).astype(float).where(io.notna() & ini.notna())
    return ind.replace([np.inf, -np.inf], np.nan)

# Lectura alternativa: df_indi2024/2025.xlsx del notebook original (nombre original -> (nombre nuevo, factor a %))
MAPA_INDI = {"ROE": ("ROE", 100), "Costo_Credito": ("Costo_Credito", 1),
             "Otros_Ingresos_Activos_Prom": ("Otros_Ingresos_Activos", 1), "IAC": ("IAC", 1),
             "Activos_Liquidos_Inversiones_Depositos": ("Liq_Inversiones_Depositos", 1),
             "Activos_Liquidos_Depositos": ("Liq_Depositos", 1), "Liquidez_Inmediata": ("Liquidez_Inmediata", 100),
             "Estabilidad_Depositos": ("Estabilidad_Depositos", 100), "Fondeo_Interbancario": ("Fondeo_Interbancario", 100),
             "Captacion_Local_Ratio": ("Captacion_Local", 100), "Morosidad_Prestamos_Vencidos": ("Morosidad_Vencidos", 1),
             "Provisiones_Prestamos_Vencidos": ("Provisiones_Vencidos", 1),
             "Provisiones_Prestamos_Totales": ("Cobertura_Morosidad", 1), "Alerta_Temprana": ("Alerta_Temprana", 100),
             "Especializacion_Comercio": ("Esp_Comercio", 1), "Especializacion_Hipotecario": ("Esp_Hipotecario", 1),
             "Especializacion_Consumo": ("Esp_Consumo", 1), "Especializacion_Industria": ("Esp_Industria", 1),
             "Especializacion_Construccion": ("Esp_Construccion", 1), "Especializacion_Agro": ("Esp_Agro", 1),
             "Egresos_Ingresos_Op_Ratio": ("Egresos_Ingresos_Op", 100), "Eficiencia_Operativa": ("Eficiencia_Operativa", 100),
             "Dummy_Diversificacion_Ingresos": ("Diversificacion_Ingresos", 1), "Dependencia_Estatal": ("Dependencia_Estatal", 100)}
def leer_indicadores(anio):
    ruta = DATA_DIR / ARCHIVOS_INDI[anio]
    d = pd.read_excel(ruta); d.columns = [str(c).strip() for c in d.columns]
    faltan = [c for c in ["Banco"] + list(MAPA_INDI) if c not in d.columns]
    if faltan:
        raise KeyError(f"{ruta.name}: faltan columnas {faltan}")
    ind = pd.DataFrame({"Banco": d["Banco"].astype(str).str.strip()})
    ind["clave"] = ind["Banco"].map(clave_banco); ind["Anio"] = anio
    for orig, (nuevo, f) in MAPA_INDI.items():
        ind[nuevo] = pd.to_numeric(d[orig], errors="coerce") * f
    ignoradas = [c for c in d.columns if c not in MAPA_INDI and c != "Banco"]
    if ignoradas:
        print(f"{anio}: columnas ignoradas (auxiliares o resultados previos): {ignoradas}")
    print(f"{anio} | indicadores | {len(ind)} bancos | {ruta.name}")
    return ind.replace([np.inf, -np.inf], np.nan)

if MODO_ENTRADA == "crudos":
    IND = {a: construir_indicadores(BASES[a]) for a in BASES}
else:
    advertir("Entrada desde df_indi2024/2025.xlsx: la integración de las fuentes de la SBP no se verifica en este "
             "notebook; para reproducibilidad completa use los seis archivos originales.")
    IND = {a: leer_indicadores(a) for a in ARCHIVOS_INDI}
df24, df25 = IND[ANIO_TRAIN].copy(), IND[ANIO_TEST].copy()
print(df24.shape, df25.shape)


# %%
# [C05] Variable objetivo (ROE_COD) y validaciones de calidad de datos
def codificar_exito(roe, criterio=CRITERIO_EXITO):
    y = (roe >= UMBRAL_ROE) if criterio == ">=" else (roe > UMBRAL_ROE)
    return y.astype(float).where(roe.notna())

for d in (df24, df25):
    d["ROE_COD"] = codificar_exito(d["ROE"])

# Variables candidatas (23 indicadores construidos en C04). Se usan en el análisis descriptivo y en los
# diagnósticos. Las variables que entran a cada modelo se definen en su propia sección:
#   - Regresión logística tradicional: MLE_VARS, al inicio de la celda C10.
#   - Regresión logística LASSO:       LASSO_VARS, al inicio de la celda C12.
CANDIDATAS = ["IAC", "Liquidez_Inmediata", "Estabilidad_Depositos", "Fondeo_Interbancario", "Captacion_Local",
              "Cobertura_Morosidad", "Alerta_Temprana", "Eficiencia_Operativa", "Dependencia_Estatal",
              "Costo_Credito", "Otros_Ingresos_Activos", "Liq_Inversiones_Depositos", "Liq_Depositos",
              "Morosidad_Vencidos", "Provisiones_Vencidos", "Egresos_Ingresos_Op", "Esp_Comercio",
              "Esp_Hipotecario", "Esp_Consumo", "Esp_Industria", "Esp_Construccion", "Esp_Agro",
              "Diversificacion_Ingresos"]

def utilizables(cols):
    """Excluye variables sin datos o constantes en 2024 (decisión basada solo en 2024)."""
    fuera = [c for c in cols if df24[c].notna().sum() == 0 or df24[c].nunique(dropna=True) <= 1]
    for c in fuera:
        advertir(f"'{c}' no tiene variación o datos en {ANIO_TRAIN}; se excluye.")
    return [c for c in cols if c not in fuera]
CANDIDATAS = utilizables(CANDIDATAS)
CONTINUAS = [c for c in CANDIDATAS if ETIQUETAS[c][1] != "0/1"]
DICOTOMICAS = [c for c in CANDIDATAS if ETIQUETAS[c][1] == "0/1"]

# --- Validaciones ---
filas = []
for a, d in ((ANIO_TRAIN, df24), (ANIO_TEST, df25)):
    n = len(d)
    if n != N_BANCOS_ESPERADOS[a]:
        advertir(f"{a}: {n} bancos en la base frente a {N_BANCOS_ESPERADOS[a]} del anteproyecto (3.5.1).")
    if d["clave"].duplicated().any():
        raise ValueError(f"{a}: bancos duplicados tras la integración")
    if d["ROE_COD"].isna().any():
        advertir(f"{a}: {int(d['ROE_COD'].isna().sum())} bancos sin ROE; se excluyen del modelado.")
    assert set(d["ROE_COD"].dropna().unique()) <= {0.0, 1.0}, "ROE_COD debe ser 0/1"
    empates = int(np.isclose(d["ROE"], UMBRAL_ROE, atol=1e-9).sum())
    faltantes = int(d[CANDIDATAS].isna().sum().sum())
    filas.append({"Año": a, "Bancos": n, "Esperados (anteproyecto)": N_BANCOS_ESPERADOS[a],
                  "ROE faltante": int(d["ROE"].isna().sum()),
                  "ROE exactamente 10 %": empates,
                  "Éxitos (ROE_COD=1)": int((d["ROE_COD"] == 1).sum()),
                  "No éxitos (ROE_COD=0)": int((d["ROE_COD"] == 0).sum()),
                  "Celdas faltantes (predictores)": faltantes,
                  "Variables candidatas": len(CANDIDATAS)})
validacion = pd.DataFrame(filas)
solo24 = sorted(set(df24["clave"]) - set(df25["clave"]))
solo25 = sorted(set(df25["clave"]) - set(df24["clave"]))
comunes = sorted(set(df24["clave"]) & set(df25["clave"]))
nombre25 = dict(zip(df25["clave"], df25["Banco"])); nombre24 = dict(zip(df24["clave"], df24["Banco"]))
print(f"Bancos en ambos años: {len(comunes)} | solo 2024: {[nombre24[c] for c in solo24]} | "
      f"solo 2025: {[nombre25[c] for c in solo25]}")
guardar_tabla(validacion, "TA1_validacion_datos", "Validación de la base de datos por año", "C05",
              "¿La base reproduce la población del anteproyecto y la variable objetivo está bien codificada?")
faltan_var = pd.DataFrame({"Variable": [etq(c) for c in CANDIDATAS],
                           f"Faltantes {ANIO_TRAIN}": df24[CANDIDATAS].isna().sum().values,
                           f"Faltantes {ANIO_TEST}": df25[CANDIDATAS].isna().sum().values})
faltan_var = faltan_var[(faltan_var.iloc[:, 1] > 0) | (faltan_var.iloc[:, 2] > 0)]
if len(faltan_var):
    guardar_tabla(faltan_var, "TA2_faltantes", "Valores faltantes por variable", "C05",
                  "¿Qué variables requieren imputación?",
                  "Imputación por la mediana de 2024, aprendida solo con 2024 y aplicada a 2025.")
n_eventos = int((df24["ROE_COD"] == 1).sum()); n_no = int((df24["ROE_COD"] == 0).sum())
clave("n_2024", len(df24), "C05", "Bancos en 2024"); clave("n_2025", len(df25), "C05", "Bancos en 2025")
clave("eventos_2024", n_eventos, "C05", "Bancos con ROE > 10 % en 2024")
clave("eventos_2025", int((df25["ROE_COD"] == 1).sum()), "C05", "Bancos con ROE > 10 % en 2025")
clave("bancos_comunes", len(comunes), "C05", "Bancos presentes en ambos años")
clave("bancos_solo_2024", [nombre24[c] for c in solo24], "C05", "Bancos solo en 2024")
clave("bancos_solo_2025", [nombre25[c] for c in solo25], "C05", "Bancos solo en 2025")
clave("empates_umbral", validacion["ROE exactamente 10 %"].tolist(), "C05", "Bancos con ROE exactamente 10 %")
clave("candidatas", [etq(c) for c in CANDIDATAS], "C05", "Variables candidatas")


# %%
# [C06] Tabla 1 (cualitativas) y Tabla 2 (continuas)
filas = []
for c in ["ROE_COD"] + DICOTOMICAS:
    nombre = "ROE (Mayor a 10%)" if c == "ROE_COD" else etq(c)
    filas.append({"Variables": nombre, "N 2024": "", "% 2024": "", "N 2025": "", "% 2025": "", "_titulo": True})
    for cat, lab in ((0, "0 (No)"), (1, "1 (Sí)")):
        fila = {"Variables": lab, "_titulo": False}
        for a, d in ((ANIO_TRAIN, df24), (ANIO_TEST, df25)):
            n_ = int((d[c] == cat).sum())
            fila[f"N {a}"] = n_; fila[f"% {a}"] = f"{100 * n_ / len(d):.1f}%"
        filas.append(fila)
tabla1 = pd.DataFrame(filas)
guardar_tabla(tabla1.drop(columns="_titulo"), "T01_cualitativas", "Distribución cualitativa comparativa, años 2024 y 2025", "C06",
              "¿Cuántos bancos alcanzan un ROE > 10 % y cómo se distribuyen las variables dicotómicas?")
TITULOS_T1 = tabla1["_titulo"].tolist()

def descriptivos(cols):
    filas = []
    for c in cols:
        fila = {"Variable": etq(c)}
        for a, d in ((ANIO_TRAIN, df24), (ANIO_TEST, df25)):
            s = d[c].dropna()
            fila.update({f"N {a}": len(s), f"Media {a}": s.mean(), f"Mediana {a}": s.median(), f"DE {a}": s.std(),
                         f"Mín. {a}": s.min(), f"Máx. {a}": s.max()})
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("Variable").round(4)
tabla2 = descriptivos(CONTINUAS)
guardar_tabla(tabla2, "T02_continuas", "Estadísticos descriptivos de las variables continuas (%), años 2024 y 2025", "C06",
              "¿Cómo se comportaron los indicadores financieros en 2024 y 2025? (objetivo específico 1)",
              "Todos los ratios en porcentaje. DE: desviación estándar.")
r24, r25 = df24["ROE"], df25["ROE"]
for a, r in ((2024, r24), (2025, r25)):
    clave(f"roe_mediana_{a}", round(float(r.median()), 2), "C06", f"Mediana del ROE {a}")
    clave(f"roe_media_{a}", round(float(r.mean()), 2), "C06", f"Media del ROE {a}")
    clave(f"pct_exito_{a}", round(100 * float((IND[a]["ROE"] > UMBRAL_ROE).mean()), 1), "C06", f"% de bancos con ROE > 10 % en {a}")


# %%
# [C07] Gráficas descriptivas: pasteles, ROE por banco (iniciales) y cajas por grupo
VERDE, ROJO = "#338b85", "#56070c"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
for ax, (a, d) in zip(axes, ((ANIO_TRAIN, df24), (ANIO_TEST, df25))):
    exito, no_exito = int((d["ROE_COD"] == 1).sum()), int((d["ROE_COD"] == 0).sum())
    _, _, pct = ax.pie([exito, no_exito], labels=[f"Éxito (ROE > 10%)\nn = {exito}", f"No exitoso (ROE ≤ 10%)\nn = {no_exito}"],
                       autopct="%1.1f%%", startangle=90, colors=[VERDE, ROJO], explode=(0.05, 0),
                       wedgeprops={"edgecolor": "white", "linewidth": 2}, textprops={"fontsize": 9})
    for t_ in pct:
        t_.set_color("white"); t_.set_fontweight("bold")
    ax.set_title(f"Diciembre {a}", fontsize=11, fontweight="bold")
fig.tight_layout()
guardar_figura(fig, "F01_estado_sector", "Estado del sector bancario según el éxito financiero, diciembre 2024 y diciembre 2025", "C07",
               "¿Qué proporción de bancos alcanza un ROE > 10 % en cada año?")

comparacion = df24[["clave", "Banco", "ROE"]].merge(df25[["clave", "Banco", "ROE"]], on="clave", how="outer",
                                                    suffixes=("_2024", "_2025"))
comparacion["Banco"] = comparacion["Banco_2024"].fillna(comparacion["Banco_2025"])
# Código de cada banco: nombre tal como viene de la SBP (espacios normalizados) -> sigla
CODIGOS_BANCOS = {
    "BAC INTERNATIONAL BANK INC.":                                "BBAC24",
    "BANCO PICHINCHA PANAMÁ, S. A.":                              "PICH13",
    "BANCO ALIADO, S.A.":                                         "ALIA32",
    "BANCO AZTECA (PANAMÁ) S.A.":                                 "AZTEC1",
    "BANCO DAVIVIENDA (PANAMÁ), S.A.":                            "DAVI42",
    "BANCO DELTA, S.A.":                                          "DELTA1",
    "BANCO FICOHSA (PANAMÁ), S. A.":                              "FICOH2",
    "BANCO GENERAL, S.A.":                                        "BG1933",
    "BANCO INTERNACIONAL DE COSTA RICA, S.A.":                    "BICSA1",
    "BANCO LA HIPOTECARIA, S. A.":                                "HIPOT3",
    "BANCO LAFISE PANAMÁ, S.A.":                                  "LAFI12",
    "BANCO LATINOAMERICANO DE COMERCIO EXTERIOR, S.A. (BLADEX)":  "BLADEX",
    "BANCO NACIONAL DE PANAMÁ":                                   "BBNP34",
    "BANCO PRIVAL, S.A.":                                         "PRIVA4",
    "BANESCO (PANAMÁ), S.A.":                                     "BANE12",
    "BANISI, S.A.":                                               "BANID1",
    "BANISTMO, S.A.":                                             "BISTMO",
    "BBP BANK, S.A.":                                             "BBP124",
    "BCT BANK INTERNATIONAL, S.A.":                               "BCT532",
    "BI-BANK, S.A.":                                              "BIBK42",
    "CAJA DE AHORROS":                                            "CAJAE3",
    "CANAL BANK S.A.":                                            "CANAL5",
    "CREDICORP BANK, S.A.":                                       "CREDI2",
    "GLOBAL BANK CORPORATION":                                    "GLOBA9",
    "MERCANTIL BANCO, S. A.":                                     "MERC10",
    "METROBANK, S.A.":                                            "METRO1",
    "MMG BANK CORPORATION":                                       "MMG507",
    "MULTIBANK INC.":                                             "MULT13",
    "PACIFIC BANK, S.A.":                                         "PACI09",
    "ST. GEORGES BANK & COMPANY, INC.":                           "STGB34",
    "TOWERBANK INTERNATIONAL, INC.":                              "TOWER3",
    "UNIBANK, S.A.":                                              "UNI809",
}

def iniciales(nombre):
    clave_ = " ".join(str(nombre).split()).upper()   # quita espacios dobles y unifica mayúsculas
    if clave_ not in CODIGOS_BANCOS:
        raise KeyError(f"Banco sin código asignado: {nombre!r}")
    return CODIGOS_BANCOS[clave_]
comparacion["Iniciales"] = comparacion["Banco"].map(iniciales)
dup = comparacion["Iniciales"].duplicated(keep=False)
comparacion.loc[dup, "Iniciales"] = comparacion.loc[dup, "Iniciales"] + comparacion.loc[dup].groupby("Iniciales").cumcount().add(1).astype(str)

def graficar_puntos(datos, mayores, id_, titulo):
    cond = (lambda r: r > UMBRAL_ROE) if mayores else (lambda r: r <= UMBRAL_ROE)
    datos = datos[cond(datos["ROE_2024"]) | cond(datos["ROE_2025"])].sort_values("ROE_2024", na_position="last").reset_index(drop=True)
    m24, m25 = cond(datos["ROE_2024"]), cond(datos["ROE_2025"])

    # Ajustamos las dimensiones para que sea apaisado/ancho en lugar de alto
    fig, ax = plt.subplots(figsize=(max(8, len(datos) * 0.45), 5.5))
    xx = np.arange(len(datos))

    # 1. Líneas conectoras verticales (Efecto mancuerna) entre 2024 y 2025
    for i, row in datos.iterrows():
        r24, r25 = row["ROE_2024"], row["ROE_2025"]
        if pd.notna(r24) and pd.notna(r25):
            ax.vlines(x=i, ymin=min(r24, r25), ymax=max(r24, r25), color="#cbd5e1", linewidth=2.5, zorder=2)

    # 2. Puntos para cada año con formas diferenciadas
    ax.scatter(xx[m24], datos.loc[m24, "ROE_2024"], color="#3b82f6", s=65, label="2024", zorder=3, marker="o")
    ax.scatter(xx[m25], datos.loc[m25, "ROE_2025"], color="#f97316", s=65, label="2025", zorder=3, marker="D")

    # Configuraciones de ejes y diseño vertical
    ax.set_xticks(xx)
    ax.set_xticklabels(datos["Iniciales"], fontsize=8, rotation=45, ha="right")
    ax.set_xlabel("Banco Codificado")
    ax.set_ylabel("ROE (%)")

    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(100))
    ax.axhline(UMBRAL_ROE, color=COLOR["texto"], ls="--", lw=1, alpha=0.7)

    ax.legend(loc="upper right", frameon=True)
    ax.grid(axis="y", alpha=0.3, linestyle=":")
    fig.tight_layout()

    guardar_figura(fig, id_, titulo, "C07", "¿Qué bancos se ubican por encima o por debajo del umbral en cada año?",
                   "Evolución del ROE (2024 vs 2025) en formato vertical. Línea discontinua: 10 %.")
    return datos
graficar_puntos(comparacion, True, "F02_bancos_roe_mayor_10", "Bancos con ROE superior al 10 %, 2024 y 2025")
graficar_puntos(comparacion, False, "F03_bancos_roe_menor_10", "Bancos con ROE igual o inferior al 10 %, 2024 y 2025")
leyenda = comparacion[["Iniciales", "Banco", "ROE_2024", "ROE_2025"]].sort_values("Iniciales").round(2)
guardar_tabla(leyenda, "TA3_iniciales_bancos", "Iniciales usadas en las gráficas y ROE por banco (%)", "C07",
              "¿A qué banco corresponde cada sigla de las gráficas 2 y 3?")

ncol = 4; nfil = int(np.ceil(len(CONTINUAS) / ncol))
fig, axes = plt.subplots(nfil, ncol, figsize=(14, 3.8 * nfil))
orden_g = ["Todos los bancos", "ROE > 10%", "ROE ≤ 10%"]
for ax, c in zip(np.ravel(axes), CONTINUAS):
    base_ = df24[[c, "ROE_COD"]].dropna()
    datos = pd.concat([base_.assign(Grupo="Todos los bancos"),
                       base_.assign(Grupo=base_["ROE_COD"].map({1: "ROE > 10%", 0: "ROE ≤ 10%"}))])
    sns.boxplot(data=datos, x="Grupo", y=c, order=orden_g, hue="Grupo", legend=False, width=0.55, fliersize=3,
                palette={"Todos los bancos": "#c9c9c9", "ROE > 10%": VERDE, "ROE ≤ 10%": ROJO}, ax=ax)
    ax.set_title(textwrap.fill(etq(c), 29), fontsize=8); ax.set_xlabel(""); ax.set_ylabel("%")
    ax.tick_params(axis="x", labelsize=7.5)
for ax in np.ravel(axes)[len(CONTINUAS):]:
    ax.set_visible(False)
fig.tight_layout()
guardar_figura(fig, "F04_cajas_por_grupo", f"Distribución de los indicadores financieros por grupo de ROE, {ANIO_TRAIN}", "C07",
               "¿Qué indicadores difieren entre los bancos con ROE > 10 % y el resto?")


# %% [markdown]
# ## 4.3 — Correlación, asociación y VIF
# 
# Se presentan la correlación de Pearson, la V de Cramér, el diagnóstico del conjunto inicial de 23 variables y el VIF del conjunto depurado de 13 indicadores. Umbral de referencia: **VIF < 5**.

# %%
from matplotlib.colors import LinearSegmentedColormap

# Colores correspondientes a -1, 0 y +1
colores = ["#FF0516", "#FFFFFF", "#338b85"]
cmap_personalizado = LinearSegmentedColormap.from_list(
    "correlacion",
    colores,
    N=256
)


# %%
# [C08] Matriz de correlación de Pearson, V de Cramér y VIF
X24c = df24[CONTINUAS]
corr = X24c.corr(method="pearson")
pv = pd.DataFrame(np.ones_like(corr), index=corr.index, columns=corr.columns)
for i, a in enumerate(CONTINUAS):
    for b in CONTINUAS[i + 1:]:
        pv.loc[a, b] = pv.loc[b, a] = stats.pearsonr(X24c[a], X24c[b])[1]
fig, ax = plt.subplots(figsize=(15, 11))
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True, fmt=".2f", cmap=cmap_personalizado, center=0,
            vmin=-1, vmax=1, linewidths=0.5, cbar_kws={"shrink": 0.75, "label": "r de Pearson"}, annot_kws={"size": 7},
            xticklabels=[etq(c) for c in CONTINUAS], yticklabels=[etq(c) for c in CONTINUAS], ax=ax)
for i in range(len(CONTINUAS)):
    for j in range(i):
        if pv.iloc[i, j] < 0.05:
            ax.text(j + 0.86, i + 0.22, "*", ha="center", va="center", fontsize=12, fontweight="bold")
ax.tick_params(axis="x", rotation=45, labelsize=8); ax.tick_params(axis="y", labelsize=8)
plt.setp(ax.get_xticklabels(), ha="right")
fig.tight_layout()
guardar_figura(fig, "F05_correlacion", f"Matriz de correlación de Pearson de los indicadores financieros, {ANIO_TRAIN} (* = p < 0.05)", "C08",
               "¿Qué indicadores están fuertemente correlacionados (posible multicolinealidad)?")
pares = [(etq(a), etq(b), corr.loc[a, b]) for i, a in enumerate(CONTINUAS) for b in CONTINUAS[i + 1:] if abs(corr.loc[a, b]) >= 0.70]
clave("pares_corr_altos", [f"{a} – {b} ({r:.2f})" for a, b, r in pares], "C08", "Pares con |r| ≥ 0.70")

def cramers_v(x, y):
    tabla = pd.crosstab(x, y)
    if tabla.shape[0] < 2 or tabla.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(tabla, correction=False)[0]; n = tabla.values.sum(); r, k = tabla.shape
    phi2c = max(0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return np.sqrt(phi2c / min(kc - 1, rc - 1))
cual = ["ROE_COD"] + DICOTOMICAS; nombres_c = ["ROE > 10%"] + [etq(c) for c in DICOTOMICAS]
mv = pd.DataFrame(np.eye(len(cual)), index=nombres_c, columns=nombres_c)
for i in range(len(cual)):
    for j in range(i + 1, len(cual)):
        mv.iloc[i, j] = mv.iloc[j, i] = cramers_v(df24[cual[i]], df24[cual[j]])
fig, ax = plt.subplots(figsize=(11, 8.5))
sns.heatmap(mv, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, linewidths=0.5, square=True,
            cbar_kws={"label": "V de Cramér", "shrink": 0.75}, annot_kws={"size": 8.5}, ax=ax)
ax.tick_params(axis="x", rotation=45, labelsize=8.5); ax.tick_params(axis="y", labelsize=8.5)
plt.setp(ax.get_xticklabels(), ha="right")
fig.tight_layout()
guardar_figura(fig, "F06_cramer", f"Matriz de asociación V de Cramér entre variables cualitativas, {ANIO_TRAIN}", "C08",
               "¿Qué variables dicotómicas se asocian con el éxito financiero y entre sí?",
               "V de Cramér con corrección de sesgo.")
clave("cramer_roe", {etq(c): (None if pd.isna(v) else round(float(v), 3)) for c, v in zip(DICOTOMICAS, mv.iloc[0, 1:])}, "C08",
      "V de Cramér entre ROE > 10 % y cada variable dicotómica")

class Preprocesador:
    """Imputación por la mediana y estandarización, aprendidas solo con 2024."""
    def fit(self, X):
        self.cols = list(X.columns); self.mediana = X.median()
        Xi = X.fillna(self.mediana); self.media = Xi.mean(); self.de = Xi.std(ddof=0)
        return self
    def transform(self, X):
        assert list(X.columns) == self.cols, "Las columnas de 2025 no están alineadas con las de 2024"
        return (X.fillna(self.mediana) - self.media) / self.de

def vif(X):
    Xv = X.values; res = []
    for j in range(Xv.shape[1]):
        otros = np.column_stack([np.ones(len(Xv)), np.delete(Xv, j, axis=1)])
        beta = np.linalg.lstsq(otros, Xv[:, j], rcond=None)[0]
        r2 = 1 - np.sum((Xv[:, j] - otros @ beta) ** 2) / np.sum((Xv[:, j] - Xv[:, j].mean()) ** 2)
        res.append(np.inf if r2 >= 1 - 1e-12 else 1 / (1 - r2))
    return np.array(res)

y24 = df24.loc[df24["ROE_COD"].notna(), "ROE_COD"].astype(int)
PREP_C = Preprocesador().fit(df24.loc[y24.index, CANDIDATAS]); X24C = PREP_C.transform(df24.loc[y24.index, CANDIDATAS])
t_vif = pd.DataFrame({"Variable": [etq(c) for c in CANDIDATAS], "VIF (23 variables)": vif(X24C)})
t_vif = t_vif.sort_values("VIF (23 variables)", ascending=False)
t_vif["Diagnóstico (23 variables)"] = np.select([t_vif["VIF (23 variables)"] < 5, t_vif["VIF (23 variables)"] < 10],
                                                ["Aceptable", "Revisar"], "Multicolinealidad elevada")
guardar_tabla(t_vif.round(2), "T03_vif", f"Factor de inflación de la varianza (VIF), {ANIO_TRAIN}", "C08",
              "¿Existe multicolinealidad entre los predictores?",
              "VIF calculado sin la variable dependiente. Umbral de referencia: 5 (anteproyecto, 3.6.1).")
clave("vif_max_23", round(float(t_vif["VIF (23 variables)"].max()), 2), "C08", "VIF máximo, 23 variables")
clave("vif_n_mayor5", int((t_vif["VIF (23 variables)"] >= 5).sum()), "C08", "Variables con VIF ≥ 5 (23 variables)")


# %%
# [C08.1] VIF de variables seleccionadas

import numpy as np
import pandas as pd

# ========= SELECCIONAR VARIABLES AQUÍ =========

VIF_VARS = [
    "Egresos_Ingresos_Op",
    "Eficiencia_Operativa",
    "Morosidad_Vencidos",
    "IAC",
    "Liquidez_Inmediata",
    "Fondeo_Interbancario",
    "Esp_Comercio",
    "Estabilidad_Depositos",
    "Esp_Industria",
    "Esp_Construccion",
    "Esp_Consumo",
    "Esp_Hipotecario",
    "Diversificacion_Ingresos"
]

# ==============================================

# Validar variables
faltantes = [v for v in VIF_VARS if v not in df24.columns]

if faltantes:
    raise ValueError(f"Variables no encontradas: {faltantes}")

if len(VIF_VARS) != len(set(VIF_VARS)):
    raise ValueError("Hay variables repetidas.")

if len(VIF_VARS) < 2:
    raise ValueError("Selecciona al menos dos variables.")

# Utilizar únicamente observaciones con ROE conocido
datos = df24.loc[
    df24["ROE_COD"].notna(),
    VIF_VARS
].copy()

# Imputación de valores faltantes con la mediana
datos = datos.apply(pd.to_numeric, errors="coerce")

if datos.isna().all().any():
    raise ValueError("Una variable no tiene valores válidos.")

datos = datos.fillna(datos.median())

# Calcular VIF
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

X = add_constant(datos, has_constant="add")

resultado = []

for i, variable in enumerate(VIF_VARS, start=1):

    valor = variance_inflation_factor(X.values, i)

    diagnostico = (
        "Aceptable" if valor < 5
        else "Revisar" if valor < 10
        else "Multicolinealidad elevada"
    )

    resultado.append({
        "Variable": etq(variable),
        "VIF": round(valor, 3),
        "Diagnóstico": diagnostico
    })

tabla_vif = pd.DataFrame(resultado)
tabla_vif = tabla_vif.sort_values(
    "VIF", ascending=False
).reset_index(drop=True)

display(tabla_vif)

guardar_tabla(tabla_vif, 'T04_vif_13_depurado', 'VIF de los 13 indicadores depurados (2024)', '4.3', '¿Todos los VIF están por debajo de 5?')
assert len(CANDIDATAS)==23 and len(tabla_vif)==13, 'Revise variables de entrada: la tesis considera 23 candidatas y 13 depuradas.'


# %% [markdown]
# ## 4.4 — Tres modelos de regresión logística tradicional (MLE)
# 
# M1 = Liquidez Inmediata + Morosidad; M2 = Liquidez Inmediata + Eficiencia Operativa; M3 = Liquidez Inmediata + Estabilidad de Depósitos. Se estiman con 2024, con coeficientes de Wald, OR, intervalos, ajuste global, Hosmer–Lemeshow, matrices y ROC.

# %%
# [C09] Funciones: estimación MLE, Hosmer-Lemeshow, tabla de coeficientes y métricas
def ajustar_logit(X, y, max_iter=100):
    X = np.asarray(X, float); y = np.asarray(y, float); n = len(y)
    Xc = np.column_stack([np.ones(n), X]); b = np.zeros(Xc.shape[1])
    ll = lambda b: float(np.sum(y * (Xc @ b) - np.logaddexp(0, Xc @ b)))
    f = ll(b); convergio = False
    for it in range(1, max_iter + 1):
        p = special.expit(Xc @ b); I = Xc.T @ (Xc * (p * (1 - p))[:, None])
        paso = np.linalg.pinv(I) @ (Xc.T @ (y - p)); t = 1.0
        while t > 1e-10:
            nb = b + t * paso; nf = ll(nb)
            if nf >= f - 1e-12: break
            t /= 2
        cambio = np.max(np.abs(nb - b)); b, f_ant, f = nb, f, nf
        if cambio < 1e-8 and abs(f - f_ant) < 1e-10:
            convergio = True; break
    p = special.expit(Xc @ b); I = Xc.T @ (Xc * (p * (1 - p))[:, None])
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(I)), 0, None)); ybar = y.mean()
    ll0 = n * (ybar * np.log(ybar) + (1 - ybar) * np.log(1 - ybar))
    return {"coef": b, "se": se, "ll": f, "ll0": ll0, "n": n, "k": X.shape[1], "p": p, "convergio": convergio, "iter": it}

def predecir_logit(fit, X):
    return special.expit(np.column_stack([np.ones(len(X)), np.asarray(X, float)]) @ fit["coef"])

def hosmer_lemeshow(y, p, g=10):
    chi = 0.0
    for idx in np.array_split(np.argsort(p), g):
        o1, e1 = y[idx].sum(), p[idx].sum(); o0, e0 = len(idx) - o1, len(idx) - e1
        chi += (o1 - e1) ** 2 / max(e1, 1e-12) + (o0 - e0) ** 2 / max(e0, 1e-12)
    return chi, stats.chi2.sf(chi, g - 2)

def tabla_coeficientes(fit, nombres, prep):
    z = stats.norm.ppf(0.975); b, se = fit["coef"], fit["se"]; filas = []
    for j, nom in enumerate(["(Intercepto)"] + list(nombres)):
        zv = b[j] / se[j]
        fila = {"Variable": etq(nom) if j else nom, "β": b[j], "EE": se[j], "Wald": zv ** 2, "p-valor": 2 * stats.norm.sf(abs(zv)),
                "IC95 β inf.": b[j] - z * se[j], "IC95 β sup.": b[j] + z * se[j], "OR": np.exp(b[j]),
                "IC95 OR inf.": np.exp(b[j] - z * se[j]), "IC95 OR sup.": np.exp(b[j] + z * se[j])}
        if j:
            d_ = prep.de[nom]
            fila.update({"1 DE (2024, p.p.)": d_, "OR por 1 p.p.": np.exp(b[j] / d_),
                         "IC95 OR 1 p.p. inf.": np.exp((b[j] - z * se[j]) / d_), "IC95 OR 1 p.p. sup.": np.exp((b[j] + z * se[j]) / d_)})
        filas.append(fila)
    return pd.DataFrame(filas)

def metricas(y, p, umbral=UMBRAL_CLASIFICACION):
    y = np.asarray(y, int); pred = (np.asarray(p) >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sd = lambda a, b: a / b if b > 0 else np.nan
    rec, esp = sd(tp, tp + fn), sd(tn, tn + fp)
    return {"VP": tp, "FP": fp, "FN": fn, "VN": tn, "Exactitud (accuracy)": sd(tp + tn, len(y)),
            "Precisión": sd(tp, tp + fp), "Sensibilidad (recall)": rec, "Especificidad": esp,
            "F1": sd(2 * tp, 2 * tp + fp + fn), "Exactitud balanceada": (rec + esp) / 2, "AUC": roc_auc_score(y, p)}

CATEG = {"VP": ("#2ecc71", "o", "VP (acierto éxito)"), "VN": ("#3498db", "X", "VN (acierto no éxito)"),
         "FP": ("#e74c3c", "s", "FP (error: predijo éxito)"), "FN": ("#f39c12", "^", "FN (error: predijo no éxito)")}
def corto(nombres):
    return (pd.Series(nombres).str.replace(r"\s+", " ", regex=True)
            .str.replace(r"(,|\s)+(S\.\s?A\.|INC\.|CORPORATION|CORP\.|\(PANAM[ÁA]\)).*$", "", regex=True)
            .str.replace(r"\s*\(BLADEX\)", "", regex=True).str.title().str.slice(0, 34).tolist())
def grafico_predicciones(ax, y, p, bancos, titulo):
    """Gráfico de distribución de predicciones (VP, VN, FP, FN) del notebook original."""
    y = np.asarray(y); p = np.asarray(p); pred = (p >= UMBRAL_CLASIFICACION).astype(int); idx = np.arange(len(y))
    grupos = {"VP": (pred == 1) & (y == 1), "VN": (pred == 0) & (y == 0), "FP": (pred == 1) & (y == 0), "FN": (pred == 0) & (y == 1)}
    for k, m in grupos.items():
        col, mk, lab = CATEG[k]
        ax.scatter(idx[m], p[m], color=col, marker=mk, s=70, alpha=0.9, label=f"{lab}: {int(m.sum())}", zorder=3)
    ax.axhline(UMBRAL_CLASIFICACION, color="black", ls="--", lw=1.2, alpha=0.7, label=f"Umbral de decisión ({UMBRAL_CLASIFICACION})")
    ax.set_ylim(-0.05, 1.05); ax.set_xticks(idx); ax.set_xticklabels(corto(bancos), rotation=90, fontsize=7)
    ax.set_ylabel("Probabilidad de éxito (ROE > 10%)"); ax.set_title(titulo, fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, title="Clasificación", title_fontsize=8.5)

def grafico_cm_roc(y, p, nombre, color, id_, titulo, celda):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    cm = confusion_matrix(y, (np.asarray(p) >= UMBRAL_CLASIFICACION).astype(int), labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", cbar=False, linewidths=1, annot_kws={"size": 13},
                xticklabels=["ROE ≤ 10%", "ROE > 10%"], yticklabels=["ROE ≤ 10%", "ROE > 10%"], ax=axes[0])
    axes[0].set_xlabel("Clasificación predicha"); axes[0].set_ylabel("Clasificación real")
    axes[0].set_title(f"Matriz de confusión (umbral {UMBRAL_CLASIFICACION})", fontsize=10)
    fpr, tpr, _ = roc_curve(y, p)
    axes[1].plot(fpr, tpr, color=color, lw=2, label=f"{nombre} (AUC = {roc_auc_score(y, p):.3f})")
    axes[1].plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Clasificador aleatorio")
    axes[1].set_xlabel("Tasa de falsos positivos (1 − especificidad)"); axes[1].set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    axes[1].set_title("Curva ROC", fontsize=10); axes[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    guardar_figura(fig, id_, titulo, celda, f"¿Cómo clasifica el modelo {nombre}?")


# %%
MODELOS_MLE = {
    'M1':['Liquidez_Inmediata','Morosidad_Vencidos'],
    'M2':['Liquidez_Inmediata','Eficiencia_Operativa'],
    'M3':['Liquidez_Inmediata','Estabilidad_Depositos'],
}
store_mle={}; rows_mle=[]; coef_mle=[]; preds24=[]
for mod, variables in MODELOS_MLE.items():
    prep = Preprocesador().fit(df24.loc[y24.index, variables])
    x24 = prep.transform(df24.loc[y24.index, variables])
    fit = ajustar_logit(x24, y24)
    if not fit['convergio']:
        raise RuntimeError(f'{mod} no convergió. Revise los datos de origen.')
    cm24 = metricas(y24.values, fit['p'])
    tt = tabla_coeficientes(fit, variables, prep)
    llr = 2*(fit['ll']-fit['ll0'])
    p_llr=stats.chi2.sf(llr,fit['k'])
    n=fit['n']; cs=1-np.exp(2*(fit['ll0']-fit['ll'])/n)
    nag=cs/(1-np.exp(2*fit['ll0']/n))
    hl,hlp=hosmer_lemeshow(y24.to_numpy(),fit['p'],g=10)
    vv=vif(x24)
    rows_mle.append({'Modelo':mod,'Variables':' + '.join(variables),'Convergencia':fit['convergio'],
        'Iteraciones':fit['iter'],'VIF máximo':max(vv),'-2LL':-2*fit['ll'],'-2LL nulo':-2*fit['ll0'],
        'LLR chi2':llr,'p LLR':p_llr,'R2 Cox Snell':cs,'R2 Nagelkerke':nag,
        'HL chi2':hl,'HL p':hlp,**cm24})
    for _,r in tt.iterrows(): coef_mle.append({'Modelo':mod,**r.to_dict()})
    for bank,yt,pp in zip(df24.loc[y24.index,'Banco'],y24,fit['p']):
        yp=int(pp >= UMBRAL_CLASIFICACION)
        clas='VP' if yt==1 and yp==1 else 'VN' if yt==0 and yp==0 else 'FP' if yt==0 else 'FN'
        preds24.append({'Año':2024,'Banco':bank,'Modelo':mod,'Real':int(yt),'Probabilidad':float(pp),'Predicho':yp,'Clasificación':clas})
    store_mle[mod]={'vars':variables,'prep':prep,'fit':fit,'p24':np.asarray(fit['p']),'m24':cm24}
    print(mod, 'VIF=',round(max(vv),2),'AUC=',round(cm24['AUC'],3),'F1=',round(cm24['F1'],3))
resumen_mle=pd.DataFrame(rows_mle)
coeficientes_mle=pd.DataFrame(coef_mle)
preds_mle_2024=pd.DataFrame(preds24)
guardar_tabla(coeficientes_mle.round(4),'T05_coeficientes_tres_mle','Coeficientes y pruebas de Wald: M1, M2, M3 (2024)','4.4','Significancia individual y OR por DE y por punto porcentual')
guardar_tabla(resumen_mle.round(4),'T06_ajuste_tres_mle','Ajuste global y métricas de entrenamiento: M1, M2 y M3','4.4','Comparación de ajuste y clasificación en 2024')


# %%
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
models={'M1':'Liquidez + Morosidad','M2':'Liquidez + Eficiencia','M3':'Liquidez + Depósitos'}
model_colors={'M1':'#2C659A','M2':'#853E8D','M3':'#C67E1E'}
preds=preds_mle_2024

# --- Graph 7: confusion matrices only ---
fig, axes = plt.subplots(1,3, figsize=(11.5,3.8))
fig.subplots_adjust(left=.04,right=.98,bottom=.16,top=.78,wspace=.28)
for ax, mod in zip(axes, models):
    a = preds[preds['Modelo']==mod]
    m = confusion_matrix(a['Real'], a['Predicho'], labels=[0,1])
    ax.imshow(m, cmap=ListedColormap(['#ECF5F1','#D6ECE2','#B9DCCD','#89BD9F','#4C9073']), vmin=0, vmax=21)
    labels = [['VN','FP'],['FN','VP']]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{m[i,j]}\n{labels[i][j]}', ha='center', va='center',
                    color='#17382d', fontsize=13, fontweight='bold')
    ax.set_xticks([0,1], ['No supera','Supera'], fontsize=9)
    ax.set_yticks([0,1], ['No supera','Supera'], fontsize=9)
    ax.set_xlabel('Clasificación predicha', fontsize=9)
    if ax is axes[0]:
        ax.set_ylabel('Clasificación observada', fontsize=9)
    else:
        ax.set_ylabel('')
    ax.set_title(f'{mod} · {models[mod]}', color=model_colors[mod], fontsize=11.5, fontweight='bold', pad=8)
    ax.axvline(.5, c='white', lw=2)
    ax.axhline(.5, c='white', lw=2)
fig.suptitle('Matrices de confusión comparativas de los modelos tradicionales', fontsize=13, fontweight='bold', y=.95)
fig.savefig(FIG/'G07_matrices_M1_M2_M3_2024.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# --- Graph 7A: ROC only ---
fig, ax = plt.subplots(figsize=(6.1,4.5))
for mod in models:
    a=preds[preds['Modelo']==mod]
    fpr, tpr, _ = roc_curve(a['Real'], a['Probabilidad'])
    auc = roc_auc_score(a['Real'], a['Probabilidad'])
    ax.plot(fpr, tpr, lw=2.4, color=model_colors[mod], label=f'{mod}: {models[mod]} (AUC = {auc:.3f})')
ax.plot([0,1],[0,1], ls='--', color='#9AA1A7', lw=1.2, label='Clasificador aleatorio')
ax.set_xlim(0,1)
ax.set_ylim(0,1.02)
ax.set_xlabel('Tasa de falsos positivos (1 − especificidad)', fontsize=10)
ax.set_ylabel('Tasa de verdaderos positivos (sensibilidad)', fontsize=10)
ax.set_title('Curvas ROC comparativas · entrenamiento 2024', fontsize=12.5, fontweight='bold', pad=10)
ax.grid(alpha=.24, linestyle=':')
ax.legend(loc='lower right', fontsize=8.6, frameon=False)
fig.savefig(FIG/'G07A_ROC_M1_M2_M3_2024.png', bbox_inches='tight', facecolor='white')
plt.close(fig)


print('Gráfica 7 y Gráfica 7A guardadas.')


# %% [markdown]
# ## 4.5 — LASSO: parámetro C, coeficientes y estabilidad
# 
# Se conserva la validación cruzada estratificada de 5 pliegues **exclusivamente en 2024**, optimizando AUC. El modelo final se ajusta con el valor de C seleccionado por el código. El diagnóstico repetido de C mediante log-loss se presenta como comprobación adicional y no reemplaza la selección principal.

# %%
# [C12] Ajuste del modelo LASSO (2024): validación cruzada, coeficientes y odds ratios

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======== VARIABLES DEL MODELO LASSO (modificar aquí) ========
LASSO_VARS = [
    "IAC",
    "Liquidez_Inmediata",
    "Estabilidad_Depositos",
    "Fondeo_Interbancario",
    "Captacion_Local",
    "Cobertura_Morosidad",
    "Alerta_Temprana",
    "Eficiencia_Operativa",
    "Dependencia_Estatal",
    "Costo_Credito",
    "Otros_Ingresos_Activos",
    "Liq_Inversiones_Depositos",
    "Liq_Depositos",
    "Morosidad_Vencidos",
    "Provisiones_Vencidos",
    "Egresos_Ingresos_Op",
    "Esp_Comercio",
    "Esp_Hipotecario",
    "Esp_Consumo",
    "Esp_Industria",
    "Esp_Construccion",
    "Esp_Agro",
    "Diversificacion_Ingresos"
]
# =============================================================

faltan = [v for v in LASSO_VARS if v not in CANDIDATAS]
assert not faltan, f"Variables no reconocidas en LASSO_VARS: {faltan}. Opciones: {CANDIDATAS}"

print(f"Variables que recibe LASSO: {len(LASSO_VARS)}")

X24_lasso = df24.loc[y24.index, LASSO_VARS]

# =============================================================
# 1. VALIDACIÓN CRUZADA PARA SELECCIONAR C
# =============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Escalado dentro de cada pliegue
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("modelo", LogisticRegression(
        penalty="l1",
        solver="liblinear",
        max_iter=5000,
        random_state=42
    ))
])

# Búsqueda moderada de valores de C
valores_C = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]

busqueda = GridSearchCV(
    estimator=pipeline,
    param_grid={"modelo__C": valores_C},
    scoring="roc_auc",
    cv=cv,
    n_jobs=1,
    refit=True
)

busqueda.fit(X24_lasso, y24)

# Parámetro óptimo
C_LASSO = float(busqueda.best_params_["modelo__C"])
LAMBDA_LASSO = 1 / C_LASSO

print("\n===== VALIDACIÓN CRUZADA LASSO =====")
print(f"C óptimo: {C_LASSO}")
print(f"Lambda equivalente: {LAMBDA_LASSO:.4f}")
print(f"AUC promedio: {busqueda.best_score_:.4f}")

# Tabla de resultados de validación cruzada
t_cv = pd.DataFrame({
    "C": busqueda.cv_results_["param_modelo__C"].astype(float),
    "Lambda (1/C)": 1 / busqueda.cv_results_["param_modelo__C"].astype(float),
    "AUC promedio": busqueda.cv_results_["mean_test_score"],
    "Desviación estándar": busqueda.cv_results_["std_test_score"]
}).sort_values("C")

print("\nResultados por parámetro:")
print(t_cv.round(4).to_string(index=False))

guardar_tabla(
    t_cv.round(4),
    "T06_validacion_cruzada_lasso",
    "Selección del parámetro de penalización mediante validación cruzada, 2024",
    "C12",
    "¿Qué valor de C maximiza el AUC promedio?",
    "Validación cruzada estratificada de cinco pliegues. "
    "Selección mediante AUC promedio, utilizando exclusivamente 2024."
)

clave("lasso_auc_cv", float(busqueda.best_score_),
      "C12", "AUC promedio en validación cruzada")

# =============================================================
# 2. AJUSTE FINAL DEL MODELO CON C ÓPTIMO
# =============================================================

# Escalado aprendido únicamente con 2024
scaler_lasso = StandardScaler().fit(X24_lasso)

X24_scaled = pd.DataFrame(
    scaler_lasso.transform(X24_lasso),
    columns=LASSO_VARS,
    index=X24_lasso.index
)

# Modelo final con penalización seleccionada
lr = LogisticRegression(
    penalty="l1",
    C=C_LASSO,
    solver="liblinear",
    max_iter=5000,
    random_state=42
).fit(X24_scaled, y24)

# =============================================================
# 3. COEFICIENTES Y ODDS RATIOS
# =============================================================

b_std = lr.coef_[0]

t_lasso = pd.DataFrame({
    "Variable": [etq(c) for c in LASSO_VARS],
    "Seleccionada": np.where(np.abs(b_std) > 1e-8, "Sí", "No"),
    "Coeficiente (1 DE)": b_std,
    "OR (1 DE)": np.exp(b_std),
    "1 DE (2024)": scaler_lasso.scale_,
    "OR por unidad original": np.exp(b_std / scaler_lasso.scale_)
})

t_lasso = pd.concat([
    pd.DataFrame([{
        "Variable": "(Intercepto)",
        "Seleccionada": "—",
        "Coeficiente (1 DE)": lr.intercept_[0],
        "OR (1 DE)": np.exp(lr.intercept_[0])
    }]),
    t_lasso.sort_values(
        "Coeficiente (1 DE)",
        key=abs,
        ascending=False
    )
], ignore_index=True)

SELECCIONADAS = [
    c for c, b in zip(LASSO_VARS, b_std)
    if abs(b) > 1e-8
]

guardar_tabla(
    t_lasso.round(4),
    "T06_lasso_coeficientes",
    "Coeficientes del modelo de regresión logística LASSO, 2024",
    "C12",
    "¿Qué indicadores retiene LASSO y con qué signo?",
    f"Penalización L1, C = {C_LASSO:g} "
    f"(λ = {LAMBDA_LASSO:g}), seleccionado mediante "
    "validación cruzada estratificada de cinco pliegues. "
    "Coeficientes penalizados (contraídos hacia cero), sin valores p. "
    "Unidad original: 1 punto porcentual; "
    "en variables dicotómicas, pasar de 0 a 1."
)

# =============================================================
# 4. REGISTRO DE RESULTADOS
# =============================================================

clave("lasso_C", C_LASSO, "C12", "C utilizado")

clave("lasso_lambda", LAMBDA_LASSO,
      "C12", "λ = 1/C")

clave(
    "lasso_seleccionadas",
    [etq(c) for c in SELECCIONADAS],
    "C12",
    "Variables retenidas por LASSO"
)

clave(
    "lasso_ceros",
    [etq(c) for c in LASSO_VARS if c not in SELECCIONADAS],
    "C12",
    "Variables con coeficiente cero"
)

print(f"\nVariables retenidas por LASSO ({len(SELECCIONADAS)}):")
print([etq(c) for c in SELECCIONADAS])

# =============================================================
# 5. GRÁFICA DE COEFICIENTES LASSO
# =============================================================

t = t_lasso.iloc[1:].iloc[::-1]

fig, ax = plt.subplots(figsize=(8, 7))

ax.barh(
    t["Variable"],
    t["Coeficiente (1 DE)"],
    color=np.where(
        t["Coeficiente (1 DE)"] > 0,
        VERDE,
        np.where(
            t["Coeficiente (1 DE)"] < 0,
            ROJO,
            "#cccccc"
        )
    ),
    height=0.6
)

ax.axvline(0, color="black", lw=0.8)
ax.tick_params(axis="y", labelsize=8.5)
ax.set_xlabel("Coeficiente LASSO (por 1 DE)")

fig.tight_layout()

guardar_figura(
    fig,
    "F09_lasso_coeficientes",
    f"Coeficientes del modelo LASSO, 2024 (C = {C_LASSO:g})",
    "C12",
    "¿Qué variables conserva LASSO y en qué dirección se asocian con el éxito?",
    "Verde: coeficiente positivo; rojo: negativo; "
    "las variables con coeficiente cero aparecen sin barra."
)


# %%
# [C12A] Diagnóstico de C para LASSO: validación cruzada SOLO con 2024
# Este diagnóstico NO altera C_LASSO ni el modelo ya ajustado en C12.
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, log_loss

CS_CANDIDATOS = np.logspace(-2, 2, 17)
CV_C_FOLDS, CV_C_REPETICIONES = 5, 5
cv_c = RepeatedStratifiedKFold(n_splits=CV_C_FOLDS, n_repeats=CV_C_REPETICIONES, random_state=SEMILLA)
X_c2024 = df24.loc[y24.index, LASSO_VARS].copy()
y_c2024 = y24.to_numpy(dtype=int)
resultados_cv = []
for c in CS_CANDIDATOS:
    pipe = Pipeline([
        ('imputar', SimpleImputer(strategy='median')),
        ('escalar', StandardScaler()),
        ('modelo', crear_logit_l1(C=float(c)))
    ])
    res = cross_validate(pipe, X_c2024, y_c2024, cv=cv_c,
                         scoring={'AUC':'roc_auc', 'NegLogLoss':'neg_log_loss'}, n_jobs=1,
                         error_score='raise')
    resultados_cv.append({'C': float(c), 'AUC media CV': res['test_AUC'].mean(),
                          'AUC DE CV': res['test_AUC'].std(ddof=1),
                          'Log-loss media CV': -res['test_NegLogLoss'].mean(),
                          'Log-loss DE CV': res['test_NegLogLoss'].std(ddof=1)})
t_cv_c = pd.DataFrame(resultados_cv)
# Se privilegia la log-loss para estudiar probabilidades (menor = mejor).
c_sugerido = float(t_cv_c.loc[t_cv_c['Log-loss media CV'].idxmin(), 'C'])
guardar_tabla(t_cv_c.round(5), 'TA5_validacion_C_lasso',
    'Validación cruzada de intensidad de penalización LASSO (solo 2024)', 'C12A',
    '¿Cómo cambia el desempeño interno del modelo al variar C?',
    '5 folds estratificados × 5 repeticiones. Escalado e imputación DENTRO de cada fold.')
fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(t_cv_c['C'], t_cv_c['Log-loss media CV'], marker='o', color=COLOR['LASSO'], label='Log-loss media CV')
ax.fill_between(t_cv_c['C'].to_numpy(),
                (t_cv_c['Log-loss media CV']-t_cv_c['Log-loss DE CV']).to_numpy(),
                (t_cv_c['Log-loss media CV']+t_cv_c['Log-loss DE CV']).to_numpy(),
                color=COLOR['LASSO'], alpha=.12, label='± 1 DE entre folds')
ax.axvline(C_LASSO, ls='--', color=COLOR['MLE'], label=f'C actual = {C_LASSO:g}')
ax.axvline(c_sugerido, ls=':', color='black', label=f'Mínimo CV = {c_sugerido:.3g}')
ax.set_xscale('log'); ax.set_xlabel('C (mayor C implica menor penalización L1)')
ax.set_ylabel('Log-loss de validación (menor es mejor)'); ax.legend(fontsize=8)
fig.tight_layout()
guardar_figura(fig, 'FA5_validacion_C_lasso', 'Selección diagnóstica de C mediante validación cruzada de 2024',
               'C12A', '¿Cómo responde la log-loss a la intensidad de la penalización?')
clave('C_sugerido_cv_2024', c_sugerido, 'C12A', 'C con menor log-loss media de validación interna')
if not np.isclose(c_sugerido, C_LASSO):
    advertir(f'C={C_LASSO} es la especificación vigente, pero la validación interna favorece C={c_sugerido:.3g}. '
             'No se reemplaza automáticamente: revisar antes de congelar modelos y evaluar 2025.')


# %%
# [C12B] Estabilidad de selección por bootstrap en 2024 (no usa 2025)
# Diagnóstico condicional al C vigente; no cambia el ajuste de producción ni afirma significancia.
N_BOOT_SELECCION = 500      # aumentar a 1000+ para la versión definitiva
rng_sel = np.random.default_rng(SEMILLA)
X_boot_base = df24.loc[y24.index, LASSO_VARS].copy().reset_index(drop=True)
y_boot_base = y24.to_numpy(dtype=int)
selecciones = np.zeros((N_BOOT_SELECCION, len(LASSO_VARS)), dtype=int)
coef_boot = np.full((N_BOOT_SELECCION, len(LASSO_VARS)), np.nan)
validos = 0
for b in range(N_BOOT_SELECCION):
    idx = rng_sel.integers(0, len(y_boot_base), len(y_boot_base))
    if np.unique(y_boot_base[idx]).size < 2:
        continue
    pipe_b = Pipeline([('imputar', SimpleImputer(strategy='median')),
                       ('escalar', StandardScaler()),
                       ('modelo', crear_logit_l1(C=C_LASSO))])
    # Si hay una columna constante en el remuestreo, StandardScaler la deja en cero.
    pipe_b.fit(X_boot_base.iloc[idx], y_boot_base[idx])
    beta_b = pipe_b.named_steps['modelo'].coef_[0]
    seleccion_b = np.abs(beta_b) > 1e-7
    selecciones[validos] = seleccion_b.astype(int)
    coef_boot[validos] = beta_b
    validos += 1
if validos == 0: raise RuntimeError('Ningún remuestreo bootstrap contiene ambas clases')
t_sel = pd.DataFrame({'Variable': [etq(c) for c in LASSO_VARS],
                      'Frecuencia selección': selecciones[:validos].mean(axis=0),
                      'Coeficiente mediano': np.nanmedian(coef_boot[:validos], axis=0),
                      'Seleccionada en ajuste original': [c in SELECCIONADAS for c in LASSO_VARS]})
t_sel = t_sel.sort_values('Frecuencia selección', ascending=False)
guardar_tabla(t_sel.round(4), 'TA6_estabilidad_bootstrap',
              'Frecuencia de selección LASSO mediante bootstrap (entrenamiento 2024)', 'C12B',
              '¿Son estables las variables retenidas al remuestrear bancos?',
              f'{validos} réplicas válidas; C fijo = {C_LASSO:g}. No son p-valores.')
fig, ax = plt.subplots(figsize=(9, max(4, .35*len(t_sel)+1)))
tmp = t_sel.iloc[::-1]
ax.barh(tmp['Variable'], 100*tmp['Frecuencia selección'], color=COLOR['LASSO'])
ax.set_xlim(0, 100); ax.set_xlabel('Remuestreos que retuvieron la variable (%)')
ax.tick_params(axis='y', labelsize=8)
fig.tight_layout()
guardar_figura(fig, 'FA6_estabilidad_lasso', 'Estabilidad de selección de indicadores en LASSO, 2024',
               'C12B', '¿Cuáles indicadores se seleccionan consistentemente?')
clave('bootstrap_validos', validos, 'C12B', 'Número de remuestreos bootstrap válidos')


# %%
from sklearn.metrics import precision_recall_curve, average_precision_score, brier_score_loss
N=globals()
y24_arr=y24.astype(int).values
banks24=df24.loc[y24.index,'Banco'].tolist()
mask25=df25['ROE_COD'].notna()
y25=df25.loc[mask25,'ROE_COD'].astype(int).values
banks25=df25.loc[mask25,'Banco'].tolist()
out=OUT

# fit M1/M2/M3 with same methodology as before
models={
 'M1':['Liquidez_Inmediata','Morosidad_Vencidos'],
 'M2':['Liquidez_Inmediata','Eficiencia_Operativa'],
 'M3':['Liquidez_Inmediata','Estabilidad_Depositos'],
}
store={}
for mod, vars in models.items():
    prep=N['Preprocesador']().fit(df24.loc[y24.index,vars])
    X24=prep.transform(df24.loc[y24.index,vars])
    fit=N['ajustar_logit'](X24,y24)
    p24=np.asarray(fit['p'], float)
    p25=np.asarray(N['predecir_logit'](fit, prep.transform(df25.loc[mask25, vars])), float)
    store[mod]={'vars':vars,'prep':prep,'fit':fit,'p24':p24,'p25':p25,
                'm24':N['metricas'](y24_arr,p24), 'm25':N['metricas'](y25,p25)}

# LASSO preds from executed C12
P24_LASSO=N['lr'].predict_proba(N['X24_scaled'])[:,1]
P25_LASSO=N['lr'].predict_proba(pd.DataFrame(N['scaler_lasso'].transform(df25.loc[mask25, N['LASSO_VARS']]), columns=N['LASSO_VARS']))[:,1]
store['LASSO']={'vars':N['SELECCIONADAS'], 'p24':P24_LASSO, 'p25':P25_LASSO,
                'm24':N['metricas'](y24_arr,P24_LASSO), 'm25':N['metricas'](y25,P25_LASSO)}

# Determine best two traditional: M1 and M2 by prior rationale
best_trad=['M1','M2']
compare=['M1','M2','LASSO']

# Save metrics
rows=[]
for mod in compare:
    m=store[mod]['m25']
    rows.append({'Modelo':mod,
                 'Variables': ' + '.join(store[mod]['vars']) if mod!='LASSO' else ', '.join([N['etq'](v) for v in store[mod]['vars']]),
                 **{k:round(float(m[k]),3) for k in ['VP','FP','FN','VN','Exactitud (accuracy)','Precisión','Sensibilidad (recall)','Especificidad','F1','Exactitud balanceada','AUC']}})
pd.DataFrame(rows).to_csv(out/'tabla_metricas_2025_lasso_vs_m1_m2.csv', index=False, encoding='utf-8-sig')

rows=[]
for mod in compare:
    for k in ['Exactitud (accuracy)','Precisión','Sensibilidad (recall)','Especificidad','F1','AUC']:
        rows.append({'Modelo':mod,'Métrica':k,'2024 (entrenamiento)':round(float(store[mod]['m24'][k]),3), '2025 (prueba)':round(float(store[mod]['m25'][k]),3)})
pd.DataFrame(rows).to_csv(out/'tabla_train_test_lasso_vs_m1_m2.csv', index=False, encoding='utf-8-sig')

# prediction-level datasets
pred_rows=[]
for year, banks, y_true, key in [('2024', banks24, y24_arr, 'p24'), ('2025', banks25, y25, 'p25')]:
    for mod in ['M1','M2','M3','LASSO']:
        p=store[mod][key]
        pred=(p>=0.5).astype(int)
        for b,yt,pp,yp in zip(banks,y_true,p,pred):
            if yt==1 and yp==1: cls='VP'
            elif yt==0 and yp==0: cls='VN'
            elif yt==0 and yp==1: cls='FP'
            else: cls='FN'
            pred_rows.append({'Año':year,'Banco':b,'Modelo':mod,'Real':int(yt),'Probabilidad':float(pp),'Predicho':int(yp),'Clasificación':cls})
preds=pd.DataFrame(pred_rows)
preds.to_csv(out/'predicciones_lasso_vs_m1_m2.csv', index=False, encoding='utf-8-sig')


print('Tablas 9 y 10 calculadas con 2025 (sin reentrenar).')


# %%
# bank aliases
alias={
 'BAC INTERNATIONAL BANK INC.':'BAC International Bank','BANCO  PICHINCHA  PANAMÁ, S. A.':'Banco Pichincha Panamá','BANCO ALIADO, S.A.':'Banco Aliado','BANCO AZTECA (PANAMÁ) S.A.':'Banco Azteca','BANCO DAVIVIENDA (PANAMÁ), S.A.':'Banco Davivienda','BANCO DELTA, S.A.':'Banco Delta','BANCO FICOHSA (PANAMÁ), S. A.':'Banco Ficohsa','BANCO GENERAL, S.A.':'Banco General','BANCO INTERNACIONAL DE COSTA RICA, S.A.':'BICSA','BANCO LA HIPOTECARIA, S. A.':'Banco La Hipotecaria','BANCO LAFISE PANAMÁ, S.A.':'Banco Lafise Panamá','BANCO LATINOAMERICANO DE COMERCIO EXTERIOR, S.A. (BLADEX)':'BLADEX','BANCO NACIONAL DE PANAMÁ':'Banco Nacional de Panamá','BANCO PRIVAL, S.A.':'Banco Prival','BANESCO (PANAMÁ), S.A.':'Banesco','BANISI, S.A.':'Banisi','BANISTMO, S.A.':'Banistmo','BBP BANK, S.A.':'BBP Bank','BCT BANK INTERNATIONAL, S.A.':'BCT Bank','BI-BANK, S.A.':'Bi-Bank','CAJA DE AHORROS':'Caja de Ahorros','CANAL BANK S.A.':'Canal Bank','CREDICORP BANK, S.A.':'Credicorp Bank','GLOBAL BANK CORPORATION':'Global Bank','MERCANTIL BANCO, S. A.':'Mercantil Banco','METROBANK, S.A.':'Metrobank','MMG BANK CORPORATION':'MMG Bank','MULTIBANK INC.':'Multibank','ST. GEORGES BANK & COMPANY, INC.':'St. Georges Bank','TOWERBANK INTERNATIONAL, INC.':'Towerbank','UNIBANK, S.A.':'Unibank'}

# plotting
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.family':'DejaVu Sans','savefig.dpi':300,'figure.dpi':140,'axes.spines.top':False,'axes.spines.right':False})
cat_colors={'VP':'#23885F','VN':'#286AB3','FP':'#B83F3F','FN':'#DA920E'}
markers={'M1':'^','M2':'s','LASSO':'o','M3':'o'}
label_names={'M1':'M1: Liquidez + Morosidad','M2':'M2: Liquidez + Eficiencia','LASSO':'LASSO'}

# Updated training graph for traditional models only, bigger and same x line
preds24_mle=preds[(preds['Año']=='2024') & (preds['Modelo'].isin(['M1','M2','M3']))].copy()
order=[b for b in banks24]
labels=[alias.get(b,b) for b in order]
fig, ax=plt.subplots(figsize=(15.5,6.8))
fig.subplots_adjust(left=.055,right=.985,bottom=.31,top=.83)
base=np.arange(len(order))
for mod in ['M1','M2','M3']:
    a=preds24_mle[preds24_mle['Modelo']==mod].set_index('Banco').loc[order].reset_index()
    x=base  # same vertical line for each bank
    for cls in ['VP','VN','FP','FN']:
        mask=a['Clasificación'].eq(cls).to_numpy()
        ax.scatter(x[mask], a.loc[mask,'Probabilidad'], marker=markers[mod], s=82, c=cat_colors[cls], edgecolor='white', linewidth=.65, alpha=.97)
ax.axhline(0.5, color='#333333', ls='--', lw=1.25)
ax.text(len(order)-0.25,0.515,'Umbral 0.5',ha='right',va='bottom',fontsize=9,color='#444')
ax.set_xlim(-0.6,len(order)-0.4); ax.set_ylim(-0.03,1.04)
ax.set_ylabel('Probabilidad estimada de ROE > 10 %', fontsize=11)
ax.set_xlabel('Banco', fontsize=11)
ax.set_xticks(base); ax.set_xticklabels(labels, rotation=75, ha='right', fontsize=8.5)
ax.grid(axis='y', color='#e0e4e7', linestyle=':', linewidth=.8)
ax.grid(axis='x', color='#eef1f3', linestyle='-', linewidth=.45, alpha=.9); ax.set_axisbelow(True)
model_handles=[Line2D([0],[0], marker=markers[k], color='#6a6a6a', linestyle='None', markersize=8, label=f'{k}: {lab}') for k,lab in [('M1','Liquidez + Morosidad'),('M2','Liquidez + Eficiencia'),('M3','Liquidez + Depósitos')]]
class_handles=[Line2D([0],[0], marker='o', color=cat_colors[k], linestyle='None', markersize=8, label=f'{k}: {v}') for k,v in [('VP','verdadero positivo'),('VN','verdadero negativo'),('FP','falso positivo'),('FN','falso negativo')]]
fig.suptitle('Distribución comparativa de las predicciones por banco · entrenamiento 2024', fontsize=14, fontweight='bold', y=.98)
fig.legend(handles=model_handles+class_handles, loc='upper center', bbox_to_anchor=(0.5,0.935), ncol=4, frameon=False, fontsize=8.5, columnspacing=1.3, handletextpad=.5)
fig.savefig(FIG/'G08_predicciones_M1_M2_M3_2024.png', bbox_inches='tight', facecolor='white')
plt.close(fig)

# LASSO 2024 separate matrix and roc
m=store['LASSO']['m24']; cm=np.array([[m['VN'],m['FP']],[m['FN'],m['VP']]])
fig, ax=plt.subplots(figsize=(4.3,4.0))
ax.imshow(cm, cmap=ListedColormap(['#ECF5F1','#D6ECE2','#B9DCCD','#89BD9F','#4C9073']), vmin=0, vmax=20)
labels2=[['VN','FP'],['FN','VP']]
for i in range(2):
    for j in range(2):
        ax.text(j,i,f"{cm[i,j]}\n{labels2[i][j]}",ha='center',va='center',fontsize=14,fontweight='bold',color='#17382d')
ax.set_xticks([0,1],['ROE ≤ 10%','ROE > 10%'],fontsize=9); ax.set_yticks([0,1],['ROE ≤ 10%','ROE > 10%'],fontsize=9)
ax.set_xlabel('Clasificación predicha', fontsize=10); ax.set_ylabel('Clasificación observada', fontsize=10)
ax.set_title('Modelo LASSO · entrenamiento 2024', fontsize=12, fontweight='bold')
ax.axvline(.5,c='white',lw=2); ax.axhline(.5,c='white',lw=2)
fig.savefig(FIG/'G12_LASSO_matriz_2024.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

fig, ax=plt.subplots(figsize=(5.2,4.3))
fpr,tpr,_=roc_curve(y24_arr, store['LASSO']['p24']); auc=roc_auc_score(y24_arr, store['LASSO']['p24'])
ax.plot(fpr,tpr,lw=2.5,color='#1baf7a',label=f'LASSO (AUC = {auc:.3f})'); ax.plot([0,1],[0,1],ls='--',color='#999',lw=1.2,label='Clasificador aleatorio')
ax.set_xlabel('Tasa de falsos positivos (1 − especificidad)', fontsize=10); ax.set_ylabel('Tasa de verdaderos positivos (sensibilidad)', fontsize=10)
ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.set_title('Curva ROC del modelo LASSO · entrenamiento 2024', fontsize=12, fontweight='bold'); ax.grid(alpha=.24, linestyle=':'); ax.legend(loc='lower right', frameon=False, fontsize=8.8)
fig.savefig(FIG/'G13_LASSO_ROC_2024.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# 2025 comparison matrices (3 models)
fig, axes=plt.subplots(1,3, figsize=(11.8,3.8)); fig.subplots_adjust(left=.04,right=.985,bottom=.17,top=.78,wspace=.30)
for ax, mod in zip(axes, compare):
    m=store[mod]['m25']; cm=np.array([[m['VN'],m['FP']],[m['FN'],m['VP']]])
    ax.imshow(cm, cmap=ListedColormap(['#ECF5F1','#D6ECE2','#B9DCCD','#89BD9F','#4C9073']), vmin=0, vmax=21)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{cm[i,j]}\n{labels2[i][j]}",ha='center',va='center',fontsize=13,fontweight='bold',color='#17382d')
    ax.set_xticks([0,1],['No supera','Supera'],fontsize=8.8); ax.set_yticks([0,1],['No supera','Supera'],fontsize=8.8)
    ax.set_xlabel('Clasificación predicha', fontsize=9)
    ax.set_title(label_names[mod], fontsize=10.8, fontweight='bold')
    if ax is axes[0]: ax.set_ylabel('Clasificación observada', fontsize=9)
    ax.axvline(.5,c='white',lw=2); ax.axhline(.5,c='white',lw=2)
fig.suptitle('Matrices de confusión comparativas · prueba 2025', fontsize=13, fontweight='bold', y=.96)
fig.savefig(FIG/'G15_matrices_M1_M2_LASSO_2025.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# ROC 2025 compare
colors={'M1':'#2C659A','M2':'#853E8D','LASSO':'#1baf7a'}
fig, ax=plt.subplots(figsize=(6.3,4.8))
for mod in compare:
    p=store[mod]['p25']; fpr,tpr,_=roc_curve(y25,p); auc=roc_auc_score(y25,p)
    ax.plot(fpr,tpr,lw=2.4,color=colors[mod],label=f"{label_names[mod]} (AUC = {auc:.3f})")
ax.plot([0,1],[0,1],ls='--',color='#9AA1A7',lw=1.2,label='Clasificador aleatorio')
ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.set_xlabel('Tasa de falsos positivos (1 − especificidad)', fontsize=10); ax.set_ylabel('Tasa de verdaderos positivos (sensibilidad)', fontsize=10)
ax.set_title('Curvas ROC comparativas · prueba 2025', fontsize=12.5, fontweight='bold'); ax.grid(alpha=.24, linestyle=':'); ax.legend(loc='lower right', fontsize=8.4, frameon=False)
fig.savefig(FIG/'G16_ROC_M1_M2_LASSO_2025.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# prediction comparison 2025, larger, same x line
preds25=preds[(preds['Año']=='2025') & (preds['Modelo'].isin(compare))].copy(); order=banks25; labels=[alias.get(b,b) for b in order]
fig, ax=plt.subplots(figsize=(15.8,7.0)); fig.subplots_adjust(left=.055,right=.985,bottom=.31,top=.80)
base=np.arange(len(order))
for mod in compare:
    a=preds25[preds25['Modelo']==mod].set_index('Banco').loc[order].reset_index(); x=base
    for cls in ['VP','VN','FP','FN']:
        mask=a['Clasificación'].eq(cls).to_numpy()
        ax.scatter(x[mask], a.loc[mask,'Probabilidad'], marker=markers[mod], s=82, c=cat_colors[cls], edgecolor='white', linewidth=.65, alpha=.97)
ax.axhline(0.5, color='#333333', ls='--', lw=1.25); ax.text(len(order)-0.25,0.515,'Umbral 0.5',ha='right',va='bottom',fontsize=9,color='#444')
ax.set_xlim(-0.6,len(order)-0.4); ax.set_ylim(-0.03,1.04)
ax.set_ylabel('Probabilidad estimada de ROE > 10 %', fontsize=11); ax.set_xlabel('Banco', fontsize=11)
ax.set_xticks(base); ax.set_xticklabels(labels, rotation=75, ha='right', fontsize=8.5)
ax.grid(axis='y', color='#e0e4e7', linestyle=':', linewidth=.8); ax.grid(axis='x', color='#eef1f3', linestyle='-', linewidth=.45, alpha=.9); ax.set_axisbelow(True)
model_handles=[Line2D([0],[0], marker=markers[k], color='#6a6a6a', linestyle='None', markersize=8, label=label_names[k]) for k in compare]
class_handles=[Line2D([0],[0], marker='o', color=cat_colors[k], linestyle='None', markersize=8, label=f'{k}: {v}') for k,v in [('VP','verdadero positivo'),('VN','verdadero negativo'),('FP','falso positivo'),('FN','falso negativo')]]
fig.suptitle('Distribución comparativa de las predicciones por banco · prueba 2025', fontsize=14, fontweight='bold', y=.98)
fig.legend(handles=model_handles+class_handles, loc='upper center', bbox_to_anchor=(0.5,0.93), ncol=4, frameon=False, fontsize=8.5, columnspacing=1.3, handletextpad=.5)
fig.savefig(FIG/'G17_predicciones_M1_M2_LASSO_2025_simple.png', bbox_inches='tight', facecolor='white'); plt.close(fig)

# Calibration + PR 2025 for 3 models
fig, axes=plt.subplots(1,2, figsize=(12,4.8)); limits=np.linspace(0,1,5)
metric_rows=[]
for mod in compare:
    p=np.asarray(store[mod]['p25'], float); bins=np.clip(np.digitize(p, limits[1:-1]),0,3); pts=[]
    for k in range(4):
        mask=bins==k
        if mask.any():
            pts.append({'Modelo':mod, 'Probabilidad media':float(p[mask].mean()), 'Proporción observada':float(y25[mask].mean())})
    d=pd.DataFrame(pts)
    axes[0].plot(d['Probabilidad media'], d['Proporción observada'], marker=markers[mod], label=label_names[mod], color=colors.get(mod,'#1baf7a'))
    precision, recall, _ = precision_recall_curve(y25, p); ap=average_precision_score(y25,p)
    axes[1].step(recall, precision, where='post', color=colors.get(mod,'#1baf7a'), label=f"{label_names[mod]} (AP = {ap:.3f})", lw=2)
    metric_rows.append({'Modelo':mod,'Brier Score':brier_score_loss(y25,p),'Average Precision (AP)':ap})
axes[0].plot([0,1],[0,1],'--', color='gray', lw=1, label='Calibración perfecta'); axes[0].set(xlim=(0,1),ylim=(0,1),xlabel='Probabilidad media predicha',ylabel='Fracción observada ROE > 10%',title='Calibración descriptiva (4 intervalos)')
axes[1].axhline(np.mean(y25), ls='--', color='gray', label=f'Prevalencia = {np.mean(y25):.3f}'); axes[1].set(xlim=(0,1),ylim=(0,1.03),xlabel='Sensibilidad (recall)',ylabel='Precisión',title='Curvas Precision–Recall')
for ax in axes: ax.legend(fontsize=8); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(FIG/'G18_calibracion_PrecisionRecall_2025.png', bbox_inches='tight', facecolor='white'); plt.close(fig)
pd.DataFrame(metric_rows).round(4).to_csv(TAB/'T11_brier_AP_2025.csv', index=False, encoding='utf-8-sig')


print('Matrices, ROC, calibración y Precision–Recall guardadas.')


# %%
P=preds.copy()  # banco, probabilidad, clase, año y modelo; construidos en esta misma ejecución
colors={'VP':'#22875D','VN':'#2868B1','FP':'#B6443F','FN':'#D8900B'}
markers={'M1':'^','M2':'s','M3':'o','LASSO':'o'}
models_names={'M1':'M1: Liquidez + Morosidad','M2':'M2: Liquidez + Eficiencia','M3':'M3: Liquidez + Depósitos','LASSO':'LASSO'}

def make_bank_fig(year,models,file):
 data=P[P['Año'].astype(str)==str(year)]
 order=data[data['Modelo']==models[0]]['Banco'].tolist()
 n=len(order)
 parts=[order[:(n+1)//2],order[(n+1)//2:]]
 labels=['(primera parte del listado)', '(segunda parte del listado)']
 # consistent x coordinate for all models for each bank, no shifts
 fig,axes=plt.subplots(2,1,figsize=(8.8,11.8),sharey=True)
 fig.subplots_adjust(left=.11,right=.982,top=.83,bottom=.08,hspace=1.0)
 for ax,part,tag in zip(axes,parts,labels):
  x=np.arange(len(part))
  for mod in models:
   a=data[data['Modelo']==mod].set_index('Banco').loc[part].reset_index()
   for typ in ['VN','VP','FP','FN']:
    mask=a['Clasificación'].eq(typ).values
    ax.scatter(x[mask],a.loc[mask,'Probabilidad'],s=74 if mod!='LASSO' else 75,
               marker=markers[mod],color=colors[typ],edgecolor='white',lw=.75,alpha=.92,zorder=4)
  ax.axhline(.5,color='#555',ls='--',lw=1.1,zorder=2)
  ax.set_xlim(-.55,len(part)-.45);ax.set_ylim(-.025,1.035)
  ax.set_xticks(x)
  ax.set_xticklabels([alias.get(k,k.title()) for k in part],rotation=62,ha='right',fontsize=9.3)
  ax.tick_params(axis='x',length=0)
  ax.set_yticks(np.arange(0,1.01,.2))
  ax.set_ylabel('Probabilidad de ROE > 10 %',fontsize=10)
  ax.set_title(tag,fontsize=9.5,color='#555',pad=5)
  ax.grid(axis='y',alpha=.26,linestyle=':',linewidth=.8)
  ax.grid(axis='x',alpha=.12,linewidth=.7)
  ax.set_axisbelow(True)
  ax.text(max(1,len(part)-1),.515,'Umbral 0.5',ha='right',fontsize=8,color='#555')
 # separate legends in fixed two rows
 handles_m=[Line2D([0],[0],marker=markers[m],color='#777',linestyle='None',label=models_names[m],markersize=8) for m in models]
 handles_c=[Line2D([0],[0],marker='o',color=colors[cls],linestyle='None',label=cls+': '+txt,markersize=8) for cls,txt in [('VP','verdadero positivo'),('VN','verdadero negativo'),('FP','falso positivo'),('FN','falso negativo')]]
 fig.suptitle(f'Distribución comparativa de las predicciones por banco · {year}',y=.99,fontsize=12.8,fontweight='bold')
 fig.legend(handles_m, [h.get_label() for h in handles_m],ncol=len(models),loc='upper center',bbox_to_anchor=(.5,.948),frameon=False,fontsize=9,columnspacing=1.4)
 fig.legend(handles_c, [h.get_label() for h in handles_c],ncol=4,loc='upper center',bbox_to_anchor=(.5,.906),frameon=False,fontsize=8.8,columnspacing=1.25)
 # explanatory note belongs in Word caption
 fig.savefig(FIG/file,bbox_inches='tight',facecolor='white');plt.close(fig)
 print('created',file)

make_bank_fig('2024',['M1','M2','M3'],'G08_predicciones_M1_M2_M3_2024.png')
make_bank_fig('2025',['M1','M2','LASSO'],'G17_predicciones_M1_M2_LASSO_2025.png')

# LASSO 2024, reuse two-part graph with 1 model
make_bank_fig('2024',['LASSO'],'G14_predicciones_LASSO_2024.png')


# %% [markdown]
# ## 4.6 — Evaluación temporal 2025 e intervalos descriptivos
# 
# En 2025 se evalúan únicamente **M1, M2 y LASSO** con los parámetros entrenados y estandarizados con 2024. Los intervalos de Wilson y de bootstrap para el AUC se interpretan como diagnósticos descriptivos de sensibilidad a los datos; no implican que el censo bancario sea una muestra aleatoria.

# %%
from statsmodels.stats.proportion import proportion_confint
import numpy as np
df=preds.copy()
rng=np.random.default_rng(43)
rows=[]
for model in ['M1','M2','LASSO']:
 a=df[(df['Año'].astype(str)=='2025')&(df['Modelo']==model)]
 y=a['Real'].to_numpy();probs=a['Probabilidad'].to_numpy()
 n=len(y); pred=(probs>=.5)
 vp=((y==1)&(pred==1)).sum(); vn=((y==0)&(pred==0)).sum(); fp=((y==0)&(pred==1)).sum();fn=((y==1)&(pred==0)).sum()
 for key,success,total in [('Exactitud',vp+vn,n),('Sensibilidad',vp,vp+fn),('Especificidad',vn,vn+fp),('Precisión',vp,vp+fp)]:
  li,ls=proportion_confint(success,total,alpha=.05,method='wilson')
  rows.append((model,key,success/total,li,ls,'Wilson',total))
 pos=np.flatnonzero(y);neg=np.flatnonzero(y==0)
 values=[]
 for rep in range(2000):
  ids=np.r_[rng.choice(pos,size=len(pos),replace=True),rng.choice(neg,size=len(neg),replace=True)]
  values.append(roc_auc_score(y[ids],probs[ids]))
 lo,hi=np.quantile(values,[.025,.975])
 rows.append((model,'AUC',roc_auc_score(y,probs),lo,hi,'Bootstrap estratificado',n))
df2=pd.DataFrame(rows,columns=['Modelo','Métrica','Estimación','IC inferior','IC superior','Procedimiento','Denominador'])
df2.to_csv(TAB/'T12_intervalos_2025.csv',index=False,encoding='utf-8-sig')
print(df2.round(3).to_string(index=False))


# %% [markdown]
# ## 4.7 — Comparación de coeficientes y odds ratios
# 
# En el gráfico, los modelos tradicionales incluyen IC de Wald, mientras que LASSO presenta OR penalizados, sin atribuirles p-valores ni IC convencionales.

# %%
# OR plot from actual training results M1/M2 and LASSO
coefs=coeficientes_mle.copy()
las=t_lasso.copy()
fig,axes=plt.subplots(3,1,figsize=(8.7,8.4))
fig.subplots_adjust(left=.34,right=.96,top=.92,bottom=.1,hspace=.55)
for i,mod in enumerate(['M1','M2']):
 df=coefs[(coefs['Modelo']==mod)&(~coefs['Variable'].str.contains('Intercepto'))].iloc[::-1]
 ax=axes[i]
 y=np.arange(len(df))
 ax.hlines(y,df['IC95 OR inf.'],df['IC95 OR sup.'],color=['#2C659A','#853E8D'][i],lw=2.0)
 ax.scatter(df['OR'],y,color=['#2C659A','#853E8D'][i],s=54,zorder=5)
 ax.set_yticks(y)
 ax.set_yticklabels([s.replace('Proporción de Activos No Crediticios','Liquidez Inmediata').replace('Morosidad (Préstamos Vencidos / Préstamos Totales)','Morosidad') for s in df.Variable],fontsize=9)
 ax.set_title(models_names[mod]+' · OR e IC 95 %',fontsize=10.3,pad=8)
 ax.grid(axis='x',linestyle=':',alpha=.3)
 df2=las[las['Seleccionada']=='Sí'].iloc[::-1]
y=np.arange(len(df2));ax=axes[2]
ax.scatter(df2['OR (1 DE)'],y,color='#1D9C76',s=56,zorder=5)
ax.set_yticks(y)
ax.set_yticklabels([s.replace('Proporción de Activos No Crediticios','Liquidez Inmediata').replace('Participación de Depósitos de Particulares','Depósitos de particulares') for s in df2.Variable],fontsize=9)
ax.set_title('LASSO · OR penalizados (sin intervalos de Wald)',fontsize=10.3,pad=8)
ax.grid(axis='x',linestyle=':',alpha=.3)
for ax in axes:
 ax.axvline(1,color='#888',ls='--',lw=1)
 ax.set_xscale('log')
 ax.set_xlim(.001,100)
 ax.set_xlabel('Odds ratio por una desviación estándar (escala logarítmica)',fontsize=9)
fig.suptitle('Comparación de los odds ratios estimados en 2024',fontsize=12.5,fontweight='bold',y=.99)
fig.savefig(FIG/'G19_odds_ratios_M1_M2_LASSO.png',bbox_inches='tight',facecolor='white');plt.close(fig)
print('done')


# %%
# ===== Índice de figuras y tablas del capítulo 4 =====
from shutil import copyfile
IMAGENES_WORD = {
    'Gráfica 1': 'F01_estado_sector.png',
    'Gráfica 2': 'F02_bancos_roe_mayor_10.png',
    'Gráfica 3': 'F03_bancos_roe_menor_10.png',
    'Gráfica 4': 'F04_cajas_por_grupo.png',
    'Gráfica 5': 'F05_correlacion.png',
    'Gráfica 6': 'F06_cramer.png',
    'Gráfica 7': 'G07_matrices_M1_M2_M3_2024.png',
    'Gráfica 7A': 'G07A_ROC_M1_M2_M3_2024.png',
    'Gráfica 8': 'G08_predicciones_M1_M2_M3_2024.png',
    'Gráfica 9': 'FA5_validacion_C_lasso.png',
    'Gráfica 10': 'F09_lasso_coeficientes.png',
    'Gráfica 11': 'FA6_estabilidad_lasso.png',
    'Gráfica 12': 'G12_LASSO_matriz_2024.png',
    'Gráfica 13': 'G13_LASSO_ROC_2024.png',
    'Gráfica 14': 'G14_predicciones_LASSO_2024.png',
    'Gráfica 15': 'G15_matrices_M1_M2_LASSO_2025.png',
    'Gráfica 16': 'G16_ROC_M1_M2_LASSO_2025.png',
    'Gráfica 17': 'G17_predicciones_M1_M2_LASSO_2025.png',
    'Gráfica 18': 'G18_calibracion_PrecisionRecall_2025.png',
    'Gráfica 19': 'G19_odds_ratios_M1_M2_LASSO.png',
}
# Los identificadores 7A y 1..19 constituyen 20 entradas si se cuenta la 7A.
TABLAS_WORD = {
    'Tabla 1': 'T01_cualitativas.csv',
    'Tabla 2': 'T02_continuas.csv',
    'Tabla 3': 'T03_vif.csv',
    'Tabla 4': 'T04_vif_13_depurado.csv',
    'Tabla 5': 'T05_coeficientes_tres_mle.csv',
    'Tabla 6': 'T06_ajuste_tres_mle.csv',
    'Tabla 7': 'T06_validacion_cruzada_lasso.csv',
    'Tabla 8': 'T06_lasso_coeficientes.csv',
    'Tabla 9': 'T09_metricas_2025_tres_modelos.csv',
    'Tabla 10': 'T10_train_test_tres_modelos.csv',
    'Tabla 11': 'T11_brier_AP_2025.csv',
    'Tabla 12': 'T12_intervalos_2025.csv',
}
# El script de comparación guardó tablas 9 y 10 en OUT: cópialas al directorio común.
copyfile(OUT/'tabla_metricas_2025_lasso_vs_m1_m2.csv', TAB/'T09_metricas_2025_tres_modelos.csv')
copyfile(OUT/'tabla_train_test_lasso_vs_m1_m2.csv', TAB/'T10_train_test_tres_modelos.csv')
idx_fig=[]; faltan=[]
for numero, nombre in IMAGENES_WORD.items():
    p=FIG/nombre
    if not p.is_file(): faltan.append(f'{numero}: {nombre}')
    idx_fig.append({'Elemento':numero, 'Archivo':str(p.resolve()), 'Existe':p.is_file()})
for numero,nombre in TABLAS_WORD.items():
    p=TAB/nombre
    if not p.is_file(): faltan.append(f'{numero}: {nombre}')
if faltan: raise FileNotFoundError('Hay archivos faltantes:\n'+'\n'.join(faltan))
pd.DataFrame(idx_fig).to_csv(OUT/'INDICE_GRAFICAS_CAP4.csv',index=False,encoding='utf-8-sig')
pd.DataFrame([{'Elemento':n,'Archivo':str((TAB/f).resolve())} for n,f in TABLAS_WORD.items()]).to_csv(OUT/'INDICE_TABLAS_CAP4.csv',index=False,encoding='utf-8-sig')
# Estadísticas de control; permiten contrastar rápidamente el Word.
resumen={
 'bancos_2024':len(df24), 'bancos_2025':len(df25),
 'exitos_2024':int(y24.sum()),'exitos_2025':int(y25.sum()),
 'VIF_inicial_max':float(t_vif['VIF (23 variables)'].max()),
 'VIF_depurado_max':float(tabla_vif.VIF.max()),
 'LASSO_C':float(C_LASSO), 'LASSO_variables_retenidas':SELECCIONADAS,
 'm1_auc_2025':float(store['M1']['m25']['AUC']),
 'm2_auc_2025':float(store['M2']['m25']['AUC']),
 'lasso_auc_2025':float(store['LASSO']['m25']['AUC']),
}
import json
(OUT/'RESUMEN_CONTROL.json').write_text(json.dumps(resumen,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n'+'='*80)
print('CAPÍTULO 4 EJECUTADO CORRECTAMENTE')
print('Carpeta de salida:',OUT.resolve())
print('Figuras verificadas:', len(idx_fig),'(Gráficas 1–19, incluida la 7A)')
print('Tablas verificadas:',len(TABLAS_WORD))
print(pd.DataFrame([resumen]).T.to_string(header=False))
print('='*80)


# %% [markdown]
# ## Vista ordenada de todas las tablas y gráficas del capítulo 4
# 
# La siguiente celda muestra los resultados en el orden del Word, además de guardarlos en PNG y CSV.

# %%

# VISTA COMPLETA: al ejecutar esta celda se muestran las tablas y gráficas
# en el mismo orden en que aparecen en el capítulo 4 del Word.
from IPython.display import display as mostrar, Markdown as MD, Image as Imagen
MOSTRAR_CAPITULO_COMPLETO = True
if MOSTRAR_CAPITULO_COMPLETO:
    secciones=[
        ('4.1 — Descripción del conjunto de bancos', [('Tabla 1','tabla'),('Gráfica 1','figura'),('Gráfica 2','figura'),('Gráfica 3','figura')]),
        ('4.2 — Indicadores financieros', [('Tabla 2','tabla'),('Gráfica 4','figura')]),
        ('4.3 — Correlaciones y multicolinealidad', [('Gráfica 5','figura'),('Gráfica 6','figura'),('Tabla 3','tabla'),('Tabla 4','tabla')]),
        ('4.4 — Regresión logística tradicional', [('Tabla 5','tabla'),('Tabla 6','tabla'),('Gráfica 7','figura'),('Gráfica 7A','figura'),('Gráfica 8','figura')]),
        ('4.5 — Regresión logística LASSO', [('Tabla 7','tabla'),('Gráfica 9','figura'),('Tabla 8','tabla'),('Gráfica 10','figura'),('Gráfica 11','figura'),('Gráfica 12','figura'),('Gráfica 13','figura'),('Gráfica 14','figura')]),
        ('4.6 — Evaluación y comparación temporal 2025', [('Tabla 9','tabla'),('Gráfica 15','figura'),('Gráfica 16','figura'),('Gráfica 17','figura'),('Tabla 10','tabla'),('Gráfica 18','figura'),('Tabla 11','tabla'),('Tabla 12','tabla')]),
        ('4.7 — Síntesis de resultados', [('Gráfica 19','figura')]),
    ]
    for titulo,elementos in secciones:
        mostrar(MD('## '+titulo))
        for numero,tipo in elementos:
            mostrar(MD('**'+numero+'**'))
            if tipo=='tabla':
                d=pd.read_csv(TAB/TABLAS_WORD[numero])
                mostrar(d.round(4) if hasattr(d,'round') else d)
            else:
                pfig=FIG/IMAGENES_WORD[numero]
                mostrar(Imagen(filename=str(pfig), width=1000 if numero in ['Gráfica 8','Gráfica 14','Gráfica 17'] else 800))
    mostrar(MD('**Reproducción finalizada.** Todos los archivos se encuentran en `resultados_capitulo_4`.'))


