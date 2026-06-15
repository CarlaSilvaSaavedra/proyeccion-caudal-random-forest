# ============================================================
# Modelo de proyección de caudal usando Random Forest
# Versión simplificada para ejecutar localmente
# ============================================================

import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error


# ============================================================
# 0) Configuración
# ============================================================

archivo_datos = "Datos para proyeccion.xlsx"

fecha_corte = pd.Timestamp("2025-05-31")
unidad_caudal = "m³/s"
anios_proyeccion = 5
cantidad_arboles = 500
z_95 = 1.96

columnas_originales = {
    "Fecha": "fecha",
    "SDT": "sdt",
    "NO3": "no3",
    "Turbiedad": "turbiedad",
    "Precipitaciones Arclim": "precipitaciones",
    "Temperatura Arclim": "temperatura",
    "Nieve Acumulada Arclim": "nieve_acumulada",
    "Caudal real": "caudal",
}

variables_base = [
    "caudal",
    "precipitaciones",
    "temperatura",
    "nieve_acumulada",
]

lags = (0, 1, 2, 3, 12)


# ============================================================
# 1) Cargar y limpiar datos
# ============================================================

df = pd.read_excel(archivo_datos)

columnas_faltantes = [col for col in columnas_originales if col not in df.columns]
if columnas_faltantes:
    raise ValueError(
        "Faltan columnas en el Excel: " + ", ".join(columnas_faltantes)
    )

df = df.rename(columns=columnas_originales)

df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce", dayfirst=True)
df.loc[df["fecha"].dt.year < 2000, "fecha"] = df.loc[
    df["fecha"].dt.year < 2000, "fecha"
] + pd.DateOffset(years=100)

df = df.dropna(subset=["fecha"]).sort_values("fecha")

for col in variables_base:
    df[col] = pd.to_numeric(df[col], errors="coerce")
    df[col] = df[col].interpolate("linear").ffill().bfill()


# ============================================================
# 2) Mensualizar datos
# ============================================================

df_mensual = (
    df.groupby("fecha")[variables_base]
    .mean()
    .sort_index()
)

df_mensual = df_mensual.asfreq("MS").interpolate("linear")


# ============================================================
# 3) Crear rezagos
# ============================================================

def agregar_rezagos(data, columna, rezagos):
    for lag in rezagos:
        data[f"{columna}_lag{lag}"] = data[columna].shift(lag)
    return data


for variable in variables_base:
    df_mensual = agregar_rezagos(df_mensual, variable, lags)

x_cols = [
    "caudal_lag1",
    "caudal_lag2",
    "caudal_lag3",
    "caudal_lag12",
    "precipitaciones_lag0",
    "precipitaciones_lag1",
    "precipitaciones_lag2",
    "precipitaciones_lag3",
    "precipitaciones_lag12",
    "temperatura_lag0",
    "temperatura_lag1",
    "temperatura_lag2",
    "temperatura_lag3",
    "temperatura_lag12",
    "nieve_acumulada_lag0",
    "nieve_acumulada_lag1",
    "nieve_acumulada_lag2",
    "nieve_acumulada_lag3",
    "nieve_acumulada_lag12",
]

df_modelo = df_mensual.dropna(subset=x_cols + ["caudal"]).copy()


# ============================================================
# 4) Separar datos históricos y futuros
# ============================================================

mascara_historica = df_modelo.index <= fecha_corte
mascara_futura = df_modelo.index > fecha_corte

x_hist = df_modelo.loc[mascara_historica, x_cols]
y_hist = df_modelo.loc[mascara_historica, "caudal"]

indice_futuro = df_modelo.index[
    (df_modelo.index > fecha_corte)
    & (df_modelo.index <= fecha_corte + pd.DateOffset(years=anios_proyeccion))
].copy()

if len(indice_futuro) == 0:
    raise ValueError(
        "No hay filas futuras después de fecha_corte. "
        "Revisa si tu Excel contiene datos climáticos futuros para proyectar."
    )


# ============================================================
# 5) Entrenar modelo Random Forest
# ============================================================

inicio = time.time()

modelo_rf = RandomForestRegressor(
    n_estimators=cantidad_arboles,
    max_depth=None,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1,
)

modelo_rf.fit(x_hist, y_hist)
arboles = modelo_rf.estimators_

# Ajuste histórico
predicciones_hist_arboles = np.stack([arbol.predict(x_hist) for arbol in arboles])
pred_hist = predicciones_hist_arboles.mean(axis=0)
pred_hist_serie = pd.Series(pred_hist, index=x_hist.index)

r2 = r2_score(y_hist, pred_hist)
mae = mean_absolute_error(y_hist, pred_hist)
mape = (np.abs((y_hist - pred_hist) / np.maximum(1e-9, np.abs(y_hist)))).mean() * 100

print("\n=== Métricas de ajuste histórico ===")
print(f"R²   : {r2:.4f}")
print(f"MAE  : {mae:.4f} {unidad_caudal}")
print(f"MAPE : {mape:.2f}%")


# ============================================================
# 6) Importancia de variables
# ============================================================

importancia = pd.Series(
    modelo_rf.feature_importances_,
    index=x_cols,
).sort_values(ascending=False)

importancia_pct = (100 * importancia / importancia.sum()).round(2)

print("\n=== Importancia de variables (%) ===")
print(importancia_pct.head(10).to_string())


# ============================================================
# 7) Proyección futura
# ============================================================

proyeccion = []
ic95_inf = []
ic95_sup = []

serie_caudal_extendida = df_mensual["caudal"].copy()
serie_caudal_extendida.loc[pred_hist_serie.index] = pred_hist_serie.values

for fecha in indice_futuro:
    fila = {
        "caudal_lag1": serie_caudal_extendida.get(fecha - pd.DateOffset(months=1), np.nan),
        "caudal_lag2": serie_caudal_extendida.get(fecha - pd.DateOffset(months=2), np.nan),
        "caudal_lag3": serie_caudal_extendida.get(fecha - pd.DateOffset(months=3), np.nan),
        "caudal_lag12": serie_caudal_extendida.get(fecha - pd.DateOffset(months=12), np.nan),
    }

    for variable in ["precipitaciones", "temperatura", "nieve_acumulada"]:
        fila[f"{variable}_lag0"] = df_mensual.at[fecha, variable]
        fila[f"{variable}_lag1"] = df_mensual[variable].shift(1).get(fecha, np.nan)
        fila[f"{variable}_lag2"] = df_mensual[variable].shift(2).get(fecha, np.nan)
        fila[f"{variable}_lag3"] = df_mensual[variable].shift(3).get(fecha, np.nan)
        fila[f"{variable}_lag12"] = df_mensual[variable].shift(12).get(fecha, np.nan)

    x_futuro = pd.DataFrame([fila], columns=x_cols)

    pred_arboles = np.stack([arbol.predict(x_futuro)[0] for arbol in arboles])
    media = pred_arboles.mean()
    desviacion = pred_arboles.std()

    proyeccion.append(media)
    ic95_inf.append(max(0.0, media - z_95 * desviacion))
    ic95_sup.append(media + z_95 * desviacion)

    serie_caudal_extendida.loc[fecha] = media

proyeccion_serie = pd.Series(proyeccion, index=indice_futuro)
ic95_inf_serie = pd.Series(ic95_inf, index=indice_futuro)
ic95_sup_serie = pd.Series(ic95_sup, index=indice_futuro)

tiempo_total = time.time() - inicio
print(f"\nTiempo total de ejecución: {tiempo_total:.2f} segundos")


# ============================================================
# 8) Exportar resultados
# ============================================================

os.makedirs("outputs", exist_ok=True)

resultado_historico = pd.DataFrame({
    "fecha": y_hist.index,
    "caudal_observado": y_hist.values,
    "caudal_ajustado_rf": pred_hist_serie.loc[y_hist.index].values,
})

resultado_futuro = pd.DataFrame({
    "fecha": proyeccion_serie.index,
    "caudal_proyectado_rf": proyeccion_serie.values,
    "ic95_inf": ic95_inf_serie.values,
    "ic95_sup": ic95_sup_serie.values,
})

resultado_historico.to_excel("outputs/ajuste_caudal_rf.xlsx", index=False)
resultado_futuro.to_excel("outputs/proyeccion_caudal_rf.xlsx", index=False)

print("\nArchivos exportados:")
print("outputs/ajuste_caudal_rf.xlsx")
print("outputs/proyeccion_caudal_rf.xlsx")


# ============================================================
# 9) Gráficos principales
# ============================================================

plt.figure(figsize=(12, 6))
plt.plot(y_hist.index, y_hist, label="Caudal observado", linewidth=2)
plt.plot(pred_hist_serie.index, pred_hist_serie, label="Ajuste histórico RF", linestyle="--", linewidth=2)
plt.plot(proyeccion_serie.index, proyeccion_serie, label="Proyección RF", linewidth=2)
plt.fill_between(
    proyeccion_serie.index,
    ic95_inf_serie,
    ic95_sup_serie,
    alpha=0.3,
    label="Intervalo 95%",
)
plt.title("Proyección de caudal - Random Forest")
plt.xlabel("Fecha")
plt.ylabel(f"Caudal ({unidad_caudal})")
plt.grid(True)
plt.legend()
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
plt.gca().xaxis.set_major_locator(mdates.YearLocator(base=2))
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
importancia_pct.head(10).iloc[::-1].plot(kind="barh")
plt.title("Importancia de variables - Random Forest")
plt.xlabel("Importancia (%)")
plt.ylabel("Variables")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
