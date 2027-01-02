import argparse
import json
import os
import re
import time
from datetime import date, timedelta

import pandas as pd
import requests


# =====================================================
# CONFIGURACION
# =====================================================

# Uso:
#   python data_retrieval.py 140                         (todos los años que falten)
#   python data_retrieval.py 140 --inicio 2024 --fin 2025
#   python data_retrieval.py 140 --reintentar            (solo los días que fallaron)
#   python data_retrieval.py 140 --inicio 2026 --actualizar   (descarga otra vez el año)

ESTACIONES = {
    139: "Santa_Catarina",
    140: "San_Bernabe",
    141: "Obispado",
    143: "ITNL",
    148: "San_Pedro",
    425: "UANL",
    426: "Monterrey_Sur"
}

AÑO_INICIAL = 2014

CARPETA_BASE = "SINAICA_Historico"

URL = "https://sinaica.inecc.gob.mx/pags/datGrafs.php"

INTENTOS = 3
ESPERA_ERROR = 5     # segundos después de un error
ESPERA_DIA = 0.15    # segundos entre cada día


NOMBRES_COLUMNAS = {
    "SO2": "dioxido_azufre",
    "NO2": "dioxido_nitrogeno",
    "O3": "ozono",
    "PM10": "particulas_PM10",
    "PM2.5": "particulas_PM25",
    "CO": "monoxido_carbono",
    "NO": "oxido_nitrico",
    "NOx": "oxidos_nitrogeno",
    "TMP": "temperatura",
    "HR": "humedad_relativa",
    "PB": "presion_barometrica",
    "PP": "precipitacion_pluvial",
    "RS": "radiacion_solar",
    "VV": "velocidad_viento",
    "DV": "direccion_viento"
}


# =====================================================
# ARCHIVOS
# =====================================================

# Los archivos de revisión van en otra carpeta, para que Station solo encuentre los datos
def rutas(estacion, año):

    nombre = ESTACIONES.get(estacion, "Estacion")
    carpeta = f"{CARPETA_BASE}/{nombre}_({estacion})"

    os.makedirs(f"{carpeta}/revisar", exist_ok=True)

    return {
        "datos": f"{carpeta}/SINAICA_estacion_{estacion}_{año}.csv",
        "fallidos": f"{carpeta}/revisar/fallidos_{año}.csv",
        "banderas": f"{carpeta}/revisar/banderas_{año}.csv"
    }


# Guarda la tabla, o borra la versión anterior si ya no hay nada que revisar
def guardar_revision(tabla, archivo):

    if len(tabla) > 0:
        tabla.to_csv(archivo, index=False)
    elif os.path.exists(archivo):
        os.remove(archivo)


# =====================================================
# DESCARGAR UN DIA
# =====================================================

# Regresa None si la descarga falló, y una tabla vacía si la estación no tiene datos ese día
# Es importante no confundirlos, porque una descarga fallida parecería una falla del sensor
def descargar_dia(estacion, fecha, parametro):

    datos = {
        "estacionId": str(estacion),
        "param": parametro,
        "fechaIni": fecha.strftime("%Y-%m-%d"),
        "rango": "1",
        "tipoDatos": "C",
        "datoBase": "1"
    }

    for intento in range(1, INTENTOS + 1):

        try:
            r = requests.post(
                URL,
                data=datos,
                headers={
                    "Referer": "https://sinaica.inecc.gob.mx/data.php?tipo=C",
                    "X-Requested-With": "XMLHttpRequest"
                },
                timeout=(20, 90)
            )
            r.raise_for_status()

            encontrado = re.search(r"var dat = (\[.*?\]);", r.text, re.S)

            if encontrado is None:
                raise ValueError("la respuesta no tiene datos")

            df = pd.DataFrame(json.loads(encontrado.group(1)))

            # A veces SINAICA regresa otro día, esas filas no son del día que se pidió
            if len(df) > 0:
                df = df[df["fecha"] == fecha.strftime("%Y-%m-%d")]

            return df

        except (requests.exceptions.RequestException, ValueError) as e:

            print(
                f"      Error {parametro} {fecha} "
                f"intento {intento}/{INTENTOS}: {type(e).__name__}"
            )

            if intento < INTENTOS:
                time.sleep(ESPERA_ERROR)

    print(f"      Falló definitivamente: {parametro} {fecha}")

    return None


# =====================================================
# DESCARGAR VARIOS DIAS
# =====================================================

# pendientes es una lista de (variable, fecha)
# Regresa una tabla con todas las filas y la lista de los días que fallaron
def descargar_dias(estacion, pendientes):

    tablas = []
    fallidos = []
    anterior = None

    for variable, fecha in pendientes:

        if anterior != (variable, fecha.month):
            print(f"    {variable}: mes {fecha.month:02d}")
            anterior = (variable, fecha.month)

        df = descargar_dia(estacion, fecha, variable)

        if df is None:
            fallidos.append((variable, fecha))
        elif len(df) > 0:
            tablas.append(df.assign(variable=variable))

        time.sleep(ESPERA_DIA)

    if len(tablas) == 0:
        return pd.DataFrame(), fallidos

    filas = pd.concat(tablas, ignore_index=True)

    filas["datetime"] = (
        pd.to_datetime(filas["fecha"])
        + pd.to_timedelta(filas["hora"].astype(int), unit="h")
    )

    return filas.drop_duplicates(["variable", "datetime"]), fallidos


# =====================================================
# CREAR TABLA MAESTRA
# =====================================================

# Una fila por hora y una columna por variable
def crear_tabla(filas, estacion):

    maestra = filas.pivot(index="datetime", columns="variable", values="valor")
    maestra = maestra.rename(columns=NOMBRES_COLUMNAS)
    maestra = maestra.reindex(columns=list(NOMBRES_COLUMNAS.values()))
    maestra = maestra.rename_axis(columns=None).sort_index().reset_index()

    maestra.insert(0, "ID", f"{estacion}_" + maestra["datetime"].dt.strftime("%Y%m%d%H"))
    maestra.insert(2, "estacion", estacion)

    return maestra


# Filas que SINAICA marcó: con una bandera (bandO) o no válidas (val distinto de 1)
def filas_marcadas(filas):

    marcadas = filas[(filas["bandO"].fillna("") != "") | (filas["val"] != 1)]

    return marcadas[["datetime", "variable", "valor", "bandO", "val"]]


def leer_tabla(archivo, fecha):

    if not os.path.exists(archivo):
        return pd.DataFrame()

    return pd.read_csv(archivo, parse_dates=[fecha])


# =====================================================
# DESCARGAR UN AÑO
# =====================================================

def crear_año(estacion, año, reintentar=False, actualizar=False):

    print("\n==============================")
    print("PROCESANDO AÑO:", año)
    print("==============================")

    archivos = rutas(estacion, año)
    existe = os.path.exists(archivos["datos"])

    # 1. Elegir los días que se van a pedir
    if reintentar:

        anteriores = leer_tabla(archivos["fallidos"], "fecha")
        pendientes = [(fila.variable, fila.fecha.date()) for fila in anteriores.itertuples()]

        if len(pendientes) == 0:
            print("No hay días fallidos")
            return

    elif existe and not actualizar:

        print("Ya existe, usa --actualizar para descargarlo otra vez")
        return

    else:

        fin = min(date(año, 12, 31), date.today())
        dias = (fin - date(año, 1, 1)).days + 1
        pendientes = [
            (variable, date(año, 1, 1) + timedelta(days=d))
            for variable in NOMBRES_COLUMNAS for d in range(dias)
        ]

    # 2. Descargar, y dar otra oportunidad al final a los días que fallaron
    filas, fallidos = descargar_dias(estacion, pendientes)

    if 0 < len(fallidos) < len(pendientes):
        print(f"\nReintentando {len(fallidos)} días fallidos")
        otras, fallidos = descargar_dias(estacion, fallidos)
        filas = pd.concat([filas, otras], ignore_index=True)

    # 3. Guardar la lista de los días que fallaron
    guardar_revision(
        pd.DataFrame(fallidos, columns=["variable", "fecha"]),
        archivos["fallidos"]
    )

    if len(fallidos) > 0:
        print(f"Fallaron {len(fallidos)} días, usa --reintentar para pedirlos otra vez")

    if len(filas) == 0:
        print("SIN DATOS NUEVOS")
        return

    # 4. Unir con lo que ya estaba guardado. Los datos nuevos tienen prioridad, y los días que
    #    fallaron conservan lo que tenían
    maestra = crear_tabla(filas, estacion)
    marcadas = filas_marcadas(filas)

    if existe:
        guardada = leer_tabla(archivos["datos"], "datetime")
        maestra = (
            maestra.set_index("datetime")
            .combine_first(guardada.set_index("datetime"))
            .reset_index()[maestra.columns]
        )

        marcadas = pd.concat([marcadas, leer_tabla(archivos["banderas"], "datetime")])
        marcadas = marcadas.drop_duplicates(["datetime", "variable"]).sort_values(["variable", "datetime"])

    maestra.to_csv(archivos["datos"], index=False)
    guardar_revision(marcadas, archivos["banderas"])

    print("\nGuardado:", archivos["datos"])
    print("Total registros:", len(maestra))
    print("Datos marcados por SINAICA:", len(marcadas))


# =====================================================
# EJECUCION HISTORICA
# =====================================================

if __name__ == "__main__":

    opciones = argparse.ArgumentParser(description="Descarga los datos horarios de una estación de SINAICA")
    opciones.add_argument("estacion", type=int, help=f"número de la estación, por ejemplo {ESTACIONES}")
    opciones.add_argument("--inicio", type=int, default=AÑO_INICIAL, help="primer año")
    opciones.add_argument("--fin", type=int, default=date.today().year, help="último año")
    opciones.add_argument("--reintentar", action="store_true", help="solo pide los días que fallaron")
    opciones.add_argument("--actualizar", action="store_true", help="descarga otra vez los años que ya existen")
    opciones = opciones.parse_args()

    for año in range(opciones.inicio, opciones.fin + 1):
        crear_año(opciones.estacion, año, opciones.reintentar, opciones.actualizar)

    print("\n==============================")
    print("PROCESO TERMINADO")
    print("==============================")
