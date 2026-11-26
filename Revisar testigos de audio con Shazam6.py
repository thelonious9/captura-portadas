import os
import sys
import shutil
import tempfile
import tkinter as tk
from tkinter import filedialog
import pandas as pd
import numpy as np
import librosa

def seleccionar_rutas():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    print("=== CONFIGURACIÓN DE MONITOREO POR CORRELACIÓN AUTO-CALIBRADA ===")

    print("\n[1/3] Selecciona la carpeta con los audios grabados (V:\\SúperStereo)...")
    carpeta_audios = filedialog.askdirectory(title="Carpeta de grabaciones de radio")
    if not carpeta_audios: sys.exit("Proceso cancelado.")

    print("\n[2/3] Selecciona la carpeta que contiene tus SPOTS ORIGINALES limpios...")
    carpeta_originales = filedialog.askdirectory(title="Carpeta de spots originales limpios")
    if not carpeta_originales: sys.exit("Proceso cancelado.")

    print("\n[3/3] Selecciona la bitácora de Excel...")
    archivo_excel = filedialog.askopenfilename(
        title="Selecciona la bitácora en Excel",
        filetypes=[("Archivos de Excel", "*.xlsx *.xls")]
    )
    if not archivo_excel: sys.exit("Proceso cancelado.")

    return carpeta_audios, carpeta_originales, archivo_excel

def validar_y_mapear_archivos():
    carpeta_audios, carpeta_originales, archivo_excel = seleccionar_rutas()

    try:
        df = pd.read_excel(archivo_excel)
        columnas_necesarias = ['#', 'Versión de la Campaña']
        for col in columnas_necesarias:
            if col not in df.columns:
                sys.exit(f"\n[ERROR] Falta la columna '{col}' en el Excel.")

        archivos_en_carpeta = os.listdir(carpeta_audios)
        mapa_audios = {}
        for archivo in archivos_en_carpeta:
            if archivo.lower().endswith(('.mp3', '.wav', '.m4a')):
                partes = archivo.split()
                if partes:
                    try:
                        id_numerico = int(partes[0].strip())
                        mapa_audios[id_numerico] = archivo
                    except ValueError:
                        continue

        return carpeta_audios, carpeta_originales, archivo_excel, df, mapa_audios
    except Exception as e:
        sys.exit(f"\n[ERROR] Al procesar archivos: {e}")

def obtener_duracion(ruta_audio):
    """Obtiene la duración real del audio en segundos sin decodificar todo el archivo dos veces."""
    try:
        return librosa.get_duration(path=ruta_audio)
    except TypeError:
        # Compatibilidad con versiones más viejas de librosa
        return librosa.get_duration(filename=ruta_audio)

def determinar_hop_length(duracion_max_seg):
    """
    NUEVO: ajusta la resolución temporal (hop_length) según la duración del
    audio más largo entre el spot y la grabación que se están comparando.

    - Audios cortos (spots típicos, ~<=45s): resolución alta (hop_length=512)
      para no perder detalle acústico.
    - Audios medianos (hasta 90s): resolución intermedia (hop_length=768).
    - Audios largos (1-2 minutos o más): resolución más gruesa (hop_length=1024)
      para que la ventana deslizante no se vuelva lenta con archivos grandes.

    IMPORTANTE: el spot y la grabación de radio de una misma comparación
    SIEMPRE deben usar el mismo hop_length, o los "fotogramas" de ambos ya no
    representarían el mismo intervalo de tiempo y la comparación dejaría de
    tener sentido. Por eso este valor se calcula una vez por comparación,
    usando la duración del audio más largo de los dos.
    """
    if duracion_max_seg <= 45:
        return 512
    elif duracion_max_seg <= 90:
        return 768
    else:
        return 1024

def obtener_espectrograma(ruta_audio, hop_length):
    """Carga el audio completo (sin truncar) y extrae MFCCs con el hop_length indicado."""
    y, sr = librosa.load(ruta_audio, sr=11025)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)

    # Omitimos el coeficiente 0 (volumen base)
    mfcc_puro = mfcc[1:, :]

    # Centramos los datos (media cero) por coeficiente
    mfcc_centered = mfcc_puro - np.mean(mfcc_puro, axis=1, keepdims=True)
    return mfcc_centered

def calcular_similitud(espectrograma_spot, espectrograma_radio, n_cols_patron_min=5):
    """
    Desliza el patrón MÁS CORTO (spot o grabación, el que sea) sobre el
    espacio de búsqueda MÁS LARGO, y devuelve:
      - puntaje_bruto: correlación máxima encontrada (0-100)
      - confianza_z: qué tan por encima está ese pico respecto al "ruido de
        fondo" de coincidencias no relacionadas dentro de esa misma comparación
    """
    if espectrograma_spot.shape[1] <= espectrograma_radio.shape[1]:
        patron, espacio = espectrograma_spot, espectrograma_radio
    else:
        patron, espacio = espectrograma_radio, espectrograma_spot

    n_cols_patron = patron.shape[1]
    n_cols_espacio = espacio.shape[1]

    if n_cols_patron < n_cols_patron_min:
        return 0.0, 0.0

    patron_flat = patron.flatten()
    patron_centered = patron_flat - np.mean(patron_flat)
    norm_patron = np.linalg.norm(patron_centered)

    if norm_patron == 0:
        return 0.0, 0.0

    correlaciones = []
    for i in range(0, n_cols_espacio - n_cols_patron + 1):
        ventana = espacio[:, i:i + n_cols_patron].flatten()
        ventana_centered = ventana - np.mean(ventana)
        norm_ventana = np.linalg.norm(ventana_centered)

        if norm_ventana == 0:
            correlaciones.append(0.0)
            continue

        corr = np.dot(patron_centered, ventana_centered) / (norm_patron * norm_ventana)
        correlaciones.append(corr)

    if not correlaciones:
        return 0.0, 0.0

    correlaciones = np.array(correlaciones)
    idx_pico = int(np.argmax(correlaciones))
    pico = correlaciones[idx_pico]

    margen = max(1, n_cols_patron // 2)
    mascara = np.ones(len(correlaciones), dtype=bool)
    ini = max(0, idx_pico - margen)
    fin = min(len(correlaciones), idx_pico + margen + 1)
    mascara[ini:fin] = False
    fondo = correlaciones[mascara]

    if len(fondo) < 3:
        fondo = correlaciones

    media_fondo = float(np.mean(fondo))
    std_fondo = float(np.std(fondo)) + 1e-8

    puntaje_bruto = max(0.0, float(pico) * 100)
    confianza_z = (float(pico) - media_fondo) / std_fondo

    return puntaje_bruto, confianza_z

def procesar_monitoreo_acustico():
    carpeta_audios, carpeta_originales, archivo_excel, df_testigos, mapa_audios = validar_y_mapear_archivos()

    print("\nDetectando duración de los spots originales...")
    duraciones_spots = {}
    rutas_spots = {}
    extensiones = ['.mp3', '.wav', '.m4a']

    for archivo in os.listdir(carpeta_originales):
        nombre_sin_ext, ext = os.path.splitext(archivo)
        if ext.lower() in extensiones:
            ruta_spot = os.path.join(carpeta_originales, archivo)
            try:
                duracion = obtener_duracion(ruta_spot)
                nombre_clave = nombre_sin_ext.strip()
                duraciones_spots[nombre_clave] = duracion
                rutas_spots[nombre_clave] = ruta_spot
                print(f"  -> {nombre_clave}: {duracion:.1f}s")
            except Exception as e:
                print(f"  -> [ERROR] No se pudo leer {archivo}: {e}")

    # Caché de espectrogramas de spots ya calculados, para no recalcular si
    # se repite el mismo hop_length en varias filas del Excel
    cache_espectrogramas_spot = {}

    estatus_lista = []
    confianza_bruta_lista = []
    confianza_z_lista = []
    archivo_procesado_lista = []
    duracion_radio_lista = []

    total_registros = len(df_testigos)
    dir_temporal = tempfile.gettempdir()

    UMBRAL_Z = 3.0
    UMBRAL_MINIMO_BRUTO = 30.0

    print(f"\n=== Iniciando comparación de patrones en {total_registros} audios ===\n")

    for index, fila in df_testigos.iterrows():
        id_excel = fila['#']
        campaña = str(fila['Versión de la Campaña']).strip()

        print(f"[{index + 1}/{total_registros}] Registro #{id_excel} - Analizando: {campaña}")

        if id_excel not in mapa_audios:
            estatus_lista.append("AUDIO NO ENCONTRADO")
            confianza_bruta_lista.append(0.0)
            confianza_z_lista.append(0.0)
            archivo_procesado_lista.append("Ninguno")
            duracion_radio_lista.append(0.0)
            continue

        if campaña not in duraciones_spots:
            estatus_lista.append("SPOT ORIGINAL FALTANTE")
            confianza_bruta_lista.append(0.0)
            confianza_z_lista.append(0.0)
            archivo_procesado_lista.append("Ninguno")
            duracion_radio_lista.append(0.0)
            continue

        nombre_archivo_audio = mapa_audios[id_excel]
        ruta_origen_red = os.path.join(carpeta_audios, nombre_archivo_audio)
        ruta_local_temporal = os.path.join(dir_temporal, nombre_archivo_audio)
        archivo_procesado_lista.append(nombre_archivo_audio)

        try:
            shutil.copy2(ruta_origen_red, ruta_local_temporal)

            # --- NUEVO: detección de duración real y ajuste dinámico ---
            duracion_radio = obtener_duracion(ruta_local_temporal)
            duracion_spot = duraciones_spots[campaña]
            duracion_radio_lista.append(round(duracion_radio, 1))

            hop_length = determinar_hop_length(max(duracion_radio, duracion_spot))
            print(f"  -> Duración grabación: {duracion_radio:.1f}s | Spot: {duracion_spot:.1f}s | hop_length usado: {hop_length}")

            espectrograma_radio = obtener_espectrograma(ruta_local_temporal, hop_length)

            clave_cache = (campaña, hop_length)
            if clave_cache not in cache_espectrogramas_spot:
                cache_espectrogramas_spot[clave_cache] = obtener_espectrograma(rutas_spots[campaña], hop_length)
            espectrograma_spot = cache_espectrogramas_spot[clave_cache]
            # --- FIN NUEVO ---

            puntaje_bruto, confianza_z = calcular_similitud(espectrograma_spot, espectrograma_radio)

            print(f"  -> Puntaje bruto: {puntaje_bruto:.2f}%  |  Confianza (z): {confianza_z:.2f}")
            confianza_bruta_lista.append(round(puntaje_bruto, 2))
            confianza_z_lista.append(round(confianza_z, 2))

            if confianza_z >= UMBRAL_Z and puntaje_bruto >= UMBRAL_MINIMO_BRUTO:
                estatus_lista.append("SÍ")
            else:
                estatus_lista.append("NO DETECTADO")

        except Exception as e:
            print(f"  -> [ERROR]: {e}")
            estatus_lista.append("ERROR EN ANÁLISIS")
            confianza_bruta_lista.append(0.0)
            confianza_z_lista.append(0.0)
            if len(duracion_radio_lista) < len(archivo_procesado_lista):
                duracion_radio_lista.append(0.0)
        finally:
            if os.path.exists(ruta_local_temporal):
                os.remove(ruta_local_temporal)

    df_testigos['Archivo de Audio Detectado'] = archivo_procesado_lista
    df_testigos['Duración Grabación (s)'] = duracion_radio_lista
    df_testigos['Se Transmitió'] = estatus_lista
    df_testigos['Puntaje de Confianza Acústica'] = confianza_bruta_lista
    df_testigos['Confianza Estadística (Z-score)'] = confianza_z_lista

    reporte_final = os.path.join(os.path.dirname(archivo_excel), "Resultado_Monitoreo_Huella_Digital.xlsx")

    try:
        df_testigos.to_excel(reporte_final, index=False)
        print(f"\n¡PROCESO COMPLETADO! Archivo generado en:\n{reporte_final}")
    except Exception as e:
        print(f"\n[ERROR] No se pudo escribir el Excel: {e}")

if __name__ == "__main__":
    procesar_monitoreo_acustico()
