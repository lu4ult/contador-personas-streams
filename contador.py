"""
Cuenta personas por cámara usando el HLS que ya genera main.js (sin tocar RTSP).

Cada INTERVAL_S segundos (INTERVAL_REPOSO_S si no hay nadie), por cada cámara de list.json:
  1. baja stream.m3u8 (HD) y el último segmento .ts completo
  2. toma su primer frame (keyframe)
  3. corre YOLO (solo clase "person") y cuenta las detecciones

Salidas en OUT_DIR:
    counts.json      {"ts": ..., "intervalo": segundos hasta el próximo análisis, "counts": {mac: cantidad (mediana)}, "lastCeroPeople": {mac: fecha en que pasó a 0}}
    frames/<mac>.jpg último frame con las cajas dibujadas

Uso:
  pip install ultralytics requests
  python contador.py
"""
import json
import os
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from urllib.parse import urljoin

import statistics
from collections import defaultdict, deque

import cv2
import psutil
import requests
from ultralytics import YOLO


# ============================================================
# PC QUE EJECUTA EL PROGRAMA
# ============================================================
def get_pc():
    name = socket.gethostname()

    if name == "DESKTOP-TDCII3R":
        return "DEV-LAUTARO"

    if name == "DESKTOP-PHI93EU":
        return "PROD-CRIANZA"

    if name == "DESKTOP-2O19MEO":
        return "DEV-ADMINISTRACION"

    return name


PC = get_pc()

# URL según la PC (PROD-CRIANZA corre en el mismo server que las cámaras)
URLS = {
    "DEV-LAUTARO": "https://camaras.cimbrapp.work",
    "PROD-CRIANZA": "http://localhost:8083",
}
BASE_URL = URLS.get(PC, "https://camaras.cimbrapp.work")  # PC desconocida -> acceso remoto

# ============================================================
# CONFIG
# ============================================================
INTERVAL_S = 30
INTERVAL_REPOSO_S = 300  # cuando todas las cámaras vienen en 0 (ej. de madrugada)
MIN_SLEEP_S = 5          # descanso mínimo entre ciclos aunque la inferencia tarde más de INTERVAL_S
# BATCH = 4                # cuántas cámaras se procesan juntas en cada predict (evita picos de VRAM/RAM)
CONF = 0.35              # umbral de confianza (original en 0.4)
# MODEL = "yolo11n.pt"    # en el server con GPU probar yolo11s.pt / yolo11m.pt
# MODEL = "yolo11m.pt"    # falsos positivos en el otro, probamos con este
IMGSZ = 1280             # si sigue pesado, bajar a 960
VENTANA = 3   # cantidad de ciclos que entran en la mediana

# En CONFIG, reemplazando MODEL / BATCH
if PC == "PROD-CRIANZA":
    MODEL, DEVICE, BATCH = "yolo11m_openvino_model/", "intel:gpu", 1
else:
    MODEL, DEVICE, BATCH = "yolo11m.pt", None, 4

# Zonas a ignorar por cámara, en fracciones del frame (x1, y1, x2, y2) entre 0 y 1
IGNORAR = {
    # Patio, por espantapájaros
    # "04-EE-CD-66-FF-2B": [(0.59, 0.08, 0.66, 0.28)],
    # Administración, cuadro Fede
    "B4-A3-82-5F-13-84": [(0.09, 0.71, 0.17, 0.92)]
}

# Cámaras que no se analizan
EXCLUIR = {
    "B4-A3-82-5F-13-84",    # Administracion
    "A8-55-6A-00-79-3D",    #3S
}

# Carpeta de salida según la PC
CARPETA = "contador_personas_streams"
BASES = {
    "DEV-LAUTARO": "E:/Descargas",
    "PROD-CRIANZA": "R:/",
    "DEV-ADMINISTRACION": os.path.join(os.path.expanduser("~"), "Downloads"),
}
OUT_DIR = os.path.join(BASES.get(PC, os.path.join(os.path.expanduser("~"), "Downloads")), CARPETA)

BOX_COLOR = (0, 200, 0)  # BGR

http = requests.Session()
http.headers["User-Agent"] = "Mozilla/5.0"  # por si Cloudflare filtra el UA por defecto de requests


# ============================================================
# FRAME DESDE HLS
# ============================================================
def grab_frame(cam):
    """Primer frame del último segmento completo del HLS (HD). None si algo falla."""
    try:
        m3u8_url = f"{BASE_URL}/streams/{cam['mac']}/hd/stream.m3u8"
        r = http.get(m3u8_url, timeout=10)
        r.raise_for_status()
        segs = [l.strip() for l in r.text.splitlines() if l.strip() and not l.startswith("#")]
        if not segs:
            return None

        seg = http.get(urljoin(m3u8_url, segs[-1]), timeout=15)
        seg.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".ts", delete=False) as f:
            f.write(seg.content)
        try:
            cap = cv2.VideoCapture(f.name)
            ok, frame = cap.read()
            cap.release()
        finally:
            os.remove(f.name)
        return frame if ok else None
    except Exception as e:
        print(f"[{cam['name']}] error: {e}")
        return None


# ============================================================
# DIBUJO DE CAJAS (solo confianza, sin el nombre de la clase)
# ============================================================

def ignorada(box, mac, w, h):
    cx = (box.xyxy[0][0] + box.xyxy[0][2]).item() / 2 / w
    cy = (box.xyxy[0][1] + box.xyxy[0][3]).item() / 2 / h
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in IGNORAR.get(mac, []))


def draw_boxes(frame, boxes):
    img = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = f"{float(box.conf[0]):.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)

        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_top = max(y1 - th - base - 2, 0)
        cv2.rectangle(img, (x1, y_top), (x1 + tw + 4, y_top + th + base + 2), BOX_COLOR, -1)
        cv2.putText(img, label, (x1 + 2, y_top + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ============================================================
# ESCRITURA ATÓMICA (Windows falla con "Acceso denegado" si otro proceso
# tiene abierto el destino justo en ese momento)
# ============================================================
def replace_con_reintentos(tmp, dst, intentos=5, espera=0.2):
    for i in range(intentos):
        try:
            os.replace(tmp, dst)
            return True
        except PermissionError:
            time.sleep(espera)
    print(f"No pude reemplazar {dst} (en uso por otro proceso); se reintenta en el próximo ciclo")
    return False


def guardar_frame(img, dst):
    """Guarda el JPG de forma atómica y avisa si falla (cv2.imwrite falla en silencio)."""
    ok, buf = cv2.imencode(".jpg", img)
    if not ok:
        print(f"No pude codificar el frame para {dst}")
        return
    tmp = dst + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(buf.tobytes())
    except Exception as e:
        print(f"No pude escribir {tmp}: {e}")
        return
    replace_con_reintentos(tmp, dst)


# ============================================================
# MAIN
# ============================================================
def main():
    print(f"PC: {PC} | URL: {BASE_URL} | Salida: {OUT_DIR}")

    # Prioridad baja: que no le saque CPU a main.js / ffmpeg / acceso remoto
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:
        print(f"No pude bajar la prioridad: {e}")

    os.makedirs(f"{OUT_DIR}/frames", exist_ok=True)
    model = YOLO(MODEL)
    counts = {}  # mac -> cantidad; si una cámara falla conserva su último valor
    historial = defaultdict(lambda: deque(maxlen=VENTANA))  # mac -> últimos conteos

    last_cero = {}
    try:  # retomar los valores si se reinicia el script
        with open(f"{OUT_DIR}/counts.json", encoding="utf-8") as f:
            last_cero = json.load(f).get("lastCeroPeople", {})
    except Exception:
        pass

    while True:
        t0 = time.time()
        try:
            cams = http.get(f"{BASE_URL}/list.json", timeout=10).json()
        except Exception as e:
            print(f"No pude leer list.json: {e}")
            time.sleep(INTERVAL_S)
            continue

        cams = [c for c in cams if c["mac"] not in EXCLUIR]

        with ThreadPoolExecutor(max_workers=10) as ex:
            frames = list(ex.map(grab_frame, cams))
        ok = [(c, f) for c, f in zip(cams, frames) if f is not None]

        intervalo = INTERVAL_S
        total = 0  # personas detectadas en este ciclo (crudo, sin mediana)
        if ok:
            # Inferencia en tandas chicas para no disparar el uso de VRAM/RAM
            results = []
            for i in range(0, len(ok), BATCH):
                chunk = [f for _, f in ok[i:i + BATCH]]
                results += model.predict(chunk, classes=[0], conf=CONF, imgsz=IMGSZ, device=DEVICE, verbose=False)
            now = datetime.now().isoformat(timespec="seconds")

            for (cam, frame), res in zip(ok, results):
                h, w = frame.shape[:2]

                # TEMPORAL: imprime las coordenadas de cada detección para calibrar IGNORAR
                # for b in res.boxes:
                #     x1, y1, x2, y2 = b.xyxy[0].tolist()
                #     print(f"[{cam['name']}] {cam['mac']} conf={float(b.conf[0]):.2f} -> ({x1/w:.2f}, {y1/h:.2f}, {x2/w:.2f}, {y2/h:.2f})")

                boxes = [b for b in res.boxes if not ignorada(b, cam["mac"], w, h)]
                historial[cam["mac"]].append(len(boxes))
                total += len(boxes)
                n = statistics.median_low(historial[cam["mac"]])

                prev = counts.get(cam["mac"])
                if n == 0 and ((prev or 0) > 0 or cam["mac"] not in last_cero):
                    last_cero[cam["mac"]] = now   # acaba de pasar a cero
                counts[cam["mac"]] = n

                img = draw_boxes(frame, boxes)
                for x1, y1, x2, y2 in IGNORAR.get(cam["mac"], []):
                    p1 = (int(x1 * w), int(y1 * h))
                    cv2.rectangle(img, p1, (int(x2 * w), int(y2 * h)), (0, 0, 255), 2)
                    cv2.putText(img, "ignorado", (p1[0], max(p1[1] - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                guardar_frame(img, f"{OUT_DIR}/frames/{cam['mac']}.jpg")

            # Reposo si la mediana de todas las cámaras es 0 (tolera un falso positivo aislado)
            # y en este ciclo no hubo detecciones (para despertar con la primera).
            if total == 0 and all(len(historial[c["mac"]]) == VENTANA and statistics.median_low(historial[c["mac"]]) == 0 for c, _ in ok):
                intervalo = INTERVAL_REPOSO_S

            tmp = f"{OUT_DIR}/counts.json.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"ts": now, "intervalo": intervalo, "counts": counts, "lastCeroPeople": last_cero}, f, ensure_ascii=False, indent=2)
            replace_con_reintentos(tmp, f"{OUT_DIR}/counts.json")

        print(f"Período entre análisis: {intervalo}s")
        print(f"{len(ok)}/{len(cams)} cámaras OK en {time.time() - t0:.1f}s ({total})")
        time.sleep(max(MIN_SLEEP_S, intervalo - (time.time() - t0)))


if __name__ == "__main__":
    main()