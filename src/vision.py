"""vision.py — câmara fixa + OpenCV.

Responsabilidade única: transformar uma imagem da câmara no estado da arena.
  - pose do robô (marcador ArUco 10)
  - posição das zonas (marcadores 20 e 21)
  - posição e tipo de cada objeto (cor + forma da base)
Todas as coordenadas são devolvidas em cm, no referencial da arena.
Não sabe nada do robô nem da máquina de estados.

Referencial da arena (definido pelos centros dos marcadores dos cantos):
    ID 0 = (0, 0)          ID 1 = (ARENA_W, 0)
    ID 3 = (0, ARENA_H)    ID 2 = (ARENA_W, ARENA_H)
O ângulo do robô é medido em radianos a partir do eixo x, positivo no sentido de x para y.

Teste isolado:
    python vision.py                 # câmara 0
    python vision.py --camera 1      # webcam USB costuma ser a 1
Teclas na janela: q = sair, c = recalibrar. Clicar num píxel imprime o seu HSV
(útil para acertar as gamas de cor em COLOR_RANGES).
"""

import argparse
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

# --- configuração (ajustar à vossa arena) ------------------------------------

ARENA_W = 100.0   # cm entre os centros dos marcadores 0 e 1
ARENA_H = 80.0    # cm entre os centros dos marcadores 0 e 3

CORNER_IDS = (0, 1, 2, 3)
ROBOT_ID = 10
ZONE_IDS = {"cube": 20, "cylinder": 21}

ARUCO_DICT = cv2.aruco.DICT_4X4_50

# Gamas HSV por classe (OpenCV: H 0–179, S 0–255, V 0–255).
# Valores de partida — medir com clique na janela e ajustar.
# Cada classe aceita várias gamas (útil para o vermelho, que dá a volta no H).
COLOR_RANGES = {
    "cube":     [((5, 120, 80), (22, 255, 255))],     # laranja
    "cylinder": [((95, 120, 60), (130, 255, 255))],   # azul
}

MIN_OBJECT_AREA_PX = 300       # ignora manchas mais pequenas
CIRCULARITY_THRESHOLD = 0.83   # quadrado ≈ 0.785, círculo ≈ 0.9+

CAMERA_W, CAMERA_H = 1280, 720


# --- tipos de saída ------------------------------------------------------------

@dataclass
class Pose:
    x: float
    y: float
    theta: float  # radianos


@dataclass
class Obj:
    x: float
    y: float
    kind: str          # "cube", "cylinder" ou "uncertain"
    by_color: str
    by_shape: str


@dataclass
class ArenaState:
    robot: Pose | None = None
    zones: dict = field(default_factory=dict)    # {"cube": (x, y), "cylinder": (x, y)}
    objects: list = field(default_factory=list)  # [Obj, ...]


# --- visão ----------------------------------------------------------------------

class Vision:
    def __init__(self, camera_index=0):
        """camera_index=None → sem câmara: as imagens são passadas a calibrate()/update() (simulação)."""
        self.cap = None
        if camera_index is not None:
            self.cap = cv2.VideoCapture(camera_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
            if not self.cap.isOpened():
                raise RuntimeError(f"Não foi possível abrir a câmara {camera_index}")

        dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
        self.detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        self.H = None          # homografia píxeis → cm
        self.last_frame = None
        self._last_markers = {}

    # --- câmara ---------------------------------------------------------

    def read(self):
        if self.cap is None:
            raise RuntimeError("Vision sem câmara: passar a imagem diretamente a update()")
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Falha a ler a câmara")
        self.last_frame = frame
        return frame

    def close(self):
        if self.cap is not None:
            self.cap.release()

    # --- calibração ---------------------------------------------------

    def calibrate(self, frame):
        """Calcula a homografia a partir dos 4 marcadores dos cantos. Devolve True se conseguiu."""
        markers = self._detect_markers(frame)
        if not all(i in markers for i in CORNER_IDS):
            return False
        src = np.float32([markers[i].mean(axis=0) for i in CORNER_IDS])
        dst = np.float32([(0, 0), (ARENA_W, 0), (ARENA_W, ARENA_H), (0, ARENA_H)])
        self.H = cv2.getPerspectiveTransform(src, dst)
        return True

    @property
    def calibrated(self):
        return self.H is not None

    # --- estado da arena ----------------------------------------------

    def update(self, frame=None):
        """Lê (ou usa) uma imagem e devolve o ArenaState. Requer calibração."""
        if frame is None:
            frame = self.read()
        if not self.calibrated:
            raise RuntimeError("Visão não calibrada: chamar calibrate() primeiro")

        markers = self._detect_markers(frame)
        state = ArenaState()

        if ROBOT_ID in markers:
            state.robot = self._robot_pose(markers[ROBOT_ID])

        for kind, mid in ZONE_IDS.items():
            if mid in markers:
                zx, zy = self._to_arena(markers[mid].mean(axis=0))[0]
                state.zones[kind] = (float(zx), float(zy))

        state.objects = self._detect_objects(frame)
        return state

    # --- internos -----------------------------------------------------

    def _detect_markers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        markers = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                markers[int(i)] = c.reshape(4, 2)   # cantos: sup-esq, sup-dir, inf-dir, inf-esq
        self._last_markers = markers
        return markers

    def _to_arena(self, pts_px):
        pts = np.float32(pts_px).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def _robot_pose(self, c):
        # O marcador deve estar colado com o lado de cima virado para a frente do Thymio.
        center = c.mean(axis=0)
        front = (c[0] + c[1]) / 2
        (cx, cy), (fx, fy) = self._to_arena([center, front])
        return Pose(float(cx), float(cy), math.atan2(fy - cy, fx - cx))

    def _detect_objects(self, frame):
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        kernel = np.ones((5, 5), np.uint8)
        objects = []

        for color_kind, ranges in COLOR_RANGES.items():
            mask = np.zeros(hsv.shape[:2], np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo), np.array(hi))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_OBJECT_AREA_PX:
                    continue
                m = cv2.moments(cnt)
                center_px = (m["m10"] / m["m00"], m["m01"] / m["m00"])
                x, y = self._to_arena([center_px])[0]
                if not (0 <= x <= ARENA_W and 0 <= y <= ARENA_H):
                    continue   # fora da arena (mãos, mesa, etc.)

                shape_kind = _shape_of(cnt, area)
                kind = color_kind if shape_kind == color_kind else "uncertain"
                objects.append(Obj(float(x), float(y), kind, color_kind, shape_kind))
        return objects

    # --- depuração ------------------------------------------------------

    def draw(self, frame, state):
        """Desenha marcadores e estado sobre a imagem (para a janela de teste)."""
        out = frame.copy()
        for mid, c in self._last_markers.items():
            cv2.polylines(out, [c.astype(int)], True, (0, 255, 0), 2)
            cv2.putText(out, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if state.robot and self.calibrated:
            r = state.robot
            tip = (r.x + 8 * math.cos(r.theta), r.y + 8 * math.sin(r.theta))
            p0, p1 = self._to_px([(r.x, r.y), tip])
            cv2.arrowedLine(out, p0, p1, (0, 0, 255), 3, tipLength=0.3)

        colors = {"cube": (0, 140, 255), "cylinder": (255, 120, 0), "uncertain": (0, 0, 255)}
        for o in state.objects:
            (px, py), = self._to_px([(o.x, o.y)])
            cv2.circle(out, (px, py), 6, colors[o.kind], -1)
            cv2.putText(out, o.kind, (px + 8, py), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors[o.kind], 2)
        return out

    def _to_px(self, pts_cm):
        Hinv = np.linalg.inv(self.H)
        pts = cv2.perspectiveTransform(np.float32(pts_cm).reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        return [tuple(int(v) for v in p) for p in pts]


def _shape_of(cnt, area):
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0:
        return "unknown"
    circularity = 4 * math.pi * area / perimeter ** 2
    return "cylinder" if circularity >= CIRCULARITY_THRESHOLD else "cube"


# --- teste isolado -------------------------------------------------------------

def _self_test(camera_index):
    v = Vision(camera_index)
    win = "vision.py — q: sair, c: recalibrar, clique: HSV"
    cv2.namedWindow(win)

    def on_click(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and v.last_frame is not None:
            hsv = cv2.cvtColor(v.last_frame, cv2.COLOR_BGR2HSV)
            print(f"HSV em ({x}, {y}): {tuple(int(c) for c in hsv[y, x])}")

    cv2.setMouseCallback(win, on_click)

    try:
        while True:
            frame = v.read()
            if not v.calibrated:
                if v.calibrate(frame):
                    print("Calibrado.")
                msg = "Calibrado" if v.calibrated else "A procurar os marcadores 0-3..."
                view = frame.copy()
                cv2.putText(view, msg, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                state = v.update(frame)
                view = v.draw(frame, state)
                r = state.robot
                robot_txt = f"robô=({r.x:.1f}, {r.y:.1f}, {math.degrees(r.theta):.0f}°)" if r else "robô=—"
                print(f"{robot_txt}  zonas={state.zones}  objetos={len(state.objects)}", end="\r")

            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                v.H = None
    finally:
        v.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Teste isolado da visão")
    ap.add_argument("--camera", type=int, default=0, help="índice da câmara (USB costuma ser 1)")
    args = ap.parse_args()
    _self_test(args.camera)
