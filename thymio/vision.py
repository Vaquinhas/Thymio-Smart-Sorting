"""vision.py — v4.5 | Visão da arena Thymio.
v4.5: posição dos objetos SEM ArUco suavizada entre frames (média móvel exponencial,
      POS_SMOOTH). O contorno muda uns cm de frame para frame (sombras, robô perto) e a
      posição saltava; as etiquetas tremiam e o robô ficava indeciso na trajetória.
v4.4: CORREÇÃO da entrega curta. A zona ignorada à frente do robô ia até 10 cm e tapava
      metade do objeto que ele empurra: o centro medido ficava ~2-3 cm À FRENTE do real e
      a entrega era dada como feita com o objeto ainda longe da zona. Agora só se ignora
      o corpo do robô (6.5 cm à frente). A luz dos LEDs no chão (mancha pequena) é
      rejeitada pela área, não por tapar a frente do robô.
v4.3: CLASSIFICADOR ML. Se existir classifier.joblib (train_classifier.py), os objetos
      SEM ArUco são classificados pelo modelo (Random Forest sobre cor, forma e textura
      do recorte), com votação ao longo dos últimos frames. Objetos com ArUco continuam
      a ser decididos pelo ID. Sem o ficheiro (ou sem scikit-learn) usa a regra de cor.
      As características do recorte (crop_features) passam a viver aqui, para o treino
      e a visão usarem exatamente o mesmo código. Teste isolado: tecla l alterna ML/regra.
v4.2: a gravação do dataset só guarda objetos vistos NESSE frame. Antes, um objeto
      mantido pela memória de 0.5 s podia ser gravado com a etiqueta antiga por cima
      de outro objeto posto no mesmo sítio (etiqueta errada no dataset).
v4.1: RECOLHA DE DADOS para treinar um classificador (cubo / cilindro / lixo).
      Tecla g no teste isolado (python vision.py --camera 0) liga/desliga a gravação.
      Para cada objeto, guarda um recorte da vista de cima (20x20 cm, 160x160 px) em
      dataset/<etiqueta>/ e uma linha em dataset/index.csv. A etiqueta é a classificação
      atual; os objetos com ArUco dão etiquetas fiáveis (o ID é a verdade), e o marcador
      é apagado no recorte (preenchido com a cor à volta) para o modelo não aprender a
      "ler" a etiqueta.
      Não grava objetos a menos de 15 cm do robô (tapados/empurrados).
v4.0: versão LIMPA da deteção de lixo (substitui v2.9-v3.5: sem fotografia de fundo).
      Regra: tudo o que NÃO tem a cor do chão é objeto (cor viva fora do bege do chão,
      ou muito escuro). Pedaços próximos (logótipo + lados) são agrupados e preenchidos
      pelo contorno exterior. Cada objeto:
        - etiqueta ArUco -> tipo pelo ID (30-32 cubo, 40-42 cilindro, outro ID = lixo);
        - sobretudo azul -> cubo; sobretudo vermelho -> cilindro (com voto da forma);
        - qualquer outro -> LIXO (incluindo objetos só com partes azuis/vermelhas).
      Reflexos e sombras são chão (claros ou bege, pouco saturados) e não contam.
v2.8: objetos LISOS — qualquer etiqueta ArUco com um ID que não esteja reservado
      (cantos 0-3, robô 10, zonas 20/21, objetos 30-32/40-42) é um objeto 'plain',
      seja de que cor ou forma for. Só é reportado depois de visto em
      PLAIN_MIN_FRAMES frames seguidos (evita falsos positivos do detetor ArUco).
v2.7: objetos sem ArUco — a COR decide o tipo e a FORMA confirma (cross-check):
      erro de ajuste a uma elipse (cilindro ≈ elipse/cápsula; cubo tem cantos),
      com votação ao longo dos últimos frames por objeto. Calibração da forma: tecla k.
v2.6: se algum canto 0-3 não for visto num frame, reutiliza a última calibração
      (câmara fixa) em vez de descartar o frame inteiro.
v2.5: leitura da câmara numa thread (só o frame mais recente) para eliminar o atraso acumulado.
Teste: python vision.py --camera 0
Teclas: 1 cubo, 2 cilindro, Enter calibrar cor, u desfazer,
r repor gama original, k calibrar forma (3 s), s guardar, c recalibrar arena, m máscaras,
g gravar dataset (liga/desliga), l alternar modelo ML / regra, q sair.
"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ARENA_W, ARENA_H = 100.0, 80.0
CORNER_IDS = (0, 1, 2, 3)
ROBOT_ID = 10
ZONE_IDS = {"cube": 20, "cylinder": 21}
OBJECT_IDS = {30: "cube", 31: "cube", 32: "cube",
              40: "cylinder", 41: "cylinder", 42: "cylinder"}
# Qualquer outro ID ArUco = objeto liso ('plain'), para expulsar da arena.
RESERVED_IDS = set(CORNER_IDS) | {ROBOT_ID} | set(ZONE_IDS.values()) | set(OBJECT_IDS)
PLAIN_MIN_FRAMES = 3      # frames seguidos para aceitar um objeto liso
# Segmentação de objetos (lixo sem ArUco). Medido na imagem real: chão e reflexos têm
# matiz bege (H 5-30) com S até ~75 no reflexo; logótipos/lados têm cor fora do bege.
FLOOR_HUE = (5, 30)       # matiz do chão (bege) em HSV OpenCV
FLOOR_MAX_S = 40          # fora do bege, saturação acima disto = objeto
VIVID_S = 120             # qualquer matiz com saturação acima disto = objeto (ex.: amarelo)
DARK_V = 80               # mais escuro que isto = objeto
TD_SCALE = 5.0            # px/cm da vista de cima onde os objetos são agrupados
GROUP_CM = 3.0            # pedaços a menos disto = mesmo objeto
COLOR_MIN_FRACTION = 0.5  # cubo/cilindro sem ArUco: >= 50% do objeto na sua cor; senão é lixo
ROBOT_BOX_CM = (-12.0, 6.5, 9.0)  # corpo do robô ignorado: trás, frente, meia-largura (cm)
ROBOT_CLEAR_CM = 16.0     # manchas a menos disto do robô e atrás/aos lados = restos do robô (LEGO)
ROBOT_AHEAD_CM = 3.0      # 'à frente' = mais de 3 cm à frente do centro do robô
NEAR_ROBOT_MIN_AREA_CM2 = 40.0  # à frente e perto do robô: menos que isto = luz dos LEDs
PLAIN_MAX_AREA_CM2 = 600.0  # inclui os lados vistos em perspetiva
# Recolha de dados (classificador).
DATASET_DIR = Path(__file__).resolve().with_name("dataset")
CROP_SCALE = 8.0          # px/cm dos recortes
CROP_CM = 20.0            # lado do recorte (cm) centrado no objeto
RECORD_EVERY_S = 0.5      # intervalo entre gravações
RECORD_ROBOT_CLEAR_CM = 15.0  # não grava objetos tão perto do robô
# Classificador ML (objetos sem ArUco).
CLASSIFIER_FILE = Path(__file__).resolve().with_name("classifier.joblib")
CLASSIFIER_MIN_FRAMES = 2     # previsões antes de reportar o objeto
OBJECT_SIZE_CM = 9.0
OBJECT_MARKER_SIZE_CM = 4.0
ARUCO_DICT = cv2.aruco.DICT_4X4_50
CAMERA_W, CAMERA_H = 1280, 720
COLORS_FILE = Path(__file__).resolve().with_name("colors.json")
DEFAULT_COLOR_RANGES = {
    "cube": [((95, 100, 50), (135, 255, 255))],
    "cylinder": [((0, 100, 50), (10, 255, 255)),
                 ((170, 100, 50), (179, 255, 255))],
}
COLOR_RANGES = {k: list(v) for k, v in DEFAULT_COLOR_RANGES.items()}
CALIB_MARGIN = (6, 15, 20)
CALIB_SHRINK = 0.8
WHITE_MAX_S = 40
MIN_OBJECT_AREA_PX = 1000
MAX_OBJECT_AREA_PX = 300000
CIRCULARITY_THRESHOLD = 0.85
MIN_SOLIDITY = 0.80
MARKER_EXCLUDE_SCALE = 1.4
ROBOT_EXCLUDE_SCALE = 1.9
# Forma (cross-check). ellipse_err: ~0.00-0.04 cilindro, ~0.07-0.10 cubo (calibrável, tecla k).
SHAPE_DEFAULTS = {"ellipse_err_threshold": 0.05, "margin": 0.01}
SHAPE_PARAMS = dict(SHAPE_DEFAULTS)
SHAPE_VOTES = 15          # frames de memória por objeto
SHAPE_CONTRADICT = 0.6    # >= 60% dos votos contra a cor -> 'uncertain'
TRACK_MATCH_CM = 6.0      # associação entre frames
TRACK_HOLD_S = 0.5        # objeto não visto há menos disto continua a ser reportado
POS_SMOOTH = 0.35         # peso da medição nova na posição (0-1); menor = mais estável, mais atraso
MIN_OBJECT_AREA_CM2 = 25.0
MAX_OBJECT_AREA_CM2 = 400.0
LABELS = {"plain": "LIXO"}  # nome mostrado no ecrã
DRAW_COLORS = {"cube": (0, 140, 255), "cylinder": (255, 120, 0),
               "uncertain": (0, 0, 255), "unknown": (0, 0, 255),
               "plain": (0, 200, 0)}


def load_colors(path=COLORS_FILE):
    path = Path(path)
    if not path.exists():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        shape = data.get("_shape")
        if isinstance(shape, dict):
            for k in SHAPE_DEFAULTS:
                if isinstance(shape.get(k), (int, float)) and math.isfinite(shape[k]):
                    SHAPE_PARAMS[k] = float(shape[k])
        for k in DEFAULT_COLOR_RANGES:
            if k not in data:
                continue
            ranges = []
            for lo, hi in data[k]:
                if len(lo) != 3 or len(hi) != 3 or not all(
                    isinstance(a, int) and isinstance(b, int) and 0 <= a <= b <= limit
                    for a, b, limit in zip(lo, hi, (179, 255, 255))
                ):
                    raise ValueError(f"Gama HSV invalida: {k}")
                ranges.append((tuple(lo), tuple(hi)))
            if ranges:
                COLOR_RANGES[k] = ranges
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Aviso: {path}: {exc}")


def save_colors(path=COLORS_FILE):
    Path(path).write_text(json.dumps({**COLOR_RANGES, "_shape": SHAPE_PARAMS}, indent=2), encoding="utf-8")


load_colors()


def _densify(poly, n=96):
    """Pontos igualmente espaçados ao longo do polígono fechado."""
    poly = np.asarray(poly, np.float64).reshape(-1, 2)
    seg = np.roll(poly, -1, axis=0) - poly
    lens = np.hypot(seg[:, 0], seg[:, 1])
    total = lens.sum()
    if total <= 0:
        return poly.astype(np.float32)
    cum = np.concatenate(([0], np.cumsum(lens)))
    out = []
    for s in np.linspace(0, total, n, endpoint=False):
        i = min(np.searchsorted(cum, s, side='right') - 1, len(poly) - 1)
        t = (s - cum[i]) / lens[i] if lens[i] else 0.0
        out.append(poly[i] + t * seg[i])
    return np.float32(out)

def shape_features(cnt_cm):
    pts = np.asarray(cnt_cm, np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return None
    hull = cv2.convexHull(pts.reshape(-1, 1, 2)).reshape(-1, 2)
    area = cv2.contourArea(hull.reshape(-1, 1, 2))
    if area <= 0 or len(hull) < 3:
        return None
    dense = _densify(hull)
    (cx, cy), (w, h), ang = cv2.fitEllipse(dense.reshape(-1, 1, 2))
    a, b = w / 2, h / 2
    if a <= 0 or b <= 0:
        return None
    t = math.radians(ang)
    dx, dy = dense[:, 0] - cx, dense[:, 1] - cy
    xr = dx * math.cos(t) + dy * math.sin(t)
    yr = -dx * math.sin(t) + dy * math.cos(t)
    r = np.sqrt((xr / a) ** 2 + (yr / b) ** 2)
    err = float(np.mean(np.abs(r - 1)))
    peri = cv2.arcLength(hull.reshape(-1, 1, 2), True)
    corners = len(cv2.approxPolyDP(hull.reshape(-1, 1, 2), 0.04 * peri, True))
    return dict(ellipse_err=err, corners=corners, area_cm2=float(area))


def shape_vote(f):
    """'cube' / 'cylinder' / 'unknown' (zona de margem) a partir do erro de elipse."""
    if f is None:
        return 'unknown'
    thr, m = SHAPE_PARAMS["ellipse_err_threshold"], SHAPE_PARAMS["margin"]
    if f["ellipse_err"] > thr + m:
        return 'cube'
    if f["ellipse_err"] < thr - m:
        return 'cylinder'
    return 'unknown'


def _not_floor(hsv):
    """Máscara de tudo o que NÃO tem a cor do chão (bege pouco saturado, claro)."""
    h, s, v = cv2.split(hsv)
    beige = (h >= FLOOR_HUE[0]) & (h <= FLOOR_HUE[1])
    return ((v < DARK_V) | ((s > FLOOR_MAX_S) & ~beige) | (s > VIVID_S)).astype(np.uint8) * 255


def _crop_object_mask(hsv):
    """Máscara do objeto central de um recorte: não-chão agrupado e preenchido."""
    nf = cv2.morphologyEx(_not_floor(hsv), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    groups = cv2.dilate(nf, np.ones((25, 25), np.uint8))          # ~3 cm a 8 px/cm
    n, lab = cv2.connectedComponents(groups)
    mask = np.zeros_like(nf)
    if n <= 1:
        return mask
    h, w = nf.shape
    yy, xx = np.nonzero(lab)
    d = (xx - w / 2) ** 2 + (yy - h / 2) ** 2
    g = lab[yy[np.argmin(d)], xx[np.argmin(d)]]                   # grupo mais perto do centro
    pts = cv2.findNonZero(((lab == g) & (nf > 0)).astype(np.uint8))
    if pts is not None and len(pts) >= 3:
        cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    return mask


def crop_features(img):
    """Características de um recorte 160x160 (vista de cima, CROP_SCALE px/cm).
    Usadas no treino (train_classifier.py) e na classificação em tempo real."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = _crop_object_mask(hsv)
    inside = mask > 0
    n = int(inside.sum())
    feats = []
    # Cor: frações azul / vermelho / não-chão dentro do objeto.
    for k in ('cube', 'cylinder'):
        cm = np.zeros(mask.shape, np.uint8)
        for lo, hi in COLOR_RANGES[k]:
            cm |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        feats.append(float((cm[inside] > 0).mean()) if n else 0.0)
    feats.append(float((_not_floor(hsv)[inside] > 0).mean()) if n else 0.0)
    # Histogramas de matiz (pesado pela saturação), saturação e valor dentro do objeto.
    if n:
        hh, ss, vv = hsv[..., 0][inside], hsv[..., 1][inside], hsv[..., 2][inside]
        hue = np.histogram(hh, bins=18, range=(0, 180), weights=ss.astype(float))[0]
        feats += list(hue / (hue.sum() + 1e-6))
        feats += list(np.histogram(ss, bins=8, range=(0, 256))[0] / n)
        feats += list(np.histogram(vv, bins=8, range=(0, 256))[0] / n)
    else:
        feats += [0.0] * (18 + 8 + 8)
    # Forma (do contorno preenchido).
    cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        peri = cv2.arcLength(c, True)
        f = shape_features(c.reshape(-1, 2) / CROP_SCALE)  # em cm
        _, (rw, rh), _ = cv2.minAreaRect(c)
        feats += [area / CROP_SCALE ** 2,
                  4 * math.pi * area / peri ** 2 if peri else 0.0,
                  min(rw, rh) / max(rw, rh) if max(rw, rh) else 0.0,
                  area / (rw * rh) if rw * rh else 0.0,
                  f['ellipse_err'] if f else 0.0,
                  f['corners'] if f else 0.0]
    else:
        feats += [0.0] * 6
    # Textura: densidade de arestas dentro do objeto (desenhos/logótipos têm muitas).
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 60, 150)
    feats.append(float((edges[inside] > 0).mean()) if n else 0.0)
    return np.float32(feats)


def load_classifier(path=CLASSIFIER_FILE):
    """Modelo treinado ou None (sem ficheiro / sem scikit-learn)."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        from joblib import load
        model = load(path)['model']
        model.n_jobs = 1          # previsões pequenas: paralelismo só atrasa
        return model
    except Exception as exc:
        print(f'Aviso: classificador nao carregado ({exc}); a usar a regra de cor.')
        return None


@dataclass
class Pose:
    x: float
    y: float
    theta: float


@dataclass
class Obj:
    x: float
    y: float
    kind: str
    by_color: str
    by_shape: str
    method: str = "HSV + Shape"
    marker_id: int | None = None
    shape_err: float | None = None
    fresh: bool = True        # visto NESTE frame (False = mantido pela memória de 0.5 s)


@dataclass
class ArenaState:
    robot: Pose | None = None
    zones: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)


def _marker_mask(shape, markers):
    mask = np.zeros(shape, np.uint8)
    for mid, c in markers.items():
        # Etiqueta centrada: exclui a sua área branca e não o objeto inteiro.
        scale = 1.4 if mid in OBJECT_IDS else (ROBOT_EXCLUDE_SCALE if mid == ROBOT_ID else MARKER_EXCLUDE_SCALE)
        center = c.mean(axis=0)
        cv2.fillPoly(mask, [(center + (c - center) * scale).astype(np.int32)], 255)
    return mask


def _arena_mask(shape, H):
    if H is None:
        return None
    pts = np.float32([(0, 0), (ARENA_W, 0), (ARENA_W, ARENA_H), (0, ARENA_H)])
    pts = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(H))
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(pts).astype(np.int32), 255)
    return mask


def make_color_mask(frame, color_kind, markers=None, H=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLOR_RANGES[color_kind]:
        mask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    exclude = _marker_mask(mask.shape, markers or {})
    roi = _arena_mask(mask.shape, H)
    mask[exclude > 0] = 0
    if roi is not None:
        mask[roi == 0] = 0
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask[exclude > 0] = 0
    if roi is not None:
        mask[roi == 0] = 0
    return mask


def _shape_of(cnt):
    cnt = np.asarray(cnt, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(cnt)
    area = cv2.contourArea(hull)
    perimeter = cv2.arcLength(hull, True)
    if area <= 0 or perimeter <= 0:
        return "unknown", 0.0
    circ = 4 * math.pi * area / perimeter**2
    solidity = cv2.contourArea(cnt) / area
    if solidity < MIN_SOLIDITY:
        return "unknown", circ
    approx = cv2.approxPolyDP(hull, 0.035 * perimeter, True)
    _, (w, h), _ = cv2.minAreaRect(hull)
    if min(w, h) <= 0:
        return "unknown", circ
    ratio = min(w, h) / max(w, h)
    rectangularity = area / (w*h)
    if 4 <= len(approx) <= 6 and ratio >= 0.65 and rectangularity >= 0.85:
        return "cube", circ
    if len(approx) >= 5 and circ >= 0.80 and ratio >= 0.55 and rectangularity < 0.85:
        return "cylinder", circ
    return "unknown", circ


def find_blobs(frame, markers=None, H=None, *, include_unknown=False, masks=None):
    """Deteta contornos HSV. H opcional corrige a geometria no plano da arena."""
    blobs = []
    for color_kind in COLOR_RANGES:
        mask = make_color_mask(frame, color_kind, markers, H)
        if masks is not None:
            masks[color_kind] = mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not MIN_OBJECT_AREA_PX <= area <= MAX_OBJECT_AREA_PX:
                continue
            m = cv2.moments(cnt)
            if not m['m00']:
                continue
            geometry = cnt.astype(np.float32)
            if H is not None:
                geometry = cv2.perspectiveTransform(geometry, H)
            shape, circ = _shape_of(geometry)
            if shape == 'unknown' and not include_unknown:
                continue
            blobs.append(dict(contour=cnt, center=(m['m10']/m['m00'], m['m01']/m['m00']),
                              color=color_kind, shape=shape, circularity=circ, area=area))
    return blobs


def marker_kind(mid):
    """'cube' / 'cylinder' pelos IDs conhecidos; 'plain' para IDs não reservados; None caso contrário."""
    if mid in OBJECT_IDS:
        return OBJECT_IDS[mid]
    if mid not in RESERVED_IDS:
        return 'plain'
    return None


def object_marker_detections(markers, H=None, *, rejected=None):
    """Centro projetivo e contorno estimado; rejeicoes explicitas para diagnostico."""
    result = []
    for mid, raw in markers.items():
        kind = marker_kind(mid)
        if kind is None:
            continue
        corners = np.asarray(raw, np.float32).reshape(4, 2)
        def reject(reason):
            if rejected is not None:
                rejected[mid] = reason
        if not np.isfinite(corners).all() or not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 1:
            reject('geometria do marcador invalida')
            continue
        # Coordenadas normalizadas positivas; centro pela intersecao das diagonais.
        src = np.float32([[0,0],[1,0],[1,1],[0,1]])
        transform = cv2.getPerspectiveTransform(src, corners)
        center = cv2.perspectiveTransform(np.float32([[[.5,.5]]]), transform).reshape(2)
        r = OBJECT_SIZE_CM / (2 * OBJECT_MARKER_SIZE_CM)
        # Liso: forma desconhecida -> quadrado de OBJECT_SIZE_CM (só serve para suprimir blobs).
        if kind == 'cylinder':
            a = np.linspace(0, 2*np.pi, 48, endpoint=False)
            boundary = np.column_stack((.5+r*np.cos(a), .5+r*np.sin(a)))
        else:
            boundary = [[.5-r,.5-r],[.5+r,.5-r],[.5+r,.5+r],[.5-r,.5+r]]
        footprint = cv2.perspectiveTransform(np.float32(boundary).reshape(-1,1,2), transform)
        if not np.isfinite(footprint).all() or not np.isfinite(center).all():
            reject('projecao invalida')
            continue
        if H is not None:
            x, y = cv2.perspectiveTransform(center.reshape(1,1,2), H).reshape(2)
            if not (0 <= x <= ARENA_W and 0 <= y <= ARENA_H):
                reject(f'fora da arena: ({x:.1f}, {y:.1f}) cm')
                continue
        result.append(dict(marker_id=mid, kind=kind, center=center,
                           contour=corners.reshape(-1,1,2), footprint=footprint))
    return result


def fuse_objects(blobs, tagged):
    """ArUco tem prioridade; suprime apenas blobs associados a um objeto etiquetado."""
    remaining = []
    for b in blobs:
        duplicate = False
        for t in tagged:
            # Centro do blob dentro da superficie estimada ou etiqueta dentro do contorno.
            if (cv2.pointPolygonTest(t['footprint'], tuple(map(float,b['center'])), False) >= 0
                or cv2.pointPolygonTest(b['contour'], tuple(map(float,t['center'])), False) >= 0):
                duplicate = True
                break
        if not duplicate:
            remaining.append(b)
    return remaining


def draw_tagged(frame, tagged):
    for t in tagged:
        px, py = map(int, t['center'])
        c = DRAW_COLORS[t['kind']]
        cv2.polylines(frame, [np.rint(t['footprint']).astype(np.int32)], True, c, 2)
        cv2.circle(frame, (px,py), 5, c, -1)
        cv2.putText(frame, f"{LABELS.get(t['kind'], t['kind'].upper())} | ArUco {t['marker_id']}",
                    (px+8,py), cv2.FONT_HERSHEY_SIMPLEX, .55, c, 2)
    return frame


def range_from_region(frame, points):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    pts = np.float32(points)
    if len(pts) >= 3:
        hull = cv2.convexHull(pts).reshape(-1, 2)
        center = hull.mean(axis=0)
        poly = (center + (hull - center) * CALIB_SHRINK).astype(np.int32)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        cv2.fillPoly(mask, [poly], 255)
        px = hsv[mask > 0]
    elif len(pts):
        px = np.vstack([hsv[max(0, int(y)-3):int(y)+4,
                            max(0, int(x)-3):int(x)+4].reshape(-1, 3) for x, y in pts])
    else:
        raise ValueError('Seleciona a superficie do objeto.')
    if len(px) < 10:
        raise ValueError('Regiao demasiado pequena.')
    lo, hi = np.percentile(px, [2, 98], axis=0)
    s_lo = int(max(0, lo[1] - CALIB_MARGIN[1]))
    s_hi = int(min(255, hi[1] + CALIB_MARGIN[1]))
    v_lo = int(max(0, lo[2] - CALIB_MARGIN[2]))
    v_hi = int(min(255, hi[2] + CALIB_MARGIN[2]))
    if np.median(px[:, 1]) < WHITE_MAX_S:
        return [((0, s_lo, v_lo), (179, s_hi, v_hi))]
    # Hue circular: encontra o arco em torno da media circular.
    h = px[:, 0].astype(float)
    angles = h * 2 * np.pi / 180
    center = (np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()) * 180 / (2*np.pi)) % 180
    offsets = (h - center + 90) % 180 - 90
    low = math.floor(center + np.percentile(offsets, 2) - CALIB_MARGIN[0])
    high = math.ceil(center + np.percentile(offsets, 98) + CALIB_MARGIN[0])
    if high-low >= 179:
        return [((0, s_lo, v_lo), (179, s_hi, v_hi))]
    low, high = low % 180, high % 180
    if low > high:
        return [((low, s_lo, v_lo), (179, s_hi, v_hi)), ((0, s_lo, v_lo), (high, s_hi, v_hi))]
    return [((low, s_lo, v_lo), (high, s_hi, v_hi))]


class Vision:
    def __init__(self, camera_index=0):
        self.cap = None
        self.H = None
        self.last_frame = None
        self._last_markers = {}
        self.rejected_markers = {}
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
                                                cv2.aruco.DetectorParameters())
        self.corners_ok = False
        self._tracks = []         # memória dos objetos sem ArUco
        self._plain_seen = {}     # ID liso -> frames seguidos em que foi visto
        self._plain_tracks = []   # lixo sem ArUco (persistência entre frames)
        self.last_objects_view = None  # vista de cima: chão branco, lixo verde, resto cinzento
        self.recording = False    # gravação de recortes para o dataset
        self._last_record = 0.0
        self.record_counts = {}   # etiqueta -> recortes gravados nesta sessão
        self._ml_tracks = []      # objetos sem ArUco classificados pelo modelo
        self.classifier = load_classifier()
        self.use_classifier = self.classifier is not None
        print('Classificacao sem ArUco:', 'MODELO ML (' + CLASSIFIER_FILE.name + ')'
              if self.use_classifier else 'regra de cor')
        self._lock = threading.Lock()
        self._latest = None
        self._running = False
        self._thread = None
        if camera_index is not None:
            # CAP_DSHOW: backend do Windows com menos buffering. Se a câmara não abrir, remove-o.
            self.cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                self.cap.release()
                raise RuntimeError(f'Nao foi possivel abrir a camara {camera_index}')
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_H)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._running = True
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    def _reader(self):
        """Lê continuamente e guarda só o frame mais recente (sem fila de frames antigos)."""
        while self._running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self._lock:
                    self._latest = frame
            else:
                time.sleep(0.01)

    def read(self):
        if self.cap is None:
            raise RuntimeError('Vision sem camara: passar imagem a update()')
        t0 = time.monotonic()
        while True:
            with self._lock:
                frame, self._latest = self._latest, None
            if frame is not None:
                break
            if time.monotonic() - t0 > 2.0:
                raise RuntimeError('Falha a ler a camara')
            time.sleep(0.005)
        self.last_frame = frame
        return frame

    def close(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()

    @property
    def calibrated(self):
        return self.H is not None

    def _detect_markers(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        self._last_markers = {} if ids is None else {
            int(i): c.reshape(4, 2) for c, i in zip(corners, ids.flatten())}
        return self._last_markers

    def calibrate(self, frame):
        return self._calibrate_markers(self._detect_markers(frame))

    @staticmethod
    def _homography(markers):
        """Pixeis -> cm a partir dos 4 cantos; None se faltar algum ou for inválida."""
        if not all(i in markers for i in CORNER_IDS):
            return None
        src = np.float32([markers[i].mean(axis=0) for i in CORNER_IDS])
        if not cv2.isContourConvex(src.reshape(-1, 1, 2)) or cv2.contourArea(src) < 100:
            return None
        dst = np.float32([(0, 0), (ARENA_W, 0), (ARENA_W, ARENA_H), (0, ARENA_H)])
        H = cv2.getPerspectiveTransform(src, dst)
        if not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
            return None
        return H

    def _calibrate_markers(self, markers):
        H = self._homography(markers)
        if H is None:
            return False
        self.H = H
        return True

    def _to_arena(self, pts_px):
        return cv2.perspectiveTransform(np.float32(pts_px).reshape(-1, 1, 2), self.H).reshape(-1, 2)

    def _to_px(self, pts_cm):
        pts = cv2.perspectiveTransform(np.float32(pts_cm).reshape(-1, 1, 2), np.linalg.inv(self.H))
        return [tuple(map(int, p)) for p in pts.reshape(-1, 2)]

    def _robot_pose(self, c):
        center = c.mean(axis=0)
        front = (c[0] + c[1]) / 2
        (cx, cy), (fx, fy) = self._to_arena([center, front])
        return Pose(float(cx), float(cy), math.atan2(fy-cy, fx-cx))

    def _blob_detections(self, frame, tagged):
        """Objetos sem ArUco deste frame: posição, cor e voto da forma."""
        dets = []
        for b in fuse_objects(find_blobs(frame, self._last_markers, self.H, include_unknown=True), tagged):
            cnt_cm = cv2.perspectiveTransform(b['contour'].astype(np.float32), self.H)
            m = cv2.moments(cnt_cm)
            if not m['m00']:
                continue
            x, y = m['m10']/m['m00'], m['m01']/m['m00']
            if not (0 <= x <= ARENA_W and 0 <= y <= ARENA_H):
                continue
            f = shape_features(cnt_cm)
            if f is None or not MIN_OBJECT_AREA_CM2 <= f['area_cm2'] <= MAX_OBJECT_AREA_CM2:
                continue
            dets.append(dict(x=float(x), y=float(y), color=b['color'], vote=shape_vote(f),
                             err=f['ellipse_err']))
        return dets

    def _update_tracks(self, dets, now):
        """Associa deteções a objetos seguidos e decide o tipo: cor + maioria da forma."""
        for t in self._tracks:
            t['matched'] = False
        for d in dets:
            best, best_d = None, TRACK_MATCH_CM
            for t in self._tracks:
                if t['matched'] or t['color'] != d['color']:
                    continue
                dd = math.hypot(t['x'] - d['x'], t['y'] - d['y'])
                if dd < best_d:
                    best, best_d = t, dd
            if best is None:
                best = dict(color=d['color'], votes=deque(maxlen=SHAPE_VOTES))
                self._tracks.append(best)
            if 'x' in best:
                d = dict(d, x=best['x'] + POS_SMOOTH * (d['x'] - best['x']),
                         y=best['y'] + POS_SMOOTH * (d['y'] - best['y']))
            best.update(x=d['x'], y=d['y'], err=d['err'], seen=now, matched=True)
            best['votes'].append(d['vote'])
        self._tracks = [t for t in self._tracks if now - t['seen'] <= TRACK_HOLD_S]
        out = []
        for t in self._tracks:
            color = t['color']
            other = 'cylinder' if color == 'cube' else 'cube'
            votes = list(t['votes'])
            n, agree, contra = len(votes), votes.count(color), votes.count(other)
            if n >= 3 and contra / n >= SHAPE_CONTRADICT:
                kind, shape = 'uncertain', other          # forma contradiz a cor
            elif agree > contra:
                kind, shape = color, color                # cor confirmada pela forma
            else:
                kind, shape = color, 'unknown'            # forma inconclusiva: vale a cor
            out.append(Obj(t['x'], t['y'], kind, color, shape,
                           f'Cor+Forma {agree}/{n}', None, t['err'], t['seen'] == now))
        return out

    # ---------------- objetos (vista de cima) ----------------
    @staticmethod
    def _topdown(img, H):
        """Imagem da câmara -> vista de cima da arena (TD_SCALE px/cm)."""
        S = np.float64([[TD_SCALE, 0, 0], [0, TD_SCALE, 0], [0, 0, 1]])
        size = (int(ARENA_W * TD_SCALE), int(ARENA_H * TD_SCALE))
        return cv2.warpPerspective(img, S @ H, size, flags=cv2.INTER_NEAREST)

    def _robot_mask_td(self, shape, robot):
        mask = np.zeros(shape, np.uint8)
        if robot is None:
            return mask
        back, front, half = ROBOT_BOX_CM
        c, s_ = math.cos(robot.theta), math.sin(robot.theta)
        box = [((robot.x + fx*c - fy*s_) * TD_SCALE, (robot.y + fx*s_ + fy*c) * TD_SCALE)
               for fx, fy in ((back, -half), (front, -half), (front, half), (back, half))]
        cv2.fillConvexPoly(mask, np.int32(np.rint(box)), 255)
        return mask

    def _segment_objects(self, frame, robot):
        """Tudo o que não é chão, agrupado em objetos. Devolve (contornos, etiquetas, ignorado)."""
        mask = self._topdown(_not_floor(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)), self.H)
        ignored = (self._topdown(_marker_mask(frame.shape[:2], self._last_markers), self.H) > 0) \
            | (self._robot_mask_td(mask.shape, robot) > 0)
        mask[ignored] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # tira riscos < 1 cm
        k = int(GROUP_CM * TD_SCALE) | 1
        n, groups = cv2.connectedComponents(cv2.dilate(mask, np.ones((k, k), np.uint8)))
        labels = np.zeros(mask.shape, np.int32)
        contours = []
        for g in range(1, n):
            pts = cv2.findNonZero(((groups == g) & (mask > 0)).astype(np.uint8))
            if pts is None or len(pts) < 3:
                continue
            hull = cv2.convexHull(pts)
            contours.append(hull)
            cv2.fillConvexPoly(labels, hull, len(contours))
        return contours, labels, ignored

    def _group_at(self, labels, x, y):
        px, py = int(round(x * TD_SCALE)), int(round(y * TD_SCALE))
        if 0 <= py < labels.shape[0] and 0 <= px < labels.shape[1]:
            return int(labels[py, px])
        return 0

    def _object_position(self, cnt, robot, known):
        """(x, y) em cm do objeto; None se contiver um objeto conhecido, for pequeno/grande ou do robô."""
        if any(cv2.pointPolygonTest(cnt, (o.x * TD_SCALE, o.y * TD_SCALE), False) >= 0 for o in known):
            return None
        area = cv2.contourArea(cnt) / TD_SCALE**2
        m = cv2.moments(cnt)
        if not m['m00'] or not MIN_OBJECT_AREA_CM2 <= area <= PLAIN_MAX_AREA_CM2:
            return None
        x, y = m['m10'] / m['m00'] / TD_SCALE, m['m01'] / m['m00'] / TD_SCALE
        if robot is not None:
            dx, dy = x - robot.x, y - robot.y
            ahead = dx*math.cos(robot.theta) + dy*math.sin(robot.theta)
            if math.hypot(dx, dy) < ROBOT_CLEAR_CM:
                if ahead < ROBOT_AHEAD_CM:
                    return None  # restos do robô (LEGO, sombra) atrás/aos lados
                if area < NEAR_ROBOT_MIN_AREA_CM2:
                    return None  # mancha pequena à frente: luz dos LEDs no chão
        return (float(x), float(y))

    # ---------------- classificação ML ----------------
    def _classify_ml(self, frame, robot, contours, ignored, tagged_known, now):
        """Cada objeto sem ArUco -> recorte -> características -> modelo -> votação."""
        view = np.full((*ignored.shape, 3), 255, np.uint8)
        view[ignored] = (0, 220, 255)
        positions = []
        for cnt in contours:
            p = self._object_position(cnt, robot, tagged_known)
            positions.append(p)
            if p is None:
                cv2.drawContours(view, [cnt], -1, (150, 150, 150), -1)
        dets = []
        valid = [(c, p) for c, p in zip(contours, positions) if p is not None]
        if valid:
            src = self._crop_source(frame)
            X = np.vstack([crop_features(self._crop(src, *p)) for _, p in valid])
            proba = self.classifier.predict_proba(X)
            classes = list(self.classifier.classes_)
            for (cnt, (x, y)), pr in zip(valid, proba):
                k = classes[int(np.argmax(pr))]
                dets.append((x, y, k, float(pr.max())))
                cv2.drawContours(view, [cnt], -1, (0, 180, 0) if k == 'plain' else (150, 150, 150), -1)
        self.last_objects_view = view
        return self._update_ml_tracks(dets, now)

    def _update_ml_tracks(self, dets, now):
        """Associa previsões entre frames e decide o tipo pela maioria dos votos."""
        for t in self._ml_tracks:
            t['matched'] = False
        for x, y, k, p in dets:
            best, best_d = None, TRACK_MATCH_CM
            for t in self._ml_tracks:
                dd = math.hypot(t['x']-x, t['y']-y)
                if not t['matched'] and dd < best_d:
                    best, best_d = t, dd
            if best is None:
                best = dict(votes=deque(maxlen=SHAPE_VOTES))
                self._ml_tracks.append(best)
            if 'x' in best:   # suavizar a posição (o contorno varia de frame para frame)
                x = best['x'] + POS_SMOOTH * (x - best['x'])
                y = best['y'] + POS_SMOOTH * (y - best['y'])
            best.update(x=x, y=y, p=p, seen=now, matched=True)
            best['votes'].append(k)
        self._ml_tracks = [t for t in self._ml_tracks if now - t['seen'] <= TRACK_HOLD_S]
        out = []
        for t in self._ml_tracks:
            votes = list(t['votes'])
            if len(votes) < CLASSIFIER_MIN_FRAMES:
                continue
            kind = max(set(votes), key=votes.count)
            out.append(Obj(t['x'], t['y'], kind, kind, kind,
                           f'ML {votes.count(kind)}/{len(votes)} p={t["p"]:.2f}', None, None, t['seen'] == now))
        return out

    def _update_plain_tracks(self, dets, now):
        """Persistência: só reporta lixo visto em PLAIN_MIN_FRAMES frames."""
        for t in self._plain_tracks:
            t['matched'] = False
        for x, y in dets:
            best, best_d = None, TRACK_MATCH_CM
            for t in self._plain_tracks:
                dd = math.hypot(t['x']-x, t['y']-y)
                if not t['matched'] and dd < best_d:
                    best, best_d = t, dd
            if best is None:
                best = dict(n=0)
                self._plain_tracks.append(best)
            if 'x' in best:
                x = best['x'] + POS_SMOOTH * (x - best['x'])
                y = best['y'] + POS_SMOOTH * (y - best['y'])
            best.update(x=x, y=y, seen=now, matched=True, n=best['n']+1)
        self._plain_tracks = [t for t in self._plain_tracks if now - t['seen'] <= TRACK_HOLD_S]
        return [Obj(t['x'], t['y'], 'plain', 'plain', 'unknown', 'sem ArUco', None, None, t['seen'] == now)
                for t in self._plain_tracks if t['n'] >= PLAIN_MIN_FRAMES]

    def _detect_objects(self, frame, robot=None):
        now = time.monotonic()
        objects = []
        # 1. Objetos com ArUco: o ID decide.
        self.rejected_markers = {}
        tagged = object_marker_detections(self._last_markers, self.H, rejected=self.rejected_markers)
        plain_now = {t['marker_id'] for t in tagged if t['kind'] == 'plain'}
        self._plain_seen = {mid: self._plain_seen.get(mid, 0) + 1 for mid in plain_now}
        for t in tagged:
            if t['kind'] == 'plain' and self._plain_seen[t['marker_id']] < PLAIN_MIN_FRAMES:
                continue  # ainda não confirmado
            x, y = self._to_arena([t['center']])[0]
            objects.append(Obj(float(x), float(y), t['kind'], 'unknown', 'unknown',
                               'ArUco', t['marker_id']))
        tagged_known = [Obj(*map(float, self._to_arena([t['center']])[0]), t['kind'], '', '')
                        for t in tagged]
        # 2. Todos os objetos (o que não é chão).
        contours, labels, ignored = self._segment_objects(frame, robot)
        if self.use_classifier and self.classifier is not None:
            objects += self._classify_ml(frame, robot, contours, ignored, tagged_known, now)
            return objects
        # 3. Cubo/cilindro sem ArUco só se o objeto for SOBRETUDO azul/vermelho.
        color_td = {k: self._topdown(make_color_mask(frame, k, self._last_markers, self.H), self.H) > 0
                    for k in COLOR_RANGES}
        dets = []
        for d in self._blob_detections(frame, tagged):
            g = self._group_at(labels, d['x'], d['y'])
            if g:
                inside = labels == g
                if color_td[d['color']][inside].mean() < COLOR_MIN_FRACTION:
                    continue  # só partes desta cor (logótipo, lados) -> é lixo
            dets.append(d)
        objects += self._update_tracks(dets, now)
        # 4. Restantes objetos = LIXO.
        known = objects + tagged_known
        view = np.full((*labels.shape, 3), 255, np.uint8)
        view[ignored] = (0, 220, 255)
        plain = []
        for cnt in contours:
            p = self._object_position(cnt, robot, known)
            cv2.drawContours(view, [cnt], -1, (0, 180, 0) if p else (150, 150, 150), -1)
            if p:
                plain.append(p)
        self.last_objects_view = view
        objects += self._update_plain_tracks(plain, now)
        return objects

    def update(self, frame=None):
        if frame is None:
            frame = self.read()
        if not self.calibrated:
            raise RuntimeError('Visao nao calibrada: chamar calibrate() primeiro')
        markers = self._detect_markers(frame)
        state = ArenaState()
        # Atualiza H com os cantos do mesmo frame. Se faltar algum canto (tapado pelo
        # robô, reflexo, mão), mantém a última H válida: a câmara está fixa.
        self.corners_ok = self._calibrate_markers(markers)
        if ROBOT_ID in markers:
            state.robot = self._robot_pose(markers[ROBOT_ID])
        for kind, mid in ZONE_IDS.items():
            if mid in markers:
                state.zones[kind] = tuple(map(float, self._to_arena([markers[mid].mean(axis=0)])[0]))
        state.objects = self._detect_objects(frame, state.robot)
        if self.recording:
            self._record(frame, state)
        return state

    # ---------------- recolha de dados ----------------
    def _crop_source(self, frame):
        """Vista de cima a CROP_SCALE px/cm + máscara dos marcadores, com margem branca."""
        S = np.float64([[CROP_SCALE, 0, 0], [0, CROP_SCALE, 0], [0, 0, 1]])
        size = (int(ARENA_W * CROP_SCALE), int(ARENA_H * CROP_SCALE))
        top = cv2.warpPerspective(frame, S @ self.H, size, flags=cv2.INTER_LINEAR)
        hide = cv2.warpPerspective(_marker_mask(frame.shape[:2], self._last_markers), S @ self.H, size,
                                   flags=cv2.INTER_NEAREST)
        hide = cv2.dilate(hide, np.ones((9, 9), np.uint8))   # inclui a margem branca do papel
        half = int(CROP_CM * CROP_SCALE / 2)
        pad = lambda im, v: cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT, value=v)
        return pad(top, (255, 255, 255)), pad(hide, 0), half

    @staticmethod
    def _crop(src, x, y):
        """Recorte CROP_CM x CROP_CM centrado em (x, y) cm. Marcadores apagados (preenchidos
        com a cor à volta): o modelo aprende pelo objeto, não pela etiqueta nem pelo papel."""
        top, hide, half = src
        cx, cy = int(round(x * CROP_SCALE)) + half, int(round(y * CROP_SCALE)) + half
        crop = top[cy - half:cy + half, cx - half:cx + half].copy()
        m = hide[cy - half:cy + half, cx - half:cx + half]
        if m.any():
            crop = cv2.inpaint(crop, m, 5, cv2.INPAINT_TELEA)
        return crop

    def _record(self, frame, state):
        """Guarda um recorte de cada objeto (vista de cima) com a etiqueta atual."""
        now = time.monotonic()
        if now - self._last_record < RECORD_EVERY_S or not state.objects:
            return
        self._last_record = now
        src = self._crop_source(frame)
        index = DATASET_DIR / 'index.csv'
        new_index = not index.exists()
        DATASET_DIR.mkdir(exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S') + f'_{int((time.time() % 1) * 1000):03d}'
        with open(index, 'a', encoding='utf-8') as f:
            if new_index:
                f.write('ficheiro,etiqueta,metodo,marker_id,x_cm,y_cm,cor,forma\n')
            for i, o in enumerate(state.objects):
                if not o.fresh:
                    continue  # não visto neste frame: o recorte podia mostrar outra coisa
                r = state.robot
                if r is not None and math.hypot(o.x - r.x, o.y - r.y) < RECORD_ROBOT_CLEAR_CM:
                    continue
                crop = self._crop(src, o.x, o.y)
                folder = DATASET_DIR / o.kind
                folder.mkdir(exist_ok=True)
                name = f'{o.kind}/{stamp}_{i}.png'
                cv2.imwrite(str(DATASET_DIR / name), crop)
                mid = '' if o.marker_id is None else o.marker_id
                f.write(f'{name},{o.kind},{o.method},{mid},{o.x:.1f},{o.y:.1f},{o.by_color},{o.by_shape}\n')
                self.record_counts[o.kind] = self.record_counts.get(o.kind, 0) + 1

    def draw(self, frame, state):
        out = frame.copy()
        draw_markers(out, self._last_markers)
        if state.robot and self.calibrated:
            r = state.robot
            tip = (r.x + 8*math.cos(r.theta), r.y + 8*math.sin(r.theta))
            p0, p1 = self._to_px([(r.x, r.y), tip])
            cv2.arrowedLine(out, p0, p1, (0, 0, 255), 3, tipLength=0.3)
            cv2.putText(out, f'ROBO ({r.x:.1f},{r.y:.1f}) cm {math.degrees(r.theta):.0f} deg',
                        (p0[0]+8,p0[1]+18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,0,255), 2)
        for o in state.objects:
            px, py = self._to_px([(o.x, o.y)])[0]
            c = DRAW_COLORS[o.kind]
            cv2.circle(out, (px, py), 6, c, -1)
            label = f'{LABELS.get(o.kind, o.kind.upper())} | {o.method}'
            if o.kind == 'uncertain':
                label += f' C:{o.by_color} F:{o.by_shape}'
            if o.shape_err is not None:
                label += f' E:{o.shape_err:.3f}'
            if o.marker_id is not None:
                label += f' {o.marker_id}'
            cv2.putText(out, label, (px+8, py), cv2.FONT_HERSHEY_SIMPLEX, .5, c, 2)
            cv2.putText(out, f'({o.x:.1f}, {o.y:.1f}) cm', (px+8, py+16), cv2.FONT_HERSHEY_SIMPLEX, .45, c, 1)
        for mid, reason in self.rejected_markers.items():
            px, py = map(int, self._last_markers[mid].mean(axis=0))
            cv2.putText(out, f'ID {mid}: {reason}', (px+8, py+18), cv2.FONT_HERSHEY_SIMPLEX, .45, (0,0,255), 2)
        return out


def draw_markers(frame, markers):
    for mid, c in markers.items():
        cv2.polylines(frame, [c.astype(np.int32)], True, (0, 255, 0), 2)
        cv2.putText(frame, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
    return frame


def draw_blobs(frame, blobs):
    for b in blobs:
        kind = b['color'] if b['color'] == b['shape'] else 'uncertain'
        c = DRAW_COLORS[kind]
        cv2.drawContours(frame, [b['contour']], -1, c, 2)
        px, py = map(int, b['center'])
        label = f"{kind.upper()} | HSV + Shape C:{b['color']} F:{b['shape']} ({b['circularity']:.2f}) A:{b['area']:.0f}"
        cv2.putText(frame, label, (px+8, py), cv2.FONT_HERSHEY_SIMPLEX, .45, c, 2)
    return frame


def calibrate_shape(samples):
    """Limiar de forma a partir de amostras dos dois tipos (identificados pela cor)."""
    cu, cy = np.array(samples['cube']), np.array(samples['cylinder'])
    print(f'Amostras: cubos={len(cu)} cilindros={len(cy)}')
    if len(cu) < 10 or len(cy) < 10:
        print('Amostras insuficientes: pelo menos um cubo e um cilindro sem ArUco a vista. Nada alterado.')
        return False
    print(f'  cubo     ellipse_err: mediana={np.median(cu):.3f}  p10={np.percentile(cu, 10):.3f}')
    print(f'  cilindro ellipse_err: mediana={np.median(cy):.3f}  p90={np.percentile(cy, 90):.3f}')
    lo_cube, hi_cyl = np.percentile(cu, 10), np.percentile(cy, 90)
    if np.median(cu) <= np.median(cy):
        print('Aviso: os cubos parecem mais redondos que os cilindros — verificar cores/mascaras. Nada alterado.')
        return False
    if lo_cube > hi_cyl:
        thr, margin = (lo_cube + hi_cyl) / 2, min(0.015, (lo_cube - hi_cyl) / 4)
    else:
        thr, margin = (np.median(cu) + np.median(cy)) / 2, 0.0
        print('Aviso: distribuicoes sobrepostas — a forma vai ser menos fiavel.')
    SHAPE_PARAMS.update(ellipse_err_threshold=float(thr), margin=float(margin))
    print(f'Forma calibrada: limiar={thr:.3f} margem={margin:.3f}  (s para guardar)')
    return True


def _self_test(camera_index):
    v = Vision(camera_index)
    win = 'vision.py'
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    clicks = []
    kind = 'cube'
    frozen = None
    displayed = None
    show_masks = True
    shape_until = 0.0
    shape_samples = {'cube': [], 'cylinder': []}

    def on_click(event, x, y, *_):
        nonlocal frozen
        if event == cv2.EVENT_LBUTTONDOWN and displayed is not None:
            if frozen is None:
                frozen = displayed.copy()
            if 0 <= x < frozen.shape[1] and 0 <= y < frozen.shape[0]:
                clicks.append((x, y))

    cv2.setMouseCallback(win, on_click)
    print('OpenCV:', cv2.__version__)
    print('Configuracao:', COLORS_FILE)
    print('HSV:', COLOR_RANGES)
    print('1 cubo | 2 cilindro | Enter calibrar cor | k calibrar forma | u desfazer | r repor | s guardar | c arena | m mascaras | g gravar dataset | l ML/regra | q sair')
    print('Forma:', SHAPE_PARAMS)
    try:
        while True:
            live = v.read()
            frame = frozen if frozen is not None else live
            displayed = frame
            if not v.calibrated:
                if v.calibrate(frame):
                    print('Arena calibrada.')
            state = v.update(frame) if v.calibrated else None
            if state is None:
                v._detect_markers(frame)
            masks = {}
            blobs = find_blobs(frame, v._last_markers, v.H, include_unknown=True, masks=masks)
            tagged = object_marker_detections(v._last_markers, v.H)
            blobs = fuse_objects(blobs, tagged)
            if time.monotonic() < shape_until and v.H is not None:
                for b in blobs:
                    f = shape_features(cv2.perspectiveTransform(b['contour'].astype(np.float32), v.H))
                    if f is not None and MIN_OBJECT_AREA_CM2 <= f['area_cm2'] <= MAX_OBJECT_AREA_CM2:
                        shape_samples[b['color']].append(f['ellipse_err'])
            elif shape_until:
                shape_until = 0.0
                calibrate_shape(shape_samples)
            view = frame.copy() if state is not None else draw_blobs(frame.copy(), blobs)
            draw_markers(view, v._last_markers)
            if state is not None:
                view = v.draw(view, state)
                tagged_count = sum(o.marker_id is not None for o in state.objects)
                hsv_count = len(state.objects) - tagged_count
            else:
                draw_tagged(view, tagged)
                tagged_count, hsv_count = len(tagged), len(blobs)
            cv2.putText(view, f'ArUco: {tagged_count} | HSV: {hsv_count}',
                        (15, 75), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,255), 2)
            for p in clicks:
                cv2.circle(view, p, 5, (0, 255, 255), -1)
            if len(clicks) >= 3:
                cv2.polylines(view, [cv2.convexHull(np.int32(clicks))], True, (0, 255, 255), 2)
            status = 'Arena calibrada' if v.calibrated else 'Sem ArUco 0-3: teste em pixeis'
            cv2.putText(view, status, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 0), 2)
            status = f'{kind} | {len(clicks)} cliques | Enter calibrar' + (' | PAUSA' if frozen is not None else '')
            cv2.putText(view, status, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 255, 255), 2)
            if v.recording:
                counts = ' '.join(f'{k}:{n}' for k, n in sorted(v.record_counts.items()))
                cv2.putText(view, f'A GRAVAR DATASET  {counts}', (15, 100), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 255), 2)
            cv2.imshow(win, view)
            if show_masks:
                for name, mask in masks.items():
                    cv2.imshow(f'MASK - {name}', mask)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('c'):
                v.H = None
            elif key in (ord('1'), ord('2')):
                kind = 'cube' if key == ord('1') else 'cylinder'
                clicks.clear()
                frozen = None
                print('A calibrar:', kind)
            elif key == ord('u') and clicks:
                clicks.pop()
                if not clicks:
                    frozen = None
            elif key in (10, 13) and clicks:
                try:
                    COLOR_RANGES[kind] = range_from_region(frame, clicks)
                    print(f'[{kind}] HSV:', COLOR_RANGES[kind])
                except ValueError as exc:
                    print(exc)
                clicks.clear()
                frozen = None
            elif key == ord('r'):
                COLOR_RANGES[kind] = list(DEFAULT_COLOR_RANGES[kind])
                clicks.clear()
                frozen = None
                print('Gama original:', kind, COLOR_RANGES[kind])
            elif key == ord('k'):
                if not v.calibrated:
                    print('Calibrar a arena primeiro (cantos 0-3 visiveis).')
                else:
                    shape_samples = {'cube': [], 'cylinder': []}
                    shape_until = time.monotonic() + 3.0
                    print('A recolher formas durante 3 s: cubos e cilindros SEM ArUco, parados e a vista...')
            elif key == ord('s'):
                save_colors()
                print('Guardado:', COLORS_FILE)
            elif key == ord('l'):
                if v.classifier is None:
                    print('Sem classificador (classifier.joblib). A usar a regra.')
                else:
                    v.use_classifier = not v.use_classifier
                    v._tracks, v._plain_tracks, v._ml_tracks = [], [], []
                    print('Classificacao sem ArUco:', 'MODELO ML' if v.use_classifier else 'regra de cor')
            elif key == ord('g'):
                if not v.calibrated:
                    print('Calibrar a arena primeiro (cantos 0-3 visiveis).')
                else:
                    v.recording = not v.recording
                    print('Gravacao do dataset:', 'LIGADA ->' if v.recording else 'desligada', DATASET_DIR)
            elif key == ord('m'):
                show_masks = not show_masks
                if not show_masks:
                    for name in COLOR_RANGES:
                        cv2.destroyWindow(f'MASK - {name}')
    finally:
        v.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Teste isolado da visao')
    ap.add_argument('--camera', type=int, default=0)
    _self_test(ap.parse_args().camera)