"""simulate.py — testa o projeto completo sem robô nem câmara.

O que é real e o que é simulado:
    REAL       vision.py (deteção ArUco, homografia, cor + forma)
    REAL       main.Controller (máquina de estados)
    SIMULADO   a imagem da câmara: uma arena desenhada com os marcadores e os objetos
    SIMULADO   o Thymio: cinemática de duas rodas + empurrar objetos com a pá
Só o robot.py (a ligação ao Thymio verdadeiro) fica de fora.

Utilização:
    python simulate.py                    # janela com a simulação
    python simulate.py --no-gui           # só texto, mais rápido
    python simulate.py --noise 2          # ruído na imagem (σ em níveis de cinzento)
    python simulate.py --seed 3           # outra disposição aleatória dos objetos
Teclas na janela: q = sair.
"""

import argparse
import csv
import math
import random

import cv2
import numpy as np

import main as M
import vision as V

PX_PER_CM = 8
MARGIN_PX = 60
MARKER_CM = 8.0

# Thymio virtual
SPEED_CM_PER_UNIT = 0.04   # 500 unidades ≈ 20 cm/s
WHEELBASE_CM = 9.5
ROBOT_RADIUS_CM = 5.5
SCOOP_DEPTH_CM = 8.0       # objeto a menos disto à frente do centro é empurrado
SCOOP_HALF_WIDTH_CM = 3.5
OBJECT_SIZE_CM = 4.0

COLOR_BGR = {"cube": (0, 128, 255), "cylinder": (255, 80, 0)}   # laranja, azul (dentro das gamas do vision.py)


class SimRobot:
    """Mesmos métodos que robot.Robot, para o Controller não notar a diferença."""

    def __init__(self, x, y, theta):
        self.x, self.y, self.theta = x, y, theta
        self.left = self.right = 0

    def drive(self, forward, turn):
        self.left = M.clamp(forward - turn, 500)
        self.right = M.clamp(forward + turn, 500)

    def stop(self):
        self.left = self.right = 0

    def obstacle_ahead(self):
        return False   # sem obstáculos fora dos objetos nesta simulação

    def step(self, dt, objects):
        v = (self.left + self.right) / 2 * SPEED_CM_PER_UNIT
        # Rodar à esquerda (direita mais rápida) diminui theta, porque o y da imagem aponta para baixo.
        w = -(self.right - self.left) * SPEED_CM_PER_UNIT / WHEELBASE_CM
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta = M.wrap(self.theta + w * dt)

        c, s = math.cos(self.theta), math.sin(self.theta)
        body = ROBOT_RADIUS_CM + OBJECT_SIZE_CM / 2
        for o in objects:
            dx, dy = o["x"] - self.x, o["y"] - self.y
            along, lateral = dx * c + dy * s, -dx * s + dy * c
            if 0 < along < SCOOP_DEPTH_CM and abs(lateral) < SCOOP_HALF_WIDTH_CM:
                # Dentro da pá: vai à frente do robô.
                o["x"] += (SCOOP_DEPTH_CM - along) * c
                o["y"] += (SCOOP_DEPTH_CM - along) * s
            else:
                # Fora da pá: o corpo do robô afasta-o para o lado.
                d = math.hypot(dx, dy)
                if 0 < d < body:
                    o["x"] += dx / d * (body - d)
                    o["y"] += dy / d * (body - d)

        # Objetos não se sobrepõem: um objeto empurrado empurra os que estão à frente.
        for _ in range(3):
            for i, a in enumerate(objects):
                for b in objects[i + 1:]:
                    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
                    d = math.hypot(dx, dy)
                    if 0 < d < OBJECT_SIZE_CM:
                        k = (OBJECT_SIZE_CM - d) / 2 / d
                        a["x"] -= dx * k; a["y"] -= dy * k
                        b["x"] += dx * k; b["y"] += dy * k


class Renderer:
    def __init__(self):
        self.w = int(V.ARENA_W * PX_PER_CM) + 2 * MARGIN_PX
        self.h = int(V.ARENA_H * PX_PER_CM) + 2 * MARGIN_PX
        d = cv2.aruco.getPredefinedDictionary(V.ARUCO_DICT)
        side = int(MARKER_CM * PX_PER_CM)
        self.markers = {}
        for mid in (*V.CORNER_IDS, V.ROBOT_ID, *V.ZONE_IDS.values()):
            m = cv2.aruco.generateImageMarker(d, mid, side)
            m = cv2.copyMakeBorder(m, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=255)
            self.markers[mid] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

    def px(self, x, y):
        return int(MARGIN_PX + x * PX_PER_CM), int(MARGIN_PX + y * PX_PER_CM)

    def _paste(self, img, mid, x, y, angle_deg=0.0):
        m = self.markers[mid]
        cx, cy = self.px(x, y)
        h, w = m.shape[:2]
        R = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
        R[0, 2] += cx - w / 2
        R[1, 2] += cy - h / 2
        warped = cv2.warpAffine(m, R, (self.w, self.h), borderValue=(0, 0, 0))
        mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), R, (self.w, self.h))
        img[mask > 0] = warped[mask > 0]

    def render(self, robot, objects, noise=0.0):
        img = np.full((self.h, self.w, 3), 215, np.uint8)
        x0, y0 = self.px(0, 0)
        x1, y1 = self.px(V.ARENA_W, V.ARENA_H)
        cv2.rectangle(img, (x0, y0), (x1, y1), (230, 230, 230), -1)

        for mid, (x, y) in zip(V.CORNER_IDS, [(0, 0), (V.ARENA_W, 0), (V.ARENA_W, V.ARENA_H), (0, V.ARENA_H)]):
            self._paste(img, mid, x, y)
        for kind, (x, y) in ZONES.items():
            self._paste(img, V.ZONE_IDS[kind], x, y)

        half = OBJECT_SIZE_CM / 2 * PX_PER_CM
        for o in objects:
            cx, cy = self.px(o["x"], o["y"])
            if o["shape"] == "cube":
                cv2.rectangle(img, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), COLOR_BGR[o["color"]], -1)
            else:
                cv2.circle(img, (cx, cy), int(half), COLOR_BGR[o["color"]], -1)

        # Corpo do Thymio (branco) + marcador 10 com o lado de cima virado para a frente.
        cv2.circle(img, self.px(robot.x, robot.y), int(ROBOT_RADIUS_CM * PX_PER_CM), (250, 250, 250), -1)
        self._paste(img, V.ROBOT_ID, robot.x, robot.y, angle_deg=-(math.degrees(robot.theta) + 90))

        if noise > 0:
            img = np.clip(img + np.random.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        return img


# Um objeto conta como entregue se estiver a menos disto do centro da zona.
# É maior do que o ZONE_RADIUS do main.py porque objetos entregues depois empurram os anteriores
# um pouco para o lado: continuam dentro da zona marcada na arena.
ZONE_ACCEPT_CM = M.ZONE_RADIUS + OBJECT_SIZE_CM

# Zonas nos cantos opostos (ficam afastadas dos marcadores dos cantos para não os taparem).
ZONES = {"cube": (20.0, 20.0), "cylinder": (V.ARENA_W - 20.0, V.ARENA_H - 20.0)}


def random_objects(rng, n_each=3):
    objs = []
    for kind in ("cube", "cylinder"):
        for _ in range(n_each):
            while True:
                x, y = rng.uniform(25, V.ARENA_W - 25), rng.uniform(20, V.ARENA_H - 20)
                if all(math.hypot(x - o["x"], y - o["y"]) > 12 for o in objs) and \
                   all(math.hypot(x - zx, y - zy) > 20 for zx, zy in ZONES.values()):
                    break
            objs.append({"x": x, "y": y, "shape": kind, "color": kind})
    return objs


def main():
    ap = argparse.ArgumentParser(description="Simulação completa sem hardware")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--noise", type=float, default=0.0, help="ruído gaussiano na imagem")
    ap.add_argument("--max-time", type=float, default=600.0, help="tempo simulado máximo (s)")
    ap.add_argument("--log", default="simulacao.csv")
    ap.add_argument("--no-gui", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    objects = random_objects(rng)
    robot = SimRobot(V.ARENA_W / 2, V.ARENA_H / 2, rng.uniform(-math.pi, math.pi))
    renderer = Renderer()
    vision = V.Vision(camera_index=None)

    if not vision.calibrate(renderer.render(robot, objects, args.noise)):
        raise SystemExit("FALHOU: a visão não encontrou os marcadores dos cantos.")
    print("Calibração OK.")

    with open(args.log, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t_s", "evento", "tipo", "x_cm", "y_cm", "duracao_s"])

        def log(now, *row):
            writer.writerow([f"{now:.1f}", *row])
            print(f"[{now:6.1f}s] {' '.join(str(c) for c in row if c != '')}")

        ctrl = M.Controller(log)
        dt = 1.0 / M.LOOP_HZ
        t = 0.0
        frames = misclassified = robot_missed = 0

        while ctrl.state != "DONE" and t < args.max_time:
            frame = renderer.render(robot, objects, args.noise)
            arena = vision.update(frame)
            frames += 1
            robot_missed += arena.robot is None
            misclassified += sum(
                1 for d in arena.objects
                if d.kind not in ("uncertain",) and
                min(objects, key=lambda o: math.hypot(o["x"] - d.x, o["y"] - d.y))["shape"] != d.kind)

            fwd, turn = ctrl.step(arena, robot.obstacle_ahead(), t)
            robot.drive(fwd, turn)
            robot.step(dt, objects)
            t += dt

            if not args.no_gui:
                view = vision.draw(frame, arena)
                cv2.putText(view, f"{ctrl.state}  t={t:.0f}s", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                cv2.imshow("simulate.py", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    if not args.no_gui:
        cv2.destroyAllWindows()

    delivered = sum(1 for o in objects if math.hypot(o["x"] - ZONES[o["shape"]][0], o["y"] - ZONES[o["shape"]][1]) < ZONE_ACCEPT_CM)
    print("\n--- resultado ---")
    print(f"estado final:        {ctrl.state} após {t:.0f} s simulados")
    print(f"objetos na zona certa: {delivered}/{len(objects)}")
    print(f"robô não detetado:   {robot_missed}/{frames} frames")
    print(f"deteções mal classificadas: {misclassified}")
    print(f"registo: {args.log}")
    print("OK" if delivered == len(objects) else "INCOMPLETO")


if __name__ == "__main__":
    main()
