"""main.py — ciclo principal: visão → máquina de estados → robô.

Junta o vision.py e o robot.py. A lógica de decisão está toda na classe Controller,
que não fala com hardware: recebe o estado da arena e devolve um comando (avanço, rotação).
Isto permite testá-la sem robô nem câmara.

Máquina de estados:
    CHOOSE   → escolhe o objeto mais próximo que ainda não está na sua zona e cujo caminho
               até lá não arrasta objetos do outro tipo; se nenhum estiver livre, tira um
               do caminho (reposicionamento) e volta a escolher
    APPROACH → vai até um ponto atrás do objeto, alinhado com a zona-alvo
    ALIGN    → roda no sítio até ficar virado para o objeto
    PUSH     → empurra o objeto até à zona
    BACKOFF  → recua e volta a CHOOSE
    DONE     → não restam objetos

Utilização:
    python main.py --camera 1
    python main.py --camera 1 --tdm --log ensaio1.csv
Teclas na janela: espaço = pausa, q = parar.
"""

import argparse
import csv
import math
import time

import cv2

from robot import Robot
from vision import ARENA_H, ARENA_W, Vision

# --- parâmetros (afinar na arena) -----------------------------------------------

LOOP_HZ = 10

V_MAX = 200          # velocidade máxima a navegar (unidades do Thymio)
V_PUSH = 120         # velocidade a empurrar
V_BACK = -150        # velocidade a recuar
K_DIST = 8.0         # ganho de avanço (unidades por cm de distância)
K_TURN = 250.0       # ganho de rotação (unidades por radiano de erro)

# Sentido da rotação. Com a câmara a olhar de cima e a imagem não espelhada, −1 está certo.
# Se o robô rodar para o lado errado (afasta-se do alvo a girar), trocar para +1.
TURN_SIGN = -1

ROTATE_IN_PLACE_DEG = 25   # erro de direção acima do qual roda parado antes de avançar
ALIGN_TOL_DEG = 8          # tolerância de alinhamento antes de empurrar

APPROACH_DIST = 15.0   # cm entre o centro do objeto e o ponto de aproximação
CLEARANCE = 9.0        # cm: se o caminho passar mais perto do objeto do que isto, contorna-o
DETOUR = 15.0          # cm: distância lateral do ponto de contorno ao objeto
REPLAN_DIST = 4.0      # cm: se o objeto se mexer mais do que isto, refaz o caminho
CORRIDOR = 7.0         # cm: meia-largura do caminho de empurrão que tem de estar livre de objetos do outro tipo
STAGE_DIST = 20.0      # cm: distância a que um objeto bloqueado é reposicionado
STAGE_TOL = 5.0        # cm: tolerância para considerar o reposicionamento feito
WALL_MARGIN = 7.0      # cm: o ponto de aproximação tem de estar pelo menos isto dentro da arena
MAX_STAGINGS = 3       # reposicionamentos seguidos permitidos sem nenhuma entrega
ARRIVE_TOL = 3.0       # cm para considerar que chegou ao ponto
ZONE_RADIUS = 8.0      # cm: objeto a menos disto do centro da zona está entregue
LOST_DIST = 20.0       # cm: a empurrar, se o objeto ficar mais longe do robô, perdeu-o
TRACK_RADIUS = 10.0    # cm: quanto o objeto pode mexer entre frames e continuar a ser "o mesmo"

BACKOFF_TIME = 1.0       # s a recuar
OBJECT_TIMEOUT = 60.0    # s máximos por objeto antes de desistir
UNCERTAIN_WAIT = 5.0     # s à espera que objetos "incertos" se resolvam antes de terminar


# --- geometria ------------------------------------------------------------------

def dist(ax, ay, bx, by):
    return math.hypot(bx - ax, by - ay)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lim):
    return max(-lim, min(lim, v))


def seg_dist(px, py, ax, ay, bx, by):
    """Distância do ponto P ao segmento AB."""
    abx, aby = bx - ax, by - ay
    L2 = abx * abx + aby * aby
    k = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / L2))
    return dist(px, py, ax + k * abx, ay + k * aby)


# --- lógica -----------------------------------------------------------------------

class Controller:
    def __init__(self, log=None):
        self.state = "CHOOSE"
        self.zones = {}          # guardadas: o robô pode tapar um marcador de zona
        self.target = None       # {"kind", "color", "x", "y", "gx", "gy", "staging"}
        self.t_state = 0.0
        self.t_object = 0.0
        self.t_uncertain = None
        self.path = None         # pontos a percorrer na aproximação
        self.plan_obj = None     # posição do objeto quando o caminho foi planeado
        self.stagings = 0        # reposicionamentos seguidos sem entregas (evita ciclos)
        self.log = log or (lambda *a, **k: None)

    def _go(self, state, now):
        self.state = state
        self.t_state = now
        self.path = None

    # --- ciclo ------------------------------------------------------------

    def step(self, arena, obstacle_ahead, now):
        """Devolve (forward, turn) para robot.drive()."""
        self.zones.update(arena.zones)
        r = arena.robot
        if r is None:
            return 0, 0   # sem pose não há navegação segura

        if self.state in ("APPROACH", "ALIGN", "PUSH"):
            if now - self.t_object > OBJECT_TIMEOUT:
                self._event("timeout", now)
                self._go("BACKOFF", now)
            elif not self._track(arena):
                self._event("perdido", now)
                self._go("BACKOFF", now)

        handler = getattr(self, "_" + self.state.lower())
        return handler(arena, r, obstacle_ahead, now)

    # --- estados ----------------------------------------------------------

    def _choose(self, arena, r, obstacle_ahead, now):
        pending = [o for o in arena.objects if o.kind in self.zones and not self._delivered(o.x, o.y, o.kind)]
        choice = self._pick(arena, r, pending) if pending else None
        if pending and choice is None:
            self.log(now, "fim", "", "", "", f"{len(pending)} objeto(s) encostado(s) à parede, inacessíveis")
            self._go("DONE", now)
            return 0, 0
        if choice:
            o, (gx, gy), staging = choice
            self.target = {"kind": o.kind, "color": o.by_color, "x": o.x, "y": o.y,
                           "gx": gx, "gy": gy, "staging": staging}
            self.t_object = now
            self.t_uncertain = None
            self._event("reposicionar" if staging else "alvo", now)
            self._go("APPROACH", now)
            return 0, 0

        uncertain = [o for o in arena.objects if o.kind == "uncertain"]
        if uncertain:
            self.t_uncertain = self.t_uncertain or now
            if now - self.t_uncertain < UNCERTAIN_WAIT:
                return 0, 0   # dar tempo à visão para os classificar
            self.log(now, "fim", "", "", "", f"{len(uncertain)} objeto(s) incerto(s) por classificar")
        else:
            self.log(now, "fim", "", "", "", "")
        self._go("DONE", now)
        return 0, 0

    def _approach(self, arena, r, obstacle_ahead, now):
        t = self.target
        zx, zy = t["gx"], t["gy"]   # destino do empurrão: a zona, ou um ponto livre se estiver bloqueado
        d = dist(t["x"], t["y"], zx, zy) or 1e-6
        ux, uy = (zx - t["x"]) / d, (zy - t["y"]) / d
        # Ponto atrás do objeto, do lado oposto à zona.
        px = t["x"] - ux * APPROACH_DIST
        py = t["y"] - uy * APPROACH_DIST

        if obstacle_ahead and dist(r.x, r.y, t["x"], t["y"]) > APPROACH_DIST + 5:
            self._event("obstáculo", now)
            self._go("BACKOFF", now)
            return 0, 0

        # O caminho é planeado uma vez e só refeito se o objeto se mexer.
        # Reavaliar a cada frame faz o robô oscilar entre opções com o ruído da pose.
        if self.path is None or dist(t["x"], t["y"], *self.plan_obj) > REPLAN_DIST:
            self.path = [(px, py)]
            if seg_dist(t["x"], t["y"], r.x, r.y, px, py) < CLEARANCE:
                # O caminho direto passa por cima do objeto: ir primeiro a um ponto ao lado dele.
                nx, ny = -uy, ux
                side = 1 if (r.x - t["x"]) * nx + (r.y - t["y"]) * ny >= 0 else -1
                self.path.insert(0, (t["x"] + side * nx * DETOUR, t["y"] + side * ny * DETOUR))
            self.plan_obj = (t["x"], t["y"])

        while self.path and dist(r.x, r.y, *self.path[0]) < (ARRIVE_TOL if len(self.path) == 1 else 2 * ARRIVE_TOL):
            self.path.pop(0)
        if not self.path:
            self._go("ALIGN", now)
            return 0, 0
        return self._go_to(r, *self.path[0], V_MAX)

    def _align(self, arena, r, obstacle_ahead, now):
        t = self.target
        err = wrap(math.atan2(t["y"] - r.y, t["x"] - r.x) - r.theta)
        if abs(err) < math.radians(ALIGN_TOL_DEG):
            self._go("PUSH", now)
            return 0, 0
        return 0, clamp(TURN_SIGN * K_TURN * err, V_MAX)

    def _push(self, arena, r, obstacle_ahead, now):
        # Aqui os sensores da frente veem o próprio objeto, por isso o desvio fica desligado.
        t = self.target
        if self._delivered(t["x"], t["y"], t["kind"]):
            self._event("entregue", now)
            self.stagings = 0
            self._go("BACKOFF", now)
            return 0, 0
        if t["staging"] and dist(t["x"], t["y"], t["gx"], t["gy"]) < STAGE_TOL:
            self._event("reposicionado", now)
            self._go("BACKOFF", now)
            return 0, 0
        if dist(r.x, r.y, t["x"], t["y"]) > LOST_DIST:
            self._event("perdido", now)
            self._go("BACKOFF", now)
            return 0, 0
        return self._go_to(r, t["gx"], t["gy"], V_PUSH, use_dist=False)

    def _backoff(self, arena, r, obstacle_ahead, now):
        if now - self.t_state >= BACKOFF_TIME:
            self.target = None
            self._go("CHOOSE", now)
            return 0, 0
        return V_BACK, 0

    def _done(self, arena, r, obstacle_ahead, now):
        return 0, 0

    # --- auxiliares ----------------------------------------------------------

    def _go_to(self, r, x, y, v_max, use_dist=True):
        err = wrap(math.atan2(y - r.y, x - r.x) - r.theta)
        turn = clamp(TURN_SIGN * K_TURN * err, v_max)
        if abs(err) > math.radians(ROTATE_IN_PLACE_DEG):
            return 0, turn
        forward = min(v_max, K_DIST * dist(r.x, r.y, x, y)) if use_dist else v_max
        return forward, turn

    def _pick(self, arena, r, pending):
        """Escolhe o próximo objeto e para onde o empurrar. Devolve (objeto, destino, é_reposicionamento)."""
        by_dist = sorted(pending, key=lambda o: dist(r.x, r.y, o.x, o.y))

        # 1) O mais próximo cujo caminho até à zona está livre.
        for o in by_dist:
            z = self.zones[o.kind]
            if self._push_ok(arena, o, o.x, o.y, *z):
                return o, z, False

        # 2) Nenhum está livre: tirar um objeto do meio, para um ponto de onde depois se chegue à zona.
        for o in by_dist:
            z = self.zones[o.kind]
            best = None
            for k in range(12):
                a = 2 * math.pi * k / 12
                gx, gy = o.x + STAGE_DIST * math.cos(a), o.y + STAGE_DIST * math.sin(a)
                margin = APPROACH_DIST + WALL_MARGIN
                if not (margin <= gx <= ARENA_W - margin and margin <= gy <= ARENA_H - margin):
                    continue
                if any(dist(gx, gy, *zz) < ZONE_RADIUS + 10 for zz in self.zones.values()):
                    continue
                if not self._push_ok(arena, o, o.x, o.y, gx, gy):
                    continue
                if not self._push_ok(arena, o, gx, gy, *z):
                    continue   # só vale a pena se do novo ponto o caminho até à zona estiver livre
                score = dist(gx, gy, *z)
                if best is None or score < best[0]:
                    best = (score, gx, gy)
            if best and self.stagings < MAX_STAGINGS:
                self.stagings += 1
                return o, (best[1], best[2]), True

        # 3) Sem alternativa: o mais próximo que o robô consegue empurrar, mesmo que arraste outro objeto.
        for o in by_dist:
            if self._reachable(o.x, o.y, *self.zones[o.kind]):
                return o, self.zones[o.kind], False
        return None   # todos encostados à parede: o robô não cabe atrás de nenhum

    def _push_ok(self, arena, o, ox, oy, gx, gy):
        """O empurrão de (ox, oy) até (gx, gy) é possível sem arrastar objetos do outro tipo?"""
        if not self._reachable(ox, oy, gx, gy):
            return False
        d = dist(ox, oy, gx, gy) or 1e-6
        px = ox - (gx - ox) / d * APPROACH_DIST
        py = oy - (gy - oy) / d * APPROACH_DIST
        for other in arena.objects:
            if other is o or other.by_color == o.by_color:
                continue   # arrastar um objeto do mesmo tipo não faz mal
            if seg_dist(other.x, other.y, px, py, gx, gy) < CORRIDOR:
                return False
        return True

    def _reachable(self, ox, oy, gx, gy):
        """O ponto atrás do objeto (de onde se empurra para G) está dentro da arena?"""
        d = dist(ox, oy, gx, gy) or 1e-6
        px = ox - (gx - ox) / d * APPROACH_DIST
        py = oy - (gy - oy) / d * APPROACH_DIST
        return WALL_MARGIN <= px <= ARENA_W - WALL_MARGIN and WALL_MARGIN <= py <= ARENA_H - WALL_MARGIN

    def _delivered(self, x, y, kind):
        z = self.zones.get(kind)
        return z is not None and dist(x, y, *z) < ZONE_RADIUS

    def _track(self, arena):
        """Atualiza a posição do alvo. Segue-o pela cor, porque a forma pode oscilar entre frames."""
        t = self.target
        same = [o for o in arena.objects if o.by_color == t["color"]]
        if not same:
            return False
        o = min(same, key=lambda o: dist(o.x, o.y, t["x"], t["y"]))
        if dist(o.x, o.y, t["x"], t["y"]) > TRACK_RADIUS:
            return False
        t["x"], t["y"] = o.x, o.y
        return True

    def _event(self, name, now):
        t = self.target or {}
        dur = f"{now - self.t_object:.1f}" if name in ("entregue", "perdido", "timeout") else ""
        self.log(now, name, t.get("kind", ""), f"{t.get('x', 0):.1f}", f"{t.get('y', 0):.1f}", dur)


# --- ciclo principal --------------------------------------------------------------

def calibrate(vision, show, timeout=15.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        frame = vision.read()
        if vision.calibrate(frame):
            print("Calibrado.")
            return
        if show:
            cv2.putText(frame, "A procurar os marcadores 0-3...", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("main.py", frame)
            cv2.waitKey(1)
    raise SystemExit("Calibração falhou: os 4 marcadores dos cantos têm de estar visíveis.")


def run(args):
    vision = Vision(args.camera)
    show = not args.no_gui
    calibrate(vision, show)

    with open(args.log, "w", newline="", encoding="utf-8") as f, \
         Robot(port=args.port, use_tdm=args.tdm) as robot:
        writer = csv.writer(f)
        writer.writerow(["t_s", "evento", "tipo", "x_cm", "y_cm", "duracao_s"])
        t_start = time.time()

        def log(now, *row):
            writer.writerow([f"{now - t_start:.1f}", *row])
            f.flush()
            print(f"[{now - t_start:6.1f}s] {' '.join(str(c) for c in row if c != '')}")

        ctrl = Controller(log)
        period = 1.0 / LOOP_HZ
        paused = False

        try:
            while ctrl.state != "DONE":
                t0 = time.time()
                frame = vision.read()
                arena = vision.update(frame)

                if paused:
                    robot.stop()
                else:
                    fwd, turn = ctrl.step(arena, robot.obstacle_ahead(), t0)
                    robot.drive(fwd, turn)

                if show:
                    view = vision.draw(frame, arena)
                    label = "PAUSA" if paused else ctrl.state
                    cv2.putText(view, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    cv2.imshow("main.py", view)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    if key == ord(" "):
                        paused = not paused

                time.sleep(max(0.0, period - (time.time() - t0)))
        except KeyboardInterrupt:
            print("Interrompido.")
        finally:
            robot.stop()
            vision.close()
            cv2.destroyAllWindows()
            print(f"Registo guardado em {args.log}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Triagem de objetos com o Thymio")
    ap.add_argument("--camera", type=int, default=0, help="índice da câmara (USB costuma ser 1)")
    ap.add_argument("--port", help="porta série do Thymio (ex.: COM3)")
    ap.add_argument("--tdm", action="store_true", help="ligar via Thymio Device Manager")
    ap.add_argument("--log", default="ensaio.csv", help="ficheiro CSV com os eventos do ensaio")
    ap.add_argument("--no-gui", action="store_true", help="não abrir a janela de visualização")
    run(ap.parse_args())
