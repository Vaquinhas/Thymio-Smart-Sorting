"""robot.py — ligação ao Thymio via thymiodirect.

Responsabilidade única: falar com o robô.
  - definir a velocidade dos motores
  - ler os sensores de proximidade
Não sabe nada de visão nem de máquina de estados.

Teste isolado (robô no chão, com espaço à volta):
    python robot.py            # ligação por cabo/dongle (porta série automática)
    python robot.py --tdm      # via Thymio Device Manager (Thymio Suite aberto)
    python robot.py --port COM3
"""

import argparse
import time

from thymiodirect import Connection, Thymio

# Limite de velocidade dos motores do Thymio (unidades nativas).
# 500 ≈ 20 cm/s, mas o valor real deve ser medido na arena.
MAX_SPEED = 500

# Índices de prox.horizontal: 0–4 frente (esquerda → direita), 5–6 trás.
FRONT = slice(0, 5)
BACK = slice(5, 7)

# Acima deste valor considera-se que há um obstáculo perto (0 = nada; ~4000+ = encostado).
OBSTACLE_THRESHOLD = 2000


class Robot:
    def __init__(self, port=None, use_tdm=False):
        if use_tdm:
            self._th = Thymio(use_tdm=True)
        else:
            port = port or Connection.serial_default_port()
            self._th = Thymio(serial_port=port)
        self._node = None

    # --- ligação -----------------------------------------------------------

    def connect(self, timeout=10.0):
        self._th.connect()
        start = time.time()
        while self._node is None:
            self._node = self._th.first_node()
            if self._node is None:
                if time.time() - start > timeout:
                    raise TimeoutError("Thymio não encontrado. Está ligado e ligado ao portátil?")
                time.sleep(0.1)
        # Dar tempo à primeira leitura das variáveis.
        time.sleep(0.3)

    def close(self):
        if self._node is not None:
            self.stop()
            time.sleep(0.1)
        self._th.disconnect()
        self._node = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    # --- motores -------------------------------------------------------------

    def set_speed(self, left, right):
        """Velocidade de cada roda, em unidades nativas (−MAX_SPEED a MAX_SPEED)."""
        node = self._th[self._node]
        node["motor.left.target"] = _clamp(left)
        node["motor.right.target"] = _clamp(right)

    def drive(self, forward, turn):
        """Comando diferencial: forward > 0 avança, turn > 0 roda para a esquerda."""
        self.set_speed(forward - turn, forward + turn)

    def stop(self):
        self.set_speed(0, 0)

    # --- sensores -----------------------------------------------------------

    def prox(self):
        """Os 7 sensores horizontais: [0–4] frente, [5–6] trás."""
        return list(self._th[self._node]["prox.horizontal"])

    def obstacle_ahead(self, threshold=OBSTACLE_THRESHOLD):
        return max(self.prox()[FRONT]) > threshold

    def obstacle_behind(self, threshold=OBSTACLE_THRESHOLD):
        return max(self.prox()[BACK]) > threshold


def _clamp(v):
    return int(max(-MAX_SPEED, min(MAX_SPEED, v)))


# --- teste isolado -------------------------------------------------------------

def _self_test(robot):
    print("Ligado. A ler sensores durante 3 s (aproxima a mão da frente)...")
    t0 = time.time()
    while time.time() - t0 < 3:
        p = robot.prox()
        print(f"frente={p[FRONT]}  trás={p[BACK]}  obstáculo={robot.obstacle_ahead()}")
        time.sleep(0.3)

    print("Avançar 1 s")
    robot.drive(150, 0)
    time.sleep(1)
    print("Rodar à esquerda 1 s")
    robot.drive(0, 100)
    time.sleep(1)
    print("Recuar 1 s")
    robot.drive(-150, 0)
    time.sleep(1)
    robot.stop()
    print("Teste concluído.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Teste isolado da ligação ao Thymio")
    ap.add_argument("--port", help="porta série (ex.: COM3, /dev/ttyACM0)")
    ap.add_argument("--tdm", action="store_true", help="ligar via Thymio Device Manager")
    args = ap.parse_args()

    with Robot(port=args.port, use_tdm=args.tdm) as r:
        try:
            _self_test(r)
        except KeyboardInterrupt:
            print("Interrompido.")
