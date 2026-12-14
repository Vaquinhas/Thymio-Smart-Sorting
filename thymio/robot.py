"""robot.py — v2.5 | Comunicação direta com Thymio via thymiodirect.

v2.5: LEDs que iluminam o chão desligados ao ligar (a câmara via a mancha vermelha
dos sensores de chão como objeto). Carrega no Thymio um programa mínimo que chama
leds.prox.v, leds.prox.h e leds.bottom.* com zeros: o firmware deixa de os acender
sozinho. Os sensores continuam a funcionar (o emissor infravermelho do sensor de
chão não se desliga por software). Sem braços LEGO: os 5 sensores frontais contam.

v2.4: CAUSA REAL do atraso. Por omissão o thymiodirect pede TODAS as variáveis do
Thymio a cada 0.1 s; isso satura a ligação série e os comandos de motor ficam em
fila 1-3 s (o robô continuava a rodar ~2.5 s depois de receber 'parar').
Agora só é atualizado prox.horizontal (a única variável que lemos).

v2.3: só envia comandos de motor quando mudam (quantizados), para não encher a
fila de mensagens da ligação série — causa do atraso de ~2-3 s entre comando e movimento.

Responsabilidades:
    - Comunicação USB.
    - Controlo diferencial dos motores.
    - Leitura dos sensores de proximidade.
    - Exclusão dos sensores obstruídos pelos LEGO.
    - Encerramento da comunicação, tarefas asyncio e threads.

Utilização:
    python robot.py --port COM3
    python robot.py --port COM3 --move
"""

import argparse
import asyncio
import threading
import time

from thymiodirect import Connection, Thymio


# ============================================================
# CONFIGURAÇÃO
# ============================================================

MAX_SPEED = 500

# Sensores frontais 0 (esquerda) a 4 (direita); traseiros 5 e 6.
FRONT = slice(0, 5)
BACK = slice(5, 7)

OBSTACLE_THRESHOLD = 2000

SPEED_STEP = 10           # quantização das velocidades (evita reenviar 79, 80, 81...)
RESEND_S = 1.0            # reenvia o mesmo comando no máximo 1x/s (segurança)

# Só estas variáveis são pedidas ao Thymio em cada atualização automática.
REFRESH_VARS = {"prox.horizontal"}
REFRESH_RATE = 0.1        # s

# LEDs desligados no arranque: (função nativa, nº de argumentos).
LEDS_OFF = (
    ("leds.prox.v", 2),       # sensores de chão (mancha vermelha no chão)
    ("leds.prox.h", 8),       # sensores horizontais
    ("leds.bottom.left", 3),  # RGB por baixo
    ("leds.bottom.right", 3),
)

CONNECTION_TIMEOUT = 10.0
SHUTDOWN_TIMEOUT = 5.0


# ============================================================
# ROBOT
# ============================================================

class Robot:

    def __init__(self, port=None, use_tdm=False):

        if use_tdm:
            raise ValueError(
                "TDM não suportado. Utiliza --port COM3 sem --tdm."
            )

        self._node = None
        self._last_cmd = None      # (left, right) enviado por último
        self._last_sent = 0.0
        self._ready = threading.Event()
        self._started = False
        self._closed = False

        self.port = port or Connection.serial_default_port()

        self._th = Thymio(
            serial_port=self.port,
            on_connect=self._on_connect,
            refreshing_rate=REFRESH_RATE,
            refreshing_coverage=REFRESH_VARS
        )

    # --------------------------------------------------------
    # COMUNICAÇÃO
    # --------------------------------------------------------

    def _on_connect(self, node_id):

        self._node = node_id
        self._ready.set()

    def connect(self, timeout=CONNECTION_TIMEOUT):

        if self._closed:
            raise RuntimeError(
                "Instância encerrada. Cria um novo Robot."
            )

        if not self._started:
            self._th.connect()
            self._started = True

        if not self._ready.wait(timeout):
            raise TimeoutError(
                f"Thymio não encontrado em {self.port}."
            )

        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:

            try:
                self.stop()

                if len(self.prox()) == 7:

                    print(
                        f"Connected: {self._node} ({self.port})"
                    )

                    self.leds_off()

                    return

            except (
                KeyError,
                TypeError,
                IndexError,
                ValueError
            ):
                pass

            time.sleep(0.1)

        raise TimeoutError(
            "Variáveis do Thymio ainda indisponíveis."
        )

    # --------------------------------------------------------
    # ENCERRAMENTO DA COMUNICAÇÃO
    # --------------------------------------------------------

    def close(self):

        if self._closed:
            return

        errors = []

        try:

            # 1. Parar os motores.
            if self._node is not None:

                try:
                    self.set_speed(0, 0, force=True)
                    time.sleep(0.3)

                    print("Comando de paragem enviado.")

                except Exception as exc:
                    errors.append(exc)
                    print(f"Erro ao parar motores: {exc}")

            # 2. Obter componentes internos do thymiodirect.
            proxy = getattr(
                self._th, "thymio_proxy", None
            )

            thread = getattr(
                self._th, "thread", None
            )

            if proxy is not None:

                connection = getattr(
                    proxy, "connection", None
                )

                loop = getattr(
                    proxy, "loop", None
                )

                # 3. Encerrar comunicação e tarefas asyncio.
                async def shutdown_connection():

                    if connection is not None:

                        try:
                            connection.shutdown()

                            print(
                                "Encerramento da thread de leitura solicitado."
                            )

                        except Exception as exc:
                            errors.append(exc)

                        try:
                            connection.close()

                            print(
                                "Ligação série encerrada."
                            )

                        except Exception as exc:
                            errors.append(exc)

                    # Permitir o processamento dos callbacks
                    # que já estavam agendados.
                    await asyncio.sleep(0)

                    current = asyncio.current_task()

                    pending = [
                        task
                        for task in asyncio.all_tasks()
                        if task is not current
                        and not task.done()
                    ]

                    print(
                        f"Tarefas asyncio pendentes: {len(pending)}"
                    )

                    # Cancelar as tarefas pendentes.
                    for task in pending:
                        task.cancel()

                    # Aguardar a conclusão dos cancelamentos.
                    if pending:

                        await asyncio.gather(
                            *pending,
                            return_exceptions=True
                        )

                    # Encerrar geradores assíncronos.
                    await loop.shutdown_asyncgens()

                    print("Tarefas asyncio encerradas.")

                # 4. Executar no event loop da comunicação.
                if loop is not None and loop.is_running():

                    future = asyncio.run_coroutine_threadsafe(
                        shutdown_connection(),
                        loop
                    )

                    try:
                        future.result(
                            timeout=SHUTDOWN_TIMEOUT
                        )

                    except Exception as exc:
                        errors.append(exc)
                        future.cancel()

                    finally:

                        if loop.is_running():

                            loop.call_soon_threadsafe(
                                loop.stop
                            )

                elif thread is not None and thread.is_alive():

                    errors.append(
                        RuntimeError(
                            "Event loop indisponível durante "
                            "o encerramento."
                        )
                    )

                elif connection is not None:

                    try:
                        connection.shutdown()

                    except Exception as exc:
                        errors.append(exc)

                    try:
                        connection.close()

                    except Exception as exc:
                        errors.append(exc)

            # 5. Aguardar o encerramento da thread.
            if thread is not None and thread.is_alive():

                thread.join(
                    timeout=SHUTDOWN_TIMEOUT
                )

                if thread.is_alive():

                    errors.append(
                        RuntimeError(
                            "Thread de comunicação ainda ativa."
                        )
                    )

                else:
                    print("Thread de comunicação encerrada.")

            # 6. Fechar o event loop após terminar a thread.
            if proxy is not None:

                loop = getattr(
                    proxy, "loop", None
                )

                if (
                    loop is not None
                    and not loop.is_running()
                    and not loop.is_closed()
                    and (
                        thread is None
                        or not thread.is_alive()
                    )
                ):

                    try:
                        loop.close()

                        print("Event loop encerrado.")

                    except Exception as exc:
                        errors.append(exc)

            # 7. Validar o encerramento.
            if errors:

                raise RuntimeError(
                    "Erros durante o encerramento: "
                    + "; ".join(
                        str(error) or type(error).__name__
                        for error in errors
                    )
                )

            print("Comunicação Thymio encerrada.")

        finally:

            self._closed = True
            self._node = None
            self._ready.clear()

    # --------------------------------------------------------
    # CONTEXT MANAGER
    # --------------------------------------------------------

    def __enter__(self):

        try:

            self.connect()

        except BaseException:

            try:
                self.close()

            except Exception as exc:
                print(
                    f"Aviso durante encerramento: {exc}"
                )

            raise

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback
    ):

        try:

            self.close()

        except Exception as exc:

            if exc_type is None:
                raise

            print(
                f"Aviso durante encerramento: {exc}"
            )

        return False

    # --------------------------------------------------------
    # ACESSO AO ROBÔ
    # --------------------------------------------------------

    def _remote(self):

        if self._node is None or self._closed:

            raise RuntimeError(
                "Thymio não está ligado."
            )

        return self._th[self._node]

    # --------------------------------------------------------
    # LEDS
    # --------------------------------------------------------

    def leds_off(self):
        """Carrega um programa que apaga os LEDs dos sensores e de baixo.
        Cada argumento das funções nativas é um endereço; todos apontam para uma
        variável a 0. Falhar aqui não impede o robô de funcionar."""

        try:
            names = set(self._th.native_functions(self._node)[0])
            calls = []
            for name, n_args in LEDS_OFF:
                if name not in names:
                    print(f"Aviso: funcao {name} inexistente neste firmware")
                    continue
                calls += ["    push.s _userdata"] * n_args
                calls.append(f"    callnat _nf.{name}")
            if not calls:
                return
            asm = "\n".join([
                "    dc end_toc",
                "    dc _ev.init, init",
                "end_toc:",
                "init:",
                "    push.s 0",
                "    store _userdata",
                *calls,
                "    stop",
                "",
            ])
            self._th.run_asm(self._node, asm)
            print("LEDs dos sensores desligados.")
        except Exception as exc:
            print(f"Aviso: LEDs nao desligados ({exc})")

    # --------------------------------------------------------
    # MOTORES
    # --------------------------------------------------------

    def set_speed(self, left, right, force=False):

        left = _quantize(_clamp(left))
        right = _quantize(_clamp(right))
        now = time.monotonic()

        # Não reenviar o mesmo comando a cada ciclo: cada escrita é uma mensagem
        # na ligação série e, acumuladas, atrasam todos os comandos seguintes.
        if (
            not force
            and (left, right) == self._last_cmd
            and now - self._last_sent < RESEND_S
        ):
            return

        node = self._remote()

        if self._last_cmd is None or force or left != self._last_cmd[0]:
            node["motor.left.target"] = left
        if self._last_cmd is None or force or right != self._last_cmd[1]:
            node["motor.right.target"] = right

        self._last_cmd = (left, right)
        self._last_sent = now

    def drive(self, forward, turn):

        self.set_speed(
            forward - turn,
            forward + turn
        )

    def stop(self):

        # Também sem repetição: o main chama stop() em cada ciclo de pausa.
        self.set_speed(0, 0)

    # --------------------------------------------------------
    # SENSORES
    # --------------------------------------------------------

    def prox(self):

        return list(
            self._remote()["prox.horizontal"]
        )

    def obstacle_ahead(
        self,
        threshold=OBSTACLE_THRESHOLD
    ):

        return max(
            self.prox()[FRONT]
        ) > threshold

    def obstacle_behind(
        self,
        threshold=OBSTACLE_THRESHOLD
    ):

        return max(
            self.prox()[BACK]
        ) > threshold


# ============================================================
# FUNÇÕES AUXILIARES
# ============================================================

def _quantize(v):

    return int(round(v / SPEED_STEP) * SPEED_STEP)


def _clamp(v):

    return int(
        max(-MAX_SPEED, min(MAX_SPEED, v))
    )


# ============================================================
# TESTE ISOLADO
# ============================================================

def _self_test(robot, move=False):

    robot.stop()

    print("A ler sensores durante 3 segundos...")

    end = time.monotonic() + 3

    while time.monotonic() < end:

        p = robot.prox()

        print(
            f"frente={p[FRONT]}  "
            f"trás={p[BACK]}"
        )

        time.sleep(0.3)

    # Teste sem movimento.
    if not move:

        print(
            "Teste de comunicação concluído. "
            "Comando de paragem enviado."
        )

        return

    # Teste dos motores.
    print(
        "Teste de motores: manter rodas livres "
        "e acesso ao botão de paragem."
    )

    movements = [
        ("Avançar", 80, 0),
        ("Rodar à esquerda", 0, 60),
        ("Recuar", -80, 0),
    ]

    for label, forward, turn in movements:

        print(label)

        end = time.monotonic() + 0.7

        try:

            while time.monotonic() < end:

                if (
                    forward >= 0
                    and robot.obstacle_ahead()
                ) or (
                    forward <= 0
                    and robot.obstacle_behind()
                ):

                    print(
                        "Obstáculo detetado. "
                        "Teste interrompido."
                    )

                    return

                robot.drive(forward, turn)

                time.sleep(0.1)

        finally:

            robot.stop()

        time.sleep(0.4)

    print("Teste concluído.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    ap = argparse.ArgumentParser(
        description="Teste isolado da ligação ao Thymio"
    )

    ap.add_argument(
        "--port",
        help="Porta série, por exemplo COM3"
    )

    ap.add_argument(
        "--tdm",
        action="store_true",
        help="Não suportado neste backend"
    )

    ap.add_argument(
        "--move",
        action="store_true",
        help="Autoriza teste de movimento"
    )

    args = ap.parse_args()

    try:

        with Robot(
            port=args.port,
            use_tdm=args.tdm
        ) as robot:

            _self_test(
                robot,
                move=args.move
            )

    except KeyboardInterrupt:

        print("Interrompido.")

    print("Programa terminado.")