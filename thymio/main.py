"""main.py v8.4 — controlador novo, sem limites da arena nem desvio de objetos.

v8.4: ALVO FIXO. Depois de escolhido, o robô compromete-se com o alvo e já não o perde
por sombras ou oclusão. A posição do alvo passa a vir de três fontes, por ordem:
  - 'visao'    : a câmara vê o objeto (como antes);
  - 'sensores' : a câmara perdeu-o, mas os sensores frontais têm contacto. O objeto está
                 à frente do robô, à distância medida no contacto (contact_off), e anda
                 com ele. Com contacto o alvo NUNCA é dado como perdido;
  - 'memoria'  : sem câmara e sem contacto: o robô continua para a última posição vista.
Só abandona o alvo após LOST_GIVEUP s seguidos em 'memoria' (antes: 3 s sem câmara).
No empurrão, deixou de recuar e replanear por desalinhamento (lado > 38°, ângulo > 30°):
os sensores e a visão corrigem a direção. Só volta a CONTACT se os sensores perderem o
objeto mais de SLIP_S s. Entrega confirmada por 'visao' ou 'sensores', nunca por 'memoria'.

v8.3: fim da indecisão na aproximação. A posição medida dos objetos varia uns cm de
frame para frame; cada variação > 3 cm refazia a trajetória e podia trocar o lado por
onde o robô contorna o objeto (esquerda <-> direita), e o robô oscilava. Agora:
  - só refaz a trajetória se o objeto se mexer mais de REPLAN_DIST (6 cm);
  - mantém o lado escolhido, a não ser que o outro seja ORBIT_SWITCH (30%) mais curto;
  - refazer a trajetória já não reinicia o limite de 60 s da aproximação.

v8.2: uma falha com UM objeto já não para o ensaio. 'alvo perdido', 'limite de
tentativas', 'aproximação sem progresso' e 'recuo sem progresso' passam a abandonar
esse objeto e a escolher o próximo (na expulsão, volta primeiro para dentro da arena).
Um objeto abandonado TARGET_MAX_FAILS vezes passa a ser ignorado (por ID, ou pela
posição se não tiver ID). O ensaio só pára por segurança: sem pose/sensores ou sensor
traseiro ativo durante um recuo.

v8.1: mais rápido. Velocidades juntas num só bloco (VELOCIDADES). Deslocações livres
100 -> 170, empurrar 90 -> 130 (abranda na mesma para 50 nos últimos 15 cm), contacto
70 -> 90, recuos 85 -> 120, rodar no lugar até 130 (antes 100). Para afinar, mudar só
SPEED_FACTOR (1.0 = estes valores; 0.8 = 20% mais lento).

v8.0: versão limpa para vision.py v4.0 (sem fotografia de fundo). Removidos a tecla b
e o aviso SEM FUNDO. Tecla f: janela OBJETOS (vista de cima: chão branco, LIXO verde,
cubos/cilindros e descartados cinzento, zonas ignoradas amarelo).
Lixo (objeto 'plain'): sem zona, é empurrado para fora da arena. Lixo sem ID é seguido
pela posição; falhas de expulsão contadas por posição.

v7.1: alvo trancado. Depois de escolhido, o alvo é seguido pela posição (sem ArUco)
ou pelo ID (com ArUco), ACEITANDO qualquer classificação. Quando o robô encosta ao
objeto, tapa-o em parte e a forma vista muda (cilindro -> 'uncertain'); antes isso
dava 'alvo perdido'. O tipo decidido na escolha mantém-se até à entrega.

v7.0: objetos LISOS (vision.py v2.8: etiqueta ArUco com ID não reservado, qualquer
cor ou forma). Não têm zona: quando um liso é o objeto mais próximo, o robô empurra-o
diretamente para fora da arena (mesma expulsão da v6.3), volta para dentro e escolhe
o próximo. Os lisos contam como pendentes (não há vitória com um liso na arena).
Um liso cuja expulsão falha EJECT_MAX_FAILS vezes passa a ser ignorado.

v6.9: centro do objeto alinhado com o centro da zona. A câmara vê o objeto pelo topo
(9 cm de altura), por isso o centro medido de um objeto CENTRADO na zona não coincide
com o marcador. Tecla o (com o programa em pausa): com objetos colocados à mão
centrados nas zonas, mede esse desvio por zona e por tipo de medição (ArUco / cor) e
guarda-o em zone_offsets.json. A entrega passa a usar zona + desvio.

v6.8: zonas memorizadas no arranque pela mediana de 20 leituras (e fixas até sair do
programa); zonas e raio de entrega desenhados no ecrã; distância de cada objeto à sua
zona mostrada junto ao objeto, para verificar a precisão da entrega.

v6.7: entrega mais rigorosa — o centro do objeto tem de ficar a <= 3 cm do marcador
da zona durante 0.5 s; o empurrão abranda nos últimos 15 cm para não passar do ponto.

v6.6: quando já não há objetos, vai ao centro da arena, dança e toca uma música
de vitória (altifalante do computador, winsound do Windows).

v6.5: usa a classificação do vision.py v2.7 (cor + forma). Objetos "uncertain"
(forma contradiz a cor) são ignorados em vez de serem tratados pela cor.

v6.4: perda breve de pose (< POSE_LOST_MAX s) já não pausa o ensaio: o robô pára,
espera que a câmara volte a vê-lo e continua sozinho, sem carregar em Espaço.

v6.3: depois de cada entrega recua 2 cm, espera 2 s, empurra o objeto para fora da
arena (pela borda mais próxima), volta para dentro e escolhe o próximo objeto.
"""
import argparse
import csv
import math
import json
import traceback
from pathlib import Path
import threading
import time
import cv2
from robot import Robot
from vision import ARENA_H, ARENA_W, Vision

VERSION = '8.4'
TURN_SIGN = -1  # convenção do controlador anterior; confirmar no robô
CONTACT = 2000
DELIVERY_RADIUS = 3.0      # cm entre o centro do objeto e o marcador da zona (antes 8)
DELIVERY_CONFIRM_S = 0.5
ZONE_SAMPLES = 20         # leituras para memorizar cada zona no arranque
OFFSETS_FILE = Path(__file__).resolve().with_name('zone_offsets.json')
OFFSET_CAL_S = 2.0        # duração da medição do desvio (tecla o)
OFFSET_SEARCH = 10.0      # cm: objeto considerado 'na zona' para medir o desvio   # tempo seguido dentro do raio para confirmar a entrega
# ---- VELOCIDADES (unidades do Thymio; 500 = máximo ~20 cm/s) ----
SPEED_FACTOR = 1.0         # multiplica todas as velocidades abaixo (exceto PUSH_SPEED_MIN)
TRAVEL_SPEED = 170 * SPEED_FACTOR   # deslocações livres (aproximação, ir ao centro)
TURN_MAX = 130 * SPEED_FACTOR       # rotação no lugar (máximo)
CONTACT_SPEED = 90 * SPEED_FACTOR   # encostar ao objeto
PUSH_SPEED = 130 * SPEED_FACTOR     # empurrar longe do destino
PUSH_SPEED_MIN = 50        # velocidade junto ao destino (precisão da entrega: não acelerar)
REVERSE_SPEED = 120 * SPEED_FACTOR  # recuos
SLOW_DIST = 15.0           # começa a abrandar a esta distância do destino
STANDOFF = 18.0
CONTACT_MAX_DIST = 18.0
MAX_SPEED = 260
MAX_ATTEMPTS = 4
RELEASE_DISTANCE = 2.0   # recuo depois da entrega (cm)
DELIVERY_WAIT = 2.0
SENSOR_GAIN = 18.0
EJECT_OVERSHOOT = 15.0   # o destino da expulsão fica 15 cm para lá da borda
EJECT_DONE_MARGIN = 12.0 # alvo desaparece a menos disto da borda = expulso
EJECT_EXTRA_TIME = 2.0   # s a continuar a empurrar depois de o objeto sair da vista
RETURN_MARGIN = 15.0     # o robô volta até ficar a 15 cm de todas as bordas
RETURN_TIMEOUT = 10.0
CENTER_TOL = 3.0         # cm: chegada ao centro
CENTER_TIMEOUT = 30.0
# Dança: (duração s, avanço, rotação). Total ~7 s.
DANCE = [(0.8, 0, 120), (0.8, 0, -120),
         (0.3, 0, 150), (0.3, 0, -150), (0.3, 0, 150), (0.3, 0, -150),
         (0.5, 100, 0), (0.5, -100, 0),
         (2.6, 0, 160)]
# Música de vitória: (frequência Hz, duração ms); 0 = pausa.
VICTORY = [(523, 140), (659, 140), (784, 140), (1047, 320), (0, 90),
           (784, 140), (1047, 480), (0, 160),
           (880, 140), (988, 140), (1047, 140), (1175, 140), (1319, 600)]
REPLAN_DIST = 6.0        # cm que o objeto tem de se mexer para refazer a trajetória
ORBIT_SWITCH = 1.3       # só troca de lado se o lado atual for 30% mais comprido
TARGET_MAX_FAILS = 2     # vezes que um objeto pode ser abandonado antes de ser ignorado
TARGET_FAIL_NEAR = 10.0  # cm: objeto sem ID perto de onde já falhou = o mesmo
TRACK_GATE = 8.0         # cm: salto máximo entre frames para continuar a ser o mesmo alvo
POSE_LOST_MAX = 4.0      # s sem pose até pausar (antes: pausa imediata)
# ---- ALVO FIXO (v8.4) ----
CONTACT_KEEP = 0.5       # manter contacto: sensor frontal >= 50% de CONTACT (histerese)
CONTACT_OFF_DEFAULT = 10.0  # cm do centro do robô ao centro do objeto encostado (sem medição)
CONTACT_OFF_MIN = 6.0    # cm: medições abaixo disto são ruído
LOST_GIVEUP = 6.0        # s sem câmara E sem contacto até abandonar o alvo
REACQUIRE_GATE = 12.0    # cm: raio para reencontrar o alvo depois de 1 s escondido
SLIP_S = 1.0             # s sem contacto no empurrão até voltar a CONTACT
CONTACT_SIDE_MAX = 45.0  # graus fora do eixo tolerados em CONTACT (antes 35)


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


def wrap(a):
    return (a+math.pi) % (2*math.pi)-math.pi


def clamp(a, limit):
    return max(-limit, min(limit, a))


def bearing(a, b):
    return math.atan2(b[1]-a[1], b[0]-a[0])


def kind(o):
    # vision.py v2.8: cor + forma para objetos sem ArUco; "uncertain" = forma contradiz
    # a cor -> não é tratado. "plain" = ArUco com ID não reservado -> expulsar.
    return o.kind if o.kind in ('cube', 'cylinder', 'plain') else None


def play_victory():
    """Toca a música numa thread, para não bloquear a dança."""
    def run():
        try:
            import winsound
            for freq, ms in VICTORY:
                if freq:
                    winsound.Beep(freq, ms)
                else:
                    time.sleep(ms / 1000)
        except Exception as exc:  # fora do Windows ou sem som
            print('Musica indisponivel:', exc)
    threading.Thread(target=run, daemon=True).start()


def method_of(o_or_tagged):
    tagged = o_or_tagged if isinstance(o_or_tagged, bool) else o_or_tagged.marker_id is not None
    return 'aruco' if tagged else 'cor'


def target_point(zones, offsets, k, tagged):
    """Onde o centro MEDIDO do objeto tem de ficar para ele estar centrado na zona."""
    zx, zy = zones[k]
    dx, dy = offsets.get(k, {}).get(method_of(tagged), (0.0, 0.0))
    return (zx + dx, zy + dy)


def load_offsets():
    try:
        data = json.loads(OFFSETS_FILE.read_text(encoding='utf-8'))
        return {k: {m: tuple(map(float, v)) for m, v in d.items()} for k, d in data.items()}
    except FileNotFoundError:
        return {}
    except Exception as exc:
        print('Aviso: zone_offsets.json invalido:', exc)
        return {}


def save_offsets(offsets):
    OFFSETS_FILE.write_text(json.dumps(offsets, indent=2), encoding='utf-8')


class Controller:
    def __init__(self, zones, log, offsets=None):
        self.zones = zones
        self.offsets = offsets or {}
        self.log = log
        self.state = 'CHOOSE'
        self.target = None
        self.attempt = 0
        self.since = 0
        self.empty_since = None
        self.best = float('inf')
        self.progress_at = 0
        self.reason = ''
        self.waypoint = None
        self.orbit_sign = 0
        self.back_origin = None
        self.delivered = []
        self.delivery_candidate = None
        self.route = []
        self.sensor_error = 0.0
        self.mode = 'deliver'    # 'deliver' (até à zona) ou 'eject' (para fora da arena)
        self.goal = None         # destino em modo 'eject'
        self.target_fails = {}    # ID do objeto -> vezes abandonado
        self.target_fail_pos = [] # posições de objetos SEM ID abandonados
        self.lost_since = None    # início do período sem câmara sobre o alvo
        self.target_src = ''      # 'visao' / 'sensores' / 'memoria'
        self.contact_off = None   # cm robô->objeto ao longo da frente, medido no contacto
        self.slip_since = None    # início da perda de contacto no empurrão

    def failures(self, o):
        """Quantas vezes este objeto já foi abandonado."""
        if o.marker_id is not None:
            return self.target_fails.get(o.marker_id, 0)
        return sum(distance((o.x,o.y),p) < TARGET_FAIL_NEAR for p in self.target_fail_pos)

    def go(self, state, now):
        self.state, self.since = state, now
        self.log(now, 'estado', state)
        return 0, 0

    def hold(self, reason, now):
        self.reason = reason
        self.log(now, 'hold', self.state, detail=reason)
        return self.go('HOLD', now)

    def goal_for(self, k):
        if self.mode == 'eject':
            return self.goal
        return target_point(self.zones, self.offsets, k, self.target[1] is not None)

    @staticmethod
    def exit_point(op):
        """Ponto fora da arena, em linha reta pela borda mais próxima do objeto."""
        x, y = op
        edges = [(x, (-1, 0)), (ARENA_W - x, (1, 0)), (y, (0, -1)), (ARENA_H - y, (0, 1))]
        d, (dx, dy) = min(edges, key=lambda e: e[0])
        return (x + dx * (d + EJECT_OVERSHOOT), y + dy * (d + EJECT_OVERSHOOT))

    @staticmethod
    def edge_distance(p):
        return min(p[0], ARENA_W - p[0], p[1], ARENA_H - p[1])

    def fail(self, reason, now):
        """Falha com o objeto atual: abandona-o e segue para o próximo (não pára o ensaio)."""
        if self.target:
            k, mid, op = self.target
            if mid is None:
                self.target_fail_pos.append(op)
            else:
                self.target_fails[mid] = self.target_fails.get(mid, 0) + 1
        self.reason = reason
        self.waypoint = None
        self.delivery_candidate = None
        self.lost_since = None
        self.slip_since = None
        if self.mode == 'eject':
            self.log(now, 'expulsao_abandonada', detail=reason)
            return self.go('RETURN', now)   # pode estar junto à borda: volta para dentro
        self.log(now, 'alvo_abandonado', self.target[0] if self.target else '', detail=reason)
        self.target = None
        self.goal = None
        return self.go('CHOOSE', now)

    def steer(self, r, p, speed):
        err = wrap(bearing((r.x,r.y), p)-r.theta)
        if abs(err) > math.radians(12):
            return 0, TURN_SIGN * math.copysign(min(TURN_MAX,max(40,abs(err)*100)),err)
        return speed, clamp(TURN_SIGN*100*err, 25)

    def track(self, objects, now):
        # O tipo (k) foi decidido na escolha e fica trancado: a classificação atual
        # do objeto é ignorada (pode passar a 'uncertain' quando o robô o tapa).
        # 'old' é a posição em que acreditamos (visão, sensores ou memória).
        k, mid, old = self.target
        if mid is not None:
            matches = [o for o in objects if o.marker_id == mid]
        else:
            hidden = self.lost_since is not None and now-self.lost_since > 1.0
            gate = REACQUIRE_GATE if hidden else TRACK_GATE
            near = [o for o in objects if o.marker_id is None and
                    distance(old,(o.x,o.y)) <= gate]
            # Preferir o objeto da mesma cor (a cor não muda com a oclusão); senão, o mais próximo.
            matches = [o for o in near if getattr(o,'by_color',None) == k] or near
        if not matches:
            return None
        o = min(matches,key=lambda o: distance(old,(o.x,o.y)))
        self.target = k, mid, (o.x,o.y)
        return o

    def retry(self, r, now, reason):
        self.attempt += 1
        self.log(now,'realinhar', self.state,detail=reason)
        if self.attempt >= MAX_ATTEMPTS:
            return self.fail('limite de tentativas: '+reason,now)
        self.back_origin = (r.x,r.y)
        self.orbit_sign = 0
        return self.go('BACK',now)

    def plan(self, rp, op, goal):
        # Caminho mais curto entre as duas alternativas em torno do alvo.
        # Nao considera outros objetos nem limites da arena.
        h = bearing(op, goal)
        start = bearing(op, rp)
        end = wrap(h + math.pi)
        radius = STANDOFF
        d = distance(rp, op)
        if abs(wrap(start-end)) < math.radians(15) and d >= radius:
            return [(op[0]+radius*math.cos(end), op[1]+radius*math.sin(end))]
        candidates = {}
        for sign in (-1, 1):
            sweep = ((end-start)*sign) % (2*math.pi)
            n = max(1, math.ceil(sweep/math.radians(25)))
            angles = [start+sign*sweep*i/n for i in range(n+1)]
            points = [(op[0]+radius*math.cos(a), op[1]+radius*math.sin(a)) for a in angles]
            cost = sum(distance(a,b) for a,b in zip([rp]+points,points))
            candidates[sign] = (cost, points)
        best = min(candidates, key=lambda k: candidates[k][0])
        # Histerese: manter o lado já escolhido enquanto não for muito pior que o outro.
        if self.orbit_sign in candidates and candidates[self.orbit_sign][0] <= ORBIT_SWITCH * candidates[best][0]:
            best = self.orbit_sign
        self.orbit_sign = best
        return candidates[best][1]

    def begin_plan(self, rp, op, goal, now):
        self.route = self.plan(rp,op,goal)
        self.plan_origin = op
        self.log(now,'trajetoria',self.target[0],*op,json.dumps(self.route+[goal]))
        return self.go('APPROACH',now)

    def replan(self, rp, op, goal, now):
        """Refaz a trajetória a meio da aproximação, sem reiniciar o relógio da aproximação."""
        self.route = self.plan(rp,op,goal)
        self.plan_origin = op
        self.log(now,'replaneamento',self.target[0],*op,json.dumps(self.route+[goal]))

    def sensor_bias(self, sensors):
        weights = [max(0.0,float(v)-CONTACT*0.35) for v in sensors[:5]]
        total = sum(weights)
        return sum(i*w for i,w in zip((-1,-.5,0,.5,1),weights))/total if total else 0.0

    def step(self, arena, sensors, now):
        r = arena.robot
        if r is None or len(sensors)!=7:
            return self.hold('pose ou sensores indisponiveis', now)
        rp = (r.x,r.y)
        if self.state in ('DONE','HOLD'):
            return 0,0
        if self.state == 'CENTER':
            center = (ARENA_W/2, ARENA_H/2)
            if distance(rp, center) <= CENTER_TOL or now-self.since > CENTER_TIMEOUT:
                self.log(now,'centro',detail=f'{rp[0]:.1f},{rp[1]:.1f}')
                play_victory()
                return self.go('DANCE',now)
            return self.steer(r, center, TRAVEL_SPEED)
        if self.state == 'DANCE':
            t = now-self.since
            for dur, fwd, turn in DANCE:
                if t < dur:
                    return fwd, turn
                t -= dur
            self.log(now,'vitoria')
            return self.go('DONE',now)
        if self.state == 'WAIT':
            if now-self.since >= DELIVERY_WAIT:
                # Expulsar o objeto acabado de entregar.
                k, mid, op = self.target
                self.mode = 'eject'
                self.goal = self.exit_point(op)
                self.attempt = 0
                self.lost_since = None
                self.log(now, 'expulsar', k, *op, json.dumps({'destino': self.goal}))
                return self.begin_plan(rp, op, self.goal, now)
            return 0,0
        if self.state == 'EJECT_FINISH':
            # O centro do objeto já saiu; empurrar mais um pouco para sair por inteiro.
            if now-self.since >= EJECT_EXTRA_TIME:
                return self.go('RETURN', now)
            return PUSH_SPEED, 0
        if self.state == 'RETURN':
            # Recuar a direito (o robô está virado para fora) até estar dentro da arena.
            if self.edge_distance(rp) >= RETURN_MARGIN:
                self.log(now, 'dentro_da_arena', detail=f'{rp[0]:.1f},{rp[1]:.1f}')
                self.target = None
                self.mode = 'deliver'
                self.goal = None
                return self.go('CHOOSE', now)
            if max(sensors[5:7]) >= CONTACT:
                return self.hold('regresso bloqueado por sensor traseiro', now)
            if now-self.since > RETURN_TIMEOUT:
                return self.hold('regresso a arena sem progresso', now)
            return -REVERSE_SPEED, 0
        if self.state == 'RELEASE':
            if distance(rp,self.back_origin)>=RELEASE_DISTANCE:
                self.log(now,'recuo_concluido',detail='pausa 2s')
                return self.go('WAIT',now)
            if max(sensors[5:7])>=CONTACT:
                return self.hold('recuo bloqueado por sensor traseiro',now)
            if now-self.since>8:
                return self.hold('recuo sem progresso',now)
            return -REVERSE_SPEED,0
        if self.state == 'CHOOSE':
            pending = [o for o in arena.objects if kind(o) in self.zones and
                       distance((o.x,o.y),target_point(self.zones,self.offsets,kind(o),o.marker_id is not None)) > DELIVERY_RADIUS]
            # Lisos: sempre pendentes enquanto estiverem na arena.
            pending += [o for o in arena.objects if kind(o)=='plain']
            # Objetos já abandonados demasiadas vezes ficam de fora.
            pending = [o for o in pending if self.failures(o) < TARGET_MAX_FAILS]
            if not pending:
                if self.empty_since is None: self.empty_since=now
                if now-self.empty_since>=2:
                    self.log(now,'sem_objetos',detail='ir para o centro')
                    return self.go('CENTER',now)
                return 0,0
            o=min(pending,key=lambda o:distance(rp,(o.x,o.y)))
            self.target=kind(o),o.marker_id,(o.x,o.y)
            self.attempt=0
            self.orbit_sign=0    # objeto novo: lado de contorno escolhido de raiz
            self.empty_since=None
            self.lost_since=None
            self.delivery_candidate=None
            self.contact_off=None
            self.slip_since=None
            self.target_src='visao'
            if kind(o)=='plain':
                # Objeto liso: sem zona, vai diretamente para fora da arena.
                self.mode='eject'
                self.goal=self.exit_point((o.x,o.y))
                self.log(now,'alvo_liso','plain',o.x,o.y,json.dumps({'id':o.marker_id,'destino':self.goal}))
                return self.begin_plan(rp,(o.x,o.y),self.goal,now)
            self.mode='deliver'
            self.goal=None
            self.log(now,'alvo',kind(o),o.x,o.y,str(o.marker_id))
            return self.begin_plan(rp,(o.x,o.y),target_point(self.zones,self.offsets,kind(o),o.marker_id is not None),now)
        if self.state=='BACK':
            if max(sensors[5:7])>=CONTACT: return self.hold('sensor traseiro ativo',now)
            if distance(rp,self.back_origin)<6:
                if now-self.since>8: return self.fail('recuo sem progresso',now)
                return -REVERSE_SPEED,0
        k,mid,_=self.target
        front=max(sensors[:5])
        touching=front>=CONTACT*CONTACT_KEEP
        o=self.track(arena.objects,now)
        if o is not None:
            if self.lost_since is not None:
                self.log(now,'alvo_reencontrado',k,o.x,o.y,f'{now-self.lost_since:.1f}s ({self.target_src})')
            self.lost_since=None
            self.target_src='visao'
            if self.state=='PUSH' and touching:
                # Atualizar a distância robô->objeto (usada quando a câmara o perder).
                ahead=(o.x-r.x)*math.cos(r.theta)+(o.y-r.y)*math.sin(r.theta)
                if CONTACT_OFF_MIN<=ahead<=CONTACT_MAX_DIST:
                    self.contact_off=ahead if self.contact_off is None else .7*self.contact_off+.3*ahead
        else:
            if self.lost_since is None:
                self.lost_since=now
                self.log(now,'alvo_oculto',k,*self.target[2],self.state)
            if self.state in ('PUSH','CONTACT') and touching:
                # Câmara perdeu-o mas os sensores sentem-no: está à frente do robô e anda com ele.
                off=self.contact_off or CONTACT_OFF_DEFAULT
                self.target=(k,mid,(r.x+off*math.cos(r.theta),r.y+off*math.sin(r.theta)))
                self.target_src='sensores'
            else:
                # Sem câmara nem contacto: alvo fixo na última posição conhecida.
                self.target_src='memoria'
            if self.mode=='eject' and self.state in ('PUSH','CONTACT','BACK') and \
                    self.edge_distance(self.target[2])<=EJECT_DONE_MARGIN:
                # A visão ignora objetos fora da arena: desapareceu junto à borda = expulso.
                self.log(now,'expulso',self.target[0],*self.target[2])
                return self.go('EJECT_FINISH',now)
            if self.target_src=='memoria' and now-self.lost_since>LOST_GIVEUP:
                return self.fail('alvo perdido (sem camara nem contacto)',now)
        k,mid,op=self.target
        goal=self.goal_for(k)
        remaining=distance(op,goal)
        if self.mode=='deliver' and remaining<=DELIVERY_RADIUS and self.target_src!='memoria':
            if self.delivery_candidate is None: self.delivery_candidate=now
            if now-self.delivery_candidate>=DELIVERY_CONFIRM_S:
                self.delivered.append((k,mid,op))
                self.log(now,'entregue',k,*op,json.dumps({'id':mid,'zona':goal,'fonte':self.target_src}))
                self.back_origin=rp
                self.waypoint=None
                return self.go('RELEASE',now)
            return 0,0
        self.delivery_candidate=None
        if self.state=='BACK': return self.begin_plan(rp,op,goal,now)
        heading=bearing(op,goal)
        d=distance(rp,op)
        err=wrap(bearing(rp,op)-r.theta)
        side=wrap(bearing(op,rp)-(heading+math.pi))
        self.sensor_error=self.sensor_bias(sensors)
        if self.state=='APPROACH':
            if now-self.since>60: return self.fail('aproximacao sem progresso',now)
            if distance(op,self.plan_origin)>REPLAN_DIST: self.replan(rp,op,goal,now)
            while self.route and distance(rp,self.route[0])<2.5: self.route.pop(0)
            if not self.route:
                self.waypoint=None
                return self.go('CONTACT',now)
            self.waypoint=self.route[0]
            return self.steer(r,self.waypoint,TRAVEL_SPEED)
        if self.state=='CONTACT':
            if now-self.since>15: return self.retry(r,now,'contacto nao confirmado')
            if abs(side)>math.radians(CONTACT_SIDE_MAX): return self.retry(r,now,'fora do eixo')
            if abs(err)>math.radians(12): return self.steer(r,op,CONTACT_SPEED)
            # Com a câmara, o objeto tem de estar perto; sem ela, valem os sensores.
            if front>=CONTACT and (d<=CONTACT_MAX_DIST or self.target_src!='visao'):
                if self.contact_off is None:
                    ahead=(op[0]-r.x)*math.cos(r.theta)+(op[1]-r.y)*math.sin(r.theta)
                    self.contact_off=min(max(ahead,CONTACT_OFF_MIN),CONTACT_MAX_DIST) \
                        if self.target_src=='visao' else CONTACT_OFF_DEFAULT
                self.best=remaining
                self.progress_at=now
                self.slip_since=None
                return self.go('PUSH',now)
            return CONTACT_SPEED,clamp(TURN_SIGN*90*err,15)
        if self.state=='PUSH':
            if remaining<self.best-.7:
                self.best=remaining
                self.progress_at=now
            if now-self.progress_at>7: return self.retry(r,now,'objeto sem progresso')
            # Sem recuo por desalinhamento: sensores + visão corrigem a direção.
            if not touching:
                if self.slip_since is None: self.slip_since=now
                if now-self.slip_since>=SLIP_S:
                    self.slip_since=None
                    self.log(now,'contacto_perdido',k,*op,self.target_src)
                    return self.go('CONTACT',now)
            else:
                self.slip_since=None
            if self.target_src=='visao' and (d>CONTACT_MAX_DIST+4 or abs(err)>math.radians(45)):
                return self.go('CONTACT',now)   # objeto fugiu: reencostar sem recuar
            goal_err=wrap(heading-r.theta)
            # Sensor 0 esquerda, 4 direita; drive negativo roda para a direita
            # na convencao empirica TURN_SIGN=-1 (confirmar em bancada).
            turn=clamp(TURN_SIGN*(90*err+35*goal_err+SENSOR_GAIN*self.sensor_error),25)
            # Abrandar perto do destino para o objeto parar em cima do marcador.
            speed=PUSH_SPEED_MIN+(PUSH_SPEED-PUSH_SPEED_MIN)*min(1.0,remaining/SLOW_DIST)
            return speed,turn
        return self.hold('estado invalido',now)


class Diagnostics:
    fields = ('t_s version active state_before state_after state_age_s reason '
              'robot_x robot_y robot_theta_deg target_kind target_id target_x target_y '
              'goal_x goal_y target_distance_cm goal_distance_cm heading_error_deg '
              'push_axis_error_deg waypoint_x waypoint_y attempts best_distance_cm '
              'no_progress_s lost_s sensor_0 sensor_1 sensor_2 sensor_3 sensor_4 '
              'sensor_5 sensor_6 front_max rear_max contact_threshold contact '
              'requested_forward requested_turn sent_left sent_right action '
              'markers zones_visible zones_cached objects loop_ms error sensor_bias route delivered mode target_src').split()

    def __init__(self, file, start):
        self.writer = csv.DictWriter(file, fieldnames=self.fields)
        self.file, self.start = file, start
        self.writer.writeheader()
        file.flush()

    def record(self, now, vision, arena, ctrl, zones, active, before, sensors,
               requested, sent, action, reason='', error=''):
        row = dict(t_s=round(now-self.start, 3), version=VERSION, active=active,
                   state_before=before, state_after=ctrl.state if ctrl else '',
                   reason=reason or (ctrl.reason if ctrl else ''), action=action,
                   requested_forward=requested[0], requested_turn=requested[1],
                   sent_left=sent[0], sent_right=sent[1], contact_threshold=CONTACT,
                   markers=json.dumps(sorted(getattr(vision, '_last_markers', {}))),
                   zones_visible=json.dumps(arena.zones if arena else {}),
                   zones_cached=json.dumps(zones), error=error,
                   loop_ms=round((time.monotonic()-now)*1000, 1))
        if sensors is not None:
            row.update({f'sensor_{i}': v for i,v in enumerate(sensors[:7])})
            if len(sensors)==7:
                row.update(front_max=max(sensors[:5]), rear_max=max(sensors[5:]),
                           contact=max(sensors[:5])>=CONTACT)
        if arena is not None:
            row['objects']=json.dumps([dict(kind=o.kind, color=o.by_color, shape=o.by_shape,
                                            id=o.marker_id, x=o.x,y=o.y) for o in arena.objects])
            r=arena.robot
            if r is not None:
                row.update(robot_x=r.x,robot_y=r.y,robot_theta_deg=math.degrees(r.theta))
        else: r=None
        if ctrl:
            row.update(sensor_bias=ctrl.sensor_error,route=json.dumps(ctrl.route),delivered=json.dumps(ctrl.delivered),mode=ctrl.mode,target_src=ctrl.target_src)
            row.update(attempts=ctrl.attempt, state_age_s=round(now-ctrl.since,3) if ctrl.since else '',
                       best_distance_cm=ctrl.best if math.isfinite(ctrl.best) else '',
                       no_progress_s=round(now-ctrl.progress_at,3) if ctrl.progress_at else '',
                       lost_s=round(now-ctrl.lost_since,3) if getattr(ctrl,'lost_since',None) is not None else '')
            if ctrl.waypoint: row.update(waypoint_x=ctrl.waypoint[0],waypoint_y=ctrl.waypoint[1])
            if ctrl.target:
                k,mid,op=ctrl.target
                g=ctrl.goal_for(k)
                row.update(target_kind=k,target_id=mid,target_x=op[0],target_y=op[1],
                           goal_x=g[0],goal_y=g[1],goal_distance_cm=distance(op,g))
                if r is not None:
                    rp=(r.x,r.y)
                    row.update(target_distance_cm=distance(rp,op),
                               heading_error_deg=math.degrees(wrap(bearing(rp,op)-r.theta)),
                               push_axis_error_deg=math.degrees(wrap(bearing(op,rp)-(bearing(op,g)+math.pi))))
        self.writer.writerow(row)
        self.file.flush()


def run(args):
    print('main.py v'+VERSION+' — sem limites da arena / sem desvio de obstaculos')
    debug_path=Path(args.debug_log) if args.debug_log else Path(args.log).with_name(Path(args.log).stem+'_debug.csv')
    if debug_path.resolve()==Path(args.log).resolve():
        raise ValueError('Logs devem ter nomes diferentes')
    print('Log diagnostico:', debug_path)
    vision=Vision(args.camera)
    try:
        with open(args.log,'x',newline='',encoding='utf-8') as f, open(debug_path,'x',newline='',encoding='utf-8') as df, Robot(port=args.port) as robot:
            writer=csv.writer(f)
            writer.writerow(['t_s','evento','tipo','x_cm','y_cm','duracao_s'])
            start=time.monotonic()
            diag=Diagnostics(df,start)
            def log(now,event,typ='',x='',y='',detail=''):
                writer.writerow([round(now-start,2),event,typ,x,y,detail]); f.flush()
                print(event,typ,x,y,detail)
            zones={}
            zone_samples={'cube':[],'cylinder':[]}
            offsets=load_offsets()
            if offsets: print('Desvios de entrega carregados:', offsets)
            offset_until=0.0
            offset_samples={}
            ctrl=None
            active=False
            robot.stop()
            last_reason=''
            lost_since=None
            show_objects=False
            try:
                while True:
                    now=time.monotonic()
                    arena=None
                    sensors=None
                    before=ctrl.state if ctrl else ''
                    requested=(0,0)
                    sent=(0,0)
                    action='stop'
                    reason=''
                    frame=vision.read()
                    if vision.calibrated or vision.calibrate(frame):
                        arena=vision.update(frame)
                    valid=arena is not None and arena.robot is not None and all(math.isfinite(v) for v in (arena.robot.x,arena.robot.y,arena.robot.theta))
                    if not zones and arena is not None:
                        # Memorizar as zonas UMA vez por arranque: mediana de várias leituras.
                        for k in zone_samples:
                            if k in arena.zones and len(zone_samples[k])<ZONE_SAMPLES:
                                zone_samples[k].append(arena.zones[k])
                        if all(len(v)>=ZONE_SAMPLES for v in zone_samples.values()):
                            for k,v in zone_samples.items():
                                xs=sorted(p[0] for p in v); ys=sorted(p[1] for p in v)
                                zones[k]=(xs[len(xs)//2],ys[len(ys)//2])
                                spread=max(xs[-1]-xs[0],ys[-1]-ys[0])
                                log(now,'zona_memorizada',k,*zones[k],f'variacao {spread:.2f} cm')
                    if not zones:
                        n=min(len(v) for v in zone_samples.values())
                        reason=f'a memorizar zonas ({n}/{ZONE_SAMPLES}) - marcadores 20 e 21 visiveis'
                    else:
                        reason='' if valid else 'sem pose/calibracao'
                    if reason:
                        robot.stop()
                        if active:
                            # Perda breve: parar e esperar, sem desativar.
                            if lost_since is None:
                                lost_since=now
                                log(now,'pose_perdida',detail=reason)
                            elif now-lost_since>POSE_LOST_MAX:
                                log(now,'pausa_seguranca',detail=f'{reason} ha {now-lost_since:.1f}s')
                                active=False
                                lost_since=None
                    elif lost_since is not None:
                        log(now,'pose_recuperada',detail=f'{now-lost_since:.1f}s')
                        lost_since=None
                    if active and not reason:
                        sensors=robot.prox()
                        fwd,turn=ctrl.step(arena,sensors,now)
                        requested=(fwd,turn)
                        if ctrl.state in ('HOLD','DONE'):
                            active=False
                            robot.stop()
                            log(now,'pausa',ctrl.state,detail=ctrl.reason)
                        else:
                            scale=max(1,abs(fwd-turn)/MAX_SPEED,abs(fwd+turn)/MAX_SPEED)
                            robot.drive(fwd/scale,turn/scale)
                            sent=(int((fwd-turn)/scale),int((fwd+turn)/scale))
                            action="drive" if fwd or turn else "stop"
                    else: robot.stop()
                    if active and reason:
                        reason=f'a aguardar pose ({now-lost_since:.1f}s)' if lost_since else reason
                    diag.record(now,vision,arena,ctrl,zones,active,before,sensors,requested,sent,action,reason)
                    view=vision.draw(frame,arena) if arena is not None else frame.copy()
                    if zones and vision.calibrated:
                        # Zonas memorizadas, raio de entrega e distância de cada objeto à sua zona.
                        for k,(zx,zy) in zones.items():
                            c,e=vision._to_px([(zx,zy),(zx+DELIVERY_RADIUS,zy)])
                            rad=max(2,int(math.hypot(e[0]-c[0],e[1]-c[1])))
                            cv2.drawMarker(view,c,(255,0,255),cv2.MARKER_CROSS,18,2)
                            cv2.circle(view,c,rad,(255,0,255),2)
                        if arena is not None:
                            for o in arena.objects:
                                k=kind(o)
                                if k in zones:
                                    p=vision._to_px([(o.x,o.y)])[0]
                                    tp=target_point(zones,offsets,k,o.marker_id is not None)
                                    d=distance((o.x,o.y),tp)
                                    cv2.circle(view,vision._to_px([tp])[0],4,(0,255,0),-1)
                                    cv2.putText(view,f'd={d:.1f}cm',(p[0]+8,p[1]+34),cv2.FONT_HERSHEY_SIMPLEX,.5,
                                                (0,255,0) if d<=DELIVERY_RADIUS else (255,0,255),2)
                    # Medição do desvio objeto-zona (tecla o).
                    if offset_until and arena is not None and zones:
                        for o in arena.objects:
                            k=kind(o)
                            if k in zones and distance((o.x,o.y),zones[k])<=OFFSET_SEARCH:
                                offset_samples.setdefault((k,method_of(o)),[]).append((o.x-zones[k][0],o.y-zones[k][1]))
                        if now>=offset_until:
                            offset_until=0.0
                            if not offset_samples:
                                print('Nenhum objeto a menos de 10 cm de uma zona. Nada alterado.')
                            for (k,m),v in offset_samples.items():
                                if len(v)<5: continue
                                xs=sorted(p[0] for p in v); ys=sorted(p[1] for p in v)
                                off=(round(xs[len(xs)//2],2),round(ys[len(ys)//2],2))
                                offsets.setdefault(k,{})[m]=off
                                log(now,'desvio_zona',k,*off,f'{m} ({len(v)} leituras)')
                            if offset_samples:
                                save_offsets(offsets)
                                print('Guardado em',OFFSETS_FILE)
                    status=reason or (ctrl.state+(' | '+ctrl.reason if ctrl.reason else '') if ctrl else 'PRONTO')
                    if offset_until: status='A MEDIR DESVIO das zonas - nao mexer nos objetos'
                    cv2.putText(view,('ATIVO ' if active else 'PAUSA ')+status,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,0) if active else (0,0,255),2)
                    cv2.putText(view,'v'+VERSION+' | Espaco: iniciar/pausar | o: medir desvio zonas | f: janela objetos | q: sair',(15,55),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1)
                    cv2.imshow('main.py',view)
                    if show_objects and vision.last_objects_view is not None:
                        cv2.imshow('OBJETOS',vision.last_objects_view)
                    key=cv2.waitKey(1)&255
                    if key in (ord('q'),27) or cv2.getWindowProperty('main.py',cv2.WND_PROP_VISIBLE)<1: break
                    if key==ord('f'):
                        show_objects=not show_objects
                        if not show_objects: cv2.destroyWindow('OBJETOS')
                    if key==ord('o') and not active and zones:
                        offset_samples={}
                        offset_until=now+OFFSET_CAL_S
                        print('A medir desvio: objetos centrados a mao nas zonas, sem lhes mexer...')
                    if key==32:
                        robot.stop()
                        if active: active=False; log(now,'pausa_manual')
                        elif not reason:
                            previous=ctrl
                            ctrl=Controller(zones,log,offsets)
                            if previous:
                                ctrl.delivered=previous.delivered.copy()
                                ctrl.target_fails=previous.target_fails.copy()
                                ctrl.target_fail_pos=previous.target_fail_pos.copy()
                            active=True; log(now,'inicio',detail=VERSION)
                    time.sleep(max(0,.1-(time.monotonic()-now)))
            except Exception:
                error=traceback.format_exc()
                try:
                    robot.stop()
                finally:
                    log(time.monotonic(),'erro',detail=error)
                    diag.record(now,vision,arena,ctrl,zones,False,before,sensors,requested,('', ''),'exception',reason,error)
                raise
            finally: robot.stop()
    finally:
        vision.close(); cv2.destroyAllWindows()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description='Triagem Thymio v'+VERSION)
    ap.add_argument('--camera',type=int,default=0)
    ap.add_argument('--port')
    ap.add_argument('--log',default=time.strftime('ensaio_v84_%Y%m%d_%H%M%S.csv'))
    ap.add_argument('--debug-log', help='CSV detalhado (por omissao: <log>_debug.csv)')
    ap.add_argument('--mode',choices=['deliver'],default='deliver')
    run(ap.parse_args())