# Relatório de exploração dos dados — projeto Thymio

Data da análise: 2026-12-13. Exploração só de leitura: nenhum ficheiro existente foi alterado e nenhum modelo foi treinado.

**Convenção de evidência** usada ao longo do relatório:

- **[dados]**: observado diretamente nos CSV.
- **[código]**: confirmado ao ler `main.py`, `vision.py`, `robot.py` ou `colors.json` (só leitura).
- **a confirmar**: plausível, mas nem os dados nem o código o provam de forma inequívoca.

---

## 0. Resumo

- Há **29 CSV** no projeto (fora do ambiente virtual `.thymio/`), em **3 formatos**:
  1. **Eventos de ensaio** `ensaio_vXX_YYYYMMDD_HHMMSS.csv`: 12 ficheiros, 6 colunas, um registo por evento.
  2. **Diagnóstico de ensaio** `ensaio_..._debug.csv`: 12 ficheiros, 52 colunas, amostragem a 10 Hz.
  3. **Índice de recortes de imagem** `dataset_sessaoN/index.csv`: 5 ficheiros, 8 colunas, um registo por recorte PNG (160×160).
- `ensaios.zip` tem mais 21 CSV, mas são **cópias byte a byte** (MD5 idêntico) de ficheiros que já estão na raiz. Não acrescenta dados.
- **Número de sessões: 17, não "mais de 20".** São 12 ensaios do robô mais 5 sessões de recolha de imagens. Além disso, **5 dos 12 ensaios nunca chegaram a ativar o robô**: só memorizaram as zonas. **a confirmar**: se existem mais sessões guardadas noutro sítio.
- O schema é **100 % consistente** dentro de cada formato: cabeçalhos iguais e nenhuma linha com número de colunas errado. Mudam é a **semântica e o preenchimento** entre versões do software (v7.4 → v8.3).
- **Não existe nenhuma coluna de "sucesso/falha" por linha.** As únicas labels explícitas são:
  - a classe do objeto (`etiqueta` nos índices de imagem; `target_kind` no debug);
  - o estado da máquina de estados e a ação;
  - eventos de resultado (`entregue`, `expulso`, `expulsao_abandonada`, `alvo_abandonado`, `vitoria`). Estes eventos são **poucos**: 14 entregas, 23 expulsões e 10 abandonos no total.

---

## 1. Inventário de CSV

"Linhas" = registos CSV de dados, sem contar o cabeçalho. Tamanho em bytes.

### 1.1 Ensaios do robô (raiz do projeto)

| Sessão (ensaio) | Versão `main.py` | Eventos: tamanho / linhas | Debug: tamanho / linhas | Duração debug | Robô chegou a ativar? |
|---|---|---|---|---|---|
| 20261213_132707 | 7.4 | 202 / 2 | 1 820 385 / 1 230 | 123 s | não |
| 20261213_133039 | 7.4 | 202 / 2 | 737 143 / 548 | 59 s | não |
| 20261213_133249 | 7.4 | 201 / 2 | 1 044 854 / 782 | 78 s | não |
| 20261213_133440 | 7.4 | 9 011 / 127 | 4 309 537 / 2 742 | 275 s | sim |
| 20261213_133932 | 7.4 | 37 / **0** (só cabeçalho) | 1 496 884 / 1 598 | 160 s | não |
| 20261213_134626 | 7.4 | 203 / 2 | 302 466 / 321 | 32 s | não |
| 20261213_134710 | 7.4 | 203 / 2 | 1 442 380 / 1 544 | 155 s | não |
| 20261213_135246 | 8.0 | 18 085 / 258 | 7 371 949 / 6 273 | 629 s | sim (terminou em `DONE`/vitória) |
| 20261213_163929 | 8.0 | 15 573 / 172 | 8 139 418 / 6 312 | 633 s | sim |
| 20261213_165232 | 8.1 | 25 291 / 227 | 5 219 338 / 4 379 | 439 s | sim |
| 20261213_170109 | 8.2 | 42 754 / 212 | 1 074 632 / 640 | 64 s | sim (só `APPROACH`) |
| 20261213_170451 | 8.3 | 9 822 / 147 | 8 315 957 / 9 362 | 939 s | sim (terminou em `DONE`/vitória) |

Totais: 1 153 linhas de eventos e 35 731 linhas de debug. Só 17 856 linhas de debug têm `active=True`.

Cada sessão é identificada pelo par de ficheiros com o mesmo prefixo `ensaio_vXX_<data>_<hora>`. A versão vem no nome do ficheiro e também na coluna `version` [dados].

### 1.2 Sessões de recolha de imagens

| Ficheiro | Tamanho | Linhas | PNG na pasta | Linhas sem PNG | PNG sem linha | Intervalo de tempo (nomes dos ficheiros) |
|---|---|---|---|---|---|---|
| dataset_sessao1/index.csv | 203 724 | 2 643 | 2 493 | 150 | 0 | 14:04:22 → 14:08:35 |
| dataset_sessao2/index.csv | 103 264 | 1 338 | 1 104 | 274 | 40 | 14:16:23 → 14:18:46 |
| dataset_sessao3/index.csv | 99 380 | 1 276 | 939 | 337 | 0 | 14:19:35 → 14:22:06 |
| dataset_sessao4/index.csv | 124 651 | 1 612 | 1 445 | 283 | 116 | 15:54:51 → 15:58:08 |
| dataset_sessao5/index.csv | 105 165 | 1 350 | 1 235 | 334 | 219 | 16:14:58 → 16:17:06 |

Todas as datas são de 2026-12-13. As sessões de imagem foram recolhidas **entre** os ensaios 135246 e 163929 [dados].

### 1.3 `ensaios.zip`

Tem 21 ficheiros, todos **idênticos** às cópias na raiz [dados: MD5]. Ficam de fora do zip:

- o par `..._132707`;
- `ensaio_v83_..._170451_debug.csv`.

---

## 2. Formatos de CSV

### 2.1 Formato A: eventos de ensaio (6 colunas)

Escrito por `log(now, event, typ, x, y, detail)` em `main.py` [código]. O **nome da 6.ª coluna (`duracao_s`) engana**: no código, esta coluna é um campo genérico `detail`, e o que guarda depende do evento.

| Coluna | Tipo observado | % nulos | Exemplos | Unidade provável |
|---|---|---|---|---|
| `t_s` | float (2 casas decimais) | 0 % | 1.91, 9.33, 632.43 | segundos desde o arranque do programa (`time.monotonic()`) [código] |
| `evento` | string (24 valores) | 0 % | estado, trajetoria, alvo, entregue, expulso… | — |
| `tipo` | string (16 valores) | 8.3 % | estado FSM (`APPROACH`, `PUSH`…) **ou** classe de objeto (`cube`, `cylinder`, `plain`), conforme o evento | — |
| `x_cm`, `y_cm` | float | 65.2 % | 40.49 / 15.06 | cm, coordenadas da arena [código: arena 100×80 cm]. **Exceção**: em `desvio_zona` valem 0.32 / −0.91, ou seja, são um **desvio** e não uma posição |
| `duracao_s` | misto (str 479, float 19, int 6) | 56.3 % | ver tabela abaixo | depende do evento |

**Amostragem**: não há frequência fixa, porque é orientado a eventos. O intervalo mediano entre eventos é ~0.1 s, porque os eventos surgem em rajadas. Os intervalos máximos vão de 15 a 118 s.

**Conteúdo de `duracao_s` (detail) por evento** [dados]:

| evento | n | x/y preenchidos | `duracao_s` contém |
|---|---|---|---|
| estado | 598 | não | vazio (o novo estado vem em `tipo`) |
| trajetoria | 274 | sim (posição do alvo) | lista JSON de waypoints `[[x,y],…]` |
| dentro_da_arena | 32 | não | posição "x,y" como texto |
| alvo | 31 | sim | `marker_id` do alvo (`None`, `31`, `40`) |
| realinhar | 31 | não | motivo ("objeto desalinhado", "fora do eixo") |
| expulso | 23 | sim | vazio |
| zona_memorizada | 22 | sim (centro da zona) | "variacao X cm" |
| inicio | 19 | não | **versão do software** (7.4 … 8.3) |
| alvo_liso | 19 | sim | JSON `{"id":…, "destino":[x,y]}` |
| entregue | 14 | sim | JSON `{"id":…, "zona":[x,y]}` |
| expulsar | 14 | sim | JSON `{"destino":[x,y]}` |
| pausa | 14 | não | motivo |
| recuo_concluido | 14 | não | "pausa 2s" |
| hold | 12 | não | motivo ("alvo perdido"…) |
| expulsao_abandonada | 9 | não | motivo ("alvo perdido" 8, "limite de tentativas: objeto desalinhado" 1) |
| pose_perdida / pose_recuperada | 8 / 7 | não | "sem pose/calibracao" / tempo, por ex. "2.1s" |
| desvio_zona | 3 | sim (**desvio**) | "cor (20 leituras)" |
| sem_objetos, centro, vitoria | 2 cada | não | "ir para o centro" / "x,y" / vazio |
| pausa_seguranca, alvo_abandonado, replaneamento | 1 cada | variável | motivo / waypoints |

### 2.2 Formato B: diagnóstico de ensaio, `_debug.csv` (52 colunas)

Escrito pela classe `Diagnostics.record` em `main.py` [código]. Algumas colunas guardam **JSON dentro de uma célula** (`markers`, `zones_*`, `objects`, `route`, `delivered`).

**Amostragem** [dados]: **10 Hz** em todas as sessões. O Δt mediano é 100.0 ms e o p95 é 101 ms. O maior intervalo é 4.14 s, na sessão 133039; nas restantes fica ≤ 0.51 s. Não há timestamps a recuar. `t_s` usa o **mesmo relógio** do ficheiro de eventos: as transições de estado coincidem ao centésimo, por exemplo 19.463 s no debug e 19.46 s nos eventos da v8.3 [dados].

| Coluna | Tipo | % nulos | Exemplos / gama | Unidade provável |
|---|---|---|---|---|
| `t_s` | float (3 casas decimais) | 0 | 0 – 938.9 | s desde o arranque |
| `version` | float | 0 | 7.4, 8.0, 8.1, 8.2, 8.3 | versão de `main.py` |
| `active` | bool | 0 | True 50 % / False 50 % | robô em modo autónomo |
| `state_before`, `state_after` | str (13 valores) | 27.1 | APPROACH, CONTACT, PUSH, BACK, RELEASE, WAIT, EJECT_FINISH, RETURN, CHOOSE, HOLD, CENTER, DANCE, DONE | estado FSM antes e depois do passo |
| `state_age_s` | float | 27.1 | 0 – 596.9 | s no estado atual |
| `reason` | str (63 valores) | 60.0 | "alvo perdido", "sem pose/calibracao", "a memorizar zonas (k/20)…", "a aguardar pose (x s)" | texto livre com números embutidos |
| `robot_x`, `robot_y` | float | 7.1 | x −7.5 – 100.6; y −9.5 – 89.7 | cm, arena 100×80 [código]. 1 290 linhas caem fora de [0,100]×[0,80] (**a confirmar**: ruído de pose ou robô fora da área calibrada) |
| `robot_theta_deg` | float | 7.1 | −180 – 180 | graus. Em 585 de 589 deslocamentos em linha reta, o movimento segue (cos θ, sin θ) [dados] |
| `target_kind` | str | 46.4 | cylinder 8 142, cube 8 105, plain 2 907 | classe do objeto-alvo |
| `target_id` | int | 87.5 | 31, 40 | ID ArUco do alvo. Fica vazio quando o objeto foi detetado por cor/forma |
| `target_x`, `target_y` | float | 46.4 | 3.1 – 98.2 / 0.1 – 79.9 | cm |
| `goal_x`, `goal_y` | float | 46.4 | zonas ≈ (64.7, 51.3) e (25.2, 20.2); expulsão −15, 95 ou 115 | cm. Os valores fora da arena (−15, 95, 115) são destinos de expulsão |
| `target_distance_cm` | float | 47.0 | 0.4 – 71.2 | cm, robô→alvo (centros) [código] |
| `goal_distance_cm` | float | 46.4 | 1.2 – 49.7 | cm, alvo→destino |
| `heading_error_deg` | float | 47.0 | −180 – 180 | graus, rumo para o alvo menos θ do robô |
| `push_axis_error_deg` | float | 47.0 | −180 – 180 | graus, desalinhamento em relação ao eixo de empurrar alvo→destino |
| `waypoint_x`, `waypoint_y` | float | 68.4 | — | cm, waypoint atual (sobretudo em APPROACH) |
| `attempts` | int | 27.1 | 0 – 4 | n.º de tentativas no alvo atual |
| `best_distance_cm` | float | 40.8 | 3.0 – 46.4 | cm, melhor distância obtida (**a confirmar**: de quê a quê) |
| `no_progress_s` | float | 40.8 | 0 – 620 | s desde o último progresso |
| `lost_s` | float | 94.3 | 0 – 48 | s desde que o alvo foi perdido (sobretudo em HOLD) |
| `sensor_0` … `sensor_6` | int | 50.3 | 0 – ~4 650 | valores brutos de `prox.horizontal` do Thymio, sem unidade física. Maior valor = objeto mais perto |
| `front_max`, `rear_max` | int | 50.3 | — | max(sensor_0..4) e max(sensor_5..6). Verificado em 17 767 de 17 767 linhas [dados] |
| `contact_threshold` | int | 0 | sempre 2000 | limiar (constante) |
| `contact` | bool | 50.3 | True 61 % | `front_max >= 2000`, verificado em todas as linhas [dados] |
| `requested_forward`, `requested_turn` | int/float | 0 | −120 – 170 / −150 – 160 | velocidade pedida pelo controlador, em unidades de motor do Thymio |
| `sent_left`, `sent_right` | int | 0 | −160 – 190 | alvo de motor enviado (`motor.left/right.target`) [código]. ≈ forward ∓ turn, com diferença ≤ 1 [dados]. Medido: comando 90 ≈ 3.1 cm/s e 130 ≈ 4.3 cm/s (**a confirmar**) |
| `action` | str | 0 | stop 55 % / drive 45 % | `stop` ⇔ sent = 0 (0 exceções) |
| `markers` | JSON lista | 0 | `[0,1,2,3,10,20,21,31,40]` | IDs ArUco vistos no frame |
| `zones_visible` | JSON dict | 0 | `{"cube":[x,y],"cylinder":[x,y]}` | centros das zonas vistos neste frame (cm) |
| `zones_cached` | JSON dict | 0 | idem | zonas memorizadas no arranque (cm) |
| `objects` | JSON lista | 1.1 | `[{"kind","color","shape","id","x","y"}]` | objetos detetados; mediana de 4 por frame, máximo 15 |
| `loop_ms` | float | 0 | 2 – 95 | ms do ciclo de registo |
| `error` | — | **100** | — | sempre vazio |
| `sensor_bias` | float | 27.1 | −1 – 1 | **a confirmar**: no código vem de `ctrl.sensor_error` (desequilíbrio esquerda/direita dos sensores?) |
| `route` | JSON lista | 27.1 | `[[x,y],…]` | rota planeada (cm) |
| `delivered` | JSON lista | 27.1 | `[["cube",31,[x,y]],…]` | lista **cumulativa** de objetos entregues: classe, id e posição |
| `mode` | str | 27.1 | deliver 72 % / eject 28 % | modo do controlador |

**Padrões de nulos** [dados]:

- `state_*`, `attempts`, `route`, `delivered`, `mode` e `sensor_bias` estão vazios exatamente nas 9 696 linhas sem controlador (`active=False`, antes de arrancar).
- `sensor_*` só vêm preenchidos com `active=True`; quase não aparecem com `active=False`.
- Os campos `target_*` e `goal_*` estão vazios quando não há alvo (CHOOSE, DONE, etc.).
- `objects` está vazio em 394 linhas, todas das sessões v80_135246 e v81.

### 2.3 Formato C: índice de recortes, `dataset_sessaoN/index.csv` (8 colunas)

| Coluna | Tipo | % nulos | Exemplos / valores | Unidade / significado provável |
|---|---|---|---|---|
| `ficheiro` | str | 0 | `cube/20261213_140422_487_1.png` | caminho relativo do PNG. O prefixo identifica o frame (data_hora_ms) e o sufixo `_k` o índice do objeto no frame |
| `etiqueta` | str | 0 | plain 3 332, cylinder 2 860, cube 2 022, uncertain 5 | classe atribuída. A primeira pasta do caminho coincide sempre com a etiqueta |
| `metodo` | str (63 valores) | 0 | "sem ArUco", "ArUco", "Cor+Forma 15/15", "Cor+Forma 0/1" | como a etiqueta foi atribuída. O "a/b" deve ser votos concordantes sobre frames observados (**a confirmar**) |
| `marker_id` | int | 69.4 | 31 (cube), 40 e 41 (cylinder) | ID ArUco do objeto, quando existe |
| `x_cm`, `y_cm` | float (1 casa decimal) | 0 | 1.9 – 98.4 / 1.0 – 79.1 | cm, posição do objeto na arena |
| `cor` | str | 0 | plain, unknown, cylinder, cube | classificação **por cor**. Usa os nomes das classes e não os nomes das cores |
| `forma` | str | 0 | unknown, cylinder, cube | classificação **por forma** |

**Amostragem**: não é uma série temporal. São recortes de 160×160 px (amostra de 200 por sessão) de 239 a 479 frames distintos por sessão, recolhidos durante cerca de 2 a 4 minutos.

---

## 3. Consistência do schema entre sessões

| Verificação | Resultado |
|---|---|
| Cabeçalhos dentro de cada formato | **Idênticos** em todos os ficheiros (12 + 12 + 5) |
| N.º de campos por linha | Nenhuma linha com contagem errada |
| Tipos | Estáveis. `requested_forward/turn` misturam int e float (`90` vs `90.0`), sem impacto |

**Diferenças semânticas e de preenchimento** (o cabeçalho é igual, o conteúdo não):

1. **Versões diferentes do controlador** (7.4, 8.0, 8.1, 8.2, 8.3) com o mesmo schema. O comportamento muda entre versões; por exemplo, `main.py` v8.3 descreve alterações na aproximação [código]. `loop_ms` mediano: 33 ms (7.4), 48 ms (8.0/8.1), 54 ms (8.2), 14.5 ms (8.3).
2. **Sessões v7.4 sem atividade**: 132707, 133039, 133249, 133932, 134626 e 134710 têm `active=False` em 100 % das linhas, sem estado, sem sensores e sem `mode`. Não servem para aprender comportamento.
3. **Sessão 133932**: o CSV de eventos só tem cabeçalho, e o debug tem 1 598 linhas inativas.
4. **Sessão 170109 (v8.2)**: tem só 64 s e só o estado APPROACH. 103 dos 212 eventos são `trajetoria` (replaneamento contínuo).
5. **Sessão 163929**: 41 % das linhas inativas (2 592 sem estado) e 1 922 linhas sem pose do robô. Tem os únicos eventos `desvio_zona` e o primeiro `inicio` só aparece aos 260 s.
6. **Sessão 134626**: a zona `cylinder` foi memorizada em (4.10, 6.87). Em todas as outras sessões está em ≈ (25.2, 20.2). **a confirmar**: erro de deteção ou zona mesmo deslocada.
7. **Eventos v8.3**: o intervalo mediano entre eventos é 0.8 s, contra 0.1 s nas restantes versões, por haver menos rajadas de `trajetoria`. Isto mostra que o volume de eventos depende da versão.
8. **Índices de imagem**:
   - `dataset_sessao3` não tem **nenhum** PNG de `cube`: as 337 linhas `cube` do índice não têm ficheiro.
   - `dataset_sessao5` não tem cubos identificados por ArUco.
   - `marker_id` 41 só aparece nas sessões 2 a 4.
   - A classe `uncertain` só aparece nas sessões 3 e 4.
   - Há 1 378 linhas do índice sem PNG (sobretudo `plain`/"sem ArUco") e 375 PNG sem linha (sessões 2, 4 e 5).
   - `treino_resultados.txt` usa as contagens das **pastas** e não as do índice.

---

## 4. O que cada coluna representa no comportamento do Thymio

**Sensores de proximidade** — `sensor_0..6`, `front_max`, `rear_max`, `contact`, `contact_threshold`:

- Os 7 valores de `prox.horizontal` [código]: 0–4 frente, 5–6 traseira.
- Os traseiros quase não disparam (≥ 2000 em < 1 % das linhas).
- `robot.py` diz que os sensores 0 e 4 estão "excluídos devido aos braços LEGO", mas `contact` no log usa 0–4 [código].
- `contact=True` aparece em 32 % das linhas com o alvo a mais de 25 cm. Os sensores estão a detetar outra coisa além do alvo (braços, outros objetos, paredes: **a confirmar**).

**Motores / ação** — `requested_forward`, `requested_turn` (intenção do controlador), `sent_left`, `sent_right` (comando diferencial enviado, quantizado a 10 [código]) e `action` (stop/drive).

**Pose / ArUco**:

- `robot_x/y/theta_deg` vem do marcador ID 10 [código].
- `markers`: IDs 0–3 = cantos da arena; 10 = robô; 20 e 21 = zonas cube e cylinder; 30–32 = cubos; 40–42 = cilindros. Qualquer outro ID é tratado como lixo [código: `vision.py`]. Nos dados só aparecem 0, 1, 2, 3, 10, 20, 21, 31, 40 e 41 (este 1 vez) [dados].
- `zones_visible` / `zones_cached`: posição das zonas.
- `reason` "sem pose/calibracao" e eventos `pose_perdida`/`pose_recuperada`: falhas de visão.

**Objetos detetados** — `objects` (JSON):

- Cada objeto tem `kind` (decisão final), `color` (classe por cor), `shape` (classe por forma) e `id` (ArUco).
- Objetos com ArUco ficam com color/shape = `unknown`.
- Aparece também `kind="uncertain"` (791 vezes), com cor = cylinder e forma = cube, ou seja, os dois métodos discordam.

**Objeto-alvo e destino**:

- `target_kind/id/x/y`, `goal_x/y`, `target_distance_cm`, `goal_distance_cm`, `heading_error_deg`, `push_axis_error_deg`.
- Com `mode=deliver`, o destino é a zona da classe. Com `mode=eject`, é um ponto fora da arena (coordenada −15, 95 ou 115).
- `plain` aparece **só** com `eject`. `cube` e `cylinder` também aparecem com `eject` (2 545 e 1 938 linhas), depois de já entregues: segundo os eventos `entregue` → `expulsar` → `expulso`, o objeto é empurrado para dentro da zona e depois para fora da arena pelo lado da zona (**a confirmar**: interpretação da regra do jogo).

**Navegação** — `waypoint_x/y`, `route` (planeamento) e `attempts`, `best_distance_cm`, `no_progress_s`, `lost_s` (supervisão de progresso e perda do alvo).

**Estado / ação de alto nível** — `state_before/after`, `state_age_s`, `reason` e `mode`.

As transições observadas [dados] seguem o ciclo CHOOSE → APPROACH → CONTACT → PUSH → (RELEASE → WAIT | EJECT_FINISH → RETURN | BACK) → … → CENTER → DANCE → DONE. Também há saídas para HOLD quando o alvo é perdido.

**Resultado**:

- Por linha: `delivered`, uma lista cumulativa. O momento em que cresce marca uma entrega.
- Nos eventos: `entregue`, `expulso`, `expulsao_abandonada`, `alvo_abandonado`, `sem_objetos` e `vitoria`.

**Metadados** — `version`, `active`, `loop_ms` e `error` (sempre vazio).

**Cores** [código: `colors.json`]:

- Os limites HSV de `cube` (H 93–109) correspondem a **azul**.
- Os de `cylinder` (H 0–10 e 170–179) correspondem a **vermelho**.
- Nenhum CSV contém as palavras azul ou vermelho. "cube" e "cylinder" são usados como nomes de cor.
- Pelos dados, **cor e forma estão acopladas**: cubo = azul, cilindro = vermelho. O enunciado fala em "cubos/cilindros azuis e vermelhos", o que pode sugerir 4 combinações; os dados só mostram 2. **a confirmar**.
- `plain` = lixo, que é expulso [código + dados].

**"Objeto mais próximo"**: nenhuma coluna regista a regra de escolha nem as distâncias aos candidatos. Para a verificar, seria preciso derivá-la de `objects` + `robot_x/y` no momento do CHOOSE. **a confirmar**.

---

## 5. Labels: existem ou têm de ser derivadas?

| Possível label | Existe? | Onde | Observações |
|---|---|---|---|
| **Tipo de objeto** | **Sim**, explícita | `index.csv:etiqueta` (por imagem); `objects[].kind`; `target_kind` | É uma label **automática** (ArUco ou votação cor+forma), não anotação humana. ArUco é a fonte mais fiável; "sem ArUco" → `plain` por exclusão |
| **Zona / destino** | Sim, implícita | `goal_x/y` + `mode` + `target_kind`; `zones_cached` | Categoria (zona cube / zona cylinder / fora da arena) deriva-se facilmente |
| **Ação de baixo nível** | Sim | `sent_left/right`, `requested_*`, `action` | `action` é uma função trivial de `sent_*` |
| **Estado / ação de alto nível** | Sim | `state_after`, `mode` | Gerado pelo controlador determinístico |
| **Contacto** | Sim | `contact` | Função determinística de `front_max` — não é uma label independente |
| **Sucesso / falha** | **Não** por linha | eventos `entregue`, `expulso`, `expulsao_abandonada`, `alvo_abandonado`, `vitoria`; `delivered`; `reason` ("limite de tentativas…", "alvo perdido") | **Tem de ser derivada**: segmentar episódios por alvo (evento `alvo`/`alvo_liso` → evento de resultado) e juntar com o debug pelo `t_s` (relógio comum). Totais: 14 entregas, 23 expulsões, 9 expulsões abandonadas, 1 alvo abandonado, 2 vitórias |
| **Sucesso de sessão** | Derivável | evento `vitoria` / estado `DONE` | Só 2 sessões chegam a `DONE` (135246, 170451) |

---

## 6. Problemas de qualidade a ter em conta

1. **Poucas sessões úteis**: só 6 ensaios com o robô ativo. Destes, 1 é muito curto (170109) e 1 tem muitos frames sem pose (163929).
2. **Mudança de política entre versões**: os dados de comportamento não são estacionários.
3. **Labels de imagem auto-geradas** e índice inconsistente com as pastas (linhas sem PNG, PNG sem linha, sessão 3 sem cubos).
4. **Forte correlação temporal**: 10 Hz com frames quase idênticos, e vários recortes do mesmo objeto em frames consecutivos. Qualquer divisão treino/teste deve ser **por sessão**, não aleatória por linha.
5. **Colunas com nomes enganadores**: `duracao_s` (campo genérico), `x_cm/y_cm` (desvio em `desvio_zona`), `cor` (valores são nomes de classes).
6. **JSON dentro de células** (`objects`, `route`, `delivered`, `markers`, `zones_*`, detail dos eventos): é preciso fazer parse.
7. **Sensores frontais influenciados pelos braços LEGO** (segundo o comentário em `robot.py`), com contacto "falso" frequente.
8. **Pose fora da arena** em 1 290 linhas, e coluna `error` sempre vazia.

---

## 7. Possíveis alvos de ML

### 7.1 Classificação do tipo de objeto a partir do recorte de imagem (cube / cylinder / plain)

- **Prós**
  - É o único alvo com label explícita e volume razoável: ~7 200 PNG presentes, 3 classes equilibradas.
  - Utilidade direta: identificar lixo e objetos sem ArUco.
  - Já existe um precedente (`classifier.joblib`, `treino_resultados.txt`).
- **Contras**
  - As labels vêm do próprio pipeline (ArUco/cor+forma), por isso o modelo aprende a imitar a regra e não a verdade.
  - O índice está inconsistente com as pastas.
  - A sessão 3 não tem cubos, o que gera um F1 artificialmente baixo nessa validação.
  - Recortes do mesmo objeto em frames seguidos levam a fuga de informação, se a divisão não for por sessão.
  - A classe `uncertain` é residual (5).

### 7.2 Classificação do objeto a partir de atributos tabulares (`objects`: color/shape/x/y)

- **Prós**: fácil de construir a partir do debug; tem muitas linhas.
- **Contras**: é **circular**, porque `kind` é calculado a partir de `color`/`shape`/`id`. O valor preditivo real é quase nulo. Só faria sentido para estudar os casos `uncertain`.

### 7.3 Previsão de sucesso/falha de um episódio (entregue/expulso vs abandonado)

- **Prós**: é o alvo com mais valor para melhorar o comportamento. As features existem: `attempts`, `push_axis_error_deg`, `no_progress_s`, `lost_s`, contacto e distâncias.
- **Contras**
  - A label **tem de ser derivada** (segmentação de episódios + junção eventos↔debug).
  - Só ~47 episódios com resultado, muito desequilibrados (≈ 37 sucessos vs ≈ 10 falhas).
  - Os episódios atravessam 5 versões do controlador.
  - Na prática, é inviável sem mais ensaios.

### 7.4 Clonagem de comportamento (prever `sent_left/right` ou `requested_forward/turn` a partir do estado)

- **Prós**: labels exatas e abundantes (~17 800 linhas ativas a 10 Hz); bom exercício de regressão.
- **Contras**
  - Reproduz um controlador determinístico já conhecido, que depende de variáveis internas (rota, estado) que estão no log, por isso o modelo tende a aprender uma tabela.
  - A política muda entre versões.
  - Não melhora o robô por si só.

### 7.5 Previsão do próximo estado / transição da FSM

- **Prós**: labels diretas (`state_before` → `state_after`); pode servir para detetar transições anómalas.
- **Contras**: só ~400 transições reais em 35 k linhas, o que dá um desequilíbrio extremo. As regras são determinísticas e estão no código.

### 7.6 Modelo dinâmico do robô (prever Δpose a 100 ms a partir de `sent_left/right`)

- **Prós**
  - Tem muitos pares consecutivos (≈ 30 k com pose).
  - É fisicamente interpretável: a relação comando↔velocidade já é visível (≈ 3 a 4 cm/s).
  - Útil para planeamento e para detetar derrapagem ou contacto ao empurrar.
- **Contras**
  - Ruído e atraso da pose por câmara.
  - Comandos quantizados com poucos valores distintos.
  - A dinâmica muda quando o robô está a empurrar um objeto.
  - Há frames sem pose.

### 7.7 Deteção de contacto / estimativa de distância ao alvo a partir dos sensores de proximidade

- **Prós**: dá para supervisionar com a visão (`target_distance_cm`, `heading_error_deg`) sem anotação manual; tem valor prático para afinar o limiar de 2000.
- **Contras**
  - Os sensores também veem outras coisas (32 % de "contacto" com alvo a > 25 cm), e os braços LEGO afetam os sensores 0 e 4.
  - A distância da visão é centro-a-centro, não borda-a-borda.
  - 50 % das linhas não têm sensores.

### 7.8 Previsão de perda de alvo / pose (HOLD, `pose_perdida`)

- **Prós**: o problema existe (9 495 linhas com "alvo perdido"; 2 017 com "sem pose/calibracao"); há features de visão (`markers`, n.º de objetos).
- **Contras**: há poucos eventos distintos (8 `pose_perdida`, 12 `hold`) e as linhas são muito correlacionadas. O mais provável é a causa ser física (oclusão pelo robô), mais fácil de resolver sem ML.

### Recomendação

Para ML com os dados atuais, os únicos alvos **viáveis sem recolher mais dados** são o **7.1** (classificação de imagem, com divisão por sessão e índice limpo) e o **7.6** (modelo dinâmico). O **7.3** (sucesso/falha) é o mais interessante para o objetivo do projeto, mas precisa de muitos mais ensaios ativos com a mesma versão do controlador.
