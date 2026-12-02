import socket
import csv
import json
import time
import os
import glob
import copy
import threading
import queue
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


# ==========================================================
# RN + RL RESIDUAL ONLINE
#
# La RN original sigue siendo el conductor principal.
# RL solo aprende pequenos ajustes:
#   dSteer
#   dThrottle
#   dBrake
#
# CORRECCION:
# Los rewards de final de vuelta se agregan al ULTIMO paso
# de la vuelta, NO como pasos nuevos.
# ==========================================================


BASE = Path(r"E:\monaco_rl\final")

REWARD_FILE = BASE / "rl_reward_config.json"
RL_MODEL_FILE = BASE / "models" / "rl_residual_policy.pth"

OBS_PORT = 5010
CONTROL_PORT = 5005
SERVER = "127.0.0.1"


# ==========================================================
# MODELOS RN
# IMPORTANTE:
# Deben ser EXACTAMENTE los mismos checkpoints que usa
# tu archivo RN de 12 segmentos que actualmente funciona.
# ==========================================================

MODEL1 = BASE / "models/segment_01_checkpoints/rn_segment_01_epoch_005.pth"
STATS1 = BASE / "models/rn_segment_01_normalization.json"

MODEL2 = BASE / "models/segment_02_checkpoints/rn_segment_02_epoch_089.pth"
STATS2 = BASE / "models/rn_segment_02_normalization.json"

MODEL3 = BASE / "models/segment_03_checkpoints/rn_segment_03_epoch_059.pth"
STATS3 = BASE / "models/rn_segment_03_normalization.json"

MODEL4 = BASE / "models/segment_04_checkpoints/rn_segment_04_epoch_008.pth"
STATS4 = BASE / "models/rn_segment_04_normalization.json"

MODEL5 = BASE / "models/segment_05_checkpoints/rn_segment_05_epoch_010.pth"
STATS5 = BASE / "models/rn_segment_05_normalization.json"

MODEL6 = BASE / "models/segment_06_checkpoints/rn_segment_06_epoch_019.pth"
STATS6 = BASE / "models/rn_segment_06_normalization.json"

MODEL7 = BASE / "models/segment_07_checkpoints/rn_segment_07_epoch_003.pth"
STATS7 = BASE / "models/rn_segment_07_normalization.json"

MODEL8 = BASE / "models/segment_08_checkpoints/rn_segment_08_epoch_110.pth"
STATS8 = BASE / "models/rn_segment_08_normalization.json"

MODEL9 = BASE / "models/segment_09_checkpoints/rn_segment_09_epoch_046.pth"
STATS9 = BASE / "models/rn_segment_09_normalization.json"

MODEL10 = BASE / "models/segment_10_checkpoints/rn_segment_10_epoch_044.pth"
STATS10 = BASE / "models/rn_segment_10_normalization.json"


MODEL11 = BASE / "models/segment_11_checkpoints/rn_segment_11_epoch_110.pth"
STATS11 = BASE / "models/rn_segment_11_normalization.json"

MODEL12 = BASE / "models/segment_12_checkpoints/rn_segment_12_epoch_065.pth"
STATS12 = BASE / "models/rn_segment_12_normalization.json"


# ==========================================================
# LIMITES DE LOS 12 SEGMENTOS
# ==========================================================

STARTS = {
    1: 0.8248,
    2: 0.8919,
    3: 0.0000,
    4: 0.1440,
    5: 0.2547,
    6: 0.3156,
    7: 0.3677,
    8: 0.3949,
    9: 0.4233,
    10: 0.5968,
    11: 0.6939,
    12: 0.7858,
}

ENDS = {
    1: 0.8919,
    2: 0.0000,
    3: 0.1440,
    4: 0.2547,
    5: 0.3156,
    6: 0.3677,
    7: 0.3949,
    8: 0.4233,
    9: 0.5968,
    10: 0.6939,
    11: 0.7858,
    12: 0.8248,
}


# ==========================================================
# ARQUITECTURA RN
# Debe coincidir con el entrenamiento original.
# ==========================================================

# ==========================================================
# ARQUITECTURA EXACTA DEL TEST RN ORIGINAL
#
# IMPORTANTE: la capa final NO lleva Tanh global.
# Steer = tanh
# Throttle = sigmoid
# Brake = sigmoid
# Esto replica exactamente 02_test_rn_segmentos_01_02_03_04_05_06.py,
# incluido RN06.
# ==========================================================
class DrivingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        y = self.net(x)
        return torch.cat([
            torch.tanh(y[:, 0:1]),
            torch.sigmoid(y[:, 1:2]),
            torch.sigmoid(y[:, 2:3])
        ], dim=1)


# ==========================================================
# CARGAR NORMALIZACION
# ==========================================================

def load_stats(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    mean = np.array(
        data["mean"],
        dtype=np.float32
    )

    std = np.array(
        data["std"],
        dtype=np.float32
    )

    std = np.maximum(std, 1e-6)

    return mean, std


# ==========================================================
# CARGAR MODELO RN
# ==========================================================

def load_rn(model_path, stats_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"\nNO EXISTE EL MODELO:\n{model_path}"
        )

    if not stats_path.exists():
        raise FileNotFoundError(
            f"\nNO EXISTE LA NORMALIZACION:\n{stats_path}"
        )

    model = DrivingNet()

    state = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(state)

    model.eval()

    mean, std = load_stats(stats_path)

    print("RN CARGADA:", model_path.name)

    return model, mean, std


# ==========================================================
# CARGAR LAS 12 RN
# ==========================================================

RN = {}

RN[1] = load_rn(MODEL1, STATS1)
RN[2] = load_rn(MODEL2, STATS2)
RN[3] = load_rn(MODEL3, STATS3)
RN[4] = load_rn(MODEL4, STATS4)
RN[5] = load_rn(MODEL5, STATS5)
RN[6] = load_rn(MODEL6, STATS6)  # EXACTAMENTE igual al test RN06 original
RN[7] = load_rn(MODEL7, STATS7)
RN[8] = load_rn(MODEL8, STATS8)
RN[9] = load_rn(MODEL9, STATS9)
RN[10] = load_rn(MODEL10, STATS10)
RN[11] = load_rn(MODEL11, STATS11)
RN[12] = load_rn(MODEL12, STATS12)


# ==========================================================
# POLITICA RL RESIDUAL
#
# Entrada:
# x
# z
# speed
# offset
# heading
# progress
# curve
# segment
# RN steer
# RN throttle
# RN brake
#
# Salida:
# media dSteer
# media dThrottle
# media dBrake
# ==========================================================

class ResidualPolicy(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(11, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 3),

            nn.Tanh()
        )

    def forward(self, x):
        return self.net(x)


# ==========================================================
# POLITICA RL
# ==========================================================

policy = ResidualPolicy()

RL_MODEL_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

if RL_MODEL_FILE.exists():

    try:
        policy.load_state_dict(
            torch.load(
                RL_MODEL_FILE,
                map_location="cpu"
            )
        )

        print(
            "POLITICA RL ANTERIOR CARGADA:",
            RL_MODEL_FILE
        )

    except Exception as e:

        print(
            "\nADVERTENCIA:"
            "\nNo se pudo cargar la politica anterior."
            "\nSe inicia una nueva politica RL."
            f"\nDetalle: {e}\n"
        )

else:

    print(
        "POLITICA RL NUEVA:"
        " empieza con ajustes pequenos."
    )


# ==========================================================
# CONFIGURACION HOT RELOAD
# ==========================================================

config = None
config_mtime = None


def load_config(force=False):

    global config
    global config_mtime

    try:

        mtime = REWARD_FILE.stat().st_mtime

        if (
            force
            or config is None
            or mtime != config_mtime
        ):

            with open(
                REWARD_FILE,
                encoding="utf-8"
            ) as f:

                config = json.load(f)

            config_mtime = mtime

            print(
                "\n>>> REWARD RECARGADO EN CALIENTE"
            )

            for i in range(1, 13):

                instruction = (
                    config["segments"]
                    [str(i)]
                    .get("instruction", "")
                )

                print(
                    f"S{i:02d}: {instruction}"
                )

    except Exception as e:

        print(
            "ERROR leyendo reward:",
            e
        )

    return config


load_config(True)


# ==========================================================
# OPTIMIZADOR
# ==========================================================

optimizer = torch.optim.Adam(
    policy.parameters(),
    lr=float(
        config["rl"]["learning_rate"]
    )
)


# ==========================================================
# UDP
# ==========================================================

obs = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

obs.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_REUSEADDR,
    1
)

obs.bind(
    ("0.0.0.0", OBS_PORT)
)

cmd = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)


def send(s, t, b):

    msg = (
        f"{s:.6f},"
        f"{t:.6f},"
        f"{b:.6f}"
    )

    cmd.sendto(
        msg.encode(),
        (SERVER, CONTROL_PORT)
    )


# ==========================================================
# IDENTIFICAR SEGMENTO
# ==========================================================

def get_segment(p):

    # Segmento 1
    if STARTS[1] <= p <= ENDS[1]:
        return 1

    # Segmento 2 cruza el cero:
    # 0.8919 -> 1.0 -> 0.0
    if p >= STARTS[2] or p < ENDS[2]:
        return 2

    # Segmentos 3 a 12
    for i in range(3, 13):

        if STARTS[i] <= p < ENDS[i]:
            return i

    return None


# ==========================================================
# DELTA DE PROGRESO
# ==========================================================

def progress_delta(prev, curr):

    if prev is None:
        return 0.0

    d = curr - prev

    # Cruce 1.0 -> 0.0
    if d < -0.5:
        d += 1.0

    # Protección dirección inversa
    elif d > 0.5:
        d -= 1.0

    return d


# ==========================================================
# SUBZONAS DE VELOCIDAD POR PROGRESS
# ==========================================================

def get_active_zone(seg, progress, cfg):
    s = cfg["segments"][str(seg)]
    for z in s.get("zones", []):
        a = float(z["from"]); b = float(z["to"])
        if a <= b:
            if a <= progress < b or (b == 1.0 and a <= progress <= 1.0):
                return z
        else:
            if progress >= a or progress < b:
                return z
    return None

def zone_value(zone, segment_cfg, key, default=0.0):
    if zone is not None and key in zone:
        return zone[key]
    return segment_cfg.get(key, default)

# ==========================================================
# REWARD LOCAL
# ==========================================================

def step_reward(
    seg, progress, speed, prev_speed, offset, dprog,
    base_action, final_action, cfg
):
    r = 0.0
    s = cfg["segments"][str(seg)]
    zone = get_active_zone(seg, progress, cfg)
    r += float(s.get("progress_reward", 0.0)) * max(dprog, 0.0) * 100.0
    if dprog < -0.0005:
        r += float(cfg["safety"]["reverse_progress_penalty"])
    target = zone.get("speed_target") if zone is not None else s.get("speed_target")
    if target is not None:
        target=float(target); tolerance=float(zone_value(zone,s,"target_tolerance",0.02))
        brake_reward=float(zone_value(zone,s,"brake_reward",0.0)); overspeed_penalty=float(zone_value(zone,s,"overspeed_penalty",0.0))
        throttle_overspeed_penalty=float(zone_value(zone,s,"throttle_overspeed_penalty",0.0)); speed_improvement_reward=float(zone_value(zone,s,"speed_improvement_reward",0.0))
        target_bonus=float(zone_value(zone,s,"target_bonus",0.0)); brake_when_slow_penalty=float(zone_value(zone,s,"brake_when_slow_penalty",0.0)); speed_reward=float(zone_value(zone,s,"speed_reward",0.0))
        err=abs(speed-target); r += speed_reward*max(0.0,1.0-err/max(target,0.05))
        throttle=float(final_action[1]); brake=float(final_action[2])
        if speed > target+tolerance:
            overspeed=speed-target; r -= overspeed_penalty*(overspeed/max(target,0.05)); r += brake_reward*brake; r -= throttle_overspeed_penalty*throttle
            if prev_speed is not None:
                improvement=abs(prev_speed-target)-err
                if improvement>0: r += speed_improvement_reward*(improvement/max(target,0.05))
        elif abs(speed-target)<=tolerance:
            r += target_bonus
            if brake>0.20: r -= brake_when_slow_penalty*(brake-0.20)
        else:
            r -= brake_when_slow_penalty*brake
    max_offset=float(cfg["safety"]["max_offset"])
    if abs(offset)>max_offset: r -= (abs(offset)-max_offset)*float(cfg["safety"]["offset_penalty_per_unit"])
    delta=np.abs(final_action-base_action).sum(); r -= float(s.get("action_penalty",0.0))*float(delta)
    return float(r), zone


# ==========================================================
# ESTADO DE ENTRENAMIENTO
# ==========================================================

episode_states = []
episode_samples = []
episode_rewards = []

lap_number = 0
lap_start_time = None
previous_progress = None
previous_speed = None
stop_started = None

n = 0
reward_ema = 0.0

# El carro conduce en el hilo principal.
# El aprendizaje ocurre en segundo plano.
policy_lock = threading.RLock()
train_queue = queue.Queue(maxsize=8)
training_stop = threading.Event()


# ==========================================================
# APLICAR BONUS DE VUELTA
# ==========================================================

def add_lap_bonus(lap_time, cfg):

    if len(episode_rewards) == 0:
        print("AVISO: no hay rewards de la vuelta para aplicar bonus.")
        return

    g = cfg["global"]

    completion_bonus = float(
        g.get("lap_completion_bonus", 0.0)
    )

    target = float(
        g.get("lap_time_target_seconds", 999999.0)
    )

    faster_bonus = 0.0

    if lap_time < target:
        faster_bonus = (
            target - lap_time
        ) * float(
            g.get(
                "faster_than_target_bonus_per_second",
                0.0
            )
        )

    total_bonus = completion_bonus + faster_bonus

    episode_rewards[-1] += total_bonus

    print(
        f"BONUS VUELTA -> "
        f"completion={completion_bonus:+.3f} | "
        f"faster={faster_bonus:+.3f} | "
        f"total={total_bonus:+.3f}"
    )


# ==========================================================
# ENVIAR VUELTA A ENTRENAMIENTO
#
# Copia y vacia inmediatamente el episodio activo.
# La siguiente vuelta comienza sin esperar a PyTorch.
# ==========================================================

def submit_episode_for_training():

    global episode_states
    global episode_samples
    global episode_rewards

    n_steps = min(
        len(episode_states),
        len(episode_samples),
        len(episode_rewards)
    )

    if n_steps <= 1:
        print("RL UPDATE OMITIDO: muy pocos pasos.")
        episode_states = []
        episode_samples = []
        episode_rewards = []
        return

    snapshot = {
        "states": np.asarray(
            episode_states[:n_steps],
            dtype=np.float32
        ),
        "samples": np.asarray(
            episode_samples[:n_steps],
            dtype=np.float32
        ),
        "rewards": np.asarray(
            episode_rewards[:n_steps],
            dtype=np.float32
        ),
        "config": copy.deepcopy(config)
    }

    # MUY IMPORTANTE:
    # se vacia antes de entrenar.
    episode_states = []
    episode_samples = []
    episode_rewards = []

    try:
        train_queue.put_nowait(snapshot)

        print(
            f"RL ENCOLADO EN BACKGROUND | "
            f"pasos={n_steps} | "
            f"cola={train_queue.qsize()}"
        )

    except queue.Full:
        # Nunca bloquear la conduccion.
        print(
            "COLA RL LLENA: vuelta descartada "
            "para no detener el carro."
        )


# ==========================================================
# UPDATE POLICY EN BACKGROUND
# ==========================================================

def update_policy(snapshot):

    global reward_ema

    states_np = snapshot["states"]
    samples_np = snapshot["samples"]
    rewards_np = snapshot["rewards"]
    cfg = snapshot["config"]

    n_steps = min(
        len(states_np),
        len(samples_np),
        len(rewards_np)
    )

    if n_steps <= 1:
        return

    states_np = states_np[:n_steps]
    samples_np = samples_np[:n_steps]
    rewards_np = rewards_np[:n_steps]

    gamma = float(cfg["rl"]["gamma"])

    returns_list = []
    G = 0.0

    for r in reversed(rewards_np):
        G = float(r) + gamma * G
        returns_list.append(G)

    returns_list.reverse()

    returns = torch.tensor(
        returns_list,
        dtype=torch.float32
    )

    if returns.numel() > 1:
        returns = (
            returns - returns.mean()
        ) / (
            returns.std() + 1e-6
        )

    states_t = torch.tensor(
        states_np,
        dtype=torch.float32
    )

    samples_t = torch.tensor(
        samples_np,
        dtype=torch.float32
    )

    exploration = float(
        cfg["rl"]["exploration_std"]
    )

    print(
        f"\n>>> ACTUALIZANDO RL EN BACKGROUND "
        f"| pasos={n_steps}"
    )

    with policy_lock:

        mean_action = policy(states_t)

        dist = Normal(
            mean_action,
            torch.ones_like(mean_action) * exploration
        )

        log_probs = (
            dist.log_prob(samples_t)
            .sum(dim=1)
        )

        n_final = min(
            log_probs.shape[0],
            returns.shape[0]
        )

        if n_final <= 1:
            return

        log_probs = log_probs[:n_final]
        returns = returns[:n_final]

        loss = -(
            log_probs * returns
        ).mean()

        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            policy.parameters(),
            1.0
        )

        optimizer.step()

        torch.save(
            policy.state_dict(),
            RL_MODEL_FILE
        )

    lap_reward = float(
        np.sum(rewards_np[:n_final])
    )

    reward_ema = (
        0.9 * reward_ema
        +
        0.1 * lap_reward
    )

    print(
        f">>> RL ACTUALIZADO "
        f"| pasos={n_final} "
        f"| reward_lap={lap_reward:.3f} "
        f"| EMA={reward_ema:.3f} "
        f"| loss={loss.item():.6f}"
    )

    # ==========================================================
    # GUARDAR EVOLUCIÓN DEL REWARD
    # ==========================================================

    reward_file = Path(
        r"E:\monaco_rl\final\rl_stats\reward_evolution.csv"
    )

    reward_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    new_file = not reward_file.exists()

    with open(
        reward_file,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow([
                "timestamp",
                "reward_lap",
                "reward_ema",
                "loss",
                "steps"
            ])

        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),
            float(lap_reward),
            float(reward_ema),
            float(loss.item()),
            int(n_final)
        ])

    # ==========================================================
    # GUARDAR DECISIONES RL
    # ==========================================================

    decisions_file = Path(
        r"E:\monaco_rl\final\rl_stats\rl_decisions.csv"
    )

    decisions_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    new_file = not decisions_file.exists()

    with open(
        decisions_file,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        if new_file:
            writer.writerow([
                "timestamp",
                "segment",
                "progress",
                "speed",

                "rn_steering",
                "rn_throttle",
                "rn_brake",

                "delta_steering",
                "delta_throttle",
                "delta_brake",

                "final_steering",
                "final_throttle",
                "final_brake",

                "target_kmh",
                "reward",

                "limit_steering",
                "limit_throttle",
                "limit_brake"
            ])

        writer.writerow([
            time.strftime("%Y-%m-%d %H:%M:%S"),

            int(seg),
            float(progress),
            float(speed),

            float(base_action[0]),
            float(base_action[1]),
            float(base_action[2]),

            float(delta_np[0]),
            float(delta_np[1]),
            float(delta_np[2]),

            float(final_action[0]),
            float(final_action[1]),
            float(final_action[2]),

            float(
                active_zone.get("target_kmh", 0)
                if active_zone
                else 0
            ),

            float(r),

            float(max_s),
            float(max_t),
            float(max_b)
        ])
# ==========================================================
# WORKER DE ENTRENAMIENTO
#
# Solo uno: no hay actualizaciones simultaneas.
# ==========================================================

def training_worker():

    while not training_stop.is_set():

        try:
            snapshot = train_queue.get(timeout=0.5)

        except queue.Empty:
            continue

        try:
            update_policy(snapshot)

        except Exception as e:
            print(
                "\nERROR EN ENTRENAMIENTO BACKGROUND:",
                e
            )

        finally:
            train_queue.task_done()


trainer_thread = threading.Thread(
    target=training_worker,
    daemon=True,
    name="RL-Training-Worker"
)

trainer_thread.start()


# ==========================================================
# INICIO
# ==========================================================

print("=" * 78)
print("RN + RL RESIDUAL ONLINE - 12 SEGMENTOS")
print("=" * 78)

print(
    "La RN conduce. "
    "RL solo hace pequenos ajustes."
)

print(
    "Reward editable sin detener el programa:"
)

print(
    REWARD_FILE
)

print(
    "Consola del ingeniero:"
)

print(
    BASE
    /
    "03_rl_engineer_console.py"
)

print()

print(
    "Esperando telemetria UDP 5010..."
)

print()


# ==========================================================
# LOOP PRINCIPAL
# ==========================================================

try:

    while True:


        # --------------------------------------------------
        # RECIBIR TELEMETRIA
        # --------------------------------------------------

        data, _ = obs.recvfrom(4096)


        try:

            v = list(
                map(
                    float,
                    data.decode().split(",")
                )
            )

        except Exception:

            continue


        if len(v) != 10:

            continue


        # --------------------------------------------------
        # HOT RELOAD DEL REWARD
        # --------------------------------------------------

        load_config(False)


        # --------------------------------------------------
        # TELEMETRIA
        # --------------------------------------------------

        (
            x,
            z,
            speed,
            real_steer,
            real_throttle,
            real_brake,
            offset,
            heading,
            progress,
            curve

        ) = v


        # --------------------------------------------------
        # SEGMENTO ACTUAL
        # --------------------------------------------------

        seg = get_segment(progress)


        if seg is None:

            send(
                0.0,
                0.0,
                0.0
            )

            previous_progress = progress

            continue


        # --------------------------------------------------
        # DETECTAR VUELTA COMPLETA
        #
        # Se detecta al pasar de >0.80 a <0.20
        # --------------------------------------------------

        lap_completed = False

        if (
            previous_progress is not None
            and previous_progress > 0.80
            and progress < 0.20
        ):

            now = time.time()


            if lap_start_time is not None:


                lap_time = (
                    now
                    -
                    lap_start_time
                )


                lap_number += 1

                lap_completed = True


                print(
                    f"\n===== "
                    f"VUELTA {lap_number} COMPLETA "
                    f"| tiempo={lap_time:.2f}s "
                    f"====="
                )


                # ------------------------------------------
                # EL BONUS VA AL ULTIMO REWARD EXISTENTE
                # ------------------------------------------

                if config["enabled"]:

                    add_lap_bonus(
                        lap_time,
                        config
                    )


                print(
                    "Reward config actual aplicado."
                )


                # ------------------------------------------
                # ENTRENAR SOLO DESPUES DEL WARMUP
                # ------------------------------------------

                if (
                    config["enabled"]
                    and
                    lap_number
                    >=
                    int(
                        config["rl"]
                        ["warmup_laps"]
                    )
                ):

                    print(
                        "RL: vuelta enviada a entrenamiento en background."
                    )

                    submit_episode_for_training()


            # ----------------------------------------------
            # NUEVA VUELTA
            # ----------------------------------------------

            lap_start_time = now


        # --------------------------------------------------
        # INICIAR CRONOMETRO
        # --------------------------------------------------

        if lap_start_time is None:

            lap_start_time = time.time()


        # --------------------------------------------------
        # RN BASE EXACTA
        # --------------------------------------------------

        model, mean, std = RN[seg]


        o = np.array(
            [
                x,
                z,
                speed,
                offset,
                heading,
                progress,
                curve
            ],
            dtype=np.float32
        )


        on = (
            o
            -
            mean
        ) / std


        with torch.no_grad():

            a = model(
                torch.tensor(
                    on,
                    dtype=torch.float32
                ).unsqueeze(0)
            ).numpy()[0]


        # --------------------------------------------------
        # ACCION BASE DE LA RN
        # --------------------------------------------------

        base_action = np.array(
            [
                float(
                    np.clip(
                        a[0],
                        -1.0,
                        1.0
                    )
                ),

                float(
                    np.clip(
                        a[1],
                        0.2,
                        1.0
                    )
                ),

                float(
                    np.clip(
                        a[2],
                        0.0,
                        1.0
                    )
                )
            ],
            dtype=np.float32
        )


        # --------------------------------------------------
        # ESTADO RL
        # --------------------------------------------------

        state = np.array(
            [
                x,
                z,
                speed,
                offset,
                heading,
                progress,
                curve,

                seg / 12.0,

                base_action[0],
                base_action[1],
                base_action[2]
            ],
            dtype=np.float32
        )


        st = torch.tensor(
            state,
            dtype=torch.float32
        ).unsqueeze(0)


        # --------------------------------------------------
        # POLITICA RL
        # --------------------------------------------------

        with policy_lock:
            with torch.no_grad():
                mean_action = policy(st)


        active_zone = get_active_zone(seg, progress, config)

        # Dentro de una subzona, SOLO los limites de esa subzona escalan
        # la accion residual. Los limites globales NO se multiplican ni
        # intervienen. Fuera de una subzona se usan los valores globales.
        if active_zone is not None:
            max_s = float(active_zone["max_delta_steer"])
            max_t = float(active_zone["max_delta_throttle"])
            max_b = float(active_zone["max_delta_brake"])
        else:
            max_s = float(config["rl"]["max_delta_steer"])
            max_t = float(config["rl"]["max_delta_throttle"])
            max_b = float(config["rl"]["max_delta_brake"])


        scales = torch.tensor(
            [
                max_s,
                max_t,
                max_b
            ],
            dtype=torch.float32
        ).unsqueeze(0)


        exploration = float(
            config["rl"]
            ["exploration_std"]
        )


        dist = Normal(
            mean_action,
            torch.ones_like(
                mean_action
            )
            *
            exploration
        )


        # --------------------------------------------------
        # RL ACTIVADO
        # --------------------------------------------------

        if config["enabled"]:


            sampled = dist.sample()

            delta = (
                torch.tanh(sampled)
                *
                scales
            )

            log_prob = None


        # --------------------------------------------------
        # RL DESACTIVADO
        # --------------------------------------------------

        else:

            with torch.no_grad():

                delta = torch.zeros_like(
                    mean_action
                )

            log_prob = None


        delta_np = (
            delta
            .detach()
            .numpy()[0]
        )


        # --------------------------------------------------
        # ACCION FINAL
        # --------------------------------------------------

        final_action = np.array(
            [
                np.clip(
                    base_action[0]
                    +
                    delta_np[0],
                    -1.0,
                    1.0
                ),

                np.clip(
                    base_action[1]
                    +
                    delta_np[1],
                    0.2,
                    1.0
                ),

                np.clip(
                    base_action[2]
                    +
                    delta_np[2],
                    0.0,
                    1.0
                )
            ],
            dtype=np.float32
        )


        # --------------------------------------------------
        # DELTA DE PROGRESO
        # --------------------------------------------------

        dprog = progress_delta(
            previous_progress,
            progress
        )


        # --------------------------------------------------
        # REWARD DEL PASO
        # --------------------------------------------------

        r, active_zone = step_reward(
            seg,
            progress,
            speed,
            previous_speed,
            offset,
            dprog,
            base_action,
            final_action,
            config
        )


        # --------------------------------------------------
        # PENALIZAR VEHICULO DETENIDO
        # --------------------------------------------------

        if speed < float(
            config["safety"]
            ["stop_speed"]
        ):

            if stop_started is None:

                stop_started = time.time()


            elif (
                time.time()
                -
                stop_started
                >
                float(
                    config["safety"]
                    ["stop_seconds"]
                )
            ):

                r += float(
                    config["safety"]
                    ["stop_penalty"]
                )


        else:

            stop_started = None


        # --------------------------------------------------
        # GUARDAR EXACTAMENTE:
        #
        # 1 LOG_PROB
        # 1 REWARD
        #
        # --------------------------------------------------

        if config["enabled"]:

            # Guardar datos sin grafo para que la conduccion
            # nunca acumule el grafo de PyTorch durante la vuelta.
            episode_states.append(
                state.copy()
            )

            episode_samples.append(
                sampled.detach().cpu().numpy()[0].copy()
            )

            episode_rewards.append(
                float(r)
            )


        # --------------------------------------------------
        # ENVIAR CONTROL
        # --------------------------------------------------

        send(
            float(final_action[0]),
            float(final_action[1]),
            float(final_action[2])
        )


        # --------------------------------------------------
        # ACTUALIZAR PROGRESO
        # --------------------------------------------------

        previous_progress = progress
        previous_speed = speed


        n += 1


        # --------------------------------------------------
        # LOG
        # --------------------------------------------------

        if n % 25 == 0:

            print(

                f"S{seg:02d} | "

                f"p={progress:.4f} | "

                f"v={speed:.3f} | "

                f"RN=("
                f"{base_action[0]:+.3f},"
                f"{base_action[1]:.3f},"
                f"{base_action[2]:.3f}"
                f") | "

                f"d=("
                f"{delta_np[0]:+.3f},"
                f"{delta_np[1]:+.3f},"
                f"{delta_np[2]:+.3f}"
                f") | "

                f"target={active_zone.get('target_kmh', '-') if active_zone else '-'}km/h | "
                f"R={r:+.3f} | lim=({max_s:.3f},{max_t:.3f},{max_b:.3f})"
            )


# ==========================================================
# DETENER
# ==========================================================

except KeyboardInterrupt:

    print(
        "\nPROGRAMA DETENIDO."
    )


# ==========================================================
# GUARDAR ULTIMO APRENDIZAJE
# ==========================================================

finally:


    if (
        config is not None
        and
        config.get("enabled", False)
        and
        episode_states
        and
        episode_samples
        and
        episode_rewards
    ):

        print(
            "Guardando ultimo aprendizaje..."
        )

        try:

            submit_episode_for_training()

        except Exception as e:

            print(
                "No se pudo actualizar:",
                e
            )


    # ------------------------------------------------------
    # DETENER WORKER DE ENTRENAMIENTO
    # ------------------------------------------------------

    training_stop.set()

    try:
        trainer_thread.join(timeout=2.0)
    except Exception:
        pass


    # ------------------------------------------------------
    # DETENER VEHICULO
    # ------------------------------------------------------

    try:

        send(
            0.0,
            0.0,
            0.0
        )

    except Exception:

        pass


    try:

        obs.close()

    except Exception:

        pass


    try:

        cmd.close()

    except Exception:

        pass


    print(
        "Programa cerrado."
    )