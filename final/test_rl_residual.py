import socket
import json
import time
import csv
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


# ==========================================================
# TEST / EVALUACION — MISMA LOGICA DE ACCION DEL TRAIN
#
# IMPORTANTE:
# - NO entrena
# - NO modifica los pesos
# - NO usa optimizer
# - NO hace backward()
# - SI reproduce la misma exploracion del train
# - SI reproduce tanh(sampled) * scales
# - SI reproduce los mismos limites de accion
#
# Uso:
#
#   python test_rl_residual.py
#       -> RN + RL residual
#
#   python test_rl_residual.py rn
#       -> solamente RN de referencia
#
# ==========================================================


BASE = Path(r"E:\monaco_rl\final")

REWARD_FILE = BASE / "rl_reward_config.json"
RL_MODEL_FILE = BASE / "models" / "rl_residual_policy.pth"

OBS_PORT = 5010
CONTROL_PORT = 5005
SERVER = "127.0.0.1"

RESULTS_DIR = BASE / "test_results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODE = "residual"

if len(sys.argv) > 1:
    MODE = sys.argv[1].lower()

if MODE not in ("rn", "residual"):
    raise ValueError(
        "Modo invalido. Usa: python test_rl_residual.py "
        "o python test_rl_residual.py rn"
    )


# ==========================================================
# MODELOS RN — EXACTAMENTE LOS DEL TRAIN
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
# RED NEURONAL DE REFERENCIA
# ==========================================================

class DrivingNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(7, 128),
            nn.ReLU(),

            nn.Linear(128, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 3)
        )

    def forward(self, x):

        y = self.net(x)

        return torch.cat(
            [
                torch.tanh(y[:, 0:1]),
                torch.sigmoid(y[:, 1:2]),
                torch.sigmoid(y[:, 2:3])
            ],
            dim=1
        )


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


def load_rn(model_path, stats_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"No existe el modelo RN:\n{model_path}"
        )

    if not stats_path.exists():
        raise FileNotFoundError(
            f"No existe la normalizacion:\n{stats_path}"
        )

    model = DrivingNet()

    state = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(state)

    model.eval()

    mean, std = load_stats(stats_path)

    print(
        "RN CARGADA:",
        model_path.name
    )

    return model, mean, std


RN = {

    1: load_rn(MODEL1, STATS1),
    2: load_rn(MODEL2, STATS2),
    3: load_rn(MODEL3, STATS3),
    4: load_rn(MODEL4, STATS4),
    5: load_rn(MODEL5, STATS5),
    6: load_rn(MODEL6, STATS6),
    7: load_rn(MODEL7, STATS7),
    8: load_rn(MODEL8, STATS8),
    9: load_rn(MODEL9, STATS9),
    10: load_rn(MODEL10, STATS10),
    11: load_rn(MODEL11, STATS11),
    12: load_rn(MODEL12, STATS12),
}


# ==========================================================
# POLITICA RESIDUAL
# MISMA ARQUITECTURA DEL TRAIN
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


policy = ResidualPolicy()

if MODE == "residual":

    if not RL_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"No existe la politica residual entrenada:\n"
            f"{RL_MODEL_FILE}"
        )

    policy.load_state_dict(
        torch.load(
            RL_MODEL_FILE,
            map_location="cpu"
        )
    )

    policy.eval()

    print(
        "RL RESIDUAL CARGADA:",
        RL_MODEL_FILE
    )

else:

    print(
        "MODO RN: politica residual desactivada."
    )


# ==========================================================
# CONFIGURACION
# ==========================================================

with open(
    REWARD_FILE,
    "r",
    encoding="utf-8"
) as f:

    config = json.load(f)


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


def send(
    steering,
    throttle,
    brake
):

    msg = (
        f"{steering:.6f},"
        f"{throttle:.6f},"
        f"{brake:.6f}"
    )

    cmd.sendto(
        msg.encode(),
        (SERVER, CONTROL_PORT)
    )


# ==========================================================
# SEGMENTO
# ==========================================================

def get_segment(progress):

    if STARTS[1] <= progress <= ENDS[1]:
        return 1

    # Segmento 2 cruza 0
    if progress >= STARTS[2] or progress < ENDS[2]:
        return 2

    for i in range(3, 13):

        if STARTS[i] <= progress < ENDS[i]:
            return i

    return None


# ==========================================================
# SUBZONA
# ==========================================================

def get_active_zone(
    seg,
    progress
):

    segment_cfg = config[
        "segments"
    ][str(seg)]

    for zone in segment_cfg.get(
        "zones",
        []
    ):

        a = float(
            zone["from"]
        )

        b = float(
            zone["to"]
        )

        if a <= b:

            if (
                a <= progress < b
                or (
                    b == 1.0
                    and a <= progress <= 1.0
                )
            ):

                return zone

        else:

            if (
                progress >= a
                or progress < b
            ):

                return zone

    return None


# ==========================================================
# REWARD
# SOLO PARA REGISTRARLO DURANTE LA EVALUACION
# NO ENTRENA
# ==========================================================

def zone_value(
    zone,
    segment_cfg,
    key,
    default=0.0
):

    if (
        zone is not None
        and key in zone
    ):

        return zone[key]

    return segment_cfg.get(
        key,
        default
    )


def step_reward(
    seg,
    progress,
    speed,
    prev_speed,
    offset,
    dprog,
    base_action,
    final_action
):

    r = 0.0

    s = config[
        "segments"
    ][str(seg)]

    zone = get_active_zone(
        seg,
        progress
    )

    r += (
        float(
            s.get(
                "progress_reward",
                0.0
            )
        )
        * max(dprog, 0.0)
        * 100.0
    )

    if dprog < -0.0005:

        r += float(
            config[
                "safety"
            ][
                "reverse_progress_penalty"
            ]
        )

    target = (
        zone.get("speed_target")
        if zone is not None
        else s.get("speed_target")
    )

    if target is not None:

        target = float(target)

        tolerance = float(
            zone_value(
                zone,
                s,
                "target_tolerance",
                0.02
            )
        )

        brake_reward = float(
            zone_value(
                zone,
                s,
                "brake_reward",
                0.0
            )
        )

        overspeed_penalty = float(
            zone_value(
                zone,
                s,
                "overspeed_penalty",
                0.0
            )
        )

        throttle_overspeed_penalty = float(
            zone_value(
                zone,
                s,
                "throttle_overspeed_penalty",
                0.0
            )
        )

        speed_improvement_reward = float(
            zone_value(
                zone,
                s,
                "speed_improvement_reward",
                0.0
            )
        )

        target_bonus = float(
            zone_value(
                zone,
                s,
                "target_bonus",
                0.0
            )
        )

        brake_when_slow_penalty = float(
            zone_value(
                zone,
                s,
                "brake_when_slow_penalty",
                0.0
            )
        )

        speed_reward = float(
            zone_value(
                zone,
                s,
                "speed_reward",
                0.0
            )
        )

        err = abs(
            speed - target
        )

        r += (
            speed_reward
            * max(
                0.0,
                1.0
                - err / max(
                    target,
                    0.05
                )
            )
        )

        throttle = float(
            final_action[1]
        )

        brake = float(
            final_action[2]
        )

        if speed > target + tolerance:

            overspeed = (
                speed - target
            )

            r -= (
                overspeed_penalty
                * (
                    overspeed
                    / max(
                        target,
                        0.05
                    )
                )
            )

            r += (
                brake_reward
                * brake
            )

            r -= (
                throttle_overspeed_penalty
                * throttle
            )

            if prev_speed is not None:

                improvement = (
                    abs(
                        prev_speed
                        - target
                    )
                    - err
                )

                if improvement > 0:

                    r += (
                        speed_improvement_reward
                        * (
                            improvement
                            / max(
                                target,
                                0.05
                            )
                        )
                    )

        elif abs(
            speed - target
        ) <= tolerance:

            r += target_bonus

            if brake > 0.20:

                r -= (
                    brake_when_slow_penalty
                    * (
                        brake
                        - 0.20
                    )
                )

        else:

            r -= (
                brake_when_slow_penalty
                * brake
            )

    max_offset = float(
        config[
            "safety"
        ][
            "max_offset"
        ]
    )

    if abs(offset) > max_offset:

        r -= (
            abs(offset)
            - max_offset
        ) * float(
            config[
                "safety"
            ][
                "offset_penalty_per_unit"
            ]
        )

    delta = np.abs(
        final_action
        - base_action
    ).sum()

    r -= (
        float(
            s.get(
                "action_penalty",
                0.0
            )
        )
        * float(delta)
    )

    return float(r)


# ==========================================================
# CSV
# ==========================================================

timestamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

steps_file = (
    RESULTS_DIR
    / f"test_steps_{MODE}_{timestamp}.csv"
)

laps_file = (
    RESULTS_DIR
    / f"test_laps_{MODE}_{timestamp}.csv"
)


steps_fields = [

    "lap",
    "segment",
    "progress",

    "x",
    "z",

    "speed",
    "offset",
    "heading",
    "curve",

    "rn_steer",
    "rn_throttle",
    "rn_brake",

    "delta_steer",
    "delta_throttle",
    "delta_brake",

    "final_steer",
    "final_throttle",
    "final_brake",

    "reward",
]


laps_fields = [

    "lap",
    "lap_time_seconds"
]


steps_csv = open(
    steps_file,
    "w",
    newline="",
    encoding="utf-8"
)

laps_csv = open(
    laps_file,
    "w",
    newline="",
    encoding="utf-8"
)


steps_writer = csv.DictWriter(
    steps_csv,
    fieldnames=steps_fields
)

laps_writer = csv.DictWriter(
    laps_csv,
    fieldnames=laps_fields
)

steps_writer.writeheader()
laps_writer.writeheader()


# ==========================================================
# ESTADO
# ==========================================================

previous_progress = None
previous_speed = None

lap_number = 0
lap_start_time = None

n = 0


print()
print("=" * 78)
print("TEST / EVALUACION")
print("=" * 78)
print("MODO:", MODE.upper())
print()
print("ENTRENAMIENTO: DESACTIVADO")
print("BACKPROPAGATION: DESACTIVADO")
print("OPTIMIZER: DESACTIVADO")
print()
print(
    "IMPORTANTE: la accion residual reproduce"
)
print(
    "la misma exploracion utilizada por el TRAIN."
)
print()
print(
    "Resultados:"
)
print(
    steps_file
)
print(
    laps_file
)
print()
print(
    "Esperando telemetria UDP 5010..."
)
print()


# ==========================================================
# LOOP
# ==========================================================

try:

    with torch.no_grad():

        while True:

            data, _ = obs.recvfrom(
                4096
            )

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


            # ==================================================
            # SEGMENTO
            # ==================================================

            seg = get_segment(
                progress
            )

            if seg is None:

                send(
                    0.0,
                    0.0,
                    0.0
                )

                previous_progress = progress

                continue


            # ==================================================
            # DETECCION DE VUELTA
            # ==================================================

            if (
                previous_progress is not None
                and previous_progress > 0.80
                and progress < 0.20
            ):

                now = time.time()

                if lap_start_time is not None:

                    lap_time = (
                        now
                        - lap_start_time
                    )

                    lap_number += 1

                    laps_writer.writerow(
                        {
                            "lap": lap_number,
                            "lap_time_seconds":
                                f"{lap_time:.6f}"
                        }
                    )

                    laps_csv.flush()

                    print(
                        f"\n===== VUELTA "
                        f"{lap_number} COMPLETA "
                        f"| {lap_time:.3f} s ====="
                    )

                lap_start_time = now


            if lap_start_time is None:

                lap_start_time = time.time()


            # ==================================================
            # RN BASE
            # ==================================================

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
                o - mean
            ) / std


            with torch.no_grad():

                a = model(
                    torch.tensor(
                        on,
                        dtype=torch.float32
                    ).unsqueeze(0)
                ).numpy()[0]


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


            # ==================================================
            # RL RESIDUAL
            #
            # EXACTAMENTE COMO TRAIN:
            #
            # mean_action = policy(state)
            # dist = Normal(mean, exploration)
            # sampled = dist.sample()
            # delta = tanh(sampled) * scales
            # ==================================================

            if MODE == "residual":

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


                mean_action = policy(st)


                active_zone = get_active_zone(
                    seg,
                    progress
                )


                if active_zone is not None:

                    max_s = float(
                        active_zone[
                            "max_delta_steer"
                        ]
                    )

                    max_t = float(
                        active_zone[
                            "max_delta_throttle"
                        ]
                    )

                    max_b = float(
                        active_zone[
                            "max_delta_brake"
                        ]
                    )

                else:

                    max_s = float(
                        config["rl"][
                            "max_delta_steer"
                        ]
                    )

                    max_t = float(
                        config["rl"][
                            "max_delta_throttle"
                        ]
                    )

                    max_b = float(
                        config["rl"][
                            "max_delta_brake"
                        ]
                    )


                scales = torch.tensor(
                    [
                        max_s,
                        max_t,
                        max_b
                    ],
                    dtype=torch.float32
                ).unsqueeze(0)


                # ==============================================
                # EXACTAMENTE EL MISMO exploration_std DEL TRAIN
                # ==============================================

                exploration = float(
                    config["rl"][
                        "exploration_std"
                    ]
                )


                dist = Normal(
                    mean_action,
                    torch.ones_like(
                        mean_action
                    )
                    * exploration
                )


                # ==============================================
                # MISMO muestreo del TRAIN
                # ==============================================

                sampled = dist.sample()


                # ==============================================
                # MISMA TRANSFORMACION DEL TRAIN
                # ==============================================

                delta = (
                    torch.tanh(
                        sampled
                    )
                    * scales
                )


                delta_np = (
                    delta.numpy()[0]
                )

            else:

                delta_np = np.zeros(
                    3,
                    dtype=np.float32
                )


            # ==================================================
            # ACCION FINAL
            # EXACTAMENTE COMO TRAIN
            # ==================================================

            final_action = np.array(
                [

                    np.clip(
                        base_action[0]
                        + delta_np[0],
                        -1.0,
                        1.0
                    ),

                    np.clip(
                        base_action[1]
                        + delta_np[1],
                        0.2,
                        1.0
                    ),

                    np.clip(
                        base_action[2]
                        + delta_np[2],
                        0.0,
                        1.0
                    )

                ],
                dtype=np.float32
            )


            # ==================================================
            # DELTA DE PROGRESO
            # ==================================================

            if previous_progress is None:

                dprog = 0.0

            else:

                dprog = (
                    progress
                    - previous_progress
                )

                if dprog < -0.5:

                    dprog += 1.0

                elif dprog > 0.5:

                    dprog -= 1.0


            # ==================================================
            # REWARD SOLO PARA ANALISIS
            # ==================================================

            reward = step_reward(
                seg,
                progress,
                speed,
                previous_speed,
                offset,
                dprog,
                base_action,
                final_action
            )


            # ==================================================
            # GUARDAR TELEMETRIA
            # ==================================================

            steps_writer.writerow(
                {

                    "lap":
                        lap_number,

                    "segment":
                        seg,

                    "progress":
                        f"{progress:.8f}",

                    "x":
                        f"{x:.6f}",

                    "z":
                        f"{z:.6f}",

                    "speed":
                        f"{speed:.6f}",

                    "offset":
                        f"{offset:.6f}",

                    "heading":
                        f"{heading:.6f}",

                    "curve":
                        f"{curve:.6f}",


                    "rn_steer":
                        f"{base_action[0]:.8f}",

                    "rn_throttle":
                        f"{base_action[1]:.8f}",

                    "rn_brake":
                        f"{base_action[2]:.8f}",


                    "delta_steer":
                        f"{delta_np[0]:.8f}",

                    "delta_throttle":
                        f"{delta_np[1]:.8f}",

                    "delta_brake":
                        f"{delta_np[2]:.8f}",


                    "final_steer":
                        f"{final_action[0]:.8f}",

                    "final_throttle":
                        f"{final_action[1]:.8f}",

                    "final_brake":
                        f"{final_action[2]:.8f}",


                    "reward":
                        f"{reward:.8f}"
                }
            )

            steps_csv.flush()


            # ==================================================
            # ENVIAR CONTROL
            # ==================================================

            send(
                float(
                    final_action[0]
                ),

                float(
                    final_action[1]
                ),

                float(
                    final_action[2]
                )
            )


            # ==================================================
            # ACTUALIZAR ESTADO
            # ==================================================

            previous_progress = progress
            previous_speed = speed

            n += 1


            if n % 50 == 0:

                print(
                    f"S{seg:02d} | "
                    f"p={progress:.4f} | "
                    f"v={speed:.2f} | "
                    f"RN=("
                    f"{base_action[0]:+.3f}, "
                    f"{base_action[1]:.3f}, "
                    f"{base_action[2]:.3f}"
                    f") | "
                    f"d=("
                    f"{delta_np[0]:+.3f}, "
                    f"{delta_np[1]:+.3f}, "
                    f"{delta_np[2]:+.3f}"
                    f") | "
                    f"FINAL=("
                    f"{final_action[0]:+.3f}, "
                    f"{final_action[1]:.3f}, "
                    f"{final_action[2]:.3f}"
                    f")"
                )


except KeyboardInterrupt:

    print(
        "\nTEST DETENIDO POR EL USUARIO."
    )


finally:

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


    steps_csv.close()
    laps_csv.close()


    print()
    print("=" * 78)
    print("EVALUACION FINALIZADA")
    print("=" * 78)
    print(
        "Pasos registrados:",
        n
    )
    print(
        "Archivo de pasos:",
        steps_file
    )
    print(
        "Archivo de vueltas:",
        laps_file
    )
    print()