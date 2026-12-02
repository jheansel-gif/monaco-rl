import csv
import mmap
import struct
import time
from pathlib import Path
from datetime import datetime


# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE = Path(r"E:\monaco_rl\final")

OUT_DIR = BASE / "rl_stats"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SESSION_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# Archivos de salida
TELEMETRY_FILE = OUT_DIR / "rl_telemetry.csv"
LAPS_FILE = OUT_DIR / "rl_laps.csv"
REWARD_FILE = OUT_DIR / "reward_evolution.csv"


# ============================================================
# ARCHIVOS DE EVALUACIÓN DEL RL
# ============================================================

EVAL_DIR = BASE / "evaluation_rl"

RL_LEARNING_FILE = (
    EVAL_DIR / "rl_learning_evolution.csv"
)


# ============================================================
# CABECERAS
# ============================================================

TELEMETRY_HEADER = [
    "session_id",
    "timestamp",
    "elapsed_seconds",

    "x",
    "z",

    "speed_kmh",
    "speed_normalized",

    "steer",
    "throttle",
    "brake",

    "offset",
    "heading",
    "progress",
    "curve",

    "segment",
]


LAP_HEADER = [
    "session_id",
    "timestamp",
    "lap",
    "lap_time_seconds",
]


REWARD_HEADER = [
    "session_id",
    "source_run_id",
    "timestamp",
    "lap",
    "reward_lap",
    "reward_ema",
    "loss",
    "steps_used",
    "return_mean",
    "return_std",
    "return_min",
    "return_max",
]


# ============================================================
# CREAR CSV SIN BORRAR
# ============================================================

def prepare_csv(path, header):

    if not path.exists() or path.stat().st_size == 0:

        with open(
            path,
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.writer(f)
            writer.writerow(header)


prepare_csv(
    TELEMETRY_FILE,
    TELEMETRY_HEADER
)

prepare_csv(
    LAPS_FILE,
    LAP_HEADER
)

prepare_csv(
    REWARD_FILE,
    REWARD_HEADER
)


# ============================================================
# APPEND CSV
# ============================================================

def append_csv(path, row):

    with open(
        path,
        "a",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)
        writer.writerow(row)


# ============================================================
# ASSETTO CORSA SHARED MEMORY
# ============================================================

SIZE = 4096


graphics = mmap.mmap(
    0,
    SIZE,
    "Local\\acpmf_graphics"
)


physics = mmap.mmap(
    0,
    SIZE,
    "Local\\acpmf_physics"
)


def read_float(memory, offset):

    memory.seek(offset)

    return struct.unpack(
        "f",
        memory.read(4)
    )[0]


# ============================================================
# SPLINE
# ============================================================

FAST_LANE_PATH = (
    r"C:\Program Files (x86)\Steam"
    r"\steamapps\common"
    r"\assettocorsa\content\tracks"
    r"\monaco_2020\ai\fast_lane.ai"
)


def load_fast_lane(filename):

    import numpy as np

    data = open(
        filename,
        "rb"
    ).read()

    floats = struct.unpack(
        "f" * (len(data) // 4),
        data
    )

    count = struct.unpack(
        "<i",
        data[4:8]
    )[0]

    points = []

    i = 4

    for _ in range(count):

        x = floats[i]
        z = floats[i + 2]

        points.append(
            (x, z)
        )

        i += 5

    return np.array(
        points,
        dtype=np.float32
    )


print()
print("=" * 72)
print("RL STATS EXTRACTOR")
print("=" * 72)
print()

print("MODO: SOLO CAPTURA")
print()

print("NO ejecuta TRAIN")
print("NO ejecuta TELEMETRY")
print("NO ejecuta VJOY")
print("NO usa SCAPY")
print()

print(
    f"SESSION ID: {SESSION_ID}"
)

print()

print(
    f"Salida: {OUT_DIR}"
)

print()

print(
    "Telemetría:"
)

print(
    TELEMETRY_FILE
)

print()

print(
    "Vueltas:"
)

print(
    LAPS_FILE
)

print()

print(
    "Rewards:"
)

print(
    REWARD_FILE
)

print()


# ============================================================
# CARGAR SPLINE
# ============================================================

try:

    import numpy as np

    spline = load_fast_lane(
        FAST_LANE_PATH
    )

    print(
        f"Spline cargada: {len(spline)} puntos"
    )

except Exception as e:

    print(
        "ADVERTENCIA: no se pudo cargar spline:"
    )

    print(e)

    spline = None


# ============================================================
# ESTADO
# ============================================================

last_index = None

previous_progress = None

lap_number = 0

lap_start_time = None

session_start = time.perf_counter()

telemetry_count = 0

last_reward_rows = 0


# ============================================================
# SEGMENTOS RN01 - RN12
# ============================================================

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


def get_segment(progress):

    for seg in range(1, 13):

        start = STARTS[seg]
        end = ENDS[seg]

        if start < end:

            if (
                progress >= start
                and progress < end
            ):
                return seg

        else:

            if (
                progress >= start
                or progress < end
            ):
                return seg

    return None


# ============================================================
# NEAREST SPLINE POINT
# ============================================================

def nearest_point(x, z):

    global last_index

    if spline is None:
        return None, None

    car = np.array(
        [x, z],
        dtype=np.float32
    )

    n = len(spline)

    if last_index is None:

        distances = np.sum(
            (spline - car) ** 2,
            axis=1
        )

        last_index = int(
            np.argmin(distances)
        )

        return (
            spline[last_index],
            last_index
        )

    window = 200

    offsets = np.arange(
        -window,
        window + 1
    )

    indices = (
        last_index + offsets
    ) % n

    local = spline[
        indices
    ]

    distances = np.sum(
        (local - car) ** 2,
        axis=1
    )

    best = np.argmin(
        distances
    )

    last_index = int(
        indices[best]
    )

    return (
        spline[last_index],
        last_index
    )


# ============================================================
# TRACK ANGLE
# ============================================================

def track_angle(index):

    if spline is None:
        return 0.0

    prev_index = (
        index - 1
    ) % len(spline)

    next_index = (
        index + 1
    ) % len(spline)

    dx = (
        spline[next_index][0]
        -
        spline[prev_index][0]
    )

    dz = (
        spline[next_index][1]
        -
        spline[prev_index][1]
    )

    return __import__(
        "math"
    ).atan2(
        dz,
        dx
    )


# ============================================================
# OFFSET
# ============================================================

def signed_offset(
    x,
    z,
    center,
    angle
):

    import math

    dx = x - center[0]
    dz = z - center[1]

    nx = -math.sin(angle)
    nz = math.cos(angle)

    return (
        dx * nx +
        dz * nz
    )


# ============================================================
# CURVATURA
# ============================================================

def curvature_ahead(idx):

    if spline is None:
        return 0.0

    import math

    total = 0.0

    previous_angle = track_angle(
        idx
    )

    for step in range(
        10,
        61,
        10
    ):

        ii = (
            idx + step
        ) % len(spline)

        angle = track_angle(
            ii
        )

        d = (
            angle -
            previous_angle
        )

        while d > math.pi:
            d -= 2 * math.pi

        while d < -math.pi:
            d += 2 * math.pi

        total += abs(d)

        previous_angle = angle

    return total


# ============================================================
# LEER REWARDS DEL RL
# ============================================================

def read_new_rewards():

    global last_reward_rows

    if not RL_LEARNING_FILE.exists():

        return

    try:

        with open(
            RL_LEARNING_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            rows = list(
                csv.DictReader(f)
            )

    except Exception:

        return

    if len(rows) <= last_reward_rows:

        return

    new_rows = rows[
        last_reward_rows:
    ]

    for row in new_rows:

        append_csv(
            REWARD_FILE,
            [
                SESSION_ID,

                row.get(
                    "run_id",
                    ""
                ),

                row.get(
                    "timestamp",
                    ""
                ),

                row.get(
                    "lap",
                    ""
                ),

                row.get(
                    "reward_lap",
                    ""
                ),

                row.get(
                    "reward_ema",
                    ""
                ),

                row.get(
                    "loss",
                    ""
                ),

                row.get(
                    "steps_used",
                    ""
                ),

                row.get(
                    "return_mean",
                    ""
                ),

                row.get(
                    "return_std",
                    ""
                ),

                row.get(
                    "return_min",
                    ""
                ),

                row.get(
                    "return_max",
                    ""
                ),
            ]
        )

        print(
            "[RL REWARD] "
            f"lap={row.get('lap','')} | "
            f"reward={row.get('reward_lap','')} | "
            f"EMA={row.get('reward_ema','')} | "
            f"loss={row.get('loss','')}"
        )

    last_reward_rows = len(rows)


# ============================================================
# LOOP PRINCIPAL
# ============================================================

print(
    "Leyendo directamente Assetto Corsa..."
)

print()

print(
    "Esperando vehículo..."
)

print()


try:

    while True:

        # ----------------------------------------------------
        # POSICIÓN DESDE ASSETTO
        # ----------------------------------------------------

        x = read_float(
            graphics,
            252
        )

        z = read_float(
            graphics,
            260
        )


        # ----------------------------------------------------
        # VELOCIDAD DESDE ASSETTO
        # ----------------------------------------------------

        speed_kmh = read_float(
            physics,
            116
        )

        speed_normalized = min(
            1.0,
            max(
                0.0,
                speed_kmh / 300.0
            )
        )


        # ----------------------------------------------------
        # CONTROLES REALES
        # ----------------------------------------------------

        steer = read_float(
            physics,
            24
        )

        steer = -steer

        throttle = read_float(
            physics,
            4
        )

        brake = read_float(
            physics,
            8
        )


        # ----------------------------------------------------
        # PROGRESS DESDE ASSETTO
        # ----------------------------------------------------

        progress = read_float(
            graphics,
            248
        )

        progress = max(
            0.0,
            min(
                1.0,
                progress
            )
        )


        # ----------------------------------------------------
        # TRACK
        # ----------------------------------------------------

        center, index = nearest_point(
            x,
            z
        )

        if center is not None:

            angle = track_angle(
                index
            )

            offset = signed_offset(
                x,
                z,
                center,
                angle
            )

            curve = curvature_ahead(
                index
            )

        else:

            offset = 0.0
            curve = 0.0


        # ----------------------------------------------------
        # HEADING
        # ----------------------------------------------------

        # Para esta captura conservamos el valor
        # calculado a partir de la trayectoria.
        #
        # Se puede reconstruir posteriormente usando
        # x/z si necesitamos mayor precisión.

        heading = 0.0


        # ----------------------------------------------------
        # SEGMENTO
        # ----------------------------------------------------

        segment = get_segment(
            progress
        )


        # ----------------------------------------------------
        # TIEMPO DE CAPTURA
        # ----------------------------------------------------

        now = time.perf_counter()

        elapsed = (
            now -
            session_start
        )


        # ----------------------------------------------------
        # GUARDAR TELEMETRÍA
        # ----------------------------------------------------

        append_csv(
            TELEMETRY_FILE,
            [
                SESSION_ID,

                datetime.now().isoformat(
                    timespec="milliseconds"
                ),

                f"{elapsed:.6f}",

                f"{x:.6f}",
                f"{z:.6f}",

                f"{speed_kmh:.6f}",
                f"{speed_normalized:.6f}",

                f"{steer:.6f}",
                f"{throttle:.6f}",
                f"{brake:.6f}",

                f"{offset:.6f}",
                f"{heading:.6f}",
                f"{progress:.8f}",
                f"{curve:.6f}",

                segment if segment is not None else ""
            ]
        )


        telemetry_count += 1


        # ----------------------------------------------------
        # DETECTAR VUELTA
        # ----------------------------------------------------

        if (
            previous_progress is not None
            and
            previous_progress > 0.80
            and
            progress < 0.20
        ):

            if lap_start_time is not None:

                lap_time = (
                    now -
                    lap_start_time
                )

                lap_number += 1

                append_csv(
                    LAPS_FILE,
                    [
                        SESSION_ID,

                        datetime.now().isoformat(
                            timespec="milliseconds"
                        ),

                        lap_number,

                        f"{lap_time:.6f}"
                    ]
                )

                print()
                print(
                    "=" * 60
                )

                print(
                    f"VUELTA {lap_number} "
                    f"| {lap_time:.3f} s"
                )

                print(
                    "=" * 60
                )

                print()


            lap_start_time = now


        if lap_start_time is None:

            lap_start_time = now


        previous_progress = progress


        # ----------------------------------------------------
        # LEER REWARDS DEL RL
        # ----------------------------------------------------

        read_new_rewards()


        # ----------------------------------------------------
        # ESTADÍSTICAS
        # ----------------------------------------------------

        if telemetry_count % 250 == 0:

            print(
                f"[STATS] "
                f"telemetría={telemetry_count} | "
                f"vueltas={lap_number} | "
                f"progress={progress:.4f}"
            )


        # ----------------------------------------------------
        # 50 Hz
        # ----------------------------------------------------

        time.sleep(
            0.02
        )


except KeyboardInterrupt:

    print()
    print(
        "=" * 60
    )

    print(
        "EXTRACTOR DETENIDO"
    )

    print(
        f"Telemetría capturada: "
        f"{telemetry_count}"
    )

    print(
        f"Vueltas detectadas: "
        f"{lap_number}"
    )

    print(
        "Los CSV permanecen guardados."
    )

    print(
        "=" * 60
    )


finally:

    try:
        graphics.close()
    except:
        pass

    try:
        physics.close()
    except:
        pass