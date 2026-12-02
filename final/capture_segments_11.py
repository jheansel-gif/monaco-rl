import socket
import csv
import os


# ==========================================================
# CAPTURA DE UN SEGMENTO
# ==========================================================

BASE_DIR = r"E:\monaco_rl\final"

LISTEN_PORT = 5010

# ----------------------------------------------------------
# CAMBIA SOLO ESTE NUMERO PARA CAPTURAR OTRO SEGMENTO
# ----------------------------------------------------------

SEGMENT_NUMBER = 11

# ----------------------------------------------------------
# LIMITES DEFINITIVOS
# ----------------------------------------------------------

SEGMENTS = {
    1: (0.8248, 0.8919),
    2: (0.8919, 0.0000),
    3: (0.0000, 0.1440),
    4: (0.1440, 0.2547),
    5: (0.2547, 0.3156),
    6: (0.3156, 0.3677),
    7: (0.3677, 0.3949),
    8: (0.3949, 0.4233),
    9: (0.4233, 0.5968),
    10: (0.5968, 0.6939),
    11: (0.6939, 0.7858),
    12: (0.7858, 0.8248),
}

# Numero de pasadas del segmento que queremos capturar.
# El piloto siempre conduce todo el circuito.
TARGET_PASSES = 1

START_SPEED = 0.5
START_THROTTLE = 0.05

FINISH_HIGH = 0.80
FINISH_LOW = 0.20

FIELDS = [
    "x",
    "z",
    "speed",
    "steer",
    "throttle",
    "brake",
    "offset",
    "heading_error",
    "progress",
    "curve"
]


# ==========================================================
# VALIDACION
# ==========================================================

if SEGMENT_NUMBER not in SEGMENTS:
    raise ValueError(
        f"SEGMENT_NUMBER invalido: {SEGMENT_NUMBER}"
    )

SEG_START, SEG_END = SEGMENTS[SEGMENT_NUMBER]

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "datasets"
)

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    f"segment_{SEGMENT_NUMBER:02d}.csv"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ==========================================================
# INFORMACION DEL SEGMENTO
# ==========================================================

print()
print("=" * 75)
print("CAPTURA DE SEGMENTO")
print("=" * 75)

print()
print(f"SEGMENTO : {SEGMENT_NUMBER:02d}")
print(
    f"RANGO    : "
    f"{SEG_START:.4f} -> {SEG_END:.4f}"
)

print(
    f"PASADAS  : {TARGET_PASSES}"
)

print()
print("IMPORTANTE:")
print()
print("Tu debes conducir TODO el circuito.")
print("El programa SOLO guarda las filas del segmento.")
print()

if SEG_START > SEG_END:

    print(
        "SEGMENTO CIRCULAR:"
    )

    print(
        f"{SEG_START:.4f} -> 1.0 -> 0.0"
    )

else:

    print(
        "SEGMENTO NORMAL:"
    )

    print(
        f"{SEG_START:.4f} -> {SEG_END:.4f}"
    )

print()
print(
    f"Dataset de salida:"
)
print(
    OUTPUT_CSV
)
print()


# ==========================================================
# SOCKET
# ==========================================================

sock = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

sock.setsockopt(
    socket.SOL_SOCKET,
    socket.SO_REUSEADDR,
    1
)

sock.bind(
    ("0.0.0.0", LISTEN_PORT)
)


# ==========================================================
# ESTADO
# ==========================================================

previous_progress = None

hotlap_started = False

inside_segment = False

passes_completed = 0

rows = 0

csv_file = None
writer = None


# ==========================================================
# FUNCIONES
# ==========================================================

def progress_inside_segment(p):

    if SEG_START < SEG_END:

        return (
            p >= SEG_START
            and
            p < SEG_END
        )

    # Segmento circular.
    #
    # Ejemplo:
    # 0.8919 -> 1.0 -> 0.0

    return (
        p >= SEG_START
        or
        p < SEG_END
    )


def crossed_end_normal(prev, curr):

    return (
        prev < SEG_END
        and
        curr >= SEG_END
    )


def crossed_zero(prev, curr):

    return (
        prev >= FINISH_HIGH
        and
        curr <= FINISH_LOW
    )


# ==========================================================
# CREAR DATASET
# ==========================================================

csv_file = open(
    OUTPUT_CSV,
    "w",
    newline=""
)

writer = csv.writer(
    csv_file
)

writer.writerow(
    FIELDS
)


# ==========================================================
# CAPTURA
# ==========================================================

print("=" * 75)
print("ESPERANDO TELEMETRIA")
print("=" * 75)
print()

try:

    while passes_completed < TARGET_PASSES:

        data, _ = sock.recvfrom(4096)

        try:

            values = list(
                map(
                    float,
                    data.decode().split(",")
                )
            )

        except (
            ValueError,
            UnicodeDecodeError
        ):

            continue

        if len(values) != 10:
            continue

        progress = values[8]
        speed = values[2]
        throttle = values[4]


        # ==================================================
        # DETECTAR INICIO DE HOT LAP
        # ==================================================

        if not hotlap_started:

            moving = (
                speed >= START_SPEED
                and
                throttle >= START_THROTTLE
            )

            # Para segmento 1 normalmente comenzamos
            # cerca de 0.8248.
            #
            # Para los demás segmentos simplemente
            # esperamos a que el coche empiece a moverse.

            if moving:

                hotlap_started = True

                print(
                    "HOT LAP INICIADO"
                )

                print(
                    f"Progress : {progress:.6f}"
                )

                print()

        if not hotlap_started:

            previous_progress = progress
            continue


        # ==================================================
        # DETECTAR ENTRADA AL SEGMENTO
        # ==================================================

        currently_inside = progress_inside_segment(
            progress
        )


        # ==================================================
        # ENTRADA
        # ==================================================

        if not inside_segment:

            if currently_inside:

                inside_segment = True

                print(
                    f">>> ENTRADA SEGMENTO "
                    f"{SEGMENT_NUMBER:02d}"
                )

                print(
                    f"progress={progress:.6f}"
                )


        # ==================================================
        # GUARDAR SOLO DENTRO DEL SEGMENTO
        # ==================================================

        if inside_segment:

            writer.writerow(
                values
            )

            rows += 1

            if rows % 100 == 0:

                csv_file.flush()

                print(
                    f"Segmento {SEGMENT_NUMBER:02d} | "
                    f"{rows} filas | "
                    f"progress={progress:.6f} | "
                    f"speed={speed:.3f}"
                )


        # ==================================================
        # DETECTAR SALIDA
        # ==================================================

        segment_finished = False


        if SEG_START < SEG_END:

            if (
                previous_progress is not None
                and
                crossed_end_normal(
                    previous_progress,
                    progress
                )
            ):

                segment_finished = True


        else:

            # Segmento circular:
            #
            # 0.8919 -> 1.0 -> 0.0

            if (
                previous_progress is not None
                and
                crossed_zero(
                    previous_progress,
                    progress
                )
            ):

                segment_finished = True


        if (
            inside_segment
            and
            segment_finished
        ):

            inside_segment = False

            passes_completed += 1

            csv_file.flush()

            print()
            print(
                f"<<< SALIDA SEGMENTO "
                f"{SEGMENT_NUMBER:02d}"
            )

            print(
                f"PASADA: "
                f"{passes_completed}/{TARGET_PASSES}"
            )

            print()


            if passes_completed < TARGET_PASSES:

                print(
                    "Continua conduciendo. "
                    "Se capturara la siguiente pasada."
                )

                print()


        previous_progress = progress


except KeyboardInterrupt:

    print()
    print(
        "Captura interrumpida manualmente."
    )


finally:

    csv_file.flush()
    csv_file.close()

    sock.close()


# ==========================================================
# RESULTADO
# ==========================================================

print()
print("=" * 75)
print("CAPTURA TERMINADA")
print("=" * 75)

print()
print(
    f"Segmento : {SEGMENT_NUMBER:02d}"
)

print(
    f"Rango    : "
    f"{SEG_START:.4f} -> {SEG_END:.4f}"
)

print(
    f"Pasadas  : "
    f"{passes_completed}/{TARGET_PASSES}"
)

print(
    f"Filas    : {rows}"
)

print()
print(
    f"Dataset:"
)

print(
    OUTPUT_CSV
)

print()

if passes_completed == TARGET_PASSES:

    print(
        "OK - SEGMENTO CAPTURADO CORRECTAMENTE."
    )

else:

    print(
        "ATENCION - faltaron pasadas."
    )

print()
