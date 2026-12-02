import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


# ============================================================
# CONFIGURACION DEFINITIVA
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "turn_dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "rn_teacher.pth"
)

STATS_PATH = os.path.join(
    BASE_DIR,
    "models",
    "normalization.json"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "models",
    "rn_offline_comparison.csv"
)


INPUT_COLUMNS = [
    "x",
    "z",
    "speed",
    "offset",
    "heading_error",
    "progress",
    "curve"
]

OUTPUT_COLUMNS = [
    "steer",
    "throttle",
    "brake"
]


# ============================================================
# MODELO: EXACTAMENTE LA RN TEACHER DE FASE 1
# ============================================================

class TurnNN(nn.Module):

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

        steer = torch.tanh(
            y[:, 0:1]
        )

        throttle = torch.sigmoid(
            y[:, 1:2]
        )

        brake = torch.sigmoid(
            y[:, 2:3]
        )

        return torch.cat(
            [
                steer,
                throttle,
                brake
            ],
            dim=1
        )


# ============================================================
# FUNCIONES
# ============================================================

def load_checkpoint(model, model_path):

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    # rn_teacher.pth es un state_dict.
    if isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        raise RuntimeError(
            "El archivo rn_teacher.pth no parece ser un state_dict."
        )


def assign_laps(progress):

    """
    Numera las vueltas detectando el salto de progress
    desde un valor alto (~1) a uno bajo (~0).

    El tramo inicial que comienza en progress=0.8248
    se considera LAP 0 / salida parcial.
    La primera vuelta completa comienza después del
    primer cruce de meta.
    """

    progress = np.asarray(progress, dtype=np.float64)

    lap = np.zeros(len(progress), dtype=np.int32)

    current_lap = 0

    for i in range(1, len(progress)):

        # Cruce de meta:
        # progress venía alto y vuelve cerca de 0.
        if (
            progress[i - 1] > 0.80
            and progress[i] < 0.20
        ):
            current_lap += 1

        lap[i] = current_lap

    return lap


def add_segment_info(df):

    """
    Añade información útil para analizar la conducción
    punto por punto.
    """

    df["lap"] = assign_laps(
        df["progress"].values
    )

    df["progress_delta"] = (
        df["progress"]
        .diff()
        .fillna(0.0)
    )

    # Tiempo aproximado por índice.
    # NO se usa para entrenar; solamente facilita localizar puntos.
    df["sample_index"] = np.arange(
        len(df)
    )

    # Marca los puntos donde comienza una vuelta.
    df["lap_start"] = (
        df["lap"]
        != df["lap"].shift(1)
    ).astype(int)

    df.loc[
        df.index[0],
        "lap_start"
    ] = 1

    return df


# ============================================================
# INICIO
# ============================================================

print()
print("=" * 80)
print("COMPARACION OFFLINE: HUMANO VS RN TEACHER")
print("=" * 80)

print()
print("DATASET:")
print(DATASET_PATH)

print()
print("MODELO:")
print(MODEL_PATH)

print()
print("NORMALIZACION:")
print(STATS_PATH)

print()
print("SALIDA:")
print(OUTPUT_PATH)


# ============================================================
# COMPROBACIONES
# ============================================================

for path in [
    DATASET_PATH,
    MODEL_PATH,
    STATS_PATH
]:

    if not os.path.exists(path):

        raise FileNotFoundError(
            "\nNo existe:\n"
            + path
        )


# ============================================================
# CARGAR DATASET
# ============================================================

print()
print("=" * 80)
print("CARGANDO DATASET")
print("=" * 80)

df = pd.read_csv(
    DATASET_PATH
)

print()
print("Filas:", len(df))

missing = [
    c
    for c in (
        INPUT_COLUMNS
        + OUTPUT_COLUMNS
    )
    if c not in df.columns
]

if missing:

    raise RuntimeError(
        "Faltan columnas:\n"
        + str(missing)
    )


# ============================================================
# LIMPIEZA MINIMA
# ============================================================

df = df.dropna(
    subset=(
        INPUT_COLUMNS
        + OUTPUT_COLUMNS
    )
).reset_index(
    drop=True
)

print(
    "Filas validas:",
    len(df)
)


# ============================================================
# CARGAR NORMALIZACION
# ============================================================

with open(
    STATS_PATH,
    "r",
    encoding="utf-8"
) as f:

    stats = json.load(f)


X_mean = np.asarray(
    stats["mean"],
    dtype=np.float32
)

X_std = np.asarray(
    stats["std"],
    dtype=np.float32
)

X_std[
    X_std < 1e-6
] = 1.0


# ============================================================
# GENERAR PREDICCIONES RN
# ============================================================

print()
print("=" * 80)
print("GENERANDO PREDICCIONES DE LA RN")
print("=" * 80)

X = df[
    INPUT_COLUMNS
].values.astype(
    np.float32
)

X_norm = (
    X - X_mean
) / X_std


model = TurnNN()

load_checkpoint(
    model,
    MODEL_PATH
)

model.eval()


with torch.no_grad():

    X_tensor = torch.tensor(
        X_norm,
        dtype=torch.float32
    )

    predictions = model(
        X_tensor
    ).numpy()


# ============================================================
# CREAR COMPARACION PUNTO POR PUNTO
# ============================================================

result = df.copy()

result = add_segment_info(
    result
)


# RN
result["rn_steer"] = predictions[:, 0]
result["rn_throttle"] = predictions[:, 1]
result["rn_brake"] = predictions[:, 2]


# ERRORES CON SIGNO
result["error_steer"] = (
    result["rn_steer"]
    - result["steer"]
)

result["error_throttle"] = (
    result["rn_throttle"]
    - result["throttle"]
)

result["error_brake"] = (
    result["rn_brake"]
    - result["brake"]
)


# ERRORES ABSOLUTOS
result["abs_error_steer"] = (
    result["error_steer"].abs()
)

result["abs_error_throttle"] = (
    result["error_throttle"].abs()
)

result["abs_error_brake"] = (
    result["error_brake"].abs()
)


# DIFERENCIA TOTAL DE ACCION
result["action_mae"] = (
    result[
        [
            "abs_error_steer",
            "abs_error_throttle",
            "abs_error_brake"
        ]
    ].mean(axis=1)
)


# ============================================================
# INDICADORES ESPECIFICOS PARA EL ARRANQUE
# ============================================================

result["human_accelerating"] = (
    result["throttle"] > 0.05
).astype(int)

result["rn_accelerating"] = (
    result["rn_throttle"] > 0.05
).astype(int)

result["human_braking"] = (
    result["brake"] > 0.05
).astype(int)

result["rn_braking"] = (
    result["rn_brake"] > 0.05
).astype(int)


# ============================================================
# ORDEN DE COLUMNAS
# ============================================================

ordered_columns = [

    "sample_index",
    "lap",
    "lap_start",

    "x",
    "z",
    "speed",
    "offset",
    "heading_error",
    "progress",
    "progress_delta",
    "curve",

    "steer",
    "throttle",
    "brake",

    "rn_steer",
    "rn_throttle",
    "rn_brake",

    "error_steer",
    "error_throttle",
    "error_brake",

    "abs_error_steer",
    "abs_error_throttle",
    "abs_error_brake",

    "action_mae",

    "human_accelerating",
    "rn_accelerating",

    "human_braking",
    "rn_braking"

]

result = result[
    ordered_columns
]


# ============================================================
# GUARDAR CSV COMPLETO
# ============================================================

result.to_csv(
    OUTPUT_PATH,
    index=False,
    float_format="%.8f"
)


# ============================================================
# RESUMEN
# ============================================================

print()
print("=" * 80)
print("RESULTADOS GENERALES")
print("=" * 80)

print()
print("Filas analizadas:", len(result))

print()
print("MAE STEERING   :",
      f"{result['abs_error_steer'].mean():.8f}")

print("MAE THROTTLE   :",
      f"{result['abs_error_throttle'].mean():.8f}")

print("MAE BRAKE      :",
      f"{result['abs_error_brake'].mean():.8f}")

print()
print("Promedios HUMANOS:")
print(
    result[
        [
            "steer",
            "throttle",
            "brake"
        ]
    ].mean()
)

print()
print("Promedios RN:")
print(
    result[
        [
            "rn_steer",
            "rn_throttle",
            "rn_brake"
        ]
    ].mean()
)


# ============================================================
# ARRANQUE: PRIMEROS 350 PUNTOS
# ============================================================

startup = result[
    result["sample_index"] < 350
]

print()
print("=" * 80)
print("ARRANQUE: PRIMEROS 350 PUNTOS")
print("=" * 80)

print()

print(
    startup[
        [
            "sample_index",
            "progress",
            "speed",
            "human_accelerating",
            "throttle",
            "rn_throttle",
            "brake",
            "rn_brake",
            "steer",
            "rn_steer"
        ]
    ].to_string(
        index=False
    )
)


# ============================================================
# PRIMEROS PUNTOS DONDE HUMANO ACELERA
# ============================================================

human_accel = result[
    result["throttle"] > 0.05
]

print()
print("=" * 80)
print("PRIMEROS 30 PUNTOS CON ACELERACION HUMANA")
print("=" * 80)

print()

print(
    human_accel[
        [
            "sample_index",
            "lap",
            "progress",
            "speed",
            "throttle",
            "rn_throttle",
            "brake",
            "rn_brake",
            "steer",
            "rn_steer",
            "abs_error_throttle"
        ]
    ].head(30).to_string(
        index=False
    )
)


# ============================================================
# RESUMEN POR VUELTA
# ============================================================

print()
print("=" * 80)
print("RESUMEN POR VUELTA")
print("=" * 80)

lap_summary = result.groupby(
    "lap"
).agg(

    samples=(
        "sample_index",
        "count"
    ),

    progress_min=(
        "progress",
        "min"
    ),

    progress_max=(
        "progress",
        "max"
    ),

    human_steer_mae=(
        "abs_error_steer",
        "mean"
    ),

    human_throttle_mae=(
        "abs_error_throttle",
        "mean"
    ),

    human_brake_mae=(
        "abs_error_brake",
        "mean"
    ),

    mean_human_throttle=(
        "throttle",
        "mean"
    ),

    mean_rn_throttle=(
        "rn_throttle",
        "mean"
    ),

    mean_human_brake=(
        "brake",
        "mean"
    ),

    mean_rn_brake=(
        "rn_brake",
        "mean"
    )

).reset_index()


print()

print(
    lap_summary.to_string(
        index=False
    )
)


# ============================================================
# GUARDAR TAMBIEN RESUMEN POR VUELTA
# ============================================================

lap_output = os.path.join(
    BASE_DIR,
    "models",
    "rn_lap_summary.csv"
)

lap_summary.to_csv(
    lap_output,
    index=False,
    float_format="%.8f"
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 80)
print("CSV COMPLETO GENERADO")
print("=" * 80)

print()
print(OUTPUT_PATH)

print()
print("RESUMEN POR VUELTA:")
print(lap_output)

print()
print("FIN.")
