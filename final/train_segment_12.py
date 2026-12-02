import os, json, shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ==========================================================
# RN SEGMENTO 12
# CHECKPOINTS + SCORE DE PERFORMANCE
# ==========================================================

BASE = r"E:\monaco_rl\final"
DATA = os.path.join(BASE, "datasets", "segment_12.csv")
MODELS = os.path.join(BASE, "models")

MODEL = os.path.join(MODELS, "rn_segment_12.pth")
STATS = os.path.join(MODELS, "rn_segment_12_normalization.json")
METRICS = os.path.join(MODELS, "rn_segment_12_metrics.json")

CHECKPOINT_DIR = os.path.join(MODELS, "segment_12_checkpoints")

START, END = 0.7858, 0.8248

MIN_SPEED = 0.03

# ----------------------------------------------------------
# ENTRENAMIENTO
# ----------------------------------------------------------

MAX_EPOCHS = 110
BATCH = 128
LR = 1e-3

# No detenemos inmediatamente por val_loss.
# Primero observamos la evolución del score de conducción.
PATIENCE = 15
MIN_SCORE_IMPROVEMENT = 0.001

# Guardar todos los checkpoints permite probar después
# exactamente qué época funciona mejor en Assetto.
SAVE_EVERY_EPOCH = True

FEATURES = [
    "x",
    "z",
    "speed",
    "offset",
    "heading_error",
    "progress",
    "curve"
]

TARGETS = [
    "steer",
    "throttle",
    "brake"
]


# ==========================================================
# MODELO ORIGINAL
# ==========================================================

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

        return torch.cat([
            torch.tanh(y[:, 0:1]),
            torch.sigmoid(y[:, 1:2]),
            torch.sigmoid(y[:, 2:3])
        ], dim=1)


# ==========================================================
# PREPARAR CARPETAS
# ==========================================================

os.makedirs(MODELS, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

print("=" * 78)
print("RN SEGMENTO 12 - CHECKPOINTS + EARLY STOP INTELIGENTE")
print("=" * 78)

print("DATA :", DATA)
print("MODEL:", MODEL)
print("CHECKPOINTS:", CHECKPOINT_DIR)

if not os.path.exists(DATA):
    raise FileNotFoundError(DATA)


# ==========================================================
# DATASET
# ==========================================================

df = pd.read_csv(DATA)

missing = [
    c for c in FEATURES + TARGETS
    if c not in df.columns
]

if missing:
    raise RuntimeError(
        "Faltan columnas: " + str(missing)
    )

df = (
    df[FEATURES + TARGETS]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
)

df = df[
    (df.progress >= START) |
    (df.progress <= END)
].copy()

original = len(df)

df = df[df.speed >= MIN_SPEED].copy()

removed = original - len(df)

if len(df) < 100:
    raise RuntimeError(
        "Muy pocas muestras después del filtro."
    )

print()
print("Filas segmento :", original)
print("Eliminadas speed < 0.03 :", removed)
print("Filas finales :", len(df))


# ==========================================================
# IMPORTANTE:
# MEZCLAR ANTES DEL TRAIN/VALIDATION SPLIT
#
# Si el dataset fue duplicado artificialmente, un split
# secuencial puede dejar bloques idénticos separados.
# ==========================================================

df = df.sample(
    frac=1.0,
    random_state=42
).reset_index(drop=True)

X = df[FEATURES].values.astype(np.float32)
Y = df[TARGETS].values.astype(np.float32)

split = int(len(X) * 0.80)

Xtr, Ytr = X[:split], Y[:split]
Xv, Yv = X[split:], Y[split:]


# ==========================================================
# NORMALIZACION
# ==========================================================

mean = Xtr.mean(axis=0)

std = np.maximum(
    Xtr.std(axis=0),
    1e-6
)

with open(STATS, "w", encoding="utf-8") as f:

    json.dump(
        {
            "features": FEATURES,
            "mean": mean.tolist(),
            "std": std.tolist()
        },
        f,
        indent=2
    )


# ==========================================================
# DATA LOADERS
# ==========================================================

ds = TensorDataset(
    torch.tensor((Xtr - mean) / std),
    torch.tensor(Ytr)
)

loader = DataLoader(
    ds,
    batch_size=BATCH,
    shuffle=True
)

vx = torch.tensor(
    (Xv - mean) / std
)

vy = torch.tensor(Yv)


# ==========================================================
# DEVICE / MODEL
# ==========================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print()
print("DEVICE:", device)
print("TRAIN:", len(Xtr))
print("VALID:", len(Xv))
print("MAX EPOCHS:", MAX_EPOCHS)
print("PATIENCE:", PATIENCE)

model = TurnNN().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LR
)

loss_fn = nn.MSELoss()


# ==========================================================
# FUNCIONES DE EVALUACION
# ==========================================================

def correlation(a, b):

    a = np.asarray(a)
    b = np.asarray(b)

    if (
        np.std(a) < 1e-8 or
        np.std(b) < 1e-8
    ):
        return 0.0

    return float(
        np.corrcoef(a, b)[0, 1]
    )


def evaluate_behavior(pred, true, xval):

    """
    Crea un SCORE PROXY de Assetto.

    No sustituye una prueba real en AC.

    Busca una combinación equilibrada de:

    1. error total de acciones
    2. steering
    3. throttle
    4. brake
    5. correlación temporal de acciones
    6. coherencia de throttle/brake
    7. ausencia de acciones simultáneas exageradas
    """

    mae = np.mean(
        np.abs(pred - true),
        axis=0
    )

    mae_s = float(mae[0])
    mae_t = float(mae[1])
    mae_b = float(mae[2])

    # Correlaciones:
    corr_s = correlation(
        pred[:, 0],
        true[:, 0]
    )

    corr_t = correlation(
        pred[:, 1],
        true[:, 1]
    )

    corr_b = correlation(
        pred[:, 2],
        true[:, 2]
    )

    # Penalizar throttle y brake simultáneamente.
    overlap_pred = np.mean(
        pred[:, 1] * pred[:, 2]
    )

    overlap_true = np.mean(
        true[:, 1] * true[:, 2]
    )

    overlap_error = abs(
        overlap_pred - overlap_true
    )

    # Penalizar cambios de steering excesivamente
    # bruscos respecto al comportamiento humano.
    pred_ds = np.diff(
        pred[:, 0]
    )

    true_ds = np.diff(
        true[:, 0]
    )

    smooth_error = abs(
        np.mean(np.abs(pred_ds))
        -
        np.mean(np.abs(true_ds))
    )

    # Penalizar throttle/brake excesivamente extremos.
    extreme_pred = np.mean(
        (pred[:, 1] > 0.95) |
        (pred[:, 2] > 0.95)
    )

    extreme_true = np.mean(
        (true[:, 1] > 0.95) |
        (true[:, 2] > 0.95)
    )

    extreme_error = abs(
        extreme_pred - extreme_true
    )

    # ------------------------------------------------------
    # SCORE
    #
    # Los pesos privilegian:
    # acción correcta + dinámica correcta.
    # ------------------------------------------------------

    score = (
        0.35 * max(0.0, 1.0 - mae_s)
        +
        0.25 * max(0.0, 1.0 - mae_t)
        +
        0.15 * max(0.0, 1.0 - mae_b)
        +
        0.10 * max(0.0, corr_s)
        +
        0.05 * max(0.0, corr_t)
        +
        0.05 * max(0.0, corr_b)
        -
        0.03 * overlap_error
        -
        0.01 * smooth_error
        -
        0.01 * extreme_error
    )

    return {
        "score": float(score),

        "mae_steer": mae_s,
        "mae_throttle": mae_t,
        "mae_brake": mae_b,

        "corr_steer": corr_s,
        "corr_throttle": corr_t,
        "corr_brake": corr_b,

        "overlap_error": float(overlap_error),
        "smooth_error": float(smooth_error),
        "extreme_error": float(extreme_error),

        "pred_throttle_mean": float(
            pred[:, 1].mean()
        ),

        "pred_brake_mean": float(
            pred[:, 2].mean()
        ),

        "pred_steer_std": float(
            pred[:, 0].std()
        )
    }


# ==========================================================
# TRAINING
# ==========================================================

best_score = -float("inf")
best_epoch = 0
wait = 0

history = []

print()
print("=" * 78)
print("ENTRENANDO")
print("=" * 78)

for epoch in range(
    1,
    MAX_EPOCHS + 1
):

    # ------------------------------------------------------
    # TRAIN
    # ------------------------------------------------------

    model.train()

    train_losses = []

    for xb, yb in loader:

        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()

        pred = model(xb)

        loss = loss_fn(
            pred,
            yb
        )

        loss.backward()

        optimizer.step()

        train_losses.append(
            loss.item()
        )

    train_loss = float(
        np.mean(train_losses)
    )

    # ------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------

    model.eval()

    with torch.no_grad():

        pv = model(
            vx.to(device)
        )

        val_loss = float(
            loss_fn(
                pv,
                vy.to(device)
            ).item()
        )

        pred = pv.cpu().numpy()

    behavior = evaluate_behavior(
        pred,
        Yv,
        Xv
    )

    score = behavior["score"]

    improved = (
        score >
        best_score + MIN_SCORE_IMPROVEMENT
    )

    # ------------------------------------------------------
    # CHECKPOINT
    # ------------------------------------------------------

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        f"rn_segment_12_epoch_{epoch:03d}.pth"
    )

    if SAVE_EVERY_EPOCH:

        torch.save(
            model.state_dict(),
            checkpoint_path
        )

    # ------------------------------------------------------
    # BEST
    # ------------------------------------------------------

    if improved:

        best_score = score
        best_epoch = epoch
        wait = 0

        torch.save(
            model.state_dict(),
            MODEL
        )

        best_mark = "<-- BEST AC PROXY"

    else:

        wait += 1
        best_mark = ""

    # ------------------------------------------------------
    # HISTORY
    # ------------------------------------------------------

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        **behavior,
        "is_best": bool(improved)
    }

    history.append(row)

    print(
        f"Epoch {epoch:3d} | "
        f"train={train_loss:.7f} | "
        f"val={val_loss:.7f} | "
        f"score={score:.5f} | "
        f"S={behavior['mae_steer']:.4f} | "
        f"T={behavior['mae_throttle']:.4f} | "
        f"B={behavior['mae_brake']:.4f} "
        f"{best_mark}"
    )

    # ------------------------------------------------------
    # EARLY STOP
    # ------------------------------------------------------

    if wait >= PATIENCE:

        print()
        print(
            "EARLY STOPPING POR SCORE DE CONDUCCION."
        )

        print(
            f"No hay mejora significativa durante "
            f"{PATIENCE} epochs."
        )

        break


# ==========================================================
# RESTAURAR BEST MODEL
# ==========================================================

model.load_state_dict(
    torch.load(
        MODEL,
        map_location=device
    )
)

model.eval()

with torch.no_grad():

    p = model(
        vx.to(device)
    ).cpu().numpy()

final_behavior = evaluate_behavior(
    p,
    Yv,
    Xv
)


# ==========================================================
# GUARDAR METRICAS
# ==========================================================

metrics = {

    "segment": 12,

    "start": START,
    "end": END,

    "rows_segment": original,
    "rows_removed_stationary": removed,
    "rows_final": len(df),

    "max_epochs": MAX_EPOCHS,
    "patience": PATIENCE,
    "min_score_improvement":
        MIN_SCORE_IMPROVEMENT,

    "best_epoch": best_epoch,
    "best_score": best_score,

    "final_best_model": MODEL,
    "checkpoint_directory": CHECKPOINT_DIR,

    "best_behavior": final_behavior,

    "history": history
}

with open(
    METRICS,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=2
    )


# ==========================================================
# TABLA RESUMEN
# ==========================================================

hist_df = pd.DataFrame(history)

summary_path = os.path.join(
    CHECKPOINT_DIR,
    "checkpoint_results.csv"
)

hist_df.to_csv(
    summary_path,
    index=False
)

# Top 10 checkpoints
top = hist_df.sort_values(
    "score",
    ascending=False
).head(10)

top_path = os.path.join(
    CHECKPOINT_DIR,
    "top_10_checkpoints.csv"
)

top.to_csv(
    top_path,
    index=False
)


# ==========================================================
# RESULTADO
# ==========================================================

print()
print("=" * 78)
print("ENTRENAMIENTO TERMINADO")
print("=" * 78)

print()
print(
    f"MEJOR EPOCA SEGUN SCORE: {best_epoch}"
)

print(
    f"MEJOR SCORE: {best_score:.6f}"
)

print()
print("MODELO BEST:")
print(MODEL)

print()
print("TODOS LOS CHECKPOINTS:")
print(CHECKPOINT_DIR)

print()
print("RESULTADOS:")
print(summary_path)

print()
print("TOP 10:")
print(top_path)

print()
print("IMPORTANTE:")
print(
    "El SCORE es un proxy offline. "
    "La confirmacion definitiva sigue siendo Assetto Corsa."
)

print()
print("TOP CHECKPOINTS:")
print(
    top[
        [
            "epoch",
            "score",
            "val_loss",
            "mae_steer",
            "mae_throttle",
            "mae_brake"
        ]
    ].to_string(index=False)
)