import mmap
import struct
import socket
import time
import math
import numpy as np

# ==========================================================
# CONFIG
# ==========================================================

CAPTURE_PORT = 5010

STEER_SIGN_FLIP = True

FAST_LANE_PATH = (
    r"C:\Program Files (x86)\Steam\steamapps\common"
    r"\assettocorsa\content\tracks\monaco_2020"
    r"\ai\fast_lane.ai"
)

# ==========================================================
# SHARED MEMORY
# ==========================================================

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

def read_graphics(offset):
    graphics.seek(offset)
    return struct.unpack("f", graphics.read(4))[0]

def read_physics(offset):
    physics.seek(offset)
    return struct.unpack("f", physics.read(4))[0]

# ==========================================================
# LOAD SPLINE
# ==========================================================

def load_fast_lane(filename):

    data = open(filename, "rb").read()

    floats = struct.unpack(
        "f" * (len(data) // 4),
        data
    )

    count = struct.unpack(
        "<i",
        data[4:8]
    )[0]

    pts = []

    i = 4

    for _ in range(count):

        x = floats[i]
        z = floats[i + 2]

        pts.append((x, z))

        i += 5

    return np.array(
        pts,
        dtype=np.float32
    )

print("Loading spline...")

spline = load_fast_lane(
    FAST_LANE_PATH
)

print(
    "Spline loaded:",
    len(spline)
)

# ==========================================================
# TRACK STATE
# ==========================================================

last_index = None

divergence_counter = 0

prev_x = None
prev_z = None

last_valid_heading = 0.0
heading_valid_count = 0

MIN_VALID_READINGS = 15

# ==========================================================
# NEAREST POINT
# ==========================================================

def nearest_point(x, z):

    global last_index
    global divergence_counter

    car = np.array(
        [x, z],
        dtype=np.float32
    )

    n = len(spline)

    if last_index is None:

        dist = np.sum(
            (spline - car) ** 2,
            axis=1
        )

        last_index = int(
            np.argmin(dist)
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

    window_indices = (
        last_index + offsets
    ) % n

    local = spline[
        window_indices
    ]

    dist = np.sum(
        (local - car) ** 2,
        axis=1
    )

    best_local = np.argmin(dist)

    candidate_index = int(
        window_indices[best_local]
    )

    candidate_point = spline[
        candidate_index
    ]

    jump_distance = np.linalg.norm(
        candidate_point - car
    )

    if jump_distance > 3.0:

        divergence_counter += 1

    else:

        divergence_counter = 0

    if divergence_counter > 10:

        dist_global = np.sum(
            (spline - car) ** 2,
            axis=1
        )

        candidate_index = int(
            np.argmin(dist_global)
        )

        divergence_counter = 0

    last_index = candidate_index

    return (
        spline[last_index],
        last_index
    )

# ==========================================================
# TRACK ANGLE
# ==========================================================

def track_angle(index):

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

    return math.atan2(
        dz,
        dx
    )

# ==========================================================
# CURVATURE
# ==========================================================

LOOKAHEAD_POINTS = 60
LOOKAHEAD_STEP = 10

def curvature_ahead(idx):

    n = len(spline)

    total = 0.0

    prev_angle = track_angle(
        idx
    )

    for step in range(
        LOOKAHEAD_STEP,
        LOOKAHEAD_POINTS + 1,
        LOOKAHEAD_STEP
    ):

        ii = (
            idx + step
        ) % n

        angle = track_angle(
            ii
        )

        d = (
            angle -
            prev_angle
        )

        while d > math.pi:
            d -= 2 * math.pi

        while d < -math.pi:
            d += 2 * math.pi

        total += abs(d)

        prev_angle = angle

    return total

# ==========================================================
# SIGNED OFFSET
# ==========================================================

def signed_offset(
    x,
    z,
    center,
    angle
):

    dx = x - center[0]
    dz = z - center[1]

    nx = -math.sin(angle)
    nz = math.cos(angle)

    return (
        dx * nx +
        dz * nz
    )

# ==========================================================
# SOCKET
# ==========================================================

sock = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)

print(
    f"Telemetry experiment -> UDP {CAPTURE_PORT}"
)

print(
    "Esperando Assetto Corsa..."
)

# ==========================================================
# LOOP
# ==========================================================

while True:

    try:

        # --------------------------------------------------
        # POSITION
        # --------------------------------------------------

        x = read_graphics(252)
        z = read_graphics(260)

        # --------------------------------------------------
        # SPEED
        # --------------------------------------------------

        speed_kmh = read_physics(116)

        speed = min(
            1.0,
            max(
                0.0,
                speed_kmh / 300.0
            )
        )

        # --------------------------------------------------
        # CONTROLS
        # --------------------------------------------------

        steer = read_physics(24)

        if STEER_SIGN_FLIP:
            steer = -steer

        throttle = read_physics(4)
        brake = read_physics(8)

        # --------------------------------------------------
        # PROGRESS
        # --------------------------------------------------

        progress = max(
            0.0,
            min(
                1.0,
                read_graphics(248)
            )
        )

        # --------------------------------------------------
        # HEADING
        # --------------------------------------------------

        if prev_x is not None:

            dx = x - prev_x
            dz = z - prev_z

            dist = math.sqrt(
                dx * dx +
                dz * dz
            )

            if dist > 0.5:

                vehicle_heading = math.atan2(
                    dz,
                    dx
                )

                last_valid_heading = (
                    vehicle_heading
                )

                heading_valid_count += 1

            else:

                vehicle_heading = (
                    last_valid_heading
                )

        else:

            vehicle_heading = (
                last_valid_heading
            )

        prev_x = x
        prev_z = z

        # --------------------------------------------------
        # TRACK
        # --------------------------------------------------

        center, idx = nearest_point(
            x,
            z
        )

        spline_heading = track_angle(
            idx
        )

        # --------------------------------------------------
        # OFFSET
        # --------------------------------------------------

        offset = signed_offset(
            x,
            z,
            center,
            spline_heading
        )

        # --------------------------------------------------
        # HEADING ERROR
        # --------------------------------------------------

        if (
            heading_valid_count
            <
            MIN_VALID_READINGS
        ):

            heading_error = 0.0

        else:

            heading_error = (
                vehicle_heading
                -
                spline_heading
            )

            while heading_error > math.pi:
                heading_error -= 2 * math.pi

            while heading_error < -math.pi:
                heading_error += 2 * math.pi

            heading_error /= math.pi

        # --------------------------------------------------
        # CURVE
        # --------------------------------------------------

        curve = curvature_ahead(
            idx
        )

        # --------------------------------------------------
        # MESSAGE
        #
        # x
        # z
        # speed
        # steer
        # throttle
        # brake
        # offset
        # heading
        # progress
        # curve
        # --------------------------------------------------

        msg = (
            f"{x},"
            f"{z},"
            f"{speed},"
            f"{steer},"
            f"{throttle},"
            f"{brake},"
            f"{offset},"
            f"{heading_error},"
            f"{progress},"
            f"{curve}"
        )

        sock.sendto(
            msg.encode(),
            (
                "127.0.0.1",
                CAPTURE_PORT
            )
        )

        print(
            f"x:{x:8.2f} "
            f"z:{z:8.2f} "
            f"speed:{speed:.3f} "
            f"steer:{steer:.3f} "
            f"thr:{throttle:.3f} "
            f"brk:{brake:.3f} "
            f"offset:{offset:.3f} "
            f"heading:{heading_error:.3f} "
            f"progress:{progress:.4f} "
            f"curve:{curve:.3f}"
        )

    except Exception as e:

        print(
            "ERROR:",
            e
        )

    time.sleep(0.02)