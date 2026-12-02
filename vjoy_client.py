import socket
import pyvjoy

# ==============================
# CONFIGURACIÓN
# ==============================

j = pyvjoy.VJoyDevice(1)
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", 5005))

# ==============================
# FUNCIONES DE MAPEO
# ==============================

def axis01(v):  # throttle y brake: 0 a 1 -> 0 a 32767
    return int(v * 0x7FFF)  # 32767

def axis11(v):  # steering: -1 a 1 -> 0 a 32767
    return int((v + 1) * 0x3FFF)  # 16383

# ==============================
# INVERTIR STEERING (cambia si es necesario)
# ==============================
# ETAPA 11: revertido a True -- se confirmo que la direccion NO era el
# problema real (con False/False tambien hacia la dona hacia la
# derecha). El problema real es que el volante no aprendio nada util
# todavia -- ver el fix de balance de loss en pretrain_bc.py.
INVERT_STEERING = True

print("Waiting RL commands...")

# ==============================
# MAIN LOOP
# ==============================

while True:
    data, addr = sock.recvfrom(1024)
    print("RECIBIDO:", data, "desde", addr)

    try:
        steering, throttle, brake = map(float, data.decode().split(","))
    except:
        continue

    steering = max(-1.0, min(1.0, steering))
    throttle = max(0.0, min(1.0, throttle))
    brake = max(0.0, min(1.0, brake))

    # Invertir steering si es necesario
    if INVERT_STEERING:
        steering = -steering

    j.set_axis(pyvjoy.HID_USAGE_X, axis11(steering))
    j.set_axis(pyvjoy.HID_USAGE_Y, axis01(throttle))
    j.set_axis(pyvjoy.HID_USAGE_Z, axis01(brake))

    print(f"vJoy -> steer:{steering:.2f} throttle:{throttle:.2f} brake:{brake:.2f}")