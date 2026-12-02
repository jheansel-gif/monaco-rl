import socket,json,numpy as np,torch
import torch.nn as nn

BASE=r"E:\monaco_rl\final"
MODEL = r"E:\monaco_rl\final\models\segment_01_checkpoints\rn_segment_01_epoch_005.pth"
STATS=BASE+r"\models\rn_segment_01_normalization.json"
OBS_PORT=5010
CONTROL_PORT=5005
SERVER="127.0.0.1"
START,END=0.8248,0.8919

class TurnNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(
            nn.Linear(7,128),nn.ReLU(),
            nn.Linear(128,128),nn.ReLU(),
            nn.Linear(128,64),nn.ReLU(),
            nn.Linear(64,3)
        )
    def forward(self,x):
        y=self.net(x)
        return torch.cat([
            torch.tanh(y[:,0:1]),
            torch.sigmoid(y[:,1:2]),
            torch.sigmoid(y[:,2:3])
        ],1)

with open(STATS,encoding="utf-8") as f:
    stats=json.load(f)

mean=np.array(stats["mean"],dtype=np.float32)
std=np.maximum(np.array(stats["std"],dtype=np.float32),1e-6)

model=TurnNN()
model.load_state_dict(torch.load(MODEL,map_location="cpu"))
model.eval()

obs=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
obs.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
obs.bind(("0.0.0.0",OBS_PORT))

cmd=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)

def send(s,t,b):
    msg=f"{s:.6f},{t:.6f},{b:.6f}"
    cmd.sendto(msg.encode(),(SERVER,CONTROL_PORT))

active=False
n=0

print("="*70)
print("TEST RN SEGMENTO 01")
print("="*70)
print("MODELO:",MODEL)
print("NORMALIZACION:",STATS)
print(f"SEGMENTO: {START} -> {END}")
print("Esperando telemetria UDP 5010...")
print()

try:
    while True:
        data,_=obs.recvfrom(4096)

        try:
            v=list(map(float,data.decode().split(",")))
        except:
            continue

        if len(v)!=10:
            continue

        x,z,speed,real_steer,real_throttle,real_brake,offset,heading,progress,curve=v

        inside=(START <= progress <= END)

        if inside and not active:
            active=True
            print(f">>> RN01 ACTIVADA | progress={progress:.6f}")

        # MUY IMPORTANTE:
        # si progress salta de 0.8919 a 0.0,
        # la RN se apaga inmediatamente.
        if active and not inside:
            active=False
            send(0.0,0.0,0.0)
            print(f"<<< RN01 DESACTIVADA | progress={progress:.6f} | CONTROL MANUAL")
            continue

        if active:

            o=np.array([
                x,z,speed,offset,heading,progress,curve
            ],dtype=np.float32)

            o=(o-mean)/std

            with torch.no_grad():
                a=model(
                    torch.tensor(o,dtype=torch.float32).unsqueeze(0)
                ).numpy()[0]

            steer=float(np.clip(a[0],-1.0,1.0))
            throttle=float(np.clip(a[1],0.2,1.0))
            brake=float(np.clip(a[2],0.0,1.0))

            send(steer,throttle,brake)

            n+=1

            if n%10==0:
                print(
                    f"RN01 | progress={progress:.4f} | "
                    f"speed={speed:.3f} | "
                    f"S={steer:.3f} | "
                    f"T={throttle:.3f} | "
                    f"B={brake:.3f}"
                )

        else:
            send(0.0,0.0,0.0)

except KeyboardInterrupt:
    print("\nTEST DETENIDO.")

finally:
    send(0.0,0.0,0.0)
    obs.close()
    cmd.close()
