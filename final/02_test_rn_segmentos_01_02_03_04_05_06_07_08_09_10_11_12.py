import socket,json,numpy as np,torch
import torch.nn as nn

BASE=r"E:\monaco_rl\final"

MODEL1=BASE+r"\models\segment_01_checkpoints\rn_segment_01_epoch_005.pth"
STATS1=BASE+r"\models\rn_segment_01_normalization.json"

MODEL2=BASE+r"\models\segment_02_checkpoints\rn_segment_02_epoch_089.pth"
STATS2=BASE+r"\models\rn_segment_02_normalization.json"

# RN03 - MISMA ESTRUCTURA DE CARGA QUE RN01 Y RN02
MODEL3=BASE+r"\models\segment_03_checkpoints\rn_segment_03_epoch_059.pth"
STATS3=BASE+r"\models\rn_segment_03_normalization.json"

# RN04 - MISMA CARGA QUE RN01, RN02 Y RN03
MODEL4=BASE+r"\models\segment_04_checkpoints\rn_segment_04_epoch_008.pth"
STATS4=BASE+r"\models\rn_segment_04_normalization.json"
MODEL5=BASE+r"\models\segment_05_checkpoints\rn_segment_05_epoch_010.pth"
STATS5=BASE+r"\models\rn_segment_05_normalization.json"
# RN06 - misma carga que RN01-RN05
MODEL6=BASE+r"\models\segment_06_checkpoints\rn_segment_06_epoch_019.pth"
STATS6=BASE+r"\models\rn_segment_06_normalization.json"
# RN07
MODEL7=BASE+r"\models\segment_07_checkpoints\rn_segment_07_epoch_003.pth"
STATS7=BASE+r"\models\rn_segment_07_normalization.json"
# RN08 - modelo BEST generado por train_segment_08.py
MODEL8=BASE+r"\models\segment_08_checkpoints\rn_segment_08_epoch_110.pth"
STATS8=BASE+r"\models\rn_segment_08_normalization.json"

MODEL9=BASE+r"\models\segment_09_checkpoints\rn_segment_09_epoch_046.pth"
STATS9=BASE+r"\models\rn_segment_09_normalization.json"

MODEL10=BASE+r"\models\segment_10_checkpoints\rn_segment_10_epoch_044.pth"
STATS10=BASE+r"\models\rn_segment_10_normalization.json"

MODEL11=BASE+r"\models\segment_11_checkpoints\rn_segment_11_epoch_110.pth"
STATS11=BASE+r"\models\rn_segment_11_normalization.json"

MODEL12=BASE+r"\models\segment_12_checkpoints\rn_segment_12_epoch_065.pth"
STATS12=BASE+r"\models\rn_segment_12_normalization.json"

OBS_PORT=5010
CONTROL_PORT=5005
SERVER="127.0.0.1"

START1,END1=0.8248,0.8919
START2,END2=0.8919,0.0000
START3,END3=0.0000,0.1440
START4,END4=0.1440,0.2547
START5,END5=0.2547,0.3156
START6,END6=0.3156,0.3677
START7,END7=0.3677,0.3949
START8,END8=0.3949,0.4233
START9,END9=0.4233,0.5968
START10,END10=0.5968,0.6939
START11,END11=0.6939,0.7858
START12,END12=0.7858,0.8248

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

def load_model(model_path,stats_path):
    with open(stats_path,encoding="utf-8") as f:
        stats=json.load(f)
    mean=np.array(stats["mean"],dtype=np.float32)
    std=np.maximum(np.array(stats["std"],dtype=np.float32),1e-6)
    model=TurnNN()
    model.load_state_dict(torch.load(model_path,map_location="cpu"))
    model.eval()
    return model,mean,std

model1,mean1,std1=load_model(MODEL1,STATS1)
model2,mean2,std2=load_model(MODEL2,STATS2)
model3,mean3,std3=load_model(MODEL3,STATS3)
model4,mean4,std4=load_model(MODEL4,STATS4)
model5,mean5,std5=load_model(MODEL5,STATS5)
model6,mean6,std6=load_model(MODEL6,STATS6)
model7,mean7,std7=load_model(MODEL7,STATS7)
model8,mean8,std8=load_model(MODEL8,STATS8)
model9,mean9,std9=load_model(MODEL9,STATS9)
model10,mean10,std10=load_model(MODEL10,STATS10)
model11,mean11,std11=load_model(MODEL11,STATS11)
model12,mean12,std12=load_model(MODEL12,STATS12)

obs=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
obs.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
obs.bind(("0.0.0.0",OBS_PORT))
cmd=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)

def send(s,t,b):
    msg=f"{s:.6f},{t:.6f},{b:.6f}"
    cmd.sendto(msg.encode(),(SERVER,CONTROL_PORT))

def in_seg1(p):
    return START1 <= p <= END1

def in_seg2(p):
    # EXACTAMENTE LA LOGICA DEL TEST 01+02:
    # RN02 cubre 0.8919 -> 1.0 -> 0.0.
    return p >= START2 or p < END2

def in_seg3(p):
    return START3 <= p < END3

def in_seg4(p):
    return START4 <= p < END4

def in_seg5(p):
    return START5 <= p < END5

def in_seg6(p):
    return START6 <= p < END6

def in_seg7(p):
    return START7 <= p < END7

def in_seg8(p):
    return START8 <= p < END8

def in_seg9(p):
    return START9 <= p < END9

def in_seg10(p):
    return START10 <= p < END10

def in_seg11(p):
    return START11 <= p < END11

def in_seg12(p):
    return START12 <= p < END12

active=None
n=0

print("="*75)
print("TEST ACUMULADO RN SEGMENTO 01 + SEGMENTO 02 + SEGMENTO 03 + SEGMENTO 04 + SEGMENTO 05 + SEGMENTO 06 + SEGMENTO 07 + SEGMENTO 08 + SEGMENTO 09 + SEGMENTO 10 + SEGMENTO 11 + SEGMENTO 12")
print("="*75)
print("RN01:",MODEL1)
print("RN02:",MODEL2)
print("RN03:",MODEL3)
print("RN04:",MODEL4)
print("RN05:",MODEL5)
print("RN06:",MODEL6)
print("RN07:",MODEL7)
print("RN08:",MODEL8)
print("RN09:",MODEL9)
print("RN10:",MODEL10)
print("RN11:",MODEL11)
print("RN12:",MODEL12)
print()
print("RN01 : 0.8248 -> 0.8919")
print("RN02 : 0.8919 -> 1.0 -> 0.0")
print("RN03 : 0.0 -> 0.1440")
print("RN04 : 0.1440 -> 0.2547")
print("RN05 : 0.2547 -> 0.3156")
print("RN06 : 0.3156 -> 0.3677")
print("RN07 : 0.3677 -> 0.3949")
print("RN08 : 0.3949 -> 0.4233")
print("RN09 : 0.4233 -> 0.5968")
print("RN10 : 0.5968 -> 0.6939")
print("RN11 : 0.6939 -> 0.7858")
print("RN12 : 0.7858 -> 0.8248")
print("Fuera de los segmentos: CONTROL MANUAL")
print()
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

        if in_seg1(progress):
            segment=1
        elif in_seg2(progress):
            segment=2
        elif in_seg3(progress):
            segment=3
        elif in_seg4(progress):
            segment=4
        elif in_seg5(progress):
            segment=5
        elif in_seg6(progress):
            segment=6
        elif in_seg7(progress):
            segment=7
        elif in_seg8(progress):
            segment=8
        elif in_seg9(progress):
            segment=9
        elif in_seg10(progress):
            segment=10
        elif in_seg11(progress):
            segment=11
        elif in_seg12(progress):
            segment=12
        else:
            segment=None

        if segment!=active:
            if active is not None:
                send(0.0,0.0,0.0)
            active=segment

            if active==1:
                print(f"\n>>> RN01 ACTIVADA | progress={progress:.6f}")
            elif active==2:
                print(f"\n>>> RN02 ACTIVADA | progress={progress:.6f}")
            elif active==3:
                print(f"\n>>> RN03 ACTIVADA | progress={progress:.6f}")
            elif active==4:
                print(f"\n>>> RN04 ACTIVADA | progress={progress:.6f}")
            elif active==5:
                print(f"\n>>> RN05 ACTIVADA | progress={progress:.6f}")
            elif active==6:
                print(f"\n>>> RN06 ACTIVADA | progress={progress:.6f}")
            elif active==7:
                print(f"\n>>> RN07 ACTIVADA | progress={progress:.6f}")
            elif active==8:
                print(f"\n>>> RN08 ACTIVADA | progress={progress:.6f}")
            elif active==9:
                print(f"\n>>> RN09 ACTIVADA | progress={progress:.6f}")
            elif active==10:
                print(f"\n>>> RN10 ACTIVADA | progress={progress:.6f}")
            elif active==11:
                print(f"\n>>> RN11 ACTIVADA | progress={progress:.6f}")
            elif active==12:
                print(f"\n>>> RN12 ACTIVADA | progress={progress:.6f}")
            else:
                print(f"\n<<< RN DESACTIVADA | progress={progress:.6f} | CONTROL MANUAL")

        if active==1:
            model,mean,std,label=model1,mean1,std1,"RN01"
        elif active==2:
            model,mean,std,label=model2,mean2,std2,"RN02"
        elif active==3:
            model,mean,std,label=model3,mean3,std3,"RN03"
        elif active==4:
            model,mean,std,label=model4,mean4,std4,"RN04"
        elif active==5:
            model,mean,std,label=model5,mean5,std5,"RN05"
        elif active==6:
            model,mean,std,label=model6,mean6,std6,"RN06"
        elif active==7:
            model,mean,std,label=model7,mean7,std7,"RN07"
        elif active==8:
            model,mean,std,label=model8,mean8,std8,"RN08"
        elif active==9:
            model,mean,std,label=model9,mean9,std9,"RN09"
        elif active==10:
            model,mean,std,label=model10,mean10,std10,"RN10"
        elif active==11:
            model,mean,std,label=model11,mean11,std11,"RN11"
        elif active==12:
            model,mean,std,label=model12,mean12,std12,"RN12"
        else:
            send(0.0,0.0,0.0)
            continue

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
                f"{label} | progress={progress:.4f} | "
                f"speed={speed:.3f} | S={steer:.3f} | "
                f"T={throttle:.3f} | B={brake:.3f}"
            )

except KeyboardInterrupt:
    print("\nTEST DETENIDO.")
finally:
    send(0.0,0.0,0.0)
    obs.close()
    cmd.close()