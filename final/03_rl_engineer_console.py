import json
from pathlib import Path
BASE=Path(r"E:\monaco_rl\final")
CONFIG=BASE/"rl_reward_config.json"
def load(): return json.loads(CONFIG.read_text(encoding="utf-8"))
def save(cfg): CONFIG.write_text(json.dumps(cfg,indent=2,ensure_ascii=False),encoding="utf-8")
def ask_float(label,current):
    v=input(f"{label} [{current}] (Enter conserva): ").strip(); return current if not v else float(v)
def show_zones(s):
    for i,z in enumerate(s.get("zones",[]),1): print(f"{i}. {z.get('from')} -> {z.get('to')} | {z.get('target_kmh','-')} km/h | dS/T/B=({z.get('max_delta_steer','-')},{z.get('max_delta_throttle','-')},{z.get('max_delta_brake','-')})")
while True:
    cfg=load(); print("\n"+"="*70); print("CONSOLA DEL INGENIERO - REWARD + SUBZONAS EN CALIENTE"); print("="*70); print("1. Ver segmento y subzonas\n2. Cambiar velocidad de una subzona\n3. Cambiar reward de velocidad de una subzona\n4. Cambiar limites RL\n5. Escribir instruccion del segmento\n6. Configurar frenado de una subzona\n7. Configurar DELTAS de una subzona\n8. Salir")
    op=input("> ").strip()
    if op=="8": break
    if op=="4":
        r=cfg["rl"]
        for key in ["max_delta_steer","max_delta_throttle","max_delta_brake","exploration_std"]:
            v=input(f"{key} [{r[key]}] (Enter conserva): ").strip()
            if v: r[key]=float(v)
        save(cfg); print("GUARDADO. El agente lo leerá sin detenerse."); continue
    seg=input("Segmento 1-12: ").strip()
    if seg not in cfg["segments"]: print("Segmento invalido"); continue
    s=cfg["segments"][seg]; print(json.dumps(s,indent=2,ensure_ascii=False)); show_zones(s)
    if op=="1": continue
    if op=="5": s["instruction"]=input("Nueva instruccion: ").strip(); save(cfg); print("GUARDADO."); continue
    zones=s.get("zones",[])
    if not zones: print("Este segmento no tiene subzonas."); continue
    try: idx=int(input(f"Subzona 1-{len(zones)}: "))-1; z=zones[idx]
    except Exception: print("Subzona invalida"); continue
    if op=="2":
        kmh=float(input(f"Nuevo target km/h [{z.get('target_kmh')}]: ")); z["target_kmh"]=kmh; z["speed_target"]=kmh/300.0
    elif op=="3": z["speed_reward"]=ask_float("speed_reward",z.get("speed_reward",0.0))
    elif op=="6":
        for k in ["target_tolerance","brake_reward","overspeed_penalty","throttle_overspeed_penalty","speed_improvement_reward","target_bonus","brake_when_slow_penalty"]: z[k]=ask_float(k,z.get(k,0.0))
    elif op=="7":
        z["max_delta_steer"]=ask_float("max_delta_steer",z.get("max_delta_steer",cfg["rl"]["max_delta_steer"]))
        z["max_delta_throttle"]=ask_float("max_delta_throttle",z.get("max_delta_throttle",cfg["rl"]["max_delta_throttle"]))
        z["max_delta_brake"]=ask_float("max_delta_brake",z.get("max_delta_brake",cfg["rl"]["max_delta_brake"]))
    else: print("Opcion invalida"); continue
    save(cfg); print("GUARDADO. El agente recargará las subzonas automaticamente.")
