import os
import sys
import traci
import numpy as np
import onnxruntime as ort
import pickle
from collections import deque
import time

# --- CONFIGURATION ---
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Version 2 uses its own weights folder
WEIGHTS_DIR = os.path.join(SCRIPT_DIR, "weights")

MODEL_FILES = {
    "onnx": os.path.join(WEIGHTS_DIR, "lstm_car_following_model.onnx"),
    "scaler_x": os.path.join(WEIGHTS_DIR, "scaler_X.pkl"),
    "scaler_y": os.path.join(WEIGHTS_DIR, "scaler_y.pkl")
}

def load_assets():
    """Load ONNX model and scalers."""
    print("Loading Version 2 Brain...")
    try:
        session = ort.InferenceSession(MODEL_FILES["onnx"])
        with open(MODEL_FILES["scaler_x"], 'rb') as f:
            sx = pickle.load(f)
        with open(MODEL_FILES["scaler_y"], 'rb') as f:
            sy = pickle.load(f)
        return session, sx, sy
    except Exception as e:
        print(f"Failed to load assets: {e}")
        sys.exit(1)

def draw_hud(veh_id, speed, headway, state):
    """Draw a professional HUD on the screen."""
    try:
        traci.gui.setSchema("View #0", "real world")
        msg = f"VEHICLE: {veh_id} | SPEED: {speed:.2f} m/s | DIST: {headway:.2f}m | STATUS: {state}"
        # Draw on screen (Layer 100)
        traci.gui.trackVehicle("View #0", veh_id)
    except:
        pass

def run_simulation_v2(model, sx, sy):
    """Run the professional Version 2 simulation."""
    sumo_cfg = os.path.join(SCRIPT_DIR, "simulation_v2.sumocfg")
    traci.start(["sumo-gui", "-c", sumo_cfg, "--start"])
    
    AI_ID = "ai_follower"
    history = deque(maxlen=50)
    future_accels = [] 
    step = 0
    
    # Smooth Camera State
    cam_pos = [0, 0]
    
    try:
        while traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            step += 1
            time.sleep(0.02) # Simulation speed
            
            if AI_ID in traci.vehicle.getIDList():
                # --- GLIDING CAMERA ---
                curr_pos = traci.vehicle.getPosition(AI_ID)
                cam_pos[0] = cam_pos[0] + (curr_pos[0] - cam_pos[0]) * 0.2
                cam_pos[1] = cam_pos[1] + (curr_pos[1] - cam_pos[1]) * 0.2
                traci.gui.setOffset("View #0", cam_pos[0], cam_pos[1])
                
                # --- DATA COLLECTION ---
                spd = traci.vehicle.getSpeed(AI_ID)
                acc = traci.vehicle.getAcceleration(AI_ID)
                pos = traci.vehicle.getPosition(AI_ID)[0]
                l = traci.vehicle.getLength(AI_ID)
                t = traci.simulation.getTime()
                jerk = (acc - history[-1][2])/0.1 if len(history)>0 else 0
                history.append([pos, spd, acc, jerk, l, t])
                
                # --- INFERENCE & HUD (Every 30 steps = 3 seconds) ---
                if len(history) == 50 and step % 30 == 0:
                    raw = np.array(list(history)).astype(np.float32)
                    scaled = sx.transform(raw).reshape(1, 50, 6)
                    inputs = {model.get_inputs()[0].name: scaled.astype(np.float32)}
                    pred_scaled = model.run(None, inputs)[0] 
                    future_preds = sy.inverse_transform(pred_scaled[0])
                    future_accels = future_preds[:, 2].tolist() # 10 predicted accelerations
                    
                    # Print Terminal Update every 3 seconds
                    leader_info = traci.vehicle.getLeader(AI_ID, 200)
                    gap = leader_info[1] if leader_info else 500.0
                    current_status = traci.vehicle.getParameter(AI_ID, 'label')
                    print(f"[HUD T={t:.1f}s] Spd: {spd:5.2f} m/s | Gap: {gap:6.2f}m | Status: {current_status}")

                # --- FAIL-SAFE CONTROL LOGIC ---
                leader_info = traci.vehicle.getLeader(AI_ID, 200)
                gap = leader_info[1] if leader_info else 999.0
                
                status = "FOLLOWING"
                final_accel = 0.0
                
                # --- SMOOTH OVERTAKING LOGIC ---
                # Check if we need to change lanes (if leader is slow and gap is low)
                lane_index = traci.vehicle.getLaneIndex(AI_ID)
                lane_count = traci.edge.getLaneNumber(traci.vehicle.getRoadID(AI_ID))
                
                if gap < 12.0 and spd < 15.0: # Too slow/close
                    # Try to change to a faster lane if possible
                    # Check left lane (if exists and clear)
                    if lane_index < lane_count - 1:
                        # Check if left lane is clear for at least 30m
                        if traci.vehicle.couldChangeLane(AI_ID, 1):
                            traci.vehicle.changeLaneRelative(AI_ID, 1, 10.0) # Smooth 10s transition
                            status = "OVERTAKING (LEFT)"
                    # Check right lane
                    elif lane_index > 0:
                        if traci.vehicle.couldChangeLane(AI_ID, -1):
                            traci.vehicle.changeLaneRelative(AI_ID, -1, 10.0)
                            status = "OVERTAKING (RIGHT)"

                if gap > 20.0:
                    # Clear road: Force acceleration to cruising speed
                    final_accel = 1.8 if spd < 18.0 else 0.5
                    status = "CRUISING (CLEAR)"
                elif future_accels:
                    # Close proximity: Use LSTM predicted sequence
                    final_accel = future_accels.pop(0)
                    status = "LSTM FOLLOWING"
                else:
                    final_accel = 0.0

                # Emergency standstill break
                if spd < 0.1 and gap > 5.0:
                    final_accel = 2.5
                    status = "STANDSTILL BREAK"

                # Apply Physics
                final_accel = np.clip(final_accel, -9.0, 3.5)
                new_spd = max(0, spd + (final_accel * 0.1))
                traci.vehicle.setSpeed(AI_ID, new_spd)
                
                # Update HUD Label
                label = f"{status} | {spd:.1f} m/s"
                traci.vehicle.setParameter(AI_ID, "label", label)

    except Exception as e:
        print(f"Simulation Error: {e}")
    finally:
        traci.close()

if __name__ == "__main__":
    brain, scaler_x, scaler_y = load_assets()
    run_simulation_v2(brain, scaler_x, scaler_y)
