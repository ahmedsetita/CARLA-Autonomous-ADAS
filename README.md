# 🚗 CARLA 0.9.16 — Full A* Autonomous Navigation & ADAS Stack

[![CARLA 0.9.16](https://img.shields.io/badge/Simulator-CARLA_0.9.16-blue.svg)](https://carla.org/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![Navigation](https://img.shields.io/badge/Planning-A*_OpenDRIVE_%2B_FSM-00b4d8.svg)](#)
[![Control](https://img.shields.io/badge/Control-PID_%2B_Pure--Pursuit_%2B_Stanley-orange.svg)](#)
[![Safety](https://img.shields.io/badge/Safety-0_Collisions_%7C_0_Sidewalk_Invasions-success.svg)](#)

An end-to-end **Urban Autonomous Navigation & Advanced Driver-Assistance Systems (ADAS)** stack running live inside **CARLA 0.9.16 (`Town10HD_Opt`)** at **20 Hz deterministic synchronous lock**.

The ego **Tesla Model 3** plans an optimal **A\* global route** from Start to a 3D **Goal Destination Beacon**, navigates multi-lane downtown boulevards, signalized intersections, and 90-degree urban turns, fuses **RGB + 24-bit Metric Depth** sensors for **Adaptive Cruise Control (ACC)** and **Autonomous Emergency Braking (AEB)**, and arrives smoothly at the Goal with **0 collisions** and **0 sidewalk/curb invasions**.

![CARLA Autonomous Navigation & ADAS Live Demo](media/adas_demo.gif)

---

## ✨ Key Engineering Highlights

1. **A\* Global Route Planning & Curvature Speed Profiling (`src/navigator.py`)**:
   - Traces shortest-path urban routes over CARLA's OpenDRIVE topology graph using `GlobalRoutePlanner` (`1.0 m` discretization).
   - Tracks vehicle progress monotonically using a sliding arc-length window so crossing perpendicular lanes inside 4-way intersections never causes route snapping.
   - Previews upcoming road curvature $\kappa_{\max}$ over a $21\text{ m}$ forward window to decelerate smoothly *before* entering $90^\circ$ turns ($v_{\text{turn}} = \sqrt{a_{\text{lat,max}} / \kappa_{\max}}$), plus a smooth arrival deceleration profile to halt at the 3D Goal Beacon.

2. **Multi-Sensor RGB + 24-Bit Depth Fusion & 3D Camera Projection (`src/perception.py`, `src/carla_env.py`)**:
   - Decodes CARLA's raw 24-bit BGRA depth buffer into exact metric distances ($0\text{--}1000\text{ m}$).
   - Projects 3D actor bounding boxes and the 3D curved A\* driving corridor onto the front RGB camera using the exact $4 \times 4$ world-to-camera extrinsic matrix and pinhole intrinsics.
   - Fuses inner-40% ROI median depth with curved route-corridor filtering (`|route_lat_m| < 1.80 m`) so adjacent-lane traffic never triggers false phantom braking while true in-path obstacles are tracked with EMA-smoothed closing speed and **Time-To-Collision ($\text{TTC} = d / v_{\text{rel}}$)**.

3. **Hierarchical Navigation & ADAS Behavioral Planner (`src/planner.py`)**:
   - **`GOAL_REACHED`**: Smooth complete stop upon arriving at the destination tolerance zone.
   - **`AEB_EMERGENCY`**: Immediate full-brake override when $\text{TTC} \le 2.0\text{ s}$ or in-corridor clearance drops below safety threshold.
   - **`RED_LIGHT_STOP` & Queue Coordination**: Indexes exact OpenDRIVE traffic-light `get_stop_waypoints()` along the route and jointly evaluates red/yellow stop-line deceleration ($v = \sqrt{2 a d}$) with queued lead vehicles.
   - **`ACC_FOLLOWING`**: Dynamic velocity-dependent time-headway spacing ($d_{\text{safe}} = d_0 + t_{\text{hw}} \cdot v_{\text{ego}}$).
   - **`INTERSECTION_TURN` & `CRUISING`**: Automatic turn-by-turn speed regulation (`TURN LEFT`, `TURN RIGHT`, `CROSS JUNCTION`).

4. **Hybrid Pure-Pursuit + Front-Axle Stanley Motion Control (`src/controller.py`)**:
   - **Longitudinal PID**: Anti-windup clamping, low-pass derivative filtering, engine-coasting deadband, and standstill brake hold.
   - **Hybrid Lateral Control**: Blends speed-adaptive Pure-Pursuit lookahead curvature anticipation ($\delta_{\text{pp}} = \arctan(2 L \sin\alpha / L_d)$) with Front-Axle Stanley cross-track damping ($\delta_{\text{st}} = -\theta_e + \arctan(-k_{\text{cte}} e_{\text{cte,front}} / (v + k_{\text{soft}}))$), normalized by the physical $70^\circ$ maximum front-wheel lock of CARLA's Tesla Model 3.

5. **Hardware Safety Verification & Studio Telemetry HUD (`src/hud_visualizer.py`)**:
   - Live **3D Exterior Chase Camera PiP**, **2D A\* Global Route Mini-Map (`S -> G`)**, **24-bit Thermal Depth PiP**, **50m BEV Tactical Radar**, rotating steering wheel, and real-time hardware collision + 4-corner OpenDRIVE sidewalk clearance counters (`COLLISIONS: 0 | SIDEWALK: 0`).

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    subgraph CARLA["CARLA 0.9.16 (Town10HD @ 20 Hz Sync)"]
        MAP["OpenDRIVE Road Graph\n& Traffic Lights"]
        RGB["Front RGB + Chase Cam"]
        DEPTH["24-Bit Metric Depth Cam"]
        SAFE["Collision Sensor +\n4-Corner Sidewalk Check"]
    end

    subgraph NAV["Global & Local Navigator (src/navigator.py)"]
        ASTAR["A* GlobalRoutePlanner\n(1.0m Waypoints)"]
        CURV["21m Curvature Preview &\nMonotonic Arc Tracker"]
    end

    subgraph PERC["Perception Fusion (src/perception.py)"]
        PROJ["4x4 Camera Extrinsic\n3D Corridor & BBox Projection"]
        DF["ROI Median Depth +\nRoute-Tube TTC Estimator"]
    end

    subgraph PLAN["FSM Planner (src/planner.py)"]
        FSM["GOAL | AEB | RED LIGHT |\nACC | TURN | CRUISE"]
    end

    subgraph CTRL["Motion Control (src/controller.py)"]
        PID["Longitudinal PID\n(Throttle / Brake)"]
        LAT["Hybrid Pure-Pursuit +\nFront-Axle Stanley"]
    end

    MAP --> ASTAR --> CURV
    RGB & DEPTH --> PROJ --> DF
    CURV --> DF & FSM & LAT
    DF --> FSM --> PID
    SAFE --> FSM
    PID & LAT --> CARLA
```

---

## 📊 Closed-Loop 3D CARLA Telemetry & Tracking Performance

![Telemetry Analysis](media/telemetry_analysis.png)

| Engineering Metric | Verified 3D CARLA 0.9.16 Performance (`Town10HD_Opt`) |
| :--- | :--- |
| **Synchronous Control Rate** | `20 Hz` ($\Delta t = 0.05\text{ s}$ deterministic lock) |
| **Default A\* Urban Route** | `211.5 m` (`Spawn 34 -> Goal 60`, $2 \times 90^\circ$ turns + $2$ signalized junctions) |
| **Straightaway Lateral `|CTE|`** | `0.00 m – 0.04 m` (Sub-5 cm lane centering) |
| **90° Intersection Turn `|CTE|`** | `0.02 m – 0.15 m` (Zero corner cutting, zero wide overshoot) |
| **Hardware Collisions** | **`0`** (`sensor.other.collision`) |
| **4-Corner Sidewalk Invasions** | **`0`** (Verified across all 4 vehicle corners at 20 Hz) |

---

## 🚀 One-Command Live Launch (Screen Recording Ready)

### 1. Launch Live 3D CARLA Window + Live Autonomous Navigation HUD
```bash
cd /home/ahmed/.gemini/antigravity/scratch/carla_autonomous_adas
./run_live_navigation.sh
```
This script automatically starts `CARLA_0.9.16` (if not already running), opens both the **3D CARLA Chase Spectator Window** and the **Live Autonomous Navigation HUD Window**, drives from Start to the 3D Goal Beacon, and saves `media/adas_demo.mp4` (H.264), `media/adas_demo.gif`, `media/hud_showcase_frame.png`, and `media/telemetry_analysis.png`.

### 2. Try Other Built-in Downtown `Town10HD` Route Presets or Custom Spawns
```bash
# Double 90-degree Left-Turn Urban Avenue (203m):
./run_live_navigation.sh --preset downtown_double_left

# Harbor Corridor Route (200m):
./run_live_navigation.sh --preset harbor_avenue_left

# Any custom Start -> Goal spawn indices (0..154):
./run_live_navigation.sh --start-idx 84 --goal-idx 70
```

### 3. Run Automated Unit Test Suite
```bash
/usr/bin/python3 -m unittest discover -s tests -v
```

---

## 📂 Repository Structure

```text
carla_autonomous_adas/
├── config/
│   └── adas_config.yaml          # Route presets, PID, Pure-Pursuit/Stanley, ACC & AEB parameters
├── media/
│   ├── adas_demo.mp4             # 720p HD H.264 video recorded from live 3D CARLA 0.9.16
│   ├── adas_demo.gif             # Animated preview for GitHub README
│   ├── hud_showcase_frame.png    # High-res 3D HUD snapshot
│   └── telemetry_analysis.png    # 4-panel closed-loop control & route progress plots
├── src/
│   ├── navigator.py              # A* GlobalRoutePlanner, curvature speed profiler & lookahead
│   ├── carla_env.py              # Live CARLA 0.9.16 environment, 3D debug beacons & safety sensors
│   ├── perception.py             # 24-bit Depth decoding, ROI fusion, route-tube filtering & TTC
│   ├── planner.py                # Hierarchical Navigation + ADAS FSM Planner
│   ├── controller.py             # Longitudinal PID + Hybrid Pure-Pursuit / Front-Axle Stanley
│   └── hud_visualizer.py         # Live HUD with 3D Chase Cam PiP, A* Mini-Map, Depth & BEV Radar
├── tests/
│   └── test_adas_pipeline.py     # Unit tests for Perception, A* Navigator, Planner & Control
├── main.py                       # Unified CLI entrypoint + H.264 LinkedIn video exporter
├── run_live_navigation.sh        # One-click live CARLA + HUD launcher
└── requirements.txt              # Python package dependencies
```
