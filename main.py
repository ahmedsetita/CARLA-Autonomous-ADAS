#!/usr/bin/env python3
"""
CARLA 0.9.16 Full Autonomous Navigation (A*) & ADAS Pipeline - Main Entrypoint.

Supports two execution modes:
  1. Live CARLA 3D Autonomous Navigation Mode (DEFAULT):
       /usr/bin/python3 main.py --mode carla --display
  2. Offline Headless Closed-Loop Scenario Mode (for CI / no-GPU verification):
       /usr/bin/python3 main.py --mode sim --duration 20

Automatically drives from Start to the 3D Goal Beacon along an A* OpenDRIVE route
with zero collisions and zero sidewalk invasions, and exports:
  - media/adas_demo.mp4          (Full 720p HD H.264/MP4 video ready for LinkedIn)
  - media/adas_demo.gif          (Animated GIF embedded in GitHub README)
  - media/hud_showcase_frame.png (High-resolution snapshot of the 3D HUD)
  - media/telemetry_analysis.png (4-panel engineering telemetry & route tracking plots)
"""

import argparse
import os
import subprocess
from typing import Dict, List
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import yaml

from src.carla_env import CarlaClosedLoopScenarioSim, CarlaLiveEnvironment, ROUTE_PRESETS_TOWN10
from src.controller import VehicleMotionController
from src.hud_visualizer import ADASHUDVisualizer
from src.perception import PerceptionPipeline
from src.planner import ADASBehavioralPlanner


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def transcode_h264_for_linkedin(raw_mp4_path: str) -> None:
    """Re-encode OpenCV mp4v output to browser/LinkedIn-compatible H.264 (yuv420p) if ffmpeg exists."""
    tmp_out = raw_mp4_path + ".h264.mp4"
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                raw_mp4_path,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                tmp_out,
            ],
            check=False,
        )
        if res.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 10000:
            os.replace(tmp_out, raw_mp4_path)
    except FileNotFoundError:
        pass
    finally:
        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except OSError:
                pass


def export_telemetry_plots(history: List[Dict], output_path: str) -> None:
    """Generate a 4-panel dark-themed engineering performance plot."""
    if not history:
        return

    plt.style.use("dark_background")
    fig, axes = plt.subplots(4, 1, figsize=(12, 10.5), sharex=True)
    fig.patch.set_facecolor("#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.grid(True, linestyle="--", alpha=0.28, color="#8b949e")

    t = np.array([h["time"] for h in history])
    ego_v = np.array([h["ego_speed_kmh"] for h in history])
    tgt_v = np.array([h["target_speed_kmh"] for h in history])
    lead_d = np.array([h["lead_dist_m"] for h in history])
    safe_d = np.array([h["safe_dist_m"] for h in history])
    rem_goal = np.array([h["remaining_goal_m"] for h in history])
    throttle = np.array([h["throttle"] * 100.0 for h in history])
    brake = np.array([h["brake"] * 100.0 for h in history])
    cte = np.array([h["cte_m"] for h in history])
    wheel_deg = np.array([h["wheel_deg"] for h in history])

    # 1. Speed Tracking (PID + Curvature/ADAS Planner Reference)
    axes[0].plot(t, tgt_v, "--", color="#58a6ff", linewidth=1.8, label="Planner Target Speed (km/h)")
    axes[0].plot(t, ego_v, "-", color="#3fb950", linewidth=2.3, label="Tesla Model 3 Actual Speed (km/h)")
    axes[0].set_ylabel("Speed (km/h)", fontsize=10, fontweight="bold")
    axes[0].set_title(
        "CARLA 0.9.16 Full A* Autonomous Navigation & ADAS — Closed-Loop Telemetry",
        fontsize=13,
        fontweight="bold",
        color="#f0f6fc",
        pad=12,
    )
    axes[0].legend(loc="upper right", framealpha=0.85)

    # 2. A* Route Distance to Goal & Lead Obstacle Distance
    ax2_twin = axes[1].twinx()
    l1 = axes[1].plot(t, rem_goal, "-", color="#58a6ff", linewidth=2.2, label="Remaining Route to Goal (m)")
    l2 = ax2_twin.plot(t, lead_d, "-", color="#f2cc60", linewidth=1.8, label="Lead Vehicle Depth (m)")
    l3 = ax2_twin.plot(t, safe_d, ":", color="#f85149", linewidth=1.5, label="Dynamic Safe Gap (m)")
    axes[1].set_ylabel("Goal Dist (m)", fontsize=10, fontweight="bold", color="#58a6ff")
    ax2_twin.set_ylabel("Obstacle (m)", fontsize=10, fontweight="bold", color="#f2cc60")
    ax2_twin.set_ylim(0, 65)
    lines2 = l1 + l2 + l3
    axes[1].legend(lines2, [l.get_label() for l in lines2], loc="upper right", framealpha=0.85)

    # 3. Longitudinal Actuation (Throttle vs Brake)
    axes[2].fill_between(t, 0, throttle, color="#3fb950", alpha=0.45, label="Throttle Command (%)")
    axes[2].fill_between(t, 0, brake, color="#f85149", alpha=0.55, label="Brake Command (%)")
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("Actuation (%)", fontsize=10, fontweight="bold")
    axes[2].legend(loc="upper right", framealpha=0.85)

    # 4. Lateral Path Tracking (Cross-Track Error & Front Wheel Angle)
    ax4_twin = axes[3].twinx()
    p1 = axes[3].plot(t, cte, "-", color="#a371f7", linewidth=2.1, label="Center Cross-Track Error CTE (m)")
    p2 = ax4_twin.plot(t, wheel_deg, "--", color="#79c0ff", linewidth=1.6, label="Front Wheel Angle (deg)")
    axes[3].axhline(0.0, color="#8b949e", linestyle=":", linewidth=1.0)
    axes[3].set_ylabel("CTE (m)", fontsize=10, fontweight="bold", color="#a371f7")
    ax4_twin.set_ylabel("Wheel (deg)", fontsize=10, fontweight="bold", color="#79c0ff")
    axes[3].set_xlabel("Simulation Time (seconds)", fontsize=11, fontweight="bold")
    lines4 = p1 + p2
    axes[3].legend(lines4, [l.get_label() for l in lines4], loc="upper right", framealpha=0.85)

    plt.tight_layout()
    plt.savefig(output_path, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def run_pipeline(args: argparse.Namespace) -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cfg_path = os.path.join(base_dir, args.config)
    config = load_config(cfg_path)

    media_dir = os.path.join(base_dir, "media")
    os.makedirs(media_dir, exist_ok=True)

    s_cfg = config.get("sensors", {})
    width = int(s_cfg.get("camera_width", 1280))
    height = int(s_cfg.get("camera_height", 720))
    fov = float(s_cfg.get("camera_fov", 90.0))
    dt = float(config.get("carla", {}).get("fixed_delta_seconds", 0.05))
    fps = 1.0 / dt

    perception_pipe = PerceptionPipeline(img_width=width, img_height=height, fov_deg=fov)
    planner = ADASBehavioralPlanner(config)
    controller = VehicleMotionController(config)
    hud = ADASHUDVisualizer(width=width, height=height)

    if args.mode == "carla":
        print("🚗 Connecting to live CARLA 0.9.16 Server on 127.0.0.1:2000...")
        env = CarlaLiveEnvironment(
            config,
            start_idx=args.start_idx,
            goal_idx=args.goal_idx,
            route_preset=args.preset,
        )
        print(f"🗺️  Active A* Route : {env.route_description}")
        print(
            f"📍 Spawn {env.start_spawn_idx} -> Goal {env.goal_spawn_idx} "
            f"({env.navigator.total_dist_m:.1f}m, {len(env.navigator.nodes)} waypoints, "
            f"{len(env._route_stop_lines)} signalized intersections)"
        )
        total_steps = args.max_steps
    else:
        print(f"⚡ Running Offline Closed-Loop ADAS Simulation ({args.duration:.1f}s @ {fps:.0f} Hz)...")
        env = CarlaClosedLoopScenarioSim(config, duration_s=args.duration)
        total_steps = int(args.duration / dt)

    mp4_path = os.path.join(media_dir, "adas_demo.mp4")
    gif_path = os.path.join(media_dir, "adas_demo.gif")
    showcase_png = os.path.join(media_dir, "hud_showcase_frame.png")
    plots_png = os.path.join(media_dir, "telemetry_analysis.png")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_writer = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))

    if args.display:
        win_name = "CARLA 0.9.16 - Autonomous A* Navigation & ADAS HUD"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, width, height)

    gif_frames: List[Image.Image] = []
    telemetry_history: List[Dict] = []
    control_cmd = None
    goal_hold_ticks = 0
    showcase_saved = False

    try:
        for step_i in range(total_steps):
            sensor_data = env.step(control_cmd)
            nav_status = sensor_data.get("nav_status")

            perception_out = perception_pipe.process_frame(
                timestamp=sensor_data["timestamp"],
                rgb_img=sensor_data["rgb_bgr"],
                depth_m=sensor_data["depth_m"],
                raw_detections=sensor_data["detections"],
                traffic_light_state=sensor_data["traffic_light_state"],
                traffic_light_dist_m=sensor_data["traffic_light_dist_m"],
                gt_cte_m=sensor_data["center_cte_m"],
                gt_heading_rad=sensor_data["gt_heading_rad"],
                curve_offset_px=sensor_data["curve_offset_px"],
                projected_corridor=sensor_data.get("projected_corridor"),
                curvature_radius_m=(
                    nav_status.curvature_radius_m if nav_status is not None else None
                ),
            )

            decision = planner.plan(
                perception=perception_out,
                ego_speed_kmh=sensor_data["ego_speed_kmh"],
                nav_status=nav_status,
            )

            control_cmd = controller.compute_control(
                target_speed_kmh=decision.target_speed_kmh,
                current_speed_kmh=sensor_data["ego_speed_kmh"],
                cross_track_error_m=sensor_data["gt_cte_m"],
                heading_error_rad=sensor_data["gt_heading_rad"],
                dt=dt,
                emergency_brake=decision.emergency_brake,
                lookahead_alpha_rad=(
                    nav_status.lookahead_alpha_rad if nav_status is not None else None
                ),
                lookahead_dist_m=(
                    nav_status.lookahead_dist_m if nav_status is not None else 4.5
                ),
            )

            hud_frame = hud.render(
                rgb_frame=sensor_data["rgb_bgr"],
                perception=perception_out,
                decision=decision,
                control=control_cmd,
                ego_speed_kmh=sensor_data["ego_speed_kmh"],
                fps=fps,
                nav_status=nav_status,
                chase_bgr=sensor_data.get("chase_bgr"),
                goal_screen_pt=sensor_data.get("goal_screen_pt"),
                collision_count=sensor_data.get("collision_count", 0),
                sidewalk_count=sensor_data.get("sidewalk_invasion_count", 0),
            )

            video_writer.write(hud_frame)

            # Capture showcase frame during dynamic ACC / Intersection interaction
            if not showcase_saved and (
                decision.state in ("INTERSECTION_TURN", "ACC_FOLLOWING") and step_i > 70
            ):
                cv2.imwrite(showcase_png, hud_frame)
                showcase_saved = True
            elif step_i == 120 and not showcase_saved:
                cv2.imwrite(showcase_png, hud_frame)
                showcase_saved = True

            if step_i % 5 == 0 and len(gif_frames) < 160:
                rgb_small = cv2.cvtColor(cv2.resize(hud_frame, (720, 405)), cv2.COLOR_BGR2RGB)
                gif_frames.append(Image.fromarray(rgb_small))

            lead_dist = (
                perception_out.lead_vehicle.distance_m
                if perception_out.lead_vehicle is not None
                else 60.0
            )
            telemetry_history.append(
                {
                    "time": sensor_data["timestamp"],
                    "state": decision.state,
                    "ego_speed_kmh": sensor_data["ego_speed_kmh"],
                    "target_speed_kmh": decision.target_speed_kmh,
                    "lead_dist_m": lead_dist,
                    "safe_dist_m": decision.desired_safe_dist_m,
                    "remaining_goal_m": (
                        nav_status.remaining_dist_m if nav_status is not None else 0.0
                    ),
                    "throttle": control_cmd.throttle,
                    "brake": control_cmd.brake,
                    "cte_m": sensor_data["center_cte_m"],
                    "wheel_deg": control_cmd.wheel_angle_deg,
                    "collisions": sensor_data.get("collision_count", 0),
                    "sidewalks": sensor_data.get("sidewalk_invasion_count", 0),
                }
            )

            if args.mode == "carla" and step_i % 40 == 0 and nav_status is not None:
                print(
                    f"  [t={sensor_data['timestamp']:5.1f}s] "
                    f"State={decision.state:<17} | "
                    f"Speed={sensor_data['ego_speed_kmh']:4.1f}/{decision.target_speed_kmh:4.1f} km/h | "
                    f"CTE={sensor_data['center_cte_m']:+5.2f}m | "
                    f"Progress={nav_status.progress_pct:5.1f}% ({nav_status.remaining_dist_m:5.1f}m left) | "
                    f"Col={sensor_data['collision_count']} Curb={sensor_data['sidewalk_invasion_count']}"
                )

            if args.display:
                cv2.imshow(win_name, hud_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("⏹️  Stopped early by user ('q').")
                    break

            # Hold for 2.0 seconds after full stop at Goal Beacon, then finish cleanly!
            if decision.state == "GOAL_REACHED" and sensor_data["ego_speed_kmh"] < 0.6:
                goal_hold_ticks += 1
                if goal_hold_ticks >= int(2.0 / dt):
                    print("🏁 Destination Goal Reached and vehicle brought to a complete safe stop!")
                    break

    except KeyboardInterrupt:
        print("\n⏹️  Interrupted by Ctrl+C — saving H.264 video & telemetry plots cleanly...")
    finally:
        video_writer.release()
        env.close()
        if args.display:
            cv2.destroyAllWindows()

    transcode_h264_for_linkedin(mp4_path)

    if gif_frames:
        gif_frames[0].save(
            gif_path,
            save_all=True,
            append_images=gif_frames[1:],
            duration=110,
            loop=0,
            optimize=True,
        )

    export_telemetry_plots(telemetry_history, plots_png)

    if telemetry_history:
        max_cte = float(np.max(np.abs([h["cte_m"] for h in telemetry_history])))
        mean_cte = float(np.mean(np.abs([h["cte_m"] for h in telemetry_history])))
        final_col = telemetry_history[-1]["collisions"]
        final_sw = telemetry_history[-1]["sidewalks"]
        print("\n============================================================")
        print("✅ AUTONOMOUS NAVIGATION & ADAS SUMMARY")
        print(f"   Duration           : {telemetry_history[-1]['time']:.1f} s ({len(telemetry_history)} frames @ 20 Hz)")
        print(f"   Final State        : {telemetry_history[-1]['state']}")
        print(f"   Mean |CTE|         : {mean_cte:.3f} m  (Max |CTE|: {max_cte:.3f} m)")
        print(f"   Collisions         : {final_col}")
        print(f"   Sidewalk Invasions : {final_sw}")
        print("============================================================")

    print(f"🎬 LinkedIn H.264 MP4 : {mp4_path}")
    print(f"🖼️  GitHub README GIF  : {gif_path}")
    print(f"📸 HUD Snapshot PNG   : {showcase_png}")
    print(f"📊 Telemetry Plot PNG : {plots_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CARLA 0.9.16 Full A* Autonomous Navigation & ADAS Stack")
    parser.add_argument(
        "--mode",
        choices=["carla", "sim"],
        default="carla",
        help="'carla' (default) runs live 3D CARLA navigation; 'sim' runs headless offline test.",
    )
    parser.add_argument(
        "--config",
        default="config/adas_config.yaml",
        help="Path to ADAS & Navigation YAML configuration file.",
    )
    parser.add_argument(
        "--preset",
        choices=list(ROUTE_PRESETS_TOWN10.keys()),
        default=None,
        help="Named A* urban route preset in Town10HD_Opt.",
    )
    parser.add_argument("--start-idx", type=int, default=None, help="Override start spawn point index.")
    parser.add_argument("--goal-idx", type=int, default=None, help="Override goal spawn point index.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1800,
        help="Maximum synchronous ticks (90s @ 20 Hz) before timeout; exits automatically upon reaching Goal.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=20.0,
        help="Simulation duration in seconds (for --mode sim).",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Open live OpenCV Autonomous Navigation HUD window during execution.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())
