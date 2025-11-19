import os
import json
import torch
import signal
import random
import clearml
import asyncio
import argparse
import traceback
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import deque

from px4_env import PX4Env
from waypoint_manager import WaypointManager
from utils import connect_to_px4_client, start_simulation, stop_simulation, initialize_agent

def parse_args():
    parser = argparse.ArgumentParser(description = "Train a drone navigation agent.")
    
    # --- Simulation Arguments ---
    parser.add_argument("--px4_dir", type = str, required = True,
                        help = "Path to the PX4-Autopilot directory.")
    
    parser.add_argument("--worlds", nargs = '+', required = True,
                        help = "List of Gazebo worlds to train on (e.g., 'baylands' 'empty').")
    
    parser.add_argument("--px4_target", type = str, required = True,
                        help = "The PX4 make target (e.g., 'px4_sitl gz_x500').")
    
    parser.add_argument("--headless", action = "store_true",
                        help = "Run Gazebo in headless mode.")
    
    parser.add_argument("--run_tag", type = str, default = "run", 
                        help = "A tag to identify this batch of runs.")
    
    parser.add_argument("--algo", type = str, default = "ddpg", choices = ["ddpg", "ppo", "sac"],
                        help = "Algorithm to use.")
    
    parser.add_argument("--control_mode", type = str, default = "velocity", 
                        choices = ["velocity", "body_rate"],
                        help = "Control mode: 'velocity' or 'body_rate'.")
    
    parser.add_argument("--use_rotation_matrix", action = "store_true",
                        help = "Use 3x3 Rotation Matrix (9 floats) instead of Quaternion.")
    
    # Training params
    parser.add_argument("--episodes", type = int, default = 2000, help = "Total number of episodes to train.")

    parser.add_argument("--actor_lr", type = float, default = 1e-4, help = "Actor learning rate.")

    parser.add_argument("--critic_lr", type = float, default = 1e-3, help = "Critic learning rate.")

    parser.add_argument("--batch_size", type = int, default = 128, help = "Batch size for training.")

    parser.add_argument("--buffer_size", type = int, default = 100000, help = "Replay buffer size (for off-policy).")
    
    # PPO specific
    parser.add_argument("--ppo_epochs", type = int, default = 10, help = "Number of epochs for PPO update.")

    parser.add_argument("--ppo_clip", type = float, default = 0.2, help = "PPO clip epsilon.")
    
    # Curriculum
    parser.add_argument("--curriculum_start", type = int, default = 200, help = "Episode to start random waypoints.")

    parser.add_argument("--waypoint_file", type = str, default = None,
                        help = "Optional: Path to a 'waypoints.npy' file to use for training.")
    
    # Env params
    parser.add_argument("--waypoint_bonus", type = float, default = 100.0)

    parser.add_argument("--crash_penalty", type = float, default = 100.0)

    parser.add_argument("--timeout_penalty", type = float, default = 10.0)

    parser.add_argument("--per_step_penalty", type = float, default = -1.0)

    parser.add_argument("--waypoint_threshold", type = float, default = 1.0)

    parser.add_argument("--max_steps_per_episode", type = int, default = 400,
                        help = "Max steps per episode (e.g., 400 steps @ 20Hz = 20s timeout)")

    # Spawning Arguments
    parser.add_argument("--model_name", type = str, default = "iris", 
                        help = "The model name in Gazebo (e.g., 'iris', 'x500').")
    
    parser.add_argument("--spawn_range_xy", type = float, default = 5.0,
                        help = "Radius for randomizing spawn position (meters).")
    
    parser.add_argument("--spawn_altitude", type = float, default = 0.5,
                        help = "Spawn altitude (meters, e.g., 0.5 to land upright).")

    # Logging & Saving
    parser.add_argument("--project_name", type = str, default = "PX4_Navigation", help = "ClearML project name.")

    parser.add_argument("--task_name", type = str, default = "Training_Run", help = "ClearML task name.")

    parser.add_argument("--save_interval", type = int, default = 100, help = "Save models every N episodes.")

    parser.add_argument("--visualize", action = "store_true",
                        help = "Spawn Gazebo markers for waypoints (slower). Default is False.")
    
    # --- NEW RECORDING ARGUMENTS ---
    parser.add_argument("--record", action = "store_true",
                        help = "Record Gazebo simulation logs for playback.")
    
    parser.add_argument("--record_interval", type = int, default = 50,
                        help = "Record an episode every N intervals.")
    
    parser.add_argument("--record_on_crash", action = "store_true",
                        help = "Force recording on episodes that end in a crash.")
    
    return parser.parse_args()

def get_column_names(control_mode, use_rotation_matrix):
    if control_mode == "velocity":
        act_cols = ["act_vx", "act_vy", "act_vz", "act_yaw_rate"]

    else: # body_rate
        act_cols = ["act_roll_rate", "act_pitch_rate", "act_yaw_rate", "act_thrust"]

    state_cols = ["rel_pos_n", "rel_pos_e", "rel_pos_d"]
    
    if use_rotation_matrix:
        state_cols += [f"rot_{i}{j}" for i in range(3) for j in range(3)]

    else:
        state_cols += ["quat_w", "quat_x", "quat_y", "quat_z"]
        
    state_cols += ["vel_n", "vel_e", "vel_d"]
    state_cols += ["ang_roll", "ang_pitch", "ang_yaw"]
    
    return act_cols, state_cols


async def run_one_episode(agent, args, wpm, waypoints_list, logger, episode_num = 0, save_dir = "."):
    env = None
    drone = None
    episode_history = []
    act_names, state_names = get_column_names(args.control_mode, args.use_rotation_matrix)

    try:
        print("Connecting to PX4...")
        drone = await connect_to_px4_client()
        
        env = PX4Env(
            drone,
            waypoints_list,
            waypoint_threshold = args.waypoint_threshold,
            waypoint_bonus = args.waypoint_bonus,
            crash_penalty = args.crash_penalty,
            timeout_penalty = args.timeout_penalty,
            per_step_penalty = args.per_step_penalty,
            model_name = args.model_name,
            spawn_range_xy = args.spawn_range_xy,
            spawn_altitude = args.spawn_altitude,
            max_steps = args.max_steps_per_episode,
            control_mode=args.control_mode,
            use_rotation_matrix=args.use_rotation_matrix
        )
        
        state, _ = await env.reset()
        episode_reward = 0
        actor_losses, critic_losses, alpha_losses = [], [], []
        terminated, truncated = False, False
        
        while not terminated and not truncated:
            if args.algo ==  "ppo":
                raw_action, log_prob, value = agent.get_action(state)

            else:
                raw_action = agent.get_action(state, exploration_noise = 0.1)
            
            action_low = env.action_space.low
            action_high = env.action_space.high
            scaled_action = action_low + (raw_action + 1.0) * 0.5 * (action_high - action_low)
            
            # print("Scaled Action:", scaled_action)

            next_state, reward, terminated, truncated, info = await env.step(scaled_action)

            step_log = {
                "step": env.current_step,
                "total_reward": reward,
            }
            
            step_log.update(info)
            step_log.update(dict(zip(act_names, scaled_action)))
            step_log.update(dict(zip(state_names, state)))

            episode_history.append(step_log)
            
            if args.algo ==  "ppo":
                agent.store(state, raw_action, reward, (terminated or truncated), log_prob, value)
            else:
                agent.remember(state, raw_action, reward, (terminated or truncated), next_state)
            
            if args.algo !=  "ppo":
                losses = agent.learn()

                if losses[0] is not None:
                    actor_losses.append(losses[0])
                    critic_losses.append(losses[1])

                    if args.algo ==  "sac":
                        alpha_losses.append(losses[2])
            
            state = next_state
            episode_reward +=  reward

        if args.algo ==  "ppo":
            with torch.no_grad():
                last_value = 0.0 if terminated else agent.critic(torch.tensor(state, dtype = torch.float32).unsqueeze(0).to(agent.device)).item()
            
            a_loss, c_loss = agent.learn(last_value, (terminated or truncated))

            if a_loss:
                actor_losses.append(a_loss)
                critic_losses.append(c_loss)
        
        csv_filename = f"episode_{episode_num}_log.csv"
        full_csv_path = os.path.join(save_dir, csv_filename)

        df = pd.DataFrame(episode_history)

        first_cols = ["step", "total_reward"]
        other_cols = [c for c in df.columns if c not in first_cols]
        df = df[first_cols + other_cols]

        df.to_csv(full_csv_path, index = False)
            
        logger.report_scalar("Training", "Episode Length", env.current_step, -1)
        logger.report_scalar("Training", "Waypoints Reached", env.current_waypoint_index, -1)

        if actor_losses:
            logger.report_scalar("Losses", "Actor Loss", np.mean(actor_losses), -1)
            logger.report_scalar("Losses", "Critic Loss", np.mean(critic_losses), -1)

            if args.algo ==  "sac":
                logger.report_scalar("Losses", "Alpha Loss", np.mean(alpha_losses), -1)
                logger.report_scalar("Parameters", "Alpha", agent.alpha, -1)
        
        is_crashed = terminated and (env.current_waypoint_index < len(waypoints_list))

        return episode_reward, env.current_step, is_crashed

    except Exception as e:
        print(f"\n--- Error during episode: {e} ---")
        traceback.print_exc()
        raise e
    
    finally:
        if env:
            await env.close()

def main():
    args = parse_args()
    
    base_dir = "training_runs"
    base_name = f"{args.run_tag}_{args.algo}"
    run_number = 1
    
    while os.path.exists(os.path.join(base_dir, f"{base_name}_{run_number}")):
        run_number +=  1
        
    final_run_name = f"{base_name}_{run_number}"
    save_dir = os.path.join(base_dir, final_run_name)
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_dir, exist_ok = True)
    
    args_dict = vars(args)
    args_json_path = os.path.join(save_dir, "args.json")
    with open(args_json_path, 'w') as f:
        json.dump(args_dict, f, indent = 4)
    
    print(f"--- Starting run: {final_run_name} ---")
    print(f"--- Saving models and logs to: {save_dir} ---")
    
    task = clearml.Task.init(
        project_name = args.project_name, 
        task_name = f"{args.task_name}_{final_run_name}"
    )
    
    logger = task.get_logger()
    task.connect(args_dict) 

    # --- Initialize WPM once, but don't use it yet ---
    wpm = WaypointManager(visualize = args.visualize)
    
    if args.use_rotation_matrix:
        state_dim = 18 # Pos(3) + Rot(9) + Vel(3) + AngVel(3)
    else:
        state_dim = 13 # Pos(3) + Quat(4) + Vel(3) + AngVel(3)
    action_dim = 4
    max_action = 1.0 
    agent = initialize_agent(args, state_dim, action_dim, max_action)
    
    print(f"Starting {args.algo.upper()} training for {args.episodes} episodes...")
    recent_rewards = deque(maxlen = 100)
    
    sim_proc = None
    try:
        for episode in tqdm(range(args.episodes)):
            sim_proc = None
            episode_did_crash = False

            try:
                current_world = random.choice(args.worlds)
                wpm.set_world_name(current_world)
                
                is_periodic_record = args.record and (episode % args.record_interval ==  0)
                
                sim_proc = start_simulation(
                    args, 
                    current_world, 
                    log_dir = save_dir, 
                    record_episode = is_periodic_record,
                    episode_num = episode
                )
                
                wpm.set_visualize(args.visualize)
                
                if episode >=  args.curriculum_start:
                    if episode ==  args.curriculum_start:
                        print("\n--- Switching to random walk curriculum ---")

                    current_waypoints = wpm.generate_random_walk_path(
                        num_waypoints = 6, max_step_dist = 10.0
                    )

                # elif args.waypoint_file:
                #     current_waypoints = wpm.spawn_from_file(args.waypoint_file)

                else:
                    current_waypoints = wpm.spawn_default_path()
                
                episode_reward, episode_length, episode_did_crash = asyncio.run(
                    run_one_episode(agent, args, wpm, current_waypoints, logger, episode, log_dir)
                )
                
                recent_rewards.append(episode_reward)
                logger.report_scalar("Rewards", "Episode Reward", episode_reward, episode)
                logger.report_scalar("Rewards", "Avg Reward (100eps)", np.mean(recent_rewards), episode)

            except Exception as e:
                print(f"Fatal error in episode {episode}: {e}")
                episode_did_crash = True
                
                if "Simulation failed to start" in str(e):
                    print("Stopping training due to simulation start failure.")
                    break 

                if "Failed to connect" in str(e):
                    print("Stopping training due to MAVSDK connection failure.")
                    break 
            
            finally:
                if sim_proc:
                    stop_simulation(sim_proc)
            
            # # --- 5. (Optional) Re-run and record if it crashed ---
            # if (args.record_on_crash and episode_did_crash and 
            #     not is_periodic_record):
                
            #     print(f"\n--- Episode {episode} crashed! Re-running to record log. ---")
            #     sim_proc = None
            #     try:
            #         # We must re-spawn the waypoints for the new sim
            #         wpm.set_visualize(args.visualize) # Use same viz setting
                    
            #         # Re-launch sim, FORCING recording
            #         sim_proc = start_simulation(
            #             args, 
            #             current_world, 
            #             log_dir = save_dir, 
            #             record_episode = True, # Force record
            #             episode_num = episode,
            #             log_suffix = "_CRASH"
            #         )
                    
            #         # Re-spawn the *same* waypoints
            #         if episode > =  args.curriculum_start:
            #             # This isn't perfect (it's a *new* random path)
            #             # but it's the best we can do without saving the path
            #             current_waypoints = wpm.generate_random_walk_path(
            #                 num_waypoints = 6, max_step_dist = 10.0
            #             )
            #         elif args.waypoint_file:
            #             current_waypoints = wpm.spawn_from_file(args.waypoint_file)
            #         else:
            #             current_waypoints = wpm.spawn_default_path()

            #         # Run episode again (deterministically)
            #         asyncio.run(
            #             run_one_episode(agent, args, wpm, current_waypoints, logger = None)
            #         )
            #     except Exception as e:
            #         print(f"Error during crash recording: {e}")
            #     finally:
            #         if sim_proc:
            #             stop_simulation(sim_proc)
            #     print("--- Crash recording complete. ---")

            if episode > 0 and episode % args.save_interval ==  0:
                print(f"\n--- Saving intermediate model at episode {episode} ---")
                agent.save_models(save_dir)
                
    except KeyboardInterrupt:
        print("\n--- Training interrupted by user ---")
    
    finally:
        print("\n--- CLEANUP IN PROGRESS: DO NOT INTERRUPT ---")
        original_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        
        if sim_proc:
            print("Stopping simulation process...")
            stop_simulation(sim_proc)

        else:
            print("No simulation process to stop.")
            
        print("\nSaving final models...")
        try:
            if 'agent' in locals():
                agent.save_models(save_dir)
                print(f"Final models saved to: {save_dir}")

            else:
                print("Agent was not initialized, models not saved.")

        except Exception as e:
            print(f"Could not save models: {e}")
            
        print("Training finished.")
        signal.signal(signal.SIGINT, original_sigint_handler)
        print("--- Cleanup complete. You can now press Ctrl-C to exit. ---")

if __name__ ==  "__main__":
    main()