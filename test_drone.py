import os
import sys
import json
import random
import asyncio
import argparse
import traceback
import numpy as np

from px4_env import PX4Env
from waypoint_manager import WaypointManager
from utils import connect_to_px4_client, start_simulation, stop_simulation, initialize_agent

def parse_args():
    parser = argparse.ArgumentParser(description = "Test a trained drone navigation agent.")
    
    parser.add_argument("--load_dir", type = str, required = True,
                        help = "Path to the directory containing saved models and 'args.json'.")
    
    parser.add_argument("--episodes", type = int, default = 10,
                        help = "Number of episodes to run for testing.")
    
    parser.add_argument("--waypoint_file", type = str, default = None,
                        help = "Optional: Path to a 'waypoints.npy' file to test a specific path.")
    
    return parser.parse_args()

def load_training_args(load_dir):
    args_json_path = os.path.join(load_dir, "args.json")

    if not os.path.exists(args_json_path):
        print(f"Error: 'args.json' not found in {load_dir}")
        sys.exit(1)
        
    with open(args_json_path, 'r') as f:
        train_args_dict = json.load(f)
    
    # Convert dict to Namespace for dot-notation access
    train_args = argparse.Namespace(**train_args_dict)
    return train_args

async def run_one_test_episode(agent, args, wpm, waypoints_list):
    drone = None
    env = None

    try:
        print("Connecting to PX4...")
        drone = await connect_to_px4_client()

        if drone is None:
            print("Failed to connect to PX4. Skipping episode.")
            return 0, 0, 0 # reward, length, waypoints
        
        env = PX4Env(
            drone,
            waypoints_list,
            waypoint_threshold = args.waypoint_threshold,
            waypoint_bonus = args.waypoint_bonus,
            crash_penalty = args.crash_penalty,
            timeout_penalty = args.timeout_penalty,
            model_name = args.model_name,
            spawn_range_xy = args.spawn_range_xy,
            spawn_altitude = args.spawn_altitude,
            max_steps = args.max_steps_per_episode,
            control_mode=args.control_mode,
            use_rotation_matrix=args.use_rotation_matrix
        )
        
        state, _ = await env.reset()
        episode_reward = 0
        terminated, truncated = False, False
        
        while not terminated and not truncated:
            raw_action = agent.get_deterministic_action(state)
            
            action_low = env.action_space.low
            action_high = env.action_space.high
            scaled_action = action_low + (raw_action + 1.0) * 0.5 * (action_high - action_low)
            
            next_state, reward, terminated, truncated, info = await env.step(scaled_action)
            
            state = next_state
            episode_reward +=  reward

        print(f"Episode finished. Reward: {episode_reward:.2f}, Length: {env.current_step}, Waypoints: {env.current_waypoint_index}")
        return episode_reward, env.current_step, env.current_waypoint_index

    except Exception as e:
        print(f"\n--- Error during episode: {e} ---")
        traceback.print_exc()
        return 0, 0, 0
    
    finally:
        if env:
            await env.close()

def main():
    test_args = parse_args()
    train_args = load_training_args(test_args.load_dir)
    
    print("--- Loaded Training Configuration ---")
    print(json.dumps(vars(train_args), indent = 2))
    print("-----------------------------------")
    
    wpm = WaypointManager(visualize = train_args.visualize)

    if train_args.use_rotation_matrix:
        state_dim = 18
    else:
        state_dim = 13
    action_dim = 4
    max_action = 1.0 
    agent = initialize_agent(train_args, state_dim, action_dim, max_action)
    
    agent.load_models(test_args.load_dir)
    print(f"\n--- Successfully loaded models from {test_args.load_dir} ---")
    
    all_rewards = []
    all_lengths = []
    all_wps_reached = []
    
    sim_proc = None
    try:
        for episode in range(test_args.episodes):
            print(f"\n--- Starting Test Episode {episode + 1}/{test_args.episodes} ---")
            sim_proc = None
            try:
                # Use the worlds list from the original training run
                current_world = random.choice(train_args.worlds)
                
                # --- START THE SIMULATION ---
                # Note: We don't record during testing by default
                sim_proc = start_simulation(
                    train_args, 
                    current_world,
                    log_dir = test_args.load_dir,
                    record_episode = False 
                )
                
                wpm.set_visualize(train_args.visualize)

                if test_args.waypoint_file:
                    waypoints_list = wpm.spawn_from_file(test_args.waypoint_file)
                    
                elif train_args.waypoint_file:
                    waypoints_list = wpm.spawn_from_file(train_args.waypoint_file)

                else:
                    waypoints_list = wpm.spawn_default_path()

                reward, length, wps = asyncio.run(
                    run_one_test_episode(agent, train_args, wpm, waypoints_list)
                )
                
                all_rewards.append(reward)
                all_lengths.append(length)
                all_wps_reached.append(wps)

            except Exception as e:
                print(f"Fatal error in test episode {episode}: {e}")

                if "Simulation failed to start" in str(e):
                    print("Stopping test run due to simulation start failure.")
                    break

                if "Failed to connect" in str(e):
                    print("Stopping test run due to MAVSDK connection failure.")
                    break
            
            finally:
                if sim_proc:
                    stop_simulation(sim_proc)
                
    except KeyboardInterrupt:
        print("\n--- Testing interrupted by user ---")
    
    finally:
        if sim_proc:
            stop_simulation(sim_proc)
        
        print("\n--- Test Run Summary ---")
        print(f"Total Episodes: {len(all_rewards)}")

        if all_rewards:
            print(f"Avg. Reward: {np.mean(all_rewards):.2f}")
            print(f"Avg. Length: {np.mean(all_lengths):.2f}")
            print(f"Avg. Waypoints Reached: {np.mean(all_wps_reached):.2f}")

        print("Testing finished.")

if __name__ ==  "__main__":
    main()