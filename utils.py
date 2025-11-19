import os
import sys
import signal
import time
import asyncio
import subprocess
from mavsdk import System
from mavsdk.offboard import PositionNedYaw

from ppo import PPOAgent
from sac import SACAgent
from ddpg import DDPGAgent

async def connect_to_px4_client(retries=5, delay=5):
    drone = System()
    system_address = "udpin://0.0.0.0:14540"
    print(f"Attempting to connect to drone ({system_address})...")
    
    for i in range(retries):
        try:
            await drone.connect(system_address=system_address)
            
            print("Waiting for connection...")
            await asyncio.wait_for(drone.core.connection_state().__aiter__().__anext__(), timeout=delay)
            async for state in drone.core.connection_state():
                if state.is_connected:
                    print("-- Connected to Drone")
                    break
            
            print("Waiting for health...")
            await asyncio.wait_for(drone.telemetry.health().__aiter__().__anext__(), timeout=delay)
            async for health in drone.telemetry.health():
                if health.is_global_position_ok and health.is_home_position_ok:
                    print("-- Global position estimate OK")
                    break
            
            await drone.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, 0.0, 0.0))
            return drone 
            
        except Exception as e:
            print(f"Connection attempt {i+1}/{retries} failed: {e}")
            await asyncio.sleep(delay)
            
    print(f"Failed to connect to drone after {retries} attempts.")
    raise ConnectionError("Failed to connect to MAVSDK after all retries.")


def start_simulation(args, world_name, log_dir = None, 
                     record_episode = False, episode_num = 0, 
                     log_suffix = ""):
    px4_dir = os.path.expanduser(args.px4_dir)
    if not os.path.isdir(px4_dir):
        print(f"Error: PX4 directory not found at: {px4_dir}")
        sys.exit(1)

    env = os.environ.copy()
    env['PX4_GZ_WORLD'] = world_name
    if args.headless:
        env['HEADLESS'] = '1'

    # --- UPDATED: RECORDING LOGIC ---
    # if record_episode and log_dir:
    #     env['GZ_LOG_RECORD'] = '1'
        
    #     log_record_dir = os.path.join(log_dir, "logs")
    #     os.makedirs(log_record_dir, exist_ok=True)
        
    #     # Use episode number for a clean, unique name
    #     log_name = f"ep_{episode_num:04d}_{world_name}{log_suffix}"
    #     log_file_path = os.path.join(log_record_dir, log_name)
        
    #     env['GZ_LOG_RECORD_PATH'] = log_file_path
        
    #     print(f"\n--- RECORDING ENABLED ---")
    #     print(f"  Saving log to directory: {log_file_path}")
    # --- END UPDATED LOGIC ---

    command = ['make'] + args.px4_target.split()

    print(f"\n--- LAUNCHING SIMULATION ---")
    print(f"  CWD: {px4_dir}")
    print(f"  CMD: {' '.join(command)}")
    print(f"  ENV: HEADLESS={env.get('HEADLESS', '0')}, PX4_GZ_WORLD={env.get('PX4_GGZ_WORLD', 'N/A')}")
    print(f"  ENV: GZ_LOG_RECORD={env.get('GZ_LOG_RECORD', '0')}")
    
    proc = subprocess.Popen(command, cwd=px4_dir, env=env,
                            preexec_fn=os.setsid)
    
    print("Waiting 5s for fast-fail check...")
    time.sleep(5)
    
    return_code = proc.poll()

    if return_code is not None:
        print("\n" + "="*50)
        print(f"  ERROR: Simulation 'make' command failed early with code {return_code}.")
        print("  Try running 'pkill px4' and 'pkill gzserver' and then run again.")
        print("="*50 + "\n")
        raise RuntimeError("Simulation failed to start. Check logs.")
    
    else:
        print("Simulation process is running. Waiting 15s more for boot...")
        time.sleep(15) 
        print("Simulation boot complete.")
        return proc

def stop_simulation(proc):
    if proc is None:
        return
        
    print("--- KILLING SIMULATION ---")
    print("Attempting graceful shutdown of gzserver to save logs...")
    
    try:
        # Send SIGINT directly to the gzserver process by name
        subprocess.run(["pkill", "-SIGINT", "gzserver"], timeout = 5)
        print("Waiting 3s for logs to save...")
        time.sleep(3)

    except Exception as e:
        print(f"Could not send graceful shutdown signal: {e}")

    # --- Kill the main 'make' process group ---
    # This cleans up everything else (px4, and gzserver if it's still alive)
    print("Forcing cleanup of entire simulation process group...")
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM) # Use SIGTERM first
        proc.wait(timeout = 10)

    except ProcessLookupError:
        print("Simulation already closed.")

    except subprocess.TimeoutExpired:
        print("Simulation did not terminate, forcing SIGKILL...")
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)

    except Exception as e:
        print(f"Error killing simulation process group: {e}")
        
    # --- Final Cleanup (in case pkill failed) ---
    # This is a fallback to ensure gzserver is truly dead
    subprocess.run(["pkill", "-9", "gzserver"], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    
    print("Simulation killed.")


def initialize_agent(args, state_dim, action_dim, max_action):
    if args.algo == "ddpg":
        print("Initializing DDPG Agent")
        agent = DDPGAgent(
            state_dim, action_dim, max_action,
            actor_lr = args.actor_lr, critic_lr = args.critic_lr,
            buffer_size = args.buffer_size, batch_size = args.batch_size
        )

    elif args.algo == "ppo":
        print("Initializing PPO Agent")
        agent = PPOAgent(
            state_dim, action_dim, max_action,
            actor_lr = args.actor_lr, critic_lr = args.critic_lr,
            n_epochs = args.ppo_epochs, clip_epsilon = args.ppo_clip,
            batch_size = args.batch_size
        )

    elif args.algo == "sac":
        print("Initializing SAC Agent")
        agent = SACAgent(
            state_dim, action_dim, max_action,
            actor_lr = args.actor_lr, critic_lr = args.critic_lr,
            buffer_size = args.buffer_size, batch_size = args.batch_size
        )

    else:
        raise ValueError(f"Unknown algorithm: {args.algo}")
    
    return agent