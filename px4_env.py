import asyncio
import gymnasium
import numpy as np
import subprocess
import time 
from mavsdk.offboard import AttitudeRate, OffboardError, VelocityNedYaw
# No longer imports connect_to_px4_client

class PX4Env(gymnasium.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, drone, waypoints_list, waypoint_threshold = 1.0, 
                 waypoint_bonus = 100.0, crash_penalty = 100.0, timeout_penalty = 10.0,
                 per_step_penalty = -1.0, model_name = "iris", spawn_range_xy = 5.0, 
                 spawn_altitude = 0.5, max_steps = 200, control_mode = "velocity", 
                 use_rotation_matrix = False):
        super().__init__()

        self.drone = drone # Drone is passed in from run_one_episode
        self.waypoints_list = []
        for wp in waypoints_list:
            # wp[0] is x (North), wp[1] is y (East), wp[2] is z (Up)
            # We store it as [North, East, Down]
            self.waypoints_list.append(np.array([wp[0], wp[1], -wp[2]]))
        
        if len(self.waypoints_list) == 0:
            raise ValueError("Waypoints list cannot be empty")
        
        self.current_waypoint_index = 0 

        # Spawning parameters
        self.model_name = model_name
        self.spawn_range_xy = spawn_range_xy
        self.spawn_altitude = spawn_altitude
        
        # Reward/Penalty parameters
        self.waypoint_threshold = waypoint_threshold
        self.waypoint_bonus = waypoint_bonus
        self.crash_penalty = crash_penalty
        self.timeout_penalty = timeout_penalty
        self.per_step_penalty = per_step_penalty

        if len(self.waypoints_list) == 0:
            raise ValueError("Waypoints list cannot be empty")
            
        self.control_mode = control_mode
        self.use_rotation_matrix = use_rotation_matrix
        self.target_position = self.waypoints_list[self.current_waypoint_index]
        
        # Observation Space
        if self.use_rotation_matrix:
            # Pos(3) + RotMat(9) + Vel(3) + AngVel(3) = 18
            self.observation_space = gymnasium.spaces.Box(
                low = -np.inf, high = np.inf, shape = (18,), dtype = np.float32
            )
        else:
            # Pos(3) + Quat(4) + Vel(3) + AngVel(3) = 13 (Default)
            self.observation_space = gymnasium.spaces.Box(
                low = -np.inf, high = np.inf, shape = (13,), dtype = np.float32
            )
        
        # Action Space
        # low = np.array([-90.0, -90.0, -90.0, 0.0])
        # high = np.array([90.0, 90.0, 90.0, 1.0])
        
        if self.control_mode == "velocity":
            # Actions: [Vx, Vy, Vz, YawRate]
            # Limits: +/- 5m/s horiz, +/- 1m/s vert, +/- 45deg/s yaw
            # Note: Vz positive is DOWN (dive), negative is UP (climb)
            low = np.array([-5.0, -5.0, -1.0, -45.0]) 
            high = np.array([5.0, 5.0, 1.0, 45.0])
            self.action_space = gymnasium.spaces.Box(low=low, high=high, dtype=np.float32)
            
        elif self.control_mode == "body_rate":
            # We limit roll/pitch rates to +/- 30 deg/s (fast, but not a flip)
            # We limit yaw rate to +/- 45 deg/s (can spin)
            # **THIS IS THE MOST IMPORTANT PART:**
            # We limit thrust to a "safe" range around hover (which is 0.5)
            # For example, 0.3 (descend) to 0.7 (climb).
            # Actions: [RollRate, PitchRate, YawRate, Thrust]
            low = np.array([-30.0, -30.0, -45.0, 0.4]) 
            high = np.array([30.0, 30.0, 45.0, 0.8])
            self.action_space = gymnasium.spaces.Box(low=low, high=high, dtype=np.float32)
            
        else:
            raise ValueError(f"Unknown control_mode: {self.control_mode}")

        self.current_step = 0
        self.max_steps = max_steps # This is the hard timeout

        self.current_distance = None
        self.prev_distance = None
    
    def _quat_to_rot_matrix(self, q):
        w, x, y, z = q.w, q.x, q.y, q.z
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z

        return np.array([
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0*(xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0*(yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0*(xx + yy)
        ], dtype = np.float32)
    
    def set_waypoints(self, waypoints_list):
        self.waypoints_list = [] 
        for wp in waypoints_list:
            self.waypoints_list.append(np.array([wp[0], wp[1], -wp[2]]))

        self.current_waypoint_index = 0
        self.target_position = self.waypoints_list[self.current_waypoint_index]
        print(f"--- Environment waypoints updated. {len(self.waypoints_list)} new waypoints. ---")
    

    async def reset(self, seed = None, options = None):
        super().reset(seed = seed)
        self.current_step = 0
        
        self.current_waypoint_index = 0
        self.target_position = self.waypoints_list[self.current_waypoint_index]

        print("--- EPISODE START ---")
        
        # --- TELEPORT TO RANDOMIZE START ---
        x = np.random.uniform(-self.spawn_range_xy, self.spawn_range_xy)
        y = np.random.uniform(-self.spawn_range_xy, self.spawn_range_xy)
        z = self.spawn_altitude
        yaw_rad = np.random.uniform(0, 2 * np.pi) 
        
        print(f"Reset: Teleporting drone to (x = {x:.2f}, y = {y:.2f}, z = {z:.2f})...")
        teleport_cmd = f"gz model -m {self.model_name} -p {x} {y} {z} -R 0 0 {yaw_rad}"
        subprocess.run(teleport_cmd, shell = True, stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        
        await asyncio.sleep(1.0)

        print("Reset: Waiting for drone to settle and be armable...")
        async for health in self.drone.telemetry.health():
            if health.is_armable:
                print("Reset: Drone is armable.")
                break

            await asyncio.sleep(0.5)
            
        # --- ARM ATTEMPT ---
        print("Reset: Attempting to arm...")
        try:
            await self.drone.action.arm()
            print("Reset: ARM SUCCESSFUL.")

        except Exception as e:
            print(f"Reset: Arming failed ({e}). This shouldn't happen on a fresh sim.")
            raise e 
        
        # --- TAKEOFF & START OFFBOARD ---
        print("Taking off...")
        await self.drone.action.set_takeoff_altitude(2.5)
        await self.drone.action.takeoff()

        print("Waiting for takeoff to stabilize (target alt: ~2.5m)...")
        # PX4's default takeoff altitude is 2.5m (NED: -2.5). We'll wait until it's at least 2.0m up.
        target_alt_ned = -2.0 # 2.0m altitude (NED is negative down)
        vel_threshold = 0.5  # m/s (to check for hover)

        while True:
            pos_vel = await self.drone.telemetry.position_velocity_ned().__aiter__().__anext__()
            current_alt_ned = pos_vel.position.down_m
            current_vel_down = pos_vel.velocity.down_m_s
            
            # Check if we are above 2.0m (i.e., less than -2.0 NED)
            # and if vertical velocity is low (i.e., close to hovering)
            if current_alt_ned < target_alt_ned and abs(current_vel_down) < vel_threshold:
                print(f"Takeoff complete. Hovering at {abs(current_alt_ned):.2f}m.")
                break
    
            await asyncio.sleep(0.5)
        
        print("Starting Offboard mode...")
        if self.control_mode == "velocity":
            # Send 0 velocity to hold
            await self.drone.offboard.set_velocity_ned(VelocityNedYaw(0.0, 0.0, 0.0, 0.0))

        else:
            # Send Hover thrust (0.7) to hold altitude
            await self.drone.offboard.set_attitude_rate(AttitudeRate(0.0, 0.0, 0.0, 0.7))

        try:
            await self.drone.offboard.start()

        except OffboardError as e:
            print(f"Offboard start failed: {e}")
            raise e

        # Get initial state
        observation, _, _, _, _ = await self._get_state()
        self.prev_distance = self.current_distance
        
        info = {}
        print("--- RESET COMPLETE ---")
        return observation, info
    
    async def _get_state(self):
        pos_vel_task = asyncio.create_task(self.drone.telemetry.position_velocity_ned().__aiter__().__anext__())
        quat_task = asyncio.create_task(self.drone.telemetry.attitude_quaternion().__aiter__().__anext__())
        ang_vel_task = asyncio.create_task(self.drone.telemetry.attitude_angular_velocity_body().__aiter__().__anext__())

        health_task = asyncio.create_task(self.drone.telemetry.health().__aiter__().__anext__())
        armed_task = asyncio.create_task(self.drone.telemetry.armed().__aiter__().__anext__())

        pos_vel = await pos_vel_task
        quat = await quat_task
        ang_vel = await ang_vel_task

        health = await health_task
        is_armed = await armed_task

        pos = pos_vel.position
        vel = pos_vel.velocity

        if self.use_rotation_matrix:
            orientation_feature = self._quat_to_rot_matrix(quat)
        else:
            orientation_feature = np.array([quat.w, quat.x, quat.y, quat.z])

        current_pos = np.array([pos.north_m, pos.east_m, pos.down_m])
        rel_pos = self.target_position - current_pos
        # print("STATE DEBUG: ")
        # print(f"\tCurrent Position: {current_pos}")
        # print(f"\tTarget Position: {self.target_position}")
        # print(f"\tQuat / Rotation Matrix: {orientation_feature}")
        # print(f"\tVel: {vel.north_m_s}, {vel.east_m_s}, {vel.down_m_s}")
        # print(f"\tRoll: {ang_vel.roll_rad_s}, Pitch: {ang_vel.pitch_rad_s}, Yaw: {ang_vel.yaw_rad_s}")

        self.current_distance = np.linalg.norm(rel_pos)
        
        if self.prev_distance is None:
            self.prev_distance = self.current_distance

        state = np.concatenate([
            rel_pos,
            orientation_feature,
            [vel.north_m_s, vel.east_m_s, vel.down_m_s],
            [ang_vel.roll_rad_s, ang_vel.pitch_rad_s, ang_vel.yaw_rad_s]
        ])
        
        return state, pos_vel, ang_vel, health, is_armed
    
    def reward_heuristic(self, observation, ang_vel_body):
        reward = 0
        distance_reward = (self.prev_distance - self.current_distance) * 1.0
        # print(f"REWARD HEURISTICS:\n\tPrevious Distance: {self.prev_distance}\n\tCurrent Distance: {self.current_distance}\n\t")

        # ang_vel = observation[10:13] 
        # instability_penalty = np.linalg.norm(ang_vel) * 0.1

        instability_penalty = np.linalg.norm([
            ang_vel_body.roll_rad_s, 
            ang_vel_body.pitch_rad_s, 
            ang_vel_body.yaw_rad_s
        ]) * 0.1

        # print(f"Roll: {ang_vel_body.roll_rad_s}, Pitch: {ang_vel_body.pitch_rad_s}, Yaw: {ang_vel_body.yaw_rad_s}")

        reward = distance_reward + (-instability_penalty) + self.per_step_penalty

        reward_info = {
            "reward_dist": distance_reward,
            "reward_instability": -instability_penalty,
            "reward_step": self.per_step_penalty
        }

        return reward, reward_info
    
    async def step(self, action: np.ndarray):
        self.current_step += 1
        self.prev_distance = self.current_distance 

        terminated = False
        truncated = False

        try:
            if self.control_mode == "velocity":
                vx, vy, vz, yaw_rate = action
                await self.drone.offboard.set_velocity_ned(
                    VelocityNedYaw(vx, vy, vz, yaw_rate)
                )

            elif self.control_mode == "body_rate":
                roll_rate, pitch_rate, yaw_rate, thrust = action
                await self.drone.offboard.set_attitude_rate(
                    AttitudeRate(roll_rate, pitch_rate, yaw_rate, thrust)
                )

        except OffboardError:
            print("OffboardError in step. Terminating.")
            return np.zeros(self.observation_space.shape), -100, True, False, {}
        
        await asyncio.sleep(0.05)

        observation, pos_vel, ang_vel, health, is_armed = await self._get_state()
        reward, reward_info = self.reward_heuristic(observation, ang_vel)
    
        # --- Waypoint Sequence Logic ---
        if self.current_distance < self.waypoint_threshold:
            reward += self.waypoint_bonus
            reward_info["reward_bonus"] = self.waypoint_bonus
            self.current_waypoint_index += 1
            
            if self.current_waypoint_index >= len(self.waypoints_list):
                terminated = True
                print("--- Sequence Complete! ---")
            else:
                self.target_position = self.waypoints_list[self.current_waypoint_index]
                observation, pos_vel, ang_vel, health, is_armed = await self._get_state() 
                self.prev_distance = self.current_distance 
                print(f"--- Reached Waypoint! Moving to {self.current_waypoint_index + 1} ---")

        # --- Termination Checks (Crash / Out of Bounds) ---
        # health = await self.drone.telemetry.health().__aiter__().__anext__()
        # is_armed = await self.drone.telemetry.armed().__aiter__().__anext__()
        # pos_vel = await self.drone.telemetry.position_velocity_ned().__aiter__().__anext__()

        position = pos_vel.position 
        is_crashed_on_ground = position.down_m > -0.2 
        out_of_bounds = (abs(position.north_m) > 50 or abs(position.east_m) > 50 or 
                        is_crashed_on_ground or position.down_m < -30)
        
        if not is_armed or out_of_bounds:
            reward -= self.crash_penalty
            terminated = True
            reward_info["reward_crash"] = -self.crash_penalty

            if not is_armed:
                print("--- Drone disarmed! ---")

            elif is_crashed_on_ground:
                print(f"--- Drone crashed! (Alt: {position.down_m:.2f}m) ---")

            else:
                print("--- Drone out of bounds! ---")

        # --- Timeout Check ---
        if self.current_step >= self.max_steps and not terminated:
            reward -= self.timeout_penalty
            truncated = True
            print(f"--- Episode timed out at {self.max_steps} steps. ---")

        info = reward_info
        return observation, reward, terminated, truncated, info

    def render(self, mode = 'human'):
        print(f"Step: {self.current_step}, Target: {self.current_waypoint_index + 1}, Dist: {self.current_distance:.2f}")

    async def close(self):
        print("Closing environment... Disarming drone.")
        if self.drone:
            try:
                await self.drone.offboard.stop()

            except OffboardError:
                pass

            try:
                await self.drone.action.disarm()
                
            except Exception:
                pass
        
        await asyncio.sleep(2)