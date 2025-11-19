import os 
import time
import shlex
import subprocess
import numpy as np

class WaypointManager:
    def __init__(self, visualize = False, world_name = "baylands"):
        self.waypoints = []
        self.marker_ids = []
        self.visualize = visualize
        self.world_name = world_name

        print(f"--- WaypointManager initialized (Visualize: {self.visualize}) ---")

    def set_visualize(self, visualize):
        self.visualize = visualize

    def set_world_name(self, world_name):
        self.world_name = world_name
        print(f"--- WaypointManager(Visualize: {self.visualize}, World Name: {self.world_name}) ---")

    def add_waypoint(self, x, y, z, color = "red"):
        waypoint = np.array([x, y, z])  # DO NOT Convert to NED (down is negative)
        self.waypoints.append(waypoint)
        
        marker_id = len(self.waypoints)
        
        if self.visualize:
            self.spawn_marker(x, y, z, marker_id, color)
            
        self.marker_ids.append(marker_id) # Track ID even if not spawned
        
        return waypoint
    
    def spawn_marker(self, x, y, z, marker_id, color = "red"):        
        color_map = {
            "red": "1 0 0 1",
            "green": "0 1 0 1",
            "blue": "0 0 1 1",
            "yellow": "1 1 0 1",
            "cyan": "0 1 1 1",
            "magenta": "1 0 1 1",
            "orange": "1 0.5 0 1",
        }
        
        model_name = f'waypoint_{marker_id}'
        color_rgba = color_map.get(color, "1 0 0 1")
        
        sdf = f"""<?xml version='1.0'?>
                    <sdf version='1.6'>
                      <model name='waypoint_{marker_id}'>
                        <static>true</static>
                        <link name='link'>
                          <visual name='visual'>
                            <geometry>
                              <sphere>
                                <radius>0.5</radius>
                              </sphere>
                            </geometry>
                            <material>
                              <ambient>{color_rgba}</ambient>
                              <diffuse>{color_rgba}</diffuse>
                              <emissive>0.5 0.5 0.5 1</emissive>
                            </material>
                          </visual>
                          <visual name='label'>
                            <pose>0 0 1.0 0 0 0</pose>
                            <geometry>
                              <box>
                                <size>0.1 0.1 0.1</size>
                              </box>
                            </geometry>
                            <material>
                              <ambient>1 1 1 1</ambient>
                            </material>
                          </visual>
                        </link>
                      </model>
                    </sdf>"""
        
        sdf_file = f'/tmp/waypoint_{marker_id}.sdf'
        with open(sdf_file, 'w') as f:
            f.write(sdf)

        req_str = f"sdf_filename: \"{sdf_file}\", name: \"{model_name}\", pose: {{position: {{x: {x}, y: {y}, z: {z}}}}}"
        
        # Gazebo Classic
        # cmd = f"gz model -f {sdf_file} -m waypoint_{marker_id} -x {x} -y {y} -z {z}"
        
        # Gz
        cmd = f"gz service -s /world/{self.world_name}/create --reqtype gz.msgs.EntityFactory --reptype gz.msgs.Boolean --timeout 1000 --req {shlex.quote(req_str)}"

        max_retries = 5
        retry_delay = 1 # Seconds
        
        for attempt in range(max_retries):
            try:
                result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True, timeout=2)
                if "data: true" in result.stdout:
                    print(f"✓ Spawned waypoint {marker_id} at ({x:.1f}, {y:.1f}, {z:.1f}) - {color}")
                    return
                
                else:
                    print(f"✗ FAILED to spawn waypoint {marker_id}. Output: {result.stdout} {result.stderr}")

            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
                print(f"✗ ERROR spawning waypoint {marker_id}: {e}")
                if e.stdout:
                    print(f"  stdout: {e.stdout}")
                if e.stderr:
                    print(f"  stderr: {e.stderr}")
    
                print(f"--- FAILED to spawn waypoint {marker_id} (Attempt {attempt+1}/{max_retries}). Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
        
        # If loop finishes, all retries failed
        print(f"--- GIVING UP on spawning waypoint {marker_id} after {max_retries} attempts. ---")
            
    def clear_waypoints(self):
        print("--- Clearing all waypoints... ---")
        for marker_id in self.marker_ids:
            model_name = f"waypoint_{marker_id}"
            
            req_str = f"name: \"{model_name}\", type: MODEL"
            cmd = f"gz service -s /world/{self.world_name}/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean --timeout 250 --req {shlex.quote(req_str)}"
            
            try:
                subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=1)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                pass
        
        self.waypoints = []
        self.marker_ids = []

#     def spawn_path_line(self, start_idx, end_idx):
#         """Spawn a line connecting two waypoints"""
#         if not self.visualize: # Don't draw lines if not visualizing
#             return
            
#         if start_idx >= len(self.waypoints) or end_idx >= len(self.waypoints):
#             return
        
#         start = self.waypoints[start_idx]
#         end = self.waypoints[end_idx]
        
#         mid_x = (start[0] + end[0]) / 2
#         mid_y = (start[1] + end[1]) / 2
#         mid_z = (-start[2] - end[2]) / 2  # Convert back to altitude
        
#         line_length = np.linalg.norm(end - start)
        
#         sdf = f"""<?xml version='1.0'?>
# <sdf version='1.6'>
#   <model name='path_line_{start_idx}_{end_idx}'>
#     <static>true</static>
#     <link name='link'>
#       <visual name='visual'>
#         <geometry>
#           <cylinder>
#             <radius>0.05</radius>
#             <length>{line_length}</length>
#           </cylinder>
#         </geometry>
#         <material>
#           <ambient>0 1 1 0.3</ambient>
#           <diffuse>0 1 1 0.3</diffuse>
#         </material>
#       </visual>
#     </link>
#   </model>
# </sdf>"""
        
#         sdf_file = f'/tmp/path_line_{start_idx}_{end_idx}.sdf'
#         with open(sdf_file, 'w') as f:
#             f.write(sdf)
        
#         cmd = f"gz model -f {sdf_file} -m path_line_{start_idx}_{end_idx} -x {mid_x} -y {mid_y} -z {mid_z}"
#         subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    def get_waypoints(self):
        return np.array(self.waypoints)
    
    def generate_random_waypoints(self, num_waypoints=5, 
                                   x_range = (-15, 15), 
                                   y_range = (-15, 15), 
                                   z_range = (3, 12)):
        self.clear_waypoints()
        self.add_waypoint(0, 0, 5, color = "green")

        for i in range(num_waypoints - 2):
            x = np.random.uniform(*x_range)
            y = np.random.uniform(*y_range)
            z = np.random.uniform(*z_range)
            self.add_waypoint(x, y, z, color = "red")
            
        self.add_waypoint(0, 0, 5, color = "blue")
        return self.get_waypoints()
    
    def generate_circular_path(self, radius = 10, num_waypoints = 8, altitude = 8):
        self.clear_waypoints()
        angles = np.linspace(0, 2 * np.pi, num_waypoints, endpoint = False)

        for i, angle in enumerate(angles):
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            color = "green" if i == 0 else "red"
            self.add_waypoint(x, y, altitude, color = color)

        return self.get_waypoints()
    
    def generate_square_path(self, side_length = 15, altitude = 8):
        self.clear_waypoints()
        half = side_length / 2
        waypoints_coords = [
            (0, 0, 5, "green"), (half, 0, altitude, "red"),
            (half, half, altitude, "red"), (0, half, altitude, "red"),
            (-half, half, altitude, "red"), (-half, 0, altitude, "red"),
            (-half, -half, altitude, "red"), (0, -half, altitude, "red"),
            (half, -half, altitude, "red"), (0, 0, 5, "blue"),
        ]

        for x, y, z, color in waypoints_coords:
            self.add_waypoint(x, y, z, color = color)

        return self.get_waypoints()
    
    def generate_zigzag_path(self, length = 20, height_variation = 5, num_waypoints = 6):
        self.clear_waypoints()
        self.add_waypoint(0, 0, 5, color = "green")

        for i in range(1, num_waypoints):
            x = (i / num_waypoints) * length
            y = (-1) ** i * 5
            z = 5 + (i / num_waypoints) * height_variation
            self.add_waypoint(x, y, z, color = "red")

        return self.get_waypoints()

    def spawn_default_path(self):
        self.clear_waypoints()

        print("\nSpawning simple 4-waypoint test path...")
        self.add_waypoint(0, 0, 5, color = "green")
        self.add_waypoint(10, 0, 7, color = "red")
        self.add_waypoint(10, 10, 9, "red")
        self.add_waypoint(0, 10, 7, "red")
        self.add_waypoint(0, 0, 5, "blue")

        return self.get_waypoints()

    def generate_random_walk_path(self, num_waypoints = 6, max_step_dist = 10.0):
        self.clear_waypoints()
        print("\nSpawning random walk path...")
        
        last_wp = np.array([0.0, 0.0, 5.0]) # Start in (x, y, z)
        self.add_waypoint(last_wp[0], last_wp[1], last_wp[2], color = "green")
        
        for i in range(1, num_waypoints):
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(max_step_dist / 2, max_step_dist)
            
            new_x = last_wp[0] + dist * np.cos(angle)
            new_y = last_wp[1] + dist * np.sin(angle)
            new_z = np.clip(last_wp[2] + np.random.uniform(-2, 2), 3, 10) # Vary alt
            
            color = "red" if i < num_waypoints - 1 else "blue"
            self.add_waypoint(new_x, new_y, new_z, color = color)
            last_wp = np.array([new_x, new_y, new_z])
            
        return self.get_waypoints()

    def spawn_from_file(self, file_path):
        self.clear_waypoints()
        if not os.path.exists(file_path):
            print(f"--- Error: Waypoint file not found: {file_path} ---")
            print("Spawning default path instead.")
            return self.spawn_default_path()
            
        try:
            waypoints_ned = np.load(file_path)
            print(f"Loaded {len(waypoints_ned)} waypoints from {file_path}")
            
            for i, wp_ned in enumerate(waypoints_ned):
                x, y, ned_down = wp_ned
                z = -ned_down # Convert back to Z-up for spawning
                color = "green" if i == 0 else ("blue" if i == len(waypoints_ned) - 1 else "red")
                self.add_waypoint(x, y, z, color = color)
                
            return self.get_waypoints()
            
        except Exception as e:
            print(f"Error loading waypoint file '{file_path}': {e}")
            print("Spawning default path instead.")
            return self.spawn_default_path()