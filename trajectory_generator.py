"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""
import numpy as np
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt

class TrajectoryGenerator:
    def __init__(self):
        pass

    def generate_trajectory(self, path, total_time=20.0):
        """
        Generate a smooth trajectory using cubic spline interpolation.
        
        Args:
            path: N x 3 numpy array of path points
            total_time: Total duration of the trajectory
            
        Returns:
            t_eval: Time points for visualization
            trajectory: M x 3 trajectory points
        """
        if len(path) == 0:
            return None, None
            
        path = np.array(path)
        n_points = len(path)
        
        # Calculate distances between consecutive points
        dists = np.linalg.norm(path[1:] - path[:-1], axis=1)
        
        # Assign time proportional to distance
        times = np.zeros(n_points)
        times[1:] = np.cumsum(dists)
        
        # Normalize time to total_time
        if times[-1] > 0:
            times = times / times[-1] * total_time
        else:
            times[-1] = 1.0 # Should not happen unless start=goal
        
        # Create Cubic Splines for x, y, z
        # bc_type='clamped' means zero velocity at start and end
        # But we don't necessarily want that for every segment, natural is fine or not specifying
        # Let's use default boundary conditions (not-a-knot) or natural
        cs_x = CubicSpline(times, path[:, 0])
        cs_y = CubicSpline(times, path[:, 1])
        cs_z = CubicSpline(times, path[:, 2])
        
        # Generate dense trajectory
        t_eval = np.linspace(0, total_time, 1000)
        traj_x = cs_x(t_eval)
        traj_y = cs_y(t_eval)
        traj_z = cs_z(t_eval)
        
        trajectory = np.vstack((traj_x, traj_y, traj_z)).T
        
        return t_eval, trajectory, times

    def plot_trajectory(self, t_eval, trajectory, path, path_times):
        """
        Plot the trajectory and the original path points.
        """
        fig, axs = plt.subplots(3, 1, sharex=True, figsize=(8, 10))
        labels = ['x', 'y', 'z']
        
        for i in range(3):
            axs[i].plot(t_eval, trajectory[:, i], label=f'Trajectory {labels[i]}')
            axs[i].scatter(path_times, path[:, i], color='red', label='Path Points')
            axs[i].set_ylabel(f'{labels[i]} (m)')
            axs[i].grid(True)
            axs[i].legend()
            
        axs[2].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.show()

