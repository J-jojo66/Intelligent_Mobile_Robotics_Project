"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
import numpy as np
import heapq

class PathPlanner:
    def __init__(self, env):
        self.env = env
        self.resolution = 0.5  # Grid resolution in meters

    def plan(self, start, goal):
        """
        A* Path Planning Algorithm
        Args:
            start: tuple (x, y, z)
            goal: tuple (x, y, z)
        Returns:
            np.array: N x 3 array of path points
        """
        # Convert coordinates to grid indices
        start_node = self._to_grid(start)
        goal_node = self._to_grid(goal)
        
        # Priority queue for A*
        open_list = []
        heapq.heappush(open_list, (0, start_node))
        
        came_from = {}
        cost_so_far = {}
        
        came_from[start_node] = None
        cost_so_far[start_node] = 0
        
        found = False
        
        while open_list:
            _, current = heapq.heappop(open_list)
            
            if current == goal_node:
                found = True
                break
            
            # Check neighbors
            for next_node in self._get_neighbors(current):
                new_cost = cost_so_far[current] + self._distance(current, next_node)
                
                if next_node not in cost_so_far or new_cost < cost_so_far[next_node]:
                    cost_so_far[next_node] = new_cost
                    priority = new_cost + self._heuristic(next_node, goal_node)
                    heapq.heappush(open_list, (priority, next_node))
                    came_from[next_node] = current
        
        if found:
            return self._reconstruct_path(came_from, start_node, goal_node)
        else:
            print("Path not found!")
            return np.array([])
            
    def _to_grid(self, pos):
        return tuple(np.round(np.array(pos) / self.resolution).astype(int))
    
    def _to_world(self, idx):
        return np.array(idx) * self.resolution
        
    def _get_neighbors(self, node):
        neighbors = []
        # 26-connectivity
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                        
                    neighbor = (node[0] + dx, node[1] + dy, node[2] + dz)
                    world_pos = self._to_world(neighbor)
                    
                    # Check bounds and collisions
                    if not self.env.is_outside(world_pos) and not self.env.is_collide(world_pos):
                        neighbors.append(neighbor)
        return neighbors

    def _distance(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def _heuristic(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def _reconstruct_path(self, came_from, start, goal):
        current = goal
        path = []
        while current != start:
            path.append(self._to_world(current))
            current = came_from[current]
        path.append(self._to_world(start))
        path.reverse()
        return np.array(path)











