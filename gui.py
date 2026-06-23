import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import math
from matplotlib.colors import LinearSegmentedColormap

# ---------- Configuration ----------
GRID_SIZE = 25
OBSTACLE_PROBABILITY = 0.18
CANVAS_PIXELS = 600

# ---------------- Wind Field ----------------
class WindField:
    def _init_(self, size):
        self.size = size
        self.wind_x = None
        self.wind_y = None

    def generate(self):
        n = self.size * self.size
        A = lil_matrix((n, n))
        bx = np.zeros(n)
        by = np.zeros(n)

        def idx(i, j):
            return i * self.size + j

        for i in range(self.size):
            for j in range(self.size):
                k = idx(i, j)
                if i == 0:
                    A[k, k] = 1
                    bx[k] = 1.0
                    by[k] = 0.0
                elif i == self.size - 1 or j == 0 or j == self.size - 1:
                    A[k, k] = 1
                    bx[k] = 0.0
                    by[k] = 0.0
                else:
                    A[k, idx(i - 1, j)] = 1
                    A[k, idx(i + 1, j)] = 1
                    A[k, idx(i, j - 1)] = 1
                    A[k, idx(i, j + 1)] = 1
                    A[k, k] = -4

        self.wind_x = spsolve(A.tocsr(), bx).reshape((self.size, self.size))
        self.wind_y = spsolve(A.tocsr(), by).reshape((self.size, self.size))

        mag = np.sqrt(self.wind_x ** 2 + self.wind_y ** 2)
        mag[mag == 0] = 1.0
        self.wind_x /= mag
        self.wind_y /= mag

    def rotate(self, angle_degrees):
        if self.wind_x is None or self.wind_y is None:
            return
        angle = math.radians(angle_degrees)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        rx = np.empty_like(self.wind_x)
        ry = np.empty_like(self.wind_y)
        for i in range(self.size):
            for j in range(self.size):
                vx = self.wind_x[i, j]
                vy = self.wind_y[i, j]
                rx[i, j] = cos_a * vx - sin_a * vy
                ry[i, j] = sin_a * vx + cos_a * vy
        self.wind_x, self.wind_y = rx, ry

# ---------------- Grid Map ----------------
class GridMap:
    def _init_(self, size, obstacle_prob):
        self.size = size
        self.obstacle_prob = obstacle_prob
        self.grid = np.zeros((size, size), dtype=int)

    def generate(self):
        self.grid = np.random.choice([0, -1], size=(self.size, self.size),
                                     p=[1 - self.obstacle_prob, self.obstacle_prob])
        self.grid[0, 0] = 0
        self.grid[self.size - 1, self.size - 1] = 0

    def toggle_obstacle(self, i, j):
        self.grid[i, j] = 0 if self.grid[i, j] == -1 else -1

# ---------------- Path Finder ----------------
class PathFinder:
    def _init_(self, grid, wind_x, wind_y):
        self.grid = grid
        self.wind_x = wind_x
        self.wind_y = wind_y
        self.size = grid.shape[0]

    def update_wind(self, wx, wy):
        self.wind_x = wx
        self.wind_y = wy

    def calculate_cost(self, node_a, node_b):
        (i1, j1) = node_a
        (i2, j2) = node_b
        if self.grid[i2, j2] == -1:
            return float('inf')
        dx, dy = j2 - j1, i2 - i1
        dist = math.sqrt(dx * dx + dy * dy)
        if dist == 0:
            return 0.0
        move_unit = np.array([dx, dy]) / dist
        wind_vec = np.array([
            0.5 * (self.wind_x[i1, j1] + self.wind_x[i2, j2]),
            0.5 * (self.wind_y[i1, j1] + self.wind_y[i2, j2])
        ])
        wind_alignment = float(np.dot(wind_vec, move_unit))
        if wind_alignment > 0.5:
            cost = dist * 0.7
        elif wind_alignment < -0.5:
            cost = dist * 1.3
        else:
            cost = dist
        return max(cost, 0.01)

    def neighbors(self, node):
        i, j = node
        candidates = [(i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        for ni, nj in candidates:
            if 0 <= ni < self.size and 0 <= nj < self.size and self.grid[ni, nj] != -1:
                yield (ni, nj)

    def bellman_ford(self, start, goal):
        dist = {(i, j): float('inf') for i in range(self.size) for j in range(self.size)}
        parent = {(i, j): None for i in range(self.size) for j in range(self.size)}
        dist[start] = 0.0
        n = self.size * self.size

        for _ in range(n - 1):
            updated = False
            for i in range(self.size):
                for j in range(self.size):
                    if self.grid[i, j] == -1 or dist[(i, j)] == float('inf'):
                        continue
                    u = (i, j)
                    for v in self.neighbors(u):
                        cost = self.calculate_cost(u, v)
                        if dist[u] + cost < dist[v]:
                            dist[v] = dist[u] + cost
                            parent[v] = u
                            updated = True
            if not updated:
                break

        if dist[goal] == float('inf'):
            return []

        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        return path

    def energy_map(self):
        energy = np.zeros((self.size, self.size))
        for i in range(self.size):
            for j in range(self.size):
                if self.grid[i, j] == -1:
                    energy[i, j] = np.nan
                    continue
                move_unit = np.array([1.0, 0.0])
                wind_vec = np.array([self.wind_x[i, j], self.wind_y[i, j]])
                alignment = float(np.dot(wind_vec, move_unit))
                if alignment > 0.5:
                    energy[i, j] = 0.7
                elif alignment < -0.5:
                    energy[i, j] = 1.3
                else:
                    energy[i, j] = 1.0
        return energy

# ---------------- GUI ----------------
class FlightPathApp:
    def _init_(self, root):
        self.root = root
        self.root.title("Flight Path Optimization (Energy + Wind)")
        self.root.geometry("900x760")
        self.wind = WindField(GRID_SIZE)
        self.grid_map = GridMap(GRID_SIZE, OBSTACLE_PROBABILITY)
        self.pathfinder = None
        self.start = (0, 0)
        self.goal = (GRID_SIZE - 1, GRID_SIZE - 1)
        self.path = []
        self.cell_size = CANVAS_PIXELS / GRID_SIZE
        self.mode = None
        self.create_widgets()
        self.generate_map()

    def create_widgets(self):
        title = tk.Label(self.root, text="Flight Path Optimization", font=("Arial", 16, "bold"))
        title.pack(pady=8)

        control_frame = tk.Frame(self.root)
        control_frame.pack(pady=5)

        ttk.Button(control_frame, text="Generate Map & Wind", command=self.generate_map).grid(row=0, column=0, padx=6)
        ttk.Button(control_frame, text="Rotate Wind 30°", command=self.rotate_wind).grid(row=0, column=1, padx=6)
        ttk.Button(control_frame, text="Set Start (Click Grid)", command=self.enable_start).grid(row=0, column=2, padx=6)
        ttk.Button(control_frame, text="Set Goal (Click Grid)", command=self.enable_goal).grid(row=0, column=3, padx=6)
        ttk.Button(control_frame, text="Compute Path (Energy Optimized)", command=self.compute_path).grid(row=0, column=4, padx=6)
        ttk.Button(control_frame, text="Visualize Heatmap", command=self.visualize_heatmap).grid(row=0, column=5, padx=6)
        ttk.Button(control_frame, text="Reset", command=self.reset).grid(row=0, column=6, padx=6)

        self.status_label = tk.Label(self.root, text="Ready.", fg="blue")
        self.status_label.pack(pady=6)

        canvas_frame = tk.Frame(self.root)
        canvas_frame.pack()
        self.canvas = tk.Canvas(canvas_frame, width=CANVAS_PIXELS, height=CANVAS_PIXELS, bg="white")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_canvas_click)

        info_frame = tk.Frame(self.root)
        info_frame.pack(pady=6)
        tk.Label(info_frame, text="Click empty cell to toggle obstacle (when not placing start/goal).").pack()

    def generate_map(self):
        self.grid_map.generate()
        self.wind.generate()
        self.pathfinder = PathFinder(self.grid_map.grid, self.wind.wind_x, self.wind.wind_y)
        self.path = []
        self.status_label.config(text="Map and wind generated.")
        self.draw_grid()

    def rotate_wind(self):
        if self.wind.wind_x is None:
            messagebox.showwarning("Warning", "Generate wind first.")
            return
        self.wind.rotate(30)
        if self.pathfinder:
            self.pathfinder.update_wind(self.wind.wind_x, self.wind.wind_y)
        self.status_label.config(text="Wind rotated 30°.")
        self.draw_grid()

    def enable_start(self):
        self.mode = 'start'
        self.status_label.config(text="Click on grid to set START point.")

    def enable_goal(self):
        self.mode = 'goal'
        self.status_label.config(text="Click on grid to set GOAL point.")

    def on_canvas_click(self, event):
        i = int(event.y // self.cell_size)
        j = int(event.x // self.cell_size)
        if 0 <= i < GRID_SIZE and 0 <= j < GRID_SIZE:
            if self.mode == 'start' and self.grid_map.grid[i, j] != -1:
                self.start = (i, j)
                self.status_label.config(text=f"Start set at {self.start}")
                self.mode = None
                self.draw_grid()
            elif self.mode == 'goal' and self.grid_map.grid[i, j] != -1:
                self.goal = (i, j)
                self.status_label.config(text=f"Goal set at {self.goal}")
                self.mode = None
                self.draw_grid()
            elif self.mode is None:
                self.grid_map.toggle_obstacle(i, j)
                if self.pathfinder:
                    self.pathfinder.grid = self.grid_map.grid
                self.draw_grid()

    def compute_path(self):
        if self.pathfinder is None:
            messagebox.showwarning("Warning", "Generate map first.")
            return
        self.path = self.pathfinder.bellman_ford(self.start, self.goal)
        if self.path:
            self.status_label.config(text=f"Path found: length {len(self.path)}")
        else:
            self.status_label.config(text="No path found.")
        self.draw_grid()

    def draw_grid(self):
        self.canvas.delete("all")
        for i in range(GRID_SIZE):
            for j in range(GRID_SIZE):
                color = "white"
                if self.grid_map.grid[i, j] == -1:
                    color = "gray"
                if (i, j) == self.start:
                    color = "green"
                if (i, j) == self.goal:
                    color = "yellow"
                x0 = j * self.cell_size
                y0 = i * self.cell_size
                x1 = (j + 1) * self.cell_size
                y1 = (i + 1) * self.cell_size
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=color, outline="black")

        skip = 2
        if self.wind.wind_x is not None and self.wind.wind_y is not None:
            arrow_scale = self.cell_size * 0.45
            for i in range(0, GRID_SIZE, skip):
                for j in range(0, GRID_SIZE, skip):
                    if self.grid_map.grid[i, j] == -1:
                        continue
                    wx = float(self.wind.wind_x[i, j])
                    wy = float(self.wind.wind_y[i, j])
                    cx = j * self.cell_size + self.cell_size / 2
                    cy = i * self.cell_size + self.cell_size / 2
                    ex = cx + wx * arrow_scale
                    ey = cy + wy * arrow_scale
                    self.canvas.create_line(cx, cy, ex, ey, arrow=tk.LAST, fill='blue', width=1.5)

        if self.path:
            for idx in range(len(self.path) - 1):
                i1, j1 = self.path[idx]
                i2, j2 = self.path[idx + 1]
                x1 = j1 * self.cell_size + self.cell_size / 2
                y1 = i1 * self.cell_size + self.cell_size / 2
                x2 = j2 * self.cell_size + self.cell_size / 2
                y2 = i2 * self.cell_size + self.cell_size / 2
                self.canvas.create_line(x1, y1, x2, y2, fill='red', width=3)

    # --------- Improved Heatmap Visualization ---------
    def visualize_heatmap(self):
        if self.pathfinder is None:
            messagebox.showwarning("Warning", "Generate map first.")
            return

        energy = self.pathfinder.energy_map()

        # Custom smooth colormap: green → yellow → red
        colors = [(0.0, "green"), (0.5, "yellow"), (1.0, "red")]
        cmap = LinearSegmentedColormap.from_list("energy_map", colors)

        plt.figure(figsize=(8, 8))
        plt.imshow(
            energy,
            cmap=cmap,
            vmin=0.7,
            vmax=1.3,
            interpolation="nearest",
            origin="upper"
        )
        plt.colorbar(label='Energy Cost (Tailwind → Green, Headwind → Red)')

        # Add wind arrows
        skip = 2
        X, Y = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE))
        plt.quiver(
            X[::skip, ::skip], Y[::skip, ::skip],
            self.wind.wind_x[::skip, ::skip],
            -self.wind.wind_y[::skip, ::skip],
            color='blue', scale=20, width=0.004, alpha=0.6, label='Wind direction'
        )

        # Overlay path
        if self.path:
            px, py = zip(*self.path)
            plt.plot(py, px, color='black', linewidth=2.5, label='Optimized Path')

        plt.scatter(self.start[1], self.start[0], c='lime', s=120, label='Start', edgecolors='black')
        plt.scatter(self.goal[1], self.goal[0], c='gold', s=120, label='Goal', edgecolors='black')

        plt.title("Energy Cost Heatmap (Wind-Aligned vs Opposed)", fontsize=13)
        plt.legend(loc='upper left', fontsize=9)
        plt.grid(False)
        plt.tight_layout()
        plt.show()

    def reset(self):
        self.grid_map = GridMap(GRID_SIZE, OBSTACLE_PROBABILITY)
        self.wind = WindField(GRID_SIZE)
        self.grid_map.generate()
        self.wind.generate()
        self.pathfinder = PathFinder(self.grid_map.grid, self.wind.wind_x, self.wind.wind_y)
        self.start = (0, 0)
        self.goal = (GRID_SIZE - 1, GRID_SIZE - 1)
        self.path = []
        self.status_label.config(text="Reset complete.")
        self.draw_grid()


# ---------------- Main ----------------
if _name_ == "_main_":
    root = tk.Tk()
    app = FlightPathApp(root)
    root.mainloop()