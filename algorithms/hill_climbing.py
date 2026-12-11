import sys
import math
import heapq
import numpy as np


SQRT2 = math.sqrt(2)
DIRECTIONS = [
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, SQRT2),
    (1, -1, SQRT2),
    (-1, 1, SQRT2),
    (-1, -1, SQRT2),
]


def octile_heuristic(x1: int, y1: int, x2: int, y2: int):
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    return (dx + dy) + (SQRT2 - 2.0) * min(dx, dy)


def step_cost_between(a: tuple[int, int], b: tuple[int, int]):
    return SQRT2 if (a[0] != b[0] and a[1] != b[1]) else 1.0


def path_cost(path: list[tuple[int, int]]):
    return sum(step_cost_between(path[i], path[i + 1]) for i in range(len(path) - 1))


def greedy_path(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    height, width = grid.shape
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < width and 0 <= sy < height) or not (0 <= gx < width and 0 <= gy < height):
        return None
    if grid[sy, sx] != 0 or grid[gy, gx] != 0:
        return None
    if start == goal:
        return [start]

    pq = [(octile_heuristic(sx, sy, gx, gy), sx, sy)]
    parent = {start: None}
    visited = set()

    while pq:
        _, x, y = heapq.heappop(pq)
        if (x, y) == goal:
            path = []
            cur = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path

        if (x, y) in visited:
            continue
        visited.add((x, y))

        for dx, dy, _ in DIRECTIONS:
            nx, ny = x + dx, y + dy

            if 0 <= nx < width and 0 <= ny < height and grid[ny, nx] == 0:
                if dx != 0 and dy != 0 and (grid[y, nx] != 0 or grid[ny, x] != 0):
                    continue
                
                if (nx, ny) not in visited and (nx, ny) not in parent:
                    parent[(nx, ny)] = (x, y)
                    heapq.heappush(pq, (octile_heuristic(nx, ny, gx, gy), nx, ny))

    return None


def try_octile_shortcut(grid: np.ndarray, p1: tuple[int, int], p2: tuple[int, int], diag_first: bool = True):
    height, width = grid.shape
    x, y = p1
    tx, ty = p2
    dx_total, dy_total = tx - x, ty - y
    sx = 1 if dx_total > 0 else (-1 if dx_total < 0 else 0)
    sy = 1 if dy_total > 0 else (-1 if dy_total < 0 else 0)

    diag_steps = min(abs(dx_total), abs(dy_total))
    straight_steps = abs(abs(dx_total) - abs(dy_total))
    mx = sx if abs(dx_total) > abs(dy_total) else 0
    my = sy if abs(dy_total) > abs(dx_total) else 0

    moves = ([(sx, sy)] * diag_steps + [(mx, my)] * straight_steps if diag_first else [(mx, my)] * straight_steps + [(sx, sy)] * diag_steps)

    seg = [(x, y)]
    for dx, dy in moves:
        nx, ny = x + dx, y + dy
        if not (0 <= nx < width and 0 <= ny < height) or grid[ny, nx] != 0:
            return None
        if dx != 0 and dy != 0 and (grid[y, nx] != 0 or grid[ny, x] != 0):
            return None
        x, y = nx, ny
        seg.append((x, y))

    return seg


def local_search_optimize(grid: np.ndarray, path: list[tuple[int, int]], window: int = 20, max_passes: int = 3):
    eps = 1e-9

    for _ in range(max_passes):
        improved = False

        i = 0
        while i < len(path) - 2:
            j_limit = min(len(path) - 1, i + window)
            replaced = False
            for j in range(j_limit, i + 1, -1):
                old_seg_cost = path_cost(path[i : j + 1])
                new_seg_cost = octile_heuristic(*path[i], *path[j])
                if new_seg_cost + eps >= old_seg_cost:
                    continue
                seg = try_octile_shortcut(grid, path[i], path[j], diag_first=True) or try_octile_shortcut(grid, path[i], path[j], diag_first=False)
                if seg is not None:
                    path = path[:i] + seg + path[j + 1 :]
                    improved = True
                    replaced = True
                    break
            if not replaced:
                i += 1

        if not improved:
            break

    return path


def greedy_local_search(grid: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    path = greedy_path(grid, start, goal)
    if path is None:
        return -1.0
    
    optimized = local_search_optimize(grid, path)
    return path_cost(optimized)


def main():
    input_data = sys.stdin.read().split()

    map_path = input_data[0]
    x_start = int(input_data[1])
    y_start = int(input_data[2])
    x_end = int(input_data[3])
    y_end = int(input_data[4])

    grid = np.load(map_path)
    result = greedy_local_search(grid, (x_start, y_start), (x_end, y_end))
    print(f"{result:.8f}")


if __name__ == "__main__":
    main()
