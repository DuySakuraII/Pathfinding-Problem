import sys
import numpy as np
from .dls import _dls_search, is_valid


def ids(maze, start, goal):
    if not is_valid(maze, *start):
        return -1, -1, 0

    if not is_valid(maze, *goal):
        return -1, -1, 0

    total_expanded = 0

    # So o co the di chuyen
    max_depth = int((maze == 0).sum()) - 1

    for limit in range(max_depth + 1):
        status, path, cost, expanded = _dls_search(
            maze, start, goal, limit
        )

        total_expanded += expanded

        if status == "FOUND":
            return path, cost, total_expanded

        if status == "FAILURE":
            return -1, -1, total_expanded

    return -1, -1, total_expanded


def main():
    input_data = sys.stdin.read().split()

    map_path = input_data[0]
    x_start, y_start = int(input_data[1]), int(input_data[2])
    x_end, y_end = int(input_data[3]), int(input_data[4])

    maze = np.load(map_path)
    _, cost, _ = ids(maze, (x_start, y_start), (x_end, y_end))
    print(f"{float(cost):.8f}")


if __name__ == "__main__":
    main()
