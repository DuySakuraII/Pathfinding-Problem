import importlib
import json
import logging
import os
import signal
import sys
import time
import resource
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

DIR = Path(__file__).resolve().parent
ROOT_DIR = DIR.parent
DATA_DIR = ROOT_DIR / 'data'
ALGO_DIR = ROOT_DIR / 'algorithms'

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

MEMORY_LIMIT_MB = 6 * 1024
MAX_WORKERS = max(1, os.cpu_count() or 1)
TIMEOUT_SECONDS: float | None = 2.0

ALGO_SPECS = {
    'Astar': ('algorithms.astar', 'astar_search', 'xy'),
    'UCS': ('algorithms.ucs', 'ucs_search', 'xy'),
    'Greedy': ('algorithms.greedy_best_first', 'greedy_best_first_search', 'xy'),
    'BFS': ('algorithms.bfs', 'bfs', 'yx'),
    'DFS': ('algorithms.dfs', 'dfs', 'yx'),
    'DLS': ('algorithms.dls', 'dls', 'xy'),
    'IDS': ('algorithms.ids', 'ids', 'xy'),
    'Hill climbing': ('algorithms.hill_climbing', 'greedy_local_search', 'xy'),
}

SELECTED_ALGORITHMS = [
    # 'Astar',
    # 'UCS',
    # 'Greedy',
    # 'BFS',
    # 'DFS',
    # 'DLS',
    # 'IDS',
    # 'Hill climbing',
]

DATASETS = [
    # DATA_DIR / 'dao',
    # DATA_DIR / 'maze',
    # DATA_DIR / 'street',
]

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s - %(message)s',
        filename=DIR / 'evaluate.log',
        filemode='w',
    )


def _timeout_handler(signum, frame):
    raise TimeoutError("Time Limit Exceeded")


def set_process_limit():
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    mem_limit_bytes = MEMORY_LIMIT_MB * 1024 * 1024
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        mem_limit_bytes = min(mem_limit_bytes, hard)
    resource.setrlimit(resource.RLIMIT_AS, (mem_limit_bytes, hard))


def run_test_case(
    test_file: Path,
    algo_spec: tuple,
    dataset_name: str,
    timeout_seconds: float | None = TIMEOUT_SECONDS,
):
    module_name, func_name, coord_order = algo_spec
    module = importlib.import_module(module_name)
    algo_func = getattr(module, func_name)

    gaps: list[float] = []
    log_entries: list[tuple[int, str]] = [
        (logging.INFO, f"[Dataset: {dataset_name} | Started evaluating {test_file.name}]")
    ]
    loaded_maps: dict[Path, np.ndarray] = {}
    total_elapsed_time = 0.0
    num_test = 0
    use_alarm = timeout_seconds is not None and hasattr(signal, 'SIGALRM') and hasattr(signal, 'setitimer')
    if use_alarm:
        signal.signal(signal.SIGALRM, _timeout_handler)

    with open(test_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('version'):
                continue

            num_test += 1
            parts = line.split()
            map_name = Path(parts[1]).with_suffix('.npy').name
            map_file = (DATA_DIR / dataset_name / 'map' / map_name).resolve()

            grid = loaded_maps.get(map_file)
            if grid is None:
                if not map_file.exists():
                    log_entries.append((logging.ERROR, f"Map file not found: {map_file}"))
                    continue
                grid = np.load(map_file)
                loaded_maps[map_file] = grid

            x_start, y_start = int(parts[4]), int(parts[5])
            x_end, y_end = int(parts[6]), int(parts[7])
            optimal_value = float(parts[8])

            if coord_order == 'yx':
                start, end = (y_start, x_start), (y_end, x_end)
            else:
                start, end = (x_start, y_start), (x_end, y_end)

            start_time = time.perf_counter()
            try:
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)

                alg_value = float(algo_func(grid, start, end))
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)

                elapsed_time = time.perf_counter() - start_time
                total_elapsed_time += elapsed_time

                if alg_value < 0:
                    log_entries.append((logging.INFO, "No solution"))
                else:
                    if optimal_value == 0:
                        gap = 0.0 if alg_value == 0 else float('inf')
                    else:
                        gap = (alg_value - optimal_value) / optimal_value * 100
                    gaps.append(gap)
                    log_entries.append((logging.INFO, f"AC | Gap: {gap:.2f}% | Time: {elapsed_time}s"))

            except TimeoutError:
                elapsed_time = time.perf_counter() - start_time
                total_elapsed_time += elapsed_time
                log_entries.append((logging.WARNING, f"TLE ({timeout_seconds}s)"))
            except MemoryError:
                elapsed_time = time.perf_counter() - start_time
                total_elapsed_time += elapsed_time
                log_entries.append((logging.WARNING, "MLE"))
            except Exception as e:
                elapsed_time = time.perf_counter() - start_time
                total_elapsed_time += elapsed_time
                log_entries.append((logging.ERROR, f"RE | {e}"))
            finally:
                if use_alarm:
                    signal.setitimer(signal.ITIMER_REAL, 0)

    return test_file.name, num_test, gaps, total_elapsed_time, log_entries


def evaluate(algo_spec: tuple[str, str, str], dataset_path: Path):
    test_files = sorted((dataset_path / 'scenario').glob('*.scen'))
    if not test_files:
        logging.error(f"No scenario files found in {dataset_path / 'scenario'}")
        return 0.0, 0.0, 0.0

    total_test = 0
    total_gaps: list[float] = []
    total_time = 0.0
    total_files = len(test_files)
    completed = 0

    wall_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=set_process_limit) as executor:
        futures = [
            executor.submit(run_test_case, test_file, algo_spec, dataset_path.name, TIMEOUT_SECONDS)
            for test_file in test_files
        ]

        for future in as_completed(futures):
            completed += 1
            scen_name, num_test, gaps, elapsed_time, log_entries = future.result()

            total_test += num_test
            total_gaps.extend(gaps)
            total_time += elapsed_time

            for level, msg in log_entries:
                logging.log(level, msg)

            scen_avg_gap = float(np.mean(gaps)) if gaps else 0.0
            print(
                f"[{completed}/{total_files}] {scen_name} | "
                f"Passed: {len(gaps)}/{num_test} | Avg Gap: {scen_avg_gap:.2f}% | "
                f"Algo Time: {elapsed_time:.2f}s",
                flush=True,
            )

    wall_elapsed = time.perf_counter() - wall_start
    logging.info(f"Wall-clock time ({MAX_WORKERS} workers): {wall_elapsed:.2f}s")

    passed_percentage = (len(total_gaps) / total_test * 100) if total_test > 0 else 0.0
    avg_gap = float(np.mean(total_gaps)) if total_gaps else 0.0

    return passed_percentage, avg_gap, total_time


def save_to_json(results: dict, dataset_name: str):
    save_dir = DIR / 'results' / dataset_name
    save_dir.mkdir(parents=True, exist_ok=True)

    json_path = save_dir / 'result.json'

    data = {}
    if json_path.exists():
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

    for algo_name, result in results.items():
        data[algo_name] = result

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    logging.info(f"Saved results to {save_dir}")


if __name__ == '__main__':
    setup_logging()
    for dataset_path in DATASETS:
        logging.info(f"=== Starting evaluation for Dataset: {dataset_path.name} ===")

        results = {}
        for algo_name in SELECTED_ALGORITHMS:
            algo_spec = ALGO_SPECS[algo_name]
            logging.info(f"--- Running Algorithm: {algo_name} on Dataset: {dataset_path.name} ---")
            print(f"=== Running {algo_name} on {dataset_path.name} ({MAX_WORKERS} workers) ===", flush=True)

            passed_percentage, avg_gap, total_time = evaluate(algo_spec, dataset_path)
            logging.info(f"[Summary Result] Dataset: {dataset_path.name} | Algo: {algo_name}")
            logging.info(f"Passed: {passed_percentage:.2f}% | Gap: {avg_gap:.2f}% | Time: {total_time:.2f}s")
            print(
                f"[Done] {dataset_path.name} | {algo_name} | "
                f"Passed: {passed_percentage:.2f}% | Gap: {avg_gap:.2f}% | Algo Time: {total_time:.2f}s",
                flush=True,
            )

            results[algo_name] = {
                'passed': passed_percentage,
                'gap': avg_gap,
                'time': total_time,
            }
            save_to_json(results, dataset_path.name)
