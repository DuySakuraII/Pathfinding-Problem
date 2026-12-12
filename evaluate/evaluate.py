import argparse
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
TIMEOUT_SECONDS = 2
START_SCEN = 1
RESUME = True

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
    'Astar',
    'UCS',
    'Greedy',
    'BFS',
    'DFS',
    'DLS',
    'IDS',
    'Hill climbing',
]

DATASETS = [
    DATA_DIR / 'dao',
    DATA_DIR / 'maze',
    DATA_DIR / 'street',
]

def setup_logging(append: bool = False):
    logging.basicConfig(
        level=logging.INFO,
        format='%(levelname)s - %(message)s',
        filename=DIR / 'evaluate.log',
        filemode='a' if append else 'w',
        force=True,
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

                if process.returncode == 0:
                    output = process.stdout.strip()
                    alg_value = float(output)

                    if alg_value == -1:
                        logging.info("No solution")

                    else:
                        gap = (alg_value - optimal_value) / optimal_value * 100
                        gaps.append(gap)

                        logging.info(f"AC | Gap: {gap:.2f}% | Time: {elapsed_time}s")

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


def _checkpoint_path(dataset_name: str, algo_name: str) -> Path:
    ckpt_dir = DIR / 'results' / dataset_name / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir / f'{algo_name}.json'


def load_checkpoint(dataset_name: str, algo_name: str) -> dict:
    ckpt_path = _checkpoint_path(dataset_name, algo_name)
    if ckpt_path.exists():
        with open(ckpt_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'algo': algo_name, 'dataset': dataset_name, 'scenarios': {}}


def save_checkpoint(dataset_name: str, algo_name: str, checkpoint: dict):
    ckpt_path = _checkpoint_path(dataset_name, algo_name)
    tmp_path = ckpt_path.with_suffix('.json.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(checkpoint, f, indent=4, ensure_ascii=False)
    os.replace(tmp_path, ckpt_path)


def select_scen_files(
    all_test_files: list[Path],
    scens: list[str] | None,
    start_scen: int,
) -> list[Path]:
    if not scens:
        if not (1 <= start_scen <= len(all_test_files)):
            raise ValueError(f"start_scen={start_scen} ngoài phạm vi 1..{len(all_test_files)}")
        return all_test_files[start_scen - 1 :]

    by_name = {f.name: i for i, f in enumerate(all_test_files)}
    selected_indices: set[int] = set()

    for token in scens:
        if '-' in token and all(part.isdigit() for part in token.split('-', 1)):
            start_idx, end_idx = (int(part) for part in token.split('-', 1))
            if not (1 <= start_idx <= end_idx <= len(all_test_files)):
                raise ValueError(f"Khoảng scen '{token}' ngoài phạm vi 1..{len(all_test_files)}")
            selected_indices.update(range(start_idx - 1, end_idx))
        elif token.isdigit():
            idx = int(token)
            if not (1 <= idx <= len(all_test_files)):
                raise ValueError(f"scen={idx} ngoài phạm vi 1..{len(all_test_files)}")
            selected_indices.add(idx - 1)
        elif token in by_name:
            selected_indices.add(by_name[token])
        else:
            raise FileNotFoundError(f"Không tìm thấy file scenario '{token}' trong dataset")

    return [all_test_files[i] for i in sorted(selected_indices)]


def evaluate(
    algo_name: str,
    algo_spec: tuple[str, str, str],
    dataset_path: Path,
    start_scen: int = START_SCEN,
    scens: list[str] | None = None,
    timeout_seconds: float | None = TIMEOUT_SECONDS,
    max_workers: int = MAX_WORKERS,
    resume: bool = RESUME,
):
    all_test_files = sorted((dataset_path / 'scenario').glob('*.scen'))
    if not all_test_files:
        logging.error(f"No scenario files found in {dataset_path / 'scenario'}")
        return 0.0, 0.0, 0.0

    test_files = select_scen_files(all_test_files, scens, start_scen)
    checkpoint = load_checkpoint(dataset_path.name, algo_name) if resume else {
        'algo': algo_name,
        'dataset': dataset_path.name,
        'scenarios': {},
    }
    done_scenarios: dict = checkpoint.setdefault('scenarios', {})

    pending_files = [f for f in test_files if f.name not in done_scenarios]
    skipped_count = len(test_files) - len(pending_files)
    if skipped_count > 0:
        msg = f"Resuming {algo_name} on {dataset_path.name}: skipped {skipped_count} completed .scen files, {len(pending_files)} remaining."
        logging.info(msg)
        print(msg, flush=True)

    total_files = len(test_files)
    completed = skipped_count

    wall_start = time.perf_counter()
    if pending_files:
        with ProcessPoolExecutor(max_workers=max_workers, initializer=set_process_limit) as executor:
            futures = [
                executor.submit(run_test_case, test_file, algo_spec, dataset_path.name, timeout_seconds)
                for test_file in pending_files
            ]

            for future in as_completed(futures):
                completed += 1
                scen_name, num_test, gaps, elapsed_time, log_entries = future.result()

                passed_count = len(gaps)
                sum_gap = float(sum(gaps))
                done_scenarios[scen_name] = {
                    'num_test': num_test,
                    'passed_count': passed_count,
                    'sum_gap': sum_gap,
                    'time': elapsed_time,
                }
                save_checkpoint(dataset_path.name, algo_name, checkpoint)

                for level, msg in log_entries:
                    logging.log(level, msg)
                for handler in logging.getLogger().handlers:
                    handler.flush()

                scen_avg_gap = (sum_gap / passed_count) if passed_count > 0 else 0.0
                print(
                    f"[{completed}/{total_files}] {scen_name} | "
                    f"Passed: {passed_count}/{num_test} | Avg Gap: {scen_avg_gap:.2f}% | "
                    f"Algo Time: {elapsed_time:.2f}s",
                    flush=True,
                )

    wall_elapsed = time.perf_counter() - wall_start
    logging.info(f"Wall-clock time ({max_workers} workers): {wall_elapsed:.2f}s")

    total_test = sum(int(s['num_test']) for s in done_scenarios.values())
    total_passed = sum(int(s['passed_count']) for s in done_scenarios.values())
    total_sum_gap = sum(float(s['sum_gap']) for s in done_scenarios.values())
    total_time = sum(float(s['time']) for s in done_scenarios.values())

    passed_percentage = (total_passed / total_test * 100) if total_test > 0 else 0.0
    avg_gap = (total_sum_gap / total_passed) if total_passed > 0 else 0.0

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


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate pathfinding algorithms.')
    parser.add_argument('--algo', nargs='+', choices=list(ALGO_SPECS.keys()), help='Algorithm(s) to run')
    parser.add_argument('--dataset', nargs='+', choices=['dao', 'maze', 'street'], help='Dataset(s) to run')
    parser.add_argument('--start-scen', type=int, default=START_SCEN, help='1-based scenario file index to start from')
    parser.add_argument(
        '--scens',
        nargs='+',
        default=None,
        help='Exact scenario files to run (1-based indices, ranges like 105-156, or filenames)',
    )
    parser.add_argument('--timeout', type=float, default=TIMEOUT_SECONDS, help='Timeout per instance in seconds (<=0 to disable)')
    parser.add_argument('--workers', type=int, default=MAX_WORKERS, help='Number of parallel workers')
    parser.add_argument('--no-resume', action='store_true', help='Ignore saved checkpoints and run from scratch')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    selected_algos = args.algo if args.algo else SELECTED_ALGORITHMS
    selected_datasets = [DATA_DIR / d for d in args.dataset] if args.dataset else DATASETS
    timeout_seconds = None if (args.timeout is None or args.timeout <= 0) else args.timeout
    max_workers = max(1, args.workers)
    resume = RESUME and not args.no_resume

    setup_logging(append=resume and (DIR / 'evaluate.log').exists())
    for dataset_path in selected_datasets:
        logging.info(f"=== Starting evaluation for Dataset: {dataset_path.name} ===")

        results = {}
        for algo_name in selected_algos:
            algo_spec = ALGO_SPECS[algo_name]
            logging.info(f"--- Running Algorithm: {algo_name} on Dataset: {dataset_path.name} ---")
            print(
                f"=== Running {algo_name} on {dataset_path.name} "
                f"({max_workers} workers, start_scen={args.start_scen}, scens={args.scens}, resume={resume}) ===",
                flush=True,
            )

            passed_percentage, avg_gap, total_time = evaluate(
                algo_name,
                algo_spec,
                dataset_path,
                start_scen=args.start_scen,
                scens=args.scens,
                timeout_seconds=timeout_seconds,
                max_workers=max_workers,
                resume=resume,
            )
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
