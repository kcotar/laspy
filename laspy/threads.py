"""The threads that laspy's own numpy code works with: copying a point record into another
one, and sorting the points of a COPC file into its octree. LAZ (de)compression is not
covered, the LAZ backends bring their own threads.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, TypeVar

T = TypeVar("T")

# Points per task. Small enough for the temporary arrays of a task to stay in the cache.
CHUNK_SIZE = 1 << 17


def get_num_threads() -> int:
    """How many threads laspy may use: the ``LASPY_NUM_THREADS`` environment variable, or one
    for each CPU the process may run on. Read at every use. It never changes a result.
    """
    num_threads = os.environ.get("LASPY_NUM_THREADS", "")
    if num_threads.isdigit() and int(num_threads) > 0:
        return int(num_threads)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on macOS and Windows
        return os.cpu_count() or 1


def thread_pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(get_num_threads(), thread_name_prefix="laspy")


def chunk_slices(num_points: int) -> List[slice]:
    """Slices of at most ``CHUNK_SIZE`` points that cover ``num_points``"""
    return [
        slice(start, min(start + CHUNK_SIZE, num_points))
        for start in range(0, num_points, CHUNK_SIZE)
    ]


def map_chunks(function: Callable[[slice], T], num_points: int) -> List[T]:
    """What ``function`` returns for each of the :func:`chunk_slices`, run in threads"""
    slices = chunk_slices(num_points)
    if len(slices) <= 1:
        return [function(chunk) for chunk in slices]
    with thread_pool() as pool:
        return list(pool.map(function, slices))
