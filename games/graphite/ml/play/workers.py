"""Processes that play matches side by side, for training (rollout.py) and for measuring (ml/evaluation/)."""

import multiprocessing
import os
from multiprocessing.pool import Pool


def start_workers(count: int) -> Pool:
    """This many processes, in which numpy and PyTorch use one thread each. With a thread for every core
    in every process, they wait for each other: 4 of them on 4 cores measured Tempo 20 times as slowly."""

    # Both libraries read this only when they load, so the processes load them anew ("spawn").
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return multiprocessing.get_context("spawn").Pool(count)
