"""Cosserat model of the robot (C++ library cpp/build/libwbc.so, loaded with ctypes)."""
import ctypes
import os

import numpy as np

from . import config

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.environ.get("WBC_LIB", os.path.join(_HERE, "..", "cpp", "build", "libwbc.so"))
_lib = None


def _load():
    global _lib
    if _lib is None:
        if not os.path.exists(_LIB):
            raise RuntimeError("cpp/build/libwbc.so not found: run cpp/build.sh")
        _lib = ctypes.CDLL(_LIB)
        _lib.wbc_solve_batch.restype = None
    return _lib


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class CosseratRobot:
    """Multi-segment tendon-driven robot; `shape(actions)` returns the backbone points (n, 10 S + 1, 3).

    Each shape is the exact solution of the Cosserat boundary-value problem (Newton shooting), warm-started
    from the previous call when `warm=True` (closed-loop use) and from constant curvature otherwise.
    """

    def __init__(self, segments=3, delta=config.DELTA_NOMINAL, tip_load=(0, 0, 0), distributed_load=(0, 0, 0),
                 length=config.SEGMENT_LENGTH, EI=config.EI, GJ=config.GJ, pps=config.POINTS_PER_SEGMENT,
                 steps=40, threads=os.cpu_count() or 1):
        self.segments, self.pps, self.threads = segments, pps, threads
        self.params = np.array([segments, length, EI, GJ, delta, steps], float)
        self.set_loads(tip_load, distributed_load)
        self._u = None

    @classmethod
    def real(cls, segments=3, **kw):
        args = dict(config.REAL)
        args.update(kw)
        return cls(segments, **args)

    def set_loads(self, tip_load=(0, 0, 0), distributed_load=(0, 0, 0)):
        self.loads = np.array(list(tip_load) + list(distributed_load), float)

    def shape(self, actions, warm=False):
        lib = _load()
        a = np.ascontiguousarray(np.atleast_2d(actions), float)
        n = len(a)
        if not (warm and self._u is not None and len(self._u) == n):
            self._u = np.zeros((n, 2 * self.segments))
            warm = False
        pts = np.zeros((n, self.segments * self.pps + 1, 3))
        ok = np.zeros(n, np.int32)
        lib.wbc_solve_batch(_p(self.params), _p(self.loads), self.pps, n, _p(a), _p(self._u), int(warm), _p(pts),
                            _p(ok), self.threads)
        if not ok.all():
            raise RuntimeError(f"Cosserat solver did not converge for {int((ok == 0).sum())} of {n} actions")
        return pts
