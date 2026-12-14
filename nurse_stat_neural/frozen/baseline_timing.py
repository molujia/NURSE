"""Measure the localization interval independently of case preparation."""

import signal
from time import perf_counter_ns


class LocalizationTimeout(TimeoutError):
    pass


class LocalizationClock:
    def __init__(self, timeout=None, now=perf_counter_ns, on_start=None):
        self.timeout = timeout
        self.now = now
        self.on_start = on_start
        self.duration_ns = None
        self.started = None

    def __enter__(self):
        if self.started is not None:
            raise RuntimeError('localization timing may begin only once per attempt')
        if self.on_start is not None:
            self.on_start()
        if self.timeout is not None:
            self.previous_handler = signal.signal(signal.SIGALRM, self.expire)
        self.started = self.now()
        if self.timeout is not None:
            signal.setitimer(signal.ITIMER_REAL, self.timeout)
        return self

    def __exit__(self, _kind, _error, _traceback):
        elapsed = self.now() - self.started
        if self.timeout is not None:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.previous_handler)
        self.duration_ns = elapsed

    @staticmethod
    def expire(_signal, _frame):
        raise LocalizationTimeout('localization exceeded the fixed RCL window')
