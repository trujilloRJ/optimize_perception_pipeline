import torch
import time
from contextlib import nullcontext

class PipelineProfiler:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.timings = {}

    def profile_scope(self, name: str, use_cuda: bool = False):
        """Returns a timing context manager if enabled, else a no-op."""
        if not self.enabled:
            return nullcontext()
        
        return PipelineTimer(name, use_cuda=use_cuda, storage=self)

    def log_time(self, name, duration):
        if name not in self.timings:
            self.timings[name] = []
        self.timings[name].append(duration)

    def print_summary(self):
        if not self.enabled: return
        print("\n--- Performance Summary ---")
        for name, values in self.timings.items():
            avg = sum(values) / len(values)
            print(f"{name}: {avg:.2f} ms")

class PipelineTimer:
    def __init__(self, name: str, use_cuda: bool, storage: PipelineProfiler):
        self.name = name
        self.use_cuda = use_cuda
        self.storage = storage
        if self.use_cuda:
            self.starter = torch.cuda.Event(enable_timing=True)
            self.ender = torch.cuda.Event(enable_timing=True)

    def __enter__(self):
        self.start_cpu = time.perf_counter()
        if self.use_cuda:
            self.starter.record()
        return self

    def __exit__(self, *args):
        if self.use_cuda:
            self.ender.record()
            torch.cuda.synchronize()
            duration = self.starter.elapsed_time(self.ender)
        else:
            duration = (time.perf_counter() - self.start_cpu) * 1000
        
        self.storage.log_time(self.name, duration)