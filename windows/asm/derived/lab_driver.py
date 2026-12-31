"""Local Windows-only CUDA Driver harness for untimed checks and isolated kernel studies."""
from contextlib import ExitStack
import ctypes as c
import numpy as np
from evaluate import check

P = c.c_void_p
U = c.c_uint32
Q = c.c_uint64
addr = c.byref


class Device(ExitStack):
    """Use the current process's primary context. Never reset a device or change driver settings."""
    def __init__(self):
        super().__init__()
        self.driver = c.WinDLL("nvcuda.dll")

    def call(self, name, *args):
        result = getattr(self.driver, "cu" + name)(*args)
        if result:
            desc = c.c_char_p()
            self.driver.cuGetErrorString(result, addr(desc))
            raise RuntimeError((name, result, desc.value))

    def __enter__(self):
        self.call("Init", 0)
        dev, n = c.c_int(), c.c_int()
        self.call("DeviceGet", addr(dev), 0)
        self.call("DeviceGetAttribute", addr(n), 16, dev)
        check(n.value == 46, "Expected the 46-SM board")
        ctx = P()
        self.call("DevicePrimaryCtxRetain", addr(ctx), dev)
        self.callback(self.call, "DevicePrimaryCtxRelease_v2", dev)
        try:
            self.call("CtxSetCurrent", ctx)
            self.callback(self.call, "CtxSetCurrent", P())
            return self
        except Exception:
            self.close()
            raise

    def array(self, data):
        a = np.ascontiguousarray(data)
        p = Q()
        self.call("MemAlloc_v2", addr(p), c.c_size_t(a.nbytes))
        self.callback(self.call, "MemFree_v2", p)
        self.call("MemcpyHtoD_v2", p, P(a.ctypes.data), c.c_size_t(a.nbytes))
        return p.value

    def download(self, p, shape, dtype=np.float32):
        a = np.empty(shape, dtype)
        self.call("MemcpyDtoH_v2", P(a.ctypes.data), Q(p), c.c_size_t(a.nbytes))
        return a

    def kernel(self, path, name, threads):
        mod, fn, live = P(), P(), c.c_int()
        self.call("ModuleLoad", addr(mod), c.c_char_p(str(path).encode()))
        self.callback(self.call, "ModuleUnload", mod)
        self.call("ModuleGetFunction", addr(fn), mod, c.c_char_p(name.encode()))
        self.call("OccupancyMaxActiveBlocksPerMultiprocessor", addr(live), fn, threads, Q(0))
        check(live.value >= 1, "One block per SM must be resident")
        return fn

    def event(self):
        ev = P()
        self.call("EventCreate", addr(ev), 0)
        self.callback(self.call, "EventDestroy_v2", ev)
        return ev

    def timed(self, fn, threads, args, iterations, increment, start, end):
        ptrs = (P * len(args))(*(c.addressof(v) for v in args))
        self.call("EventRecord", start, P())
        for _ in range(iterations):
            self.call("LaunchKernel", fn, 46, 1, 1, threads, 1, 1, 0, P(), ptrs, P())
            args[-1].value += increment
        self.call("EventRecord", end, P())
        self.call("EventSynchronize", end)
        ms = c.c_float()
        self.call("EventElapsedTime", addr(ms), start, end)
        return ms.value * 1000 / iterations
