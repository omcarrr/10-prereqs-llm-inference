import time

t0=time.perf_counter()

sum(range(1_000_000))
print(f"{(time.perf_counter()-t0)*1000} ms")