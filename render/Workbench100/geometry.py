import ctypes as ct, sys, struct, time, os, concurrent.futures as futures
import numpy as np
from archive import State, root, N
from timeline import timeline, COUNT

P = ct.c_void_p
lib = ct.CDLL(str(root / "nets.so"))
lib.nets.argtypes = [P, P, ct.c_int, ct.c_float, ct.c_int, P, P, P, P]
lib.nets.restype = ct.c_int
s = State()
c = np.column_stack(
    (s.mass, s.theia, s.fe, s.layer, np.random.default_rng(119).uniform(-1.0, 1.0, N))
).astype("f4")


def sample(k, again=False):
    path = root / "geo" / f"{k:04d}.dat"
    shot, x, t = timeline(k)
    if path.exists() and not again:
        with path.open("rb") as stream:
            header = stream.read(20)
        if len(header) == 20 and abs(struct.unpack("<iiid", header)[3] - t) < 1e-5:
            return
    a = s.at(t)
    v = np.empty((120000, 9), "f4")
    f = np.empty((250000, 3), "i4")
    n = ct.c_int()
    h = np.empty(len(a), "f4")
    nv = lib.nets(
        a.ctypes.data,
        c.ctypes.data,
        N,
        t,
        shot == 6,
        v.ctypes.data,
        f.ctypes.data,
        ct.byref(n),
        h.ctypes.data,
    )
    if nv <= 0 or n.value <= 0 or not np.isfinite(v[:nv]).all():
        raise ValueError((k, nv, n.value))
    keep = (h < 1.06) & (np.einsum("ij,ij->i", a[:, :3], a[:, :3]) < 22**2)
    if shot == 6:
        keep &= a[:, 2] < 0.015
    sel = np.flatnonzero(keep)
    with path.with_suffix(".part").open("wb") as file:
        file.write(struct.pack("<iiid", nv, n.value, len(sel), t))
        file.write(v[:nv].tobytes())
        file.write(f[: n.value].tobytes())
        file.write(np.column_stack((a[sel, :7], h[sel], sel)).astype("f4").tobytes())
    path.with_suffix(".part").replace(path)
    return nv, n.value, len(sel)


if __name__ == "__main__":
    tic = time.perf_counter()
    if sys.argv[1:] and sys.argv[1] == "test":
        for k in [0, 380, 545, 700, 805, 900, 1100, 1240, 1310, 1620, 1860, 2010, 2290, 2399]:
            print(k, sample(k, True), "%.3fs" % (time.perf_counter() - tic), flush=True)
        sys.exit()
    workers = int(sys.argv[1]) if sys.argv[1:] else 3
    order = list(dict.fromkeys(list(range(0, COUNT, 12)) + [COUNT - 1] + list(range(COUNT))))
    with futures.ThreadPoolExecutor(workers) as pool:
        for j, o in enumerate(pool.map(sample, order)):
            if j % 100 == 99:
                print(j + 1, "%.2fs" % (time.perf_counter() - tic), o, flush=True)
