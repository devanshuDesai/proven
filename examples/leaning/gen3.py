import numpy as np, json, os
import sys
out = sys.argv[1] if len(sys.argv) > 1 else "data"
def save(name, x):
    x = np.ascontiguousarray(x, dtype=np.float32); p = os.path.join(out, name); os.makedirs(p, exist_ok=True)
    x.tofile(os.path.join(p, "base.f32")); json.dump({"n": int(x.shape[0]), "d": int(x.shape[1])}, open(os.path.join(p, "meta.json"), "w")); print(name, x.shape)
rng = np.random.default_rng(5); n = 20000
for d in [33, 64, 96]:
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    for s in [0.3, 1.0, 3.0]:
        save(f"dom{s}_d{d}", rng.normal(0, 10, n)[:, None] * u + rng.normal(0, s, (n, d)))
# dominant direction with a mean offset along it (all rows on one side): centres lean along u for every list
d = 64; u = rng.normal(size=d); u /= np.linalg.norm(u)
save("domoff_d64", (20 + np.abs(rng.normal(0, 10, n)))[:, None] * u + rng.normal(0, 1.0, (n, d)))
# decaying spectrum (power law), like embeddings
d = 96; sc = (np.arange(1, d + 1) ** -0.7); save("power_d96", rng.normal(size=(n, d)) * sc @ np.linalg.qr(rng.normal(size=(d, d)))[0])
d = 384; sc = (np.arange(1, d + 1) ** -0.7); save("power_d384", rng.normal(size=(n, d)) * sc @ np.linalg.qr(rng.normal(size=(d, d)))[0])
# clustered power law
d = 96; cen = rng.normal(size=(200, d)) * sc[:d] * 3; save("powclust_d96", (cen[np.arange(n) % 200] + rng.normal(size=(n, d)) * sc[:d] * 0.5) @ np.linalg.qr(rng.normal(size=(d, d)))[0])
