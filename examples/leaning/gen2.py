import numpy as np, json, os
import sys
out = sys.argv[1] if len(sys.argv) > 1 else "data"
def save(name, x):
    x = np.ascontiguousarray(x, dtype=np.float32); p = os.path.join(out, name); os.makedirs(p, exist_ok=True)
    x.tofile(os.path.join(p, "base.f32")); json.dump({"n": int(x.shape[0]), "d": int(x.shape[1])}, open(os.path.join(p, "meta.json"), "w")); print(name, x.shape)
rng = np.random.default_rng(11)
n = 20000; of = np.arange(n) % 40
for d in [64, 96]:
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    cen = rng.normal(0, 1, (40, d))
    save(f"domclust_d{d}", rng.normal(0, 10, n)[:, None] * u + cen[of] + rng.normal(0, 0.05, (n, d)))
# one dominant direction, rows tight around a line but clusters along it (centres lean along u)
d = 64; u = rng.normal(size=d); u /= np.linalg.norm(u)
save("line_clust_d64", rng.choice(np.linspace(-30, 30, 40), n)[:, None] * u + rng.normal(0, 0.05, (n, d)) + rng.normal(0, 0.3, (40, d))[of])
# centres near the mean: each cluster is two tight blobs symmetric about the mean (list centre lands near 0 if both blobs fall in one list)
c = rng.normal(0, 5, (20, d)); sign = np.where(rng.random(n) < 0.5, 1, -1)
save("sym_d64", c[np.arange(n) % 20] * sign[:, None] + rng.normal(0, 0.05, (n, d)))
# tight clusters with outlier rows that point away from their centre
x = rng.normal(0, 5, (40, d))[of] + rng.normal(0, 0.05, (n, d)); m = rng.random(n) < 0.05
x[m] += rng.normal(0, 3, (m.sum(), d)); save("outlier_d64", x)
# rank-6 in 96 plus tight noise (low intrinsic dim)
save("rank6_d96", rng.normal(size=(n, 6)) @ rng.normal(size=(6, 96)) + rng.normal(0, 0.01, (n, 96)))
# 8 dims tight clusters (single level: control)
save("tight_d8", rng.normal(0, 5, (40, 8))[of] + rng.normal(0, 0.05, (n, 8)))
# many small clusters (2000 clusters of 10)
save("tiny_clusters_d64", rng.normal(0, 5, (2000, d))[np.arange(n) % 2000] + rng.normal(0, 0.05, (n, d)))
# anisotropic tight clusters: spread 1.0 along one random direction per cluster, 0.02 elsewhere
dirs = rng.normal(size=(40, d)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
save("aniso_d64", rng.normal(0, 5, (40, d))[of] + rng.normal(0, 1.0, n)[:, None] * dirs[of] + rng.normal(0, 0.02, (n, d)))
