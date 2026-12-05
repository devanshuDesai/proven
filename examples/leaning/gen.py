import numpy as np, json, os, sys
import sys
out = sys.argv[1] if len(sys.argv) > 1 else "data"
def save(name, x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    p = os.path.join(out, name); os.makedirs(p, exist_ok=True)
    x.tofile(os.path.join(p, "base.f32"))
    json.dump({"n": int(x.shape[0]), "d": int(x.shape[1])}, open(os.path.join(p, "meta.json"), "w"))
    print(name, x.shape)
rng = np.random.default_rng(7)
def clusters(n, d, c, csd, rsd, rng=rng):
    cen = rng.normal(0, csd, (c, d)); of = np.arange(n) % c
    return cen[of] + rng.normal(0, 1, (n, d)) * (rsd if np.isscalar(rsd) else rsd[of][:, None])
for d in [32, 33, 64, 96, 384]:
    save(f"tight_d{d}", clusters(20000, d, 40, 5.0, 0.05))
# mixed spreads: per-cluster sd log-uniform 0.01..3
sd = np.exp(rng.uniform(np.log(0.01), np.log(3), 60))
save("mixed_d64", clusters(20000, 64, 60, 5.0, sd))
save("mixed_d96", clusters(20000, 96, 60, 2.0, sd))
# centre leans, rows don't: wide clusters
save("wide_d64", clusters(20000, 64, 40, 5.0, 2.0))
# one dominant direction plus small isotropic noise
u = rng.normal(size=96); u /= np.linalg.norm(u)
t = rng.normal(0, 10, 20000)
save("dominant_d96", t[:, None] * u + rng.normal(0, 0.1, (20000, 96)))
# radial clusters: rows = centre * s (offset parallel to the centre) + tiny noise
cen = rng.normal(0, 5, (40, 64)); of = np.arange(20000) % 40
save("radial_d64", cen[of] * rng.uniform(0.5, 1.5, 20000)[:, None] + rng.normal(0, 0.05, (20000, 64)))
# clusters differing only in leading coordinates; trailing coords shared isotropic noise (centres near zero past the levels)
x = rng.normal(0, 0.3, (20000, 96)); x[:, :8] += rng.normal(0, 5, (40, 8))[of]
save("lead_only_d96", x)
# duplicates: 4000 points each 5 times, tight clusters
b = clusters(4000, 64, 40, 5.0, 0.05); save("dup_d64", np.repeat(b, 5, axis=0))
# huge and tiny norms
b = clusters(20000, 64, 40, 5.0, 0.05); save("huge_d64", b * 1e6); save("tiny_d64", b * 1e-6)
# offset clusters: all far from origin along one shared direction + tight clusters (centres lean along a common axis)
b = clusters(20000, 64, 40, 1.0, 0.05); save("shifted_d64", b + 50 * u[:64] / np.linalg.norm(u[:64]))
# hierarchical: 10 super clusters, each 20 sub clusters tight
sup = rng.normal(0, 5, (10, 64)); sub = sup[np.arange(200) % 10] + rng.normal(0, 0.5, (200, 64))
of = np.arange(20000) % 200; save("hier_d64", sub[of] + rng.normal(0, 0.05, (20000, 64)))
# isotropic gaussian (no clusters)
save("gauss_d64", rng.normal(size=(20000, 64)))
