import subprocess, sys, re, itertools, concurrent.futures as cf
import os
R = os.environ.get("REVIEW", "/home/user/proven-review")  # holds data/, t-base/, t-head/
def run(which, ds, extra, proof):
    cmd = [f"{R}/t-{which}/release/examples/stress2", f"{R}/data/{ds}"] + extra + ([] if proof else ["--noproof"])
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode: return {"err": p.stderr[-300:]}
    res = {}; bad = 0
    for line in p.stdout.splitlines():
        m = re.match(r"k\s*(\d+): (.*)", line)
        if m:
            for item in m.group(2).split():
                pr, rest = item.split(":", 1); f = rest.split("/")
                res[(int(m.group(1)), int(pr))] = (int(f[0]), int(f[1]), int(f[2]), int(f[3][1:]), int(f[4][1:]))
        m = re.match(r"bounds violations (\d+)", line)
        if m: bad = int(m.group(1))
    res["bad"] = bad
    return res
def job(ds, extra):
    b = run("base", ds, extra, False); h = run("head", ds, extra, True)
    if "err" in b or "err" in h: return f"{ds} {' '.join(extra)} ERR {b.get('err')} {h.get('err')}"
    keys = sorted(k for k in b if k != "bad")
    worse = [(k, b[k][0], h[k][0]) for k in keys if h[k][0] < b[k][0]]
    below = [(k, h[k][0], h[k][1], h[k][3]) for k in keys if h[k][0] < h[k][1]]
    hand = [(k, b[k][4], h[k][4]) for k in keys if h[k][4] > max(1.5 * b[k][4], b[k][4] + 20)]
    s = f"{ds} {' '.join(extra)}: worse {worse} | bad {b['bad']},{h['bad']}"
    s += f"\n   below-proof(head) {[(k, f, p) for (k, f, p, _) in below]}"
    s += f"\n   found base>head " + " ".join(f"{k[0]}/{k[1]}:{b[k][0]}>{h[k][0]}(pf{h[k][1]},h{b[k][4]}>{h[k][4]})" for k in keys)
    return s
if __name__ == "__main__":
    dss = sys.argv[1].split(","); opts = [o.split() for o in sys.argv[2].split(";")]; common = sys.argv[3].split() if len(sys.argv) > 3 else []
    with cf.ThreadPoolExecutor(int(__import__('os').environ.get("J", "2"))) as ex:
        futs = [ex.submit(job, ds, o + common) for ds in dss for o in opts]
        for f in futs: print(f.result(), flush=True)
