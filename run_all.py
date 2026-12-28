"""Run all variants x seeds in parallel.   python run_all.py --seeds 5 --steps 200000 --workers 4"""
import argparse, itertools
from multiprocessing import Pool
from train import train

def job(a):
    v, s, steps, shift, ev, out = a
    train(v, s, steps, shift, out, ev)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["ppo", "ppo_icm", "diayn", "hier_free", "hier", "full_nocount", "full", "full_replay", "full_mcmc"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--shift", type=int, default=100_000)
    ap.add_argument("--eval_every", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    jobs = [(v, s, a.steps, a.shift, a.eval_every, a.out) for s, v in itertools.product(range(a.seeds), a.variants)]
    with Pool(a.workers) as p:
        p.map(job, jobs, chunksize=1)
