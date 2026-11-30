#time and memory cost of our als on the real data
#we time one full run (50 steps) of our als and of the numpy als, and the svd baseline
#run it from the project folder with   python src/time_als.py
#the seconds depend on the computer, the flop counts do not

#time.perf_counter is a clock for measuring how long code takes
import time

import numpy as np

#our own functions from src/methods.py
from methods import my_als
#iteration 2 functions, als there uses numpy.linalg.solve
from simulate import als, svd_baseline
from load_data import build_rating_matrix, load_ratings

#settings, the same as in run_real.py
ITERS = 50
SEED = 0
LAM = 1.0
K_VALUES = [2, 20]


#flops for one round of als from the iteration 2 report (without computing J)
#4 |omega| k (k + 1) to build the small systems, (n_u + n_i)(2/3 k^3 + 2 k^2) to solve them
def flops_one_round(n_known, nu, ni, k):
    build = 4 * n_known * k * (k + 1)
    solve = (nu + ni) * (2 / 3 * k ** 3 + 2 * k ** 2)
    return build + solve


#runs the function once and returns how many seconds it took
def seconds(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


if __name__ == "__main__":
    R, mask = build_rating_matrix(load_ratings("u1.base"))
    nu, ni = R.shape
    n_known = int(mask.sum())
    print(f"u1.base   {nu} by {ni}   known cells {n_known}   {ITERS} steps")
    print()

    #memory   one float64 number takes 8 bytes and one true or false takes 1 byte
    #2**20 bytes is one megabyte (MB)
    print("memory")
    print(f"  R as a full table    {R.nbytes / 2**20:6.2f} MB")
    print(f"  mask                 {mask.nbytes / 2**20:6.2f} MB")
    print(f"  only the known cells {n_known * (8 + 4 + 4) / 2**20:6.2f} MB   (rating + user + movie numbers)")
    for k in K_VALUES:
        print(f"  U and V for k = {k:2d}   {(nu + ni) * k * 8 / 2**20:6.2f} MB")
    print()

    print("time for one full run")
    for k in K_VALUES:
        flops = ITERS * flops_one_round(n_known, nu, ni, k)
        t_mine = seconds(lambda: my_als(R, mask, k=k, lam=LAM, iters=ITERS, seed=SEED))
        t_lib = seconds(lambda: als(R, mask, k=k, lam=LAM, iters=ITERS, seed=SEED))
        print(f"  k = {k:2d}   flops {flops:.2e}   our als {t_mine:6.1f} s   numpy als {t_lib:6.1f} s")
    t_svd = seconds(lambda: svd_baseline(R, mask, k=2))
    print(f"  filled SVD (one numpy svd of the full table)   {t_svd:6.1f} s")
