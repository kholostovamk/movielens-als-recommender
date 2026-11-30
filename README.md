# Movie Recommender with Matrix Factorization

DS5020 final project, Fall 2026. Team members are Aarav Jain, Madhu Vadhani Madasamy and Margarita Kholostova.

## What this project does

We have a table of movie ratings where one row is one user and one column is one movie. Most cells are empty because each person rates only a few movies (only 6.3% of the cells have a rating). We want to guess the empty cells, so that we can recommend movies a person has not seen yet but would probably like. To do this we write the big table as a product of two thin tables U and V (matrix factorization) and find U and V with alternating least squares (ALS). Then we compare ALS with a simpler method, the truncated SVD. So in the end we can say how well each method guesses ratings that were hidden from it.

## Folders

| Folder | What is inside |
|---|---|
| `src/` | all Python code |
| `notebooks/` | `final.ipynb` runs the final results and is our demo (about 15 seconds). `iteration2.ipynb` explores the data and the simulation step by step |
| `data/` | the dataset (not in git, see below) |
| `figures/` | plots made by the code |
| `docs/` | report PDFs (`report_iteration2.pdf`, `report_iteration3.pdf`), each member's LaTeX part, and the Excel plan |

## How to get the data

The raw data is not stored in git because the rules ask us to keep large raw files out. Download it once from the project folder with the commands below.

```
mkdir -p data/raw && cd data/raw
curl -O https://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
```

After this the files are in `data/raw/ml-100k/`, so the code can find them.

### About the dataset and its license

| | |
|---|---|
| Name | MovieLens 100K |
| Made by | GroupLens Research, University of Minnesota |
| Link | https://grouplens.org/datasets/movielens/100k/ |
| Size | 100,000 ratings (1 to 5 stars) from 943 users on 1,682 movies, every user rated at least 20 movies |
| Collected | September 1997 to April 1998 on the MovieLens website |
| License | free for research use. We may not say GroupLens supports our work, we must cite the paper below, we may not share the data ourselves, and we may not use it to make money. The full text is in `data/raw/ml-100k/README` after the download |
| Citation | F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19. https://doi.org/10.1145/2827872 |

Because the license does not let us share the data, this is one more reason the raw files are not in git.

## How to run

We use only numpy, pandas and matplotlib. Install them once with `pip install -r requirements.txt` (we tested these versions on Python 3.14). To open the notebooks you also need Jupyter (`pip install jupyter`). The fastest way to see the final results is to open `notebooks/final.ipynb` and run all cells (about 15 seconds). It does one ALS step on the 3 by 3 example, loads the split, gives the baselines, runs our ALS at the best setting and checks it against numpy, and then has two demo cells: change k and lambda, and see the top 5 movies we recommend to one user. `notebooks/iteration2.ipynb` shows the data and the simulation step by step. The scripts below are a quick check from the terminal (run them from the project folder).

| Command | What it does |
|---|---|
| `python src/load_data.py` | loads MovieLens 100K and builds the rating matrix R, prints its size |
| `python src/simulate.py` | builds a rating matrix where we know the true answer, hides 70% of it, runs ALS and prints the checks |
| `python src/small_example.py` | Iteration 3: one full ALS step on a 3 by 3 matrix with exact fractions |
| `python src/verify_small_example.py` | Iteration 3: checks the small example a second way with numpy |
| `python src/check_simulation.py` | Iteration 3: our ALS against the truth and against numpy, bigger matrices, stress test |
| `python src/run_real.py` | Iteration 3: train on `u1.base`, test on `u1.test`, baselines, every k and lambda, numpy check (about 2 minutes) |
| `python src/check_als_steps.py` | Iteration 3: every small system of one ALS step against `numpy.linalg.solve`, J after every half step on the simulation and on MovieLens, and where the simulation error comes from (about 10 seconds) |
| `python src/time_als.py` | time and memory of one full ALS run on `u1.base`, ours against numpy, for k = 2 and k = 20 (about 30 seconds) |

All scripts use seed 0, so every run gives the same numbers. The last digits of the tiny differences (numbers like `1e-15`) can change from one computer to another, because they are rounding error.

### What you should see (Iteration 3)

| Script | Main numbers it prints | Figure it saves |
|---|---|---|
| `small_example.py` | U = (2, 2, 3), V = (5/3, 13/14, 17/14), J goes from 39 to 212/7, guesses 13/7 and 17/7 for the 2 missing cells | none |
| `verify_small_example.py` | numpy and `methods.py` give the same U and V as the fractions | none |
| `check_simulation.py` | RMSE 0.147 on the hidden cells (filled SVD 1.394), slope -1.08 over sizes, stress test passes down to 20% known | `simulation_error_vs_size.png`, `stress_test_known_share.png` |
| `run_real.py` | best test RMSE 0.940 at k = 2, lambda = 1 (movie mean 1.033), same as numpy to 10 digits | `real_test_rmse.png`, `real_objective.png` |
| `check_als_steps.py` | all 2,805 systems match numpy to about 1e-15, J never increases in 200 half steps, slope -0.63 with lambda = 0.01 | `objective_half_steps.png` |

## Time and memory cost

**Flops.** One round of ALS costs about 4|Ω|k(k+1) flops to build the small systems plus (n_u + n_i)(2/3 k³ + 2k²) to solve them (Iteration 2 report, algorithm section). The first part grows with the number of known ratings, not with the size of the full table. So ALS stays cheap on a table that is 93.7% empty.

**Measured** with `python src/time_als.py` on `u1.base` (943 × 1682, 80,000 known cells, 50 steps) on an Apple M4 Pro. The seconds change from one computer to another.

| | k = 2 | k = 20 |
|---|---|---|
| flops for 50 steps | 9.8e7 | 7.5e9 |
| our ALS (`my_als`) | 1.4 s | 21.3 s |
| ALS with `numpy.linalg.solve` | 1.2 s | 2.1 s |

The filled SVD baseline takes 0.1 s, because it is one call to numpy.

**Why our ALS is slower at k = 20.** `my_gauss_solve` does the elimination with Python loops, about k³ steps for one system, and there are 2,625 systems in each step. numpy does the same steps in compiled code. We keep our loops on purpose, because the project asks us to build the method ourselves, and `check_als_steps.py` shows both give the same answer to about 1e-15. At k = 2, the best setting, the two are almost the same speed.

**Memory.**

| What | Size |
|---|---|
| R as a full table (943 × 1682 numbers) | 12.1 MB |
| mask (true or false for each cell) | 1.5 MB |
| only the 80,000 known cells (rating, user, movie) | 1.2 MB |
| U and V for k = 20 | 0.4 MB |

We keep R as a full table because it is small here and the code stays simple. For a much bigger data set we would store only the known cells (a sparse matrix), which is about 10 times less memory here.

## Who did what

| Part | Owner |
|---|---|
| Data loading and description, simulation check, repository | Margarita |
| Notation, assumptions, derivations Q2 to Q5 (math) | Madhu |
| Algorithm as numbered steps with sizes and operation counts, Overleaf report, check of the data, simulation, notation and Q2 to Q5 parts | Aarav |

The full Iteration 2 report is `docs/report_iteration2.pdf`. Each section of the report names its owner and its checker, and Margarita leads Iteration 2.

### Iteration 3

| Part | Owner | Checker |
|---|---|---|
| Small worked example (Q1), `small_example.py`, `verify_small_example.py` | Madhu | Margarita, Aarav |
| ALS from scratch (`methods.py`), simulation test, real data, SVD baseline, test RMSE grid, verification table | Margarita | Aarav, Madhu |
| Q2 and Q5 write-up, `check_als_steps.py` (every system against numpy, J after every half step), README, Iteration 3 report PDF | Aarav | Madhu, Margarita |

The full Iteration 3 report is `docs/report_iteration3.pdf`.
