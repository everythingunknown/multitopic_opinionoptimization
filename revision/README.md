# Cross-topic opinion optimization experiments

This directory accompanies the revised manuscript *Opinion Optimization in Social Networks with Multidimensional Interdependent Topics*. It contains the Julia implementations, benchmark scripts, and measured results for the revised experiments.

## Setup

Run the commands below from this directory. The experiments used Julia 1.11.5 on an Apple M4 Max with 36 GB of memory. The core benchmarks use Julia standard libraries and the `gzip` command. The download and figure scripts use Python 3.9 or newer. Compiling the figure requires XeLaTeX with PGFPlots.

```sh
julia --startup-file=no --history-file=no -t 1 scripts/check.jl
julia --startup-file=no --history-file=no -t 1 benchmarks/allocation/benchmark.jl --check
julia --startup-file=no --history-file=no -t 1 benchmarks/walks/common_walks.jl --check
```

The ten SNAP and KONECT inputs are listed in [the data manifest](data/sources.tsv), with source and edge-list checksums. The download script verifies existing inputs and downloads any missing ones. The benchmarks use directed unit-weight edges, retain all vertices, and remove self-loops.

```sh
compj_data="$PWD/inputs"
python3 scripts/fetch_data.py "$compj_data"
python3 scripts/fetch_data.py "$compj_data" --verify-only
```

To reconstruct the three normalized KONECT edge lists from already downloaded archives, run `python3 scripts/rebuild_extra_graphs.py "$compj_data" --archives-dir /path/to/archives`. Archive names are `<dataset>.konect.tar.bz2`, where `<dataset>` is the output filename without `.txt.gz`.

## Manuscript experiments

Write new results to `runs/`. The matching files in [`results/`](results/) record the runs used in the paper.

| Manuscript item | Recorded results |
| --- | --- |
| Tables 1 and 2, allocation loss and sampling budgets | [`results/allocation/summary.tsv`](results/allocation/summary.tsv) |
| Table 1, Iterative runtimes and stopping criteria | [`results/certified-iterative/results.tsv`](results/certified-iterative/results.tsv) |
| Table 1, sparse direct solver times and cross-check | [Exact benchmark instructions](benchmarks/exact/README.md) |
| Table 3, iterative solvers at a common tolerance | [`results/solvers/paper-networks-results.tsv`](results/solvers/paper-networks-results.tsv) |
| Figure 2, running time as the number of topics grows | [`results/topic-scaling/`](results/topic-scaling/) |
| Section 9, effect of the topic matrix on random-walk sampling | [`results/walks/`](results/walks/) |

```sh
mkdir -p runs
julia --startup-file=no --history-file=no -t 10 benchmarks/allocation/benchmark.jl "$compj_data" runs/allocation
julia --startup-file=no --history-file=no -t 1 benchmarks/certified-iterative/benchmark.jl "$compj_data" > runs/certified-iterative.tsv
julia --startup-file=no --history-file=no -t 1 benchmarks/solvers/paper_networks.jl "$compj_data" 3 runs/solvers
julia --startup-file=no --history-file=no -t 1 benchmarks/topic-scaling/benchmark.jl "$compj_data" runs/topic-scaling iterative
julia --startup-file=no --history-file=no -t 10 benchmarks/topic-scaling/benchmark.jl "$compj_data" runs/topic-scaling sampling
julia --startup-file=no --history-file=no -t 10 benchmarks/walks/benchmark.jl "$compj_data" runs/walks 3 20000000
```

For Table 1, use the sampling rows with 2,000 forests and 20 million nominal walks. The displayed relative-loss column uses `1000 * relative_loss`. Table 2 uses the sampling rows at all three budgets and the `weight_gap_inf` column. Table 3 reports median total runtime and the maximum observed weight gap at the common stopping tolerance. The topic matrix comparison uses the `ReducedTail` rows for the `Fixed` and `Complex` cases.

The Iterative runs in Table 1 and Figure 2 check for a certified optimal allocation and a weight error at most `1e-10` after each BiCGSTAB step, up to 5,000 steps. The logs record the stop, the residual bound, and the budget spent. The Table 1 verifier uses the exact decimal coefficients of the default two-topic matrix. The topic-count verifier encloses coefficients from the exact row normalization of the archived Gaussian draws. Both use unit-weight graph inputs.

To regenerate Figure 2 from the recorded times, run the following. Substitute `runs/topic-scaling` for fresh measurements.

```sh
mkdir -p runs/figures
python3 scripts/render_scaling.py results/topic-scaling figures/runtime-by-k.tex runs/figures/runtime-by-k.tex
cd runs/figures && latexmk -xelatex runtime-by-k.tex
```

## Additional solver and sampling experiments

The results include comparisons of the spectral and full-system iterative solvers, and of independent and shared forest samples. Run these commands from this directory to reproduce them.

```sh
julia --startup-file=no --history-file=no -t 1 benchmarks/spectral/benchmark.jl "$compj_data" 5 runs/spectral
julia --startup-file=no --history-file=no -t 10 benchmarks/modal-forests/benchmark.jl "$compj_data" 3 2000 runs/modal-forests Epinions Stanford
```

Recorded results are in [`results/spectral/`](results/spectral/) and [`results/modal-forests/`](results/modal-forests/).
