# Sparse direct benchmarks for Table 1

Use 64-bit Julia 1.11.5 with its bundled SuiteSparse libraries, Python 3 and
`gzip`. Prepare the ten graph files using the repository's data acquisition
script. The benchmark checks the input against the recorded archive hash or
the expected uncompressed payload hash.

Run the following commands from the `revision/` directory. Set `compj_data` to the graph input directory as in the main reproduction instructions.

```sh
julia --startup-file=no -t 1 benchmarks/exact/benchmark.jl --check
julia --startup-file=no -t 1 benchmarks/exact/pokec.jl --check
```

Reproduce the measured UMFPACK cases using one Julia session for the five
small graphs and separate sessions for the larger graphs:

```sh
julia --startup-file=no --history-file=no -t 10 benchmarks/exact/benchmark.jl \
    --rescore "$compj_data" FilmTrust AdolescentHealth Gnutella TwitterLists Google
for graph in Epinions Stanford Twitter cit-Patents; do
    julia --startup-file=no --history-file=no -t 10 benchmarks/exact/benchmark.jl \
        "$compj_data" "$graph"
done
```

Each `EXACT` line reports the elapsed time in seconds, the time rounded for
Table 1, the scaled original-system residual of the direct solve, the
maximum weight difference from the iterative reference, and that reference's
scaled residual. The timer includes transposed system assembly, factorization,
one solve, weight extraction and budget allocation. Input loading, warm-up,
garbage collection before the run, residual verification and the extra
intervention-topic solve are outside the timer. BLAS uses one thread.

On Pokec, the benchmark factors two shifted systems with KLU, using block
triangular form and a static degree ordering. The controller starts the
3,600-second limit at the beginning of operator assembly and stops the child
if the timed work exceeds it.

```sh
python3 benchmarks/exact/run_pokec.py "$compj_data"
```

The recorded Pokec run reached a peak physical memory footprint of about
30.3 GiB. It reached the time limit while factoring the first shift and
produced no exact solution. Its `>3600` table entry is a censored time.
The replay controller applies the time limit and does not monitor memory
pressure.

The records in [results/exact](../../results/exact) were collected on an
Apple M4 Max with 36 GB of main memory, using Julia 1.11.5. They contain:

- `summary.tsv` — the nine completed UMFPACK measurements and the censored
  Pokec entry used in Table 1.
- `small-rescoring.tsv` — direct and iterative scores for the same rerun
  allocations on the five smaller graphs, from the seeded `--rescore` runs.
  The fixed-tolerance Iterative rows are diagnostic. Table 1 uses the separate
  [certified Iterative runs](../../results/certified-iterative/results.tsv).
- `large-reference.tsv` — direct and iterative reference optima and direct
  intervention-topic diagnostics for the four larger completed cases.
- `large-display-checks.tsv` — conservative intervals for the exact-weight
  relative losses on those four graphs, multiplied by 1,000 as in Table 1.
  The intervals use each recorded allocation's budget spent, gain under the
  iterative reference, and the maximum observed difference between the
  direct and reference weights. A weight gap of `d` can change the gain
  by at most `d` times the spent budget, before a small rounding margin.
- `pokec-status.tsv` — the recorded KLU termination phase and time limit.
