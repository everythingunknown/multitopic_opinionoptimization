include("common.jl")

const DATASETS = [
    ("Google", "google-modern.txt.gz", 23_628, 39_242),
    ("Epinions", "soc-Epinions1.txt.gz", 75_879, 508_837),
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797),
]

const REUSE_DATASETS = [DATASETS...,
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]

function iterative_weights(A, C, tolerance)
    sys = ScaledSystem(A,C,1)
    stop = sys.n * tolerance
    result = bicgstab_solve(sys, stop; maxiter=MAXITER)
    y = result.y
    r = similar(y)
    residual = true_residual!(r, sys, y)
    if !isfinite(residual) || residual > max(sys.n, stop)
        fill!(y, 0)
        copyto!(r, sys.rhs)
        residual = sys.n
    end
    sweeps = 0
    while residual > stop
        y .+= r
        residual = true_residual!(r, sys, y)
        sweeps += 1
        isfinite(residual) && sweeps < 20_000 || error("Jacobi fallback missed the residual tolerance")
    end
    return weight_slice(sys, y, 2), residual / sys.n, result.iterations, sweeps
end

function comparison_cases()
    return [
        ("Fixed", topic_matrix()),
        ("Negative", [0.35 -0.65; -0.80 0.20]),
        ("Complex", [0.45 -0.55; 0.55 0.45]),
        ("Gaussian", random_topics()[8]),
    ]
end

function run_walk_comparison(data_dir, output_dir, repetitions, samples)
    repetitions > 0 && samples > 0 || error("Positive trial and sample counts required")
    BLAS.set_num_threads(1)
    cases = comparison_cases()
    methods = [:Signed, :Shared, :Tail, :ReducedTail]
    warm = synthetic_graph(30, 4)
    for method in methods
        measure_common_walk(method, warm, cases[1][2], zeros(30), 1000, 718)
    end
    mkpath(output_dir)
    open(joinpath(output_dir, "topic-matrices.tsv"), "w") do io
        printrow(io, ("case", "k", "row", "column", "value"))
        for (case, C) in cases, j in axes(C, 2), i in axes(C, 1)
            printrow(io, (case, size(C, 1), i, j, C[i,j]))
        end
    end
    open(joinpath(output_dir, "trials.tsv"), "w") do raw
        printrow(raw, ("graph", "case", "k", "method", "trial", "walks", "survival", "seconds",
                       "weight_gap", "relative_gain_loss", "reference_residual_over_n"))
        open(joinpath(output_dir, "summary.tsv"), "w") do summary
            printrow(summary, ("graph", "case", "k", "method", "repetitions", "walks", "survival",
                               "median_seconds", "median_weight_gap", "median_relative_gain_loss"))
            for (index, (label, file, n, m)) in enumerate(REUSE_DATASETS)
                label in COMMON_NETWORKS || continue
                A = read_snap(joinpath(data_dir, file), n, m)
                opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
                for (case, C) in cases
                    ref, bound, _, _ = iterative_weights(A, C, REFERENCE_ETA)
                    @assert bound <= REFERENCE_ETA
                    optimum = dot(ref, allocate_budget(ref, opinions))
                    @assert optimum > BUDGET * bound
                    rows = Dict(method => NTuple{5,Float64}[] for method in methods)
                    for trial in 1:repetitions, method in circshift(methods, trial - 1)
                        seed = SAMPLE_SEED + 100_000index + 1000trial
                        run = measure_common_walk(method, A, C, opinions, samples, seed)
                        gap = norm(run.weights - ref, Inf)
                        loss = max(0.0, optimum - dot(ref, run.allocation)) / optimum
                        values = (run.walks, run.survival, run.elapsed, gap, loss)
                        push!(rows[method], values)
                        printrow(raw, (label, case, size(C, 1), method, trial, values..., bound))
                        flush(raw)
                    end
                    for method in methods
                        medians = (median(getindex.(rows[method], j)) for j in 1:5)
                        printrow(summary, (label, case, size(C, 1), method, repetitions, medians...))
                    end
                    flush(summary)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    data_dir, output_dir, repetitions, samples = ARGS
    run_walk_comparison(data_dir, output_dir, parse(Int, repetitions), parse(Int, samples))
end
