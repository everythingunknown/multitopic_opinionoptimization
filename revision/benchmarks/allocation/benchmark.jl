# julia --startup-file=no --history-file=no -t 10 benchmark.jl DATA_DIR [OUTPUT_DIR] [NETWORK...]
# julia --startup-file=no --history-file=no -t 1 benchmark.jl --check
include(joinpath(@__DIR__, "..", "walks", "common_walks.jl"))

const ALLOCATION_DATASETS = [
    ("FilmTrust", "librec-filmtrust-trust.txt.gz", 874, 1_853),
    ("AdolescentHealth", "moreno_health.txt.gz", 2_539, 12_969),
    ("Gnutella", "p2p-Gnutella08.txt.gz", 6_301, 20_777),
    ("TwitterLists", "ego-twitter.txt.gz", 23_370, 33_101),
    ("Google", "google-modern.txt.gz", 23_628, 39_242),
    ("Epinions", "soc-Epinions1.txt.gz", 75_879, 508_837),
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797),
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]
const ALLOCATION_FOREST_BUDGETS = (100, 500, 2_000)
const ALLOCATION_WALK_BUDGETS = (200_000, 2_000_000, 20_000_000)
# Slot 2 preserves the historical sampling seeds and sparse-direct rescoring.
const ALLOCATION_CONFIGS = [
    ("Reference", 0), ("Iterative", 0),
    [("Forest", samples) for samples in ALLOCATION_FOREST_BUDGETS]...,
    [("RandomWalk", samples) for samples in ALLOCATION_WALK_BUDGETS]...,
]
const SAMPLING_RUNS = [(i, method, samples)
    for (i, (method, samples)) in enumerate(ALLOCATION_CONFIGS) if method != "Iterative"]
const ALLOCATION_COLUMNS = (
    "graph", "n", "raw_m", "m", "method", "nominal_samples", "actual_samples", "survival", "time_s",
    "weight_gap_inf", "squared_weight_gap", "residual_over_n", "reference_residual_over_n",
    "q_reference_residual_over_n", "bicg_iters", "jacobi_sweeps", "reference_optimum", "gain",
    "loss", "relative_loss", "q_equilibrium_change", "q_innate_mean_change", "budget_spent", "seed",
)

function allocation_weights(A, C, p, q, tolerance)
    sys = ScaledSystem(A, C, p)
    threshold = sys.n * tolerance
    result = bicgstab_solve(sys, threshold; maxiter=MAXITER)
    y = result.y
    r = similar(y)
    residual = true_residual!(r, sys, y)
    if !isfinite(residual) || residual > max(sys.n, threshold)
        fill!(y, 0)
        copyto!(r, sys.rhs)
        residual = sys.n
    end
    sweeps = 0
    while residual > threshold
        previous = residual
        y .+= r
        residual = true_residual!(r, sys, y)
        sweeps += 1
        isfinite(residual) && residual < previous ||
            error("Jacobi fallback stopped at residual/n = $(residual / sys.n) for tolerance $tolerance")
    end
    return (; weights=weight_slice(sys, y, q), residual=residual / sys.n, iterations=result.iterations, sweeps)
end

function measure_allocation(method, A, C, opinions, samples, seed)
    GC.gc()
    start = time_ns()
    estimate = if method == "Reference" || method == "Iterative"
        tolerance = method == "Reference" ? REFERENCE_ETA : ETA
        result = allocation_weights(A, C, 1, 2, tolerance)
        (; result..., actual_samples=0, survival="NA")
    elseif method == "Forest"
        weights = PaperSampling.forest_weights(A, C, 1, 2, samples, seed)
        (; weights, actual_samples=samples, survival="NA", residual="NA", iterations="NA", sweeps="NA")
    elseif method == "RandomWalk"
        result = shared_walk_weights(A, C, 1, 2, samples, seed; steps=PREFIX_LENGTH, matched_variance=true)
        (; result.weights, actual_samples=result.walks, result.survival,
            residual="NA", iterations="NA", sweeps="NA")
    else
        error("Unknown allocation method $method")
    end
    allocation = allocate_budget(estimate.weights, opinions)
    seconds = (time_ns() - start) / 1e9
    spent = sum(abs, allocation)
    @assert all(isfinite, estimate.weights) && spent <= BUDGET + 1e-10
    @assert all(i -> -1-1e-12 <= opinions[i] + allocation[i] <= 1+1e-12, eachindex(opinions))
    return (; estimate..., allocation, seconds, spent)
end

function allocation_metrics(run, target, intervention)
    signed_gain = dot(target.weights, run.allocation)
    optimum = dot(target.weights, target.allocation)
    loss = optimum - signed_gain
    @assert loss >= -64eps(Float64)*max(1.0, abs(optimum))
    loss = max(0.0, loss)
    gap = run.weights - target.weights
    return (; optimum, signed_gain, loss, relative_loss=optimum > 0 ? loss / optimum : "NA",
        weight_gap_inf=norm(gap, Inf), squared_weight_gap=sum(abs2, gap),
        q_equilibrium_change=dot(intervention.weights, run.allocation),
        q_innate_mean_change=sum(run.allocation) / length(run.allocation))
end

function check_allocation()
    BLAS.set_num_threads(1)
    A = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.2, 0.8, 0.9, 0.3], 4, 4)
    C = topic_matrix(2)
    opinions = [-0.5, 0.0, 0.25, 0.75]
    target = measure_allocation("Reference", A, C, opinions, 0, 617)
    intervention = allocation_weights(A, C, 2, 2, REFERENCE_ETA)
    n = size(A, 1)
    H = Diagonal(1 .+ vec(sum(A; dims=2)))
    full = transpose(kron(Matrix{Float64}(I, 2, 2), H) - kron(C, Matrix(A)))
    for (topic, run) in enumerate((target, intervention))
        rhs = zeros(2n)
        rhs[(topic-1)*n+1:topic*n] .= 1
        exact = (full \ rhs)[n+1:2n] ./ n
        @assert norm(run.weights - exact, Inf) <= REFERENCE_ETA
        @assert run.residual <= REFERENCE_ETA
    end
    for (method, count) in (("Forest", 30), ("RandomWalk", 30))
        run = measure_allocation(method, A, C, opinions, count, 617)
        stats = allocation_metrics(run, target, intervention)
        @assert abs(stats.q_equilibrium_change - dot(intervention.weights, run.allocation)) < 1e-15
    end
    println("Allocation checks passed: both reference solves, both sampling methods, signed gain and side effect.")
end

function completed_allocations(path)
    done = Set{Tuple{String,String,Int}}()
    isfile(path) || return done
    open(path) do input
        Tuple(split(readline(input), '\t')) == ALLOCATION_COLUMNS || error("Existing result schema differs")
        for line in eachline(input)
            row = split(line, '\t')
            length(row) == length(ALLOCATION_COLUMNS) || error("Incomplete result row: $line")
            push!(done, (String(row[1]), String(row[5]), parse(Int, row[6])))
        end
    end
    return done
end

function write_allocation_info(outdir, C)
    path = joinpath(outdir, "run-info.txt")
    isfile(path) && return
    open(path, "w") do out
        println(out, "Julia ", VERSION, ", ", Sys.ARCH, ", ", first(Sys.cpu_info()).model)
        println(out, "One measured run per configuration. Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads(), ".")
        println(out, "Sampling runs use up to 10 workers. Reference solves use one thread.")
        println(out, "C = ", C, ", p = 1, q = 2, budget = ", BUDGET, "; q-opinions are uniform on [-1,1].")
        println(out, "Forest budgets ", ALLOCATION_FOREST_BUDGETS, "; RandomWalk nominal budgets ", ALLOCATION_WALK_BUDGETS, ".")
        println(out, "RandomWalk uses prefix s=", PREFIX_LENGTH, ", T=ceil(nominal_samples * survival) when survival > 0.")
        println(out, "Reference solves use matrix-free BiCGSTAB with Jacobi as a fallback.")
        println(out, "The original residual/n is checked against ", REFERENCE_ETA, " for both reference topics.")
        println(out, "For Table 1, use the Iterative results in results/certified-iterative/results.tsv and the direct-solver results in results/exact/summary.tsv.")
        println(out, "End-to-end time includes operator or sampler setup, weight computation and budget allocation.")
        println(out, "Excludes input loading, compilation warm-up, pre-run GC, and evaluation against the reference.")
        println(out, "Gain is the signed target reference weight vector dotted with the returned allocation.")
        println(out, "The reference allocation maximizes that reference objective. Its true gain error is at most budget times reference_residual_over_n in exact arithmetic.")
        println(out, "q_equilibrium_change is the effect on topic q's average equilibrium opinion for the same allocation.")
        println(out, "q_innate_mean_change is the average innate intervention on q; positive indicates an increase.")
        println(out, "Opinion seed is ", C_SEED, " + graph index. Sampling seed is ", SAMPLE_SEED, " + 100000 * graph index + 1000 * configuration index in ALLOCATION_CONFIGS.")
        println(out, "Names, graph indices, and expected raw input sizes are in benchmarks/allocation/benchmark.jl.")
        println(out, "Self-loops are removed. Zero-out-degree vertices absorb immediately without artificial self-loops.")
    end
end

function run_allocations(data_dir, output_dir, labels)
    Threads.nthreads() == 10 || error("Run measured allocations with -t 10")
    BLAS.set_num_threads(1)
    selected = filter(graph -> first(graph) in labels, ALLOCATION_DATASETS)
    Set(first.(selected)) == Set(labels) || throw(ArgumentError("Unrecognized network"))
    for (_, file, _, _) in selected
        isfile(joinpath(data_dir, file)) || error("Missing dataset $file")
    end
    check_allocation()
    C = topic_matrix(2)
    mkpath(output_dir)
    write_allocation_info(output_dir, C)
    path = joinpath(output_dir, "summary.tsv")
    new_summary = !isfile(path)
    done = completed_allocations(path)
    graph_path = joinpath(output_dir, "graphs.tsv")
    graph_header = !isfile(graph_path)
    recorded_graphs = Dict{String,String}()
    if !graph_header
        for line in readlines(graph_path)[2:end]
            row = split(line, '\t')
            recorded_graphs[row[1]] = row[3]
        end
    end
    open(path, new_summary ? "w" : "a") do out
        new_summary && printrow(out, ALLOCATION_COLUMNS)
        open(graph_path, graph_header ? "w" : "a") do graphs
            graph_header && printrow(graphs, ("graph", "file", "input_sha256", "n", "raw_m", "m", "sinks"))
            for (index, (label, file, n, raw_m)) in enumerate(ALLOCATION_DATASETS)
                label in labels || continue
                any(!((label, method, samples) in done) for (_, method, samples) in SAMPLING_RUNS) || continue
                input = joinpath(data_dir, file)
                println("Loading ", label)
                flush(stdout)
                A = read_snap(input, n, raw_m)
                checksum = bytes2hex(open(sha256, input))
                if haskey(recorded_graphs, label)
                    checksum == recorded_graphs[label] || error("Input changed since the preceding run for $label")
                else
                    printrow(graphs, (label, file, checksum, n, raw_m, nnz(A), count(iszero, vec(sum(A; dims=2)))))
                    flush(graphs)
                end
                opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
                target = measure_allocation("Reference", A, C, opinions, 0, 0)
                intervention = allocation_weights(A, C, 2, 2, REFERENCE_ETA)
                @assert max(target.residual, intervention.residual) <= REFERENCE_ETA
                for (config_index, method, nominal) in SAMPLING_RUNS
                    (label, method, nominal) in done && continue
                    seed = SAMPLE_SEED + 100_000 * index + 1_000 * config_index
                    if method == "Forest" || method == "RandomWalk"
                        println("Timing ", label, " ", method, " ", nominal)
                        flush(stdout)
                    end
                    run = method == "Reference" ? target : measure_allocation(method, A, C, opinions, nominal, seed)
                    stats = allocation_metrics(run, target, intervention)
                    printrow(out, (label, n, raw_m, nnz(A), method, nominal, run.actual_samples, run.survival, run.seconds,
                        stats.weight_gap_inf, stats.squared_weight_gap, run.residual, target.residual, intervention.residual,
                        run.iterations, run.sweeps, stats.optimum, stats.signed_gain, stats.loss, stats.relative_loss,
                        stats.q_equilibrium_change, stats.q_innate_mean_change, run.spent,
                        method == "Reference" ? "NA" : seed))
                    flush(out)
                    @printf("%s %s %d: %.3f s, max weight gap %.4g, signed gain %.4g\n",
                        label, method, nominal, run.seconds, stats.weight_gap_inf, stats.signed_gain)
                    flush(stdout)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS == ["--check"]
        check_allocation()
    else
        isempty(ARGS) && error("Use --check or specify DATA_DIR [OUTPUT_DIR] [NETWORK...]")
        output_dir = length(ARGS) < 2 ? joinpath(@__DIR__, "..", "..", "runs", "allocation") : ARGS[2]
        networks = length(ARGS) < 3 ? first.(ALLOCATION_DATASETS) : ARGS[3:end]
        run_allocations(first(ARGS), output_dir, networks)
    end
end
