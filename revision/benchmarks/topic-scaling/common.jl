# julia --startup-file=no --history-file=no -t 1 benchmark.jl DATA_DIR OUTPUT_DIR iterative
# julia --startup-file=no --history-file=no -t 10 benchmark.jl DATA_DIR OUTPUT_DIR sampling
include(joinpath(@__DIR__, "..", "solvers", "benchmark.jl"))

const TOPICS = (2, 4, 6, 8, 10)
const C_SEED = 202612031
const SAMPLE_SEED = 202612032
const FORESTS = 2000
const WALKS = 20_000_000
const BUDGET = 100.0
const DATASETS = [
    ("Google", "google-modern.txt.gz", 23_628, 39_242),
    ("Epinions", "soc-Epinions1.txt.gz", 75_879, 508_837),
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797),
]
const HEADERS = (
    "graph", "n", "m", "k", "method", "status", "seconds", "samples", "julia_threads",
    "blas_threads", "residual_over_n", "gap_to_reference", "reference_residual_over_n",
    "iterations", "notes",
)

function random_topics()
    draws = randn(Xoshiro(C_SEED), maximum(TOPICS), maximum(TOPICS))
    return Dict(k => let C = draws[1:k, 1:k]
        C ./ sum(abs, C; dims=2)
    end for k in TOPICS)
end

function allocate_budget(weights, opinions)
    change = zeros(length(weights))
    balance = BUDGET
    for i in sortperm(abs.(weights); rev=true)
        direction = sign(weights[i])
        (iszero(direction) || balance <= 0) && break
        amount = min(balance, 1 - direction * opinions[i])
        change[i] = direction * amount
        balance -= amount
    end
    return change
end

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

function timed_weights(method, A, C, opinions, samples, seed)
    GC.gc()
    begin_run = time_ns()
    weights, residual, iterations, notes = if method == "Iterative"
        result, bound, steps, fallback = iterative_weights(A, C, ETA)
        result, bound, steps, "Jacobi fallback steps=$fallback"
    elseif method == "Forest"
        PaperSampling.forest_weights(A, C, 1, 2, samples, seed), "NA", "NA", ""
    else
        PaperSampling.walk_weights(A, C, 1, 2, samples, seed), "NA", "NA", ""
    end
    allocation = allocate_budget(weights, opinions)
    seconds = (time_ns() - begin_run) / 1e9
    all(isfinite, weights) && sum(abs, allocation) <= BUDGET + 1e-10 ||
        error("Invalid weights or budget allocation")
    return weights, seconds, residual, iterations, notes
end

function warm_up(phase, matrices)
    A = sparse([1,1,2,2,3,4], [2,3,3,4,1,3], [0.75,0.2,0.5,0.3,0.8,0.1], 5, 5)
    C = matrices[2]
    _, bound, _, _ = iterative_weights(A,C,REFERENCE_ETA)
    @assert bound <= REFERENCE_ETA
    opinions = zeros(size(A,1))
    if phase == "sampling"
        PaperSampling.check_sampling()
        timed_weights("Forest",A,C,opinions,20,SAMPLE_SEED)
        timed_weights("RandomWalk",A,C,opinions,200,SAMPLE_SEED)
    else
        timed_weights("Iterative",A,C,opinions,0,SAMPLE_SEED)
    end
end

function result_row(io, graph, n, m, k, method, status, seconds, samples, residual, gap, bound, iterations, notes)
    printrow(io, (
        graph, n, m, k, method, status, seconds, samples, Threads.nthreads(), BLAS.get_num_threads(),
        residual, gap, bound, iterations, notes,
    ))
    flush(io)
    println(join((graph, "k=$k", method, status, seconds, notes), ' '))
    flush(stdout)
end

function run_scaling(data_dir, output_dir, phase)
    matrices = random_topics()
    settings = phase == "iterative" ? [("Iterative", 0)] :
               phase == "sampling" ? [("Forest", FORESTS), ("RandomWalk", WALKS)] :
               error("Invalid phase $phase")
    BLAS.set_num_threads(1)
    warm_up(phase, matrices)
    mkpath(output_dir)
    if phase == "iterative"
        open(joinpath(output_dir, "topic-matrices.tsv"), "w") do out
            printrow(out, ("k", "row", "column", "value"))
            for k in TOPICS, i in 1:k, j in 1:k
                printrow(out, (k,i,j,matrices[k][i,j]))
            end
        end
    end
    open(joinpath(output_dir, "$phase.tsv"), "w") do out
        printrow(out, HEADERS)
        for (index, (graph,path,n,m)) in enumerate(DATASETS)
            A = read_snap(joinpath(data_dir, path),n,m)
            opinions = 2 .* rand(Xoshiro(C_SEED + index),n) .- 1
            for k in TOPICS
                C = matrices[k]
                println("Running ", graph, " k=", k, " ", phase)
                flush(stdout)
                reference, bound, _, _ = iterative_weights(A,C,REFERENCE_ETA)
                for (offset, (method,samples)) in enumerate(settings)
                    seed = SAMPLE_SEED + 1000index + 10k + offset
                    try
                        weights, seconds, residual, iterations, notes =
                            timed_weights(method, A, C, opinions, samples, seed)
                        gap = maximum(abs, weights - reference)
                        result_row(out, graph, n, m, k, method, "ok", seconds, samples,
                                   residual, gap, bound, iterations, notes)
                    catch failure
                        failure isa OutOfMemoryError || rethrow()
                        result_row(out, graph, n, m, k, method, "memory_limit", "NA", samples,
                                   "NA", "NA", bound, "NA", "allocation failed")
                    end
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    data_dir, output_dir, phase = ARGS
    phase == "sampling" && include(joinpath(@__DIR__, "..", "..", "src", "sampling.jl"))
    run_scaling(data_dir, output_dir, phase)
end
