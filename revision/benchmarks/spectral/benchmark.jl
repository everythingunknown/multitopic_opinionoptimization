# julia --startup-file=no --history-file=no -t 1 benchmark.jl DATA_DIRECTORY [REPETITIONS] [OUTPUT_DIRECTORY]
include(joinpath(@__DIR__, "..", "solvers", "paper_networks.jl"))

const LOCAL_DATASETS = [
    ("Gnutella08", "p2p-Gnutella08.txt.gz", 6_301, 20_777),
    ("Google", "google-modern.txt.gz", 23_628, 39_242),
    [(label, file, n, m) for (label, file, n, m, _) in PAPER_DATASETS]...,
]

mutable struct ModalSystem
    network::SparseMatrixCSC{Float64,Int}
    rhs::Vector{Float64}
    lambda::Float64
    products::Int
end

function apply_system!(out, sys::ModalSystem, x)
    mul!(out, sys.network, x)
    @. out = x - sys.lambda * out
    sys.products += 1
    return out
end

function true_residual!(out, sys::ModalSystem, x)
    apply_system!(out, sys, x)
    @. out = sys.rhs - out
    return sum(abs, out)
end

function solve_modes(sys, basis, stop)
    modes = Matrix{Float64}(undef, sys.n, sys.k)
    products = Int[]
    iterations = Int[]
    modal_rhs = ones(sys.n)
    # Each row of the reconstruction matrix multiplies one modal residual.
    # With a common modal tolerance, their row norms give a sufficient bound.
    modal_stop = stop / sum(abs, basis.reconstruction)
    for (r, lambda) in enumerate(basis.values)
        mode = ModalSystem(sys.network, modal_rhs, lambda, 0)
        result = bicgstab_solve(mode, modal_stop; maxiter=MAXITER)
        result.status == :converged || error("Mode $lambda ended with $(result.status)")
        modes[:, r] .= result.y
        push!(iterations, result.iterations)
        push!(products, mode.products)
    end
    return (; modes, iterations, products)
end

function measure_pair(method, A, C)
    GC.gc()
    started = time_ns()
    sys = ScaledSystem(A, C, 1)
    basis = if method == :Spectral
        F = eigen(C)
        reconstruction = F.vectors[1, :] .* inv(F.vectors)
        (; values=F.values, reconstruction)
    end
    solve_start = time_ns()
    stop = sys.n * ETA
    if method == :Spectral
        result = solve_modes(sys, basis, stop)
        verified_start = time_ns()
        y = vec(result.modes * basis.reconstruction)
        iterations = join(result.iterations, '+')
        mode_products = join(result.products, '+')
        modal_spmvs = sum(result.products)
    else
        result = bicgstab_solve(sys, stop; maxiter=MAXITER)
        result.status == :converged || error("Direct BiCGSTAB ended with $(result.status)")
        verified_start = time_ns()
        y = result.y
        iterations = string(result.iterations)
        mode_products = ""
        modal_spmvs = 0
    end
    residual_over_n = true_residual!(similar(y), sys, y) / sys.n
    weights = weight_slice(sys, y, 2)
    finished = time_ns()
    residual_over_n <= ETA || error("Original-system residual $residual_over_n exceeds $ETA")
    return (; iterations, mode_products, original_products=sys.products,
            spmv_equivalents=modal_spmvs + sys.k * sys.products,
            setup_ms=(solve_start-started)/1e6, solve_ms=(verified_start-solve_start)/1e6,
            reconstruct_verify_extract_ms=(finished-verified_start)/1e6,
            total_ms=(finished-started)/1e6, residual_over_n, weights)
end

function write_summary(summary, label, n, m, direct, spectral)
    medianfield(samples, field) = median(getproperty.(samples, field))
    direct_ms = medianfield(direct, :total_ms)
    spectral_ms = medianfield(spectral, :total_ms)
    printrow(summary, (label, n, m, length(direct), direct_ms, spectral_ms, direct_ms / spectral_ms,
        minimum(getproperty.(direct, :total_ms)), maximum(getproperty.(direct, :total_ms)),
        minimum(getproperty.(spectral, :total_ms)), maximum(getproperty.(spectral, :total_ms)),
        medianfield(direct, :solve_ms), medianfield(spectral, :solve_ms),
        medianfield(direct, :spmv_equivalents), medianfield(spectral, :spmv_equivalents),
        maximum(getproperty.(direct, :residual_over_n)), maximum(getproperty.(spectral, :residual_over_n)),
        maximum(getproperty.(spectral, :weight_gap))))
    @printf("  %.2f ms direct, %.2f ms spectral, %.3fx\n", direct_ms, spectral_ms, direct_ms / spectral_ms)
    flush(summary)
    flush(stdout)
end

function run_comparison(data_dir, reps, output_dir)
    Threads.nthreads() == 1 || error("Run with -t 1")
    reps > 0 || error("Repetitions must be positive")
    BLAS.set_num_threads(1)
    C = topic_matrix(2)
    warm = synthetic_graph(30, 4)
    for method in (:Direct, :Spectral)
        measure_pair(method, warm, C)
    end
    mkpath(output_dir)
    open(joinpath(output_dir, "run_info.txt"), "w") do info
        println(info, "Julia ", VERSION, ", ", Sys.ARCH, ", ", first(Sys.cpu_info()).model)
        println(info, "Julia threads 1, BLAS threads 1, alternating paired trials per graph: ", reps)
        println(info, "C = ", C, ", p = 1, q = 2, zero initial iterate, iteration cap ", MAXITER)
        println(info, "Shared original-system criterion: norm(v - B*y, 1)/n <= ", ETA)
        println(info, "Same BiCGSTAB implementation for both routes. Spectral runs solve λ=0.3 then λ=1, sharing G.")
        println(info, "Modal right-hand sides are all ones. The common per-mode l1 threshold is 7/15 of the original threshold.")
        println(info, "Times include setup, solve, reconstruction when applicable, verification and extraction.")
        println(info, "Input loading, GC before each trial, paired gap calculation and budget allocation are excluded.")
        println(info, "A direct operator application counts as two network SpMV equivalents, even if performed as one SpMM.")
        println(info, "Weights are checked pairwise using the sum of the two residual certificates.")
        open(joinpath(output_dir, "trials.tsv"), "w") do trials
            printrow(trials, ("graph", "trial", "method", "iterations", "mode_products", "original_products",
                "spmv_equivalents", "setup_ms", "solve_ms", "reconstruct_verify_extract_ms", "total_ms",
                "residual_over_n", "paired_max_weight_gap"))
            open(joinpath(output_dir, "results.tsv"), "w") do summary
                printrow(summary, ("graph", "n", "m", "pairs", "direct_median_ms", "spectral_median_ms", "speedup",
                    "direct_min_ms", "direct_max_ms", "spectral_min_ms", "spectral_max_ms",
                    "direct_solve_median_ms", "spectral_solve_median_ms", "direct_median_spmv_equivalents",
                    "spectral_median_spmv_equivalents", "direct_max_residual_over_n", "spectral_max_residual_over_n",
                    "max_paired_weight_gap"))
                for (label, file, n, raw_m) in LOCAL_DATASETS
                    println("Loading ", label)
                    flush(stdout)
                    path = joinpath(data_dir, file)
                    A = label == "Pokec" ? first(read_pokec(path)) : read_snap(path, n, raw_m)
                    println(info, label, ": n=", n, ", raw m=", raw_m, ", loopless m=", nnz(A),
                        ", input SHA-256 ", bytes2hex(open(sha256, path)))
                    flush(info)
                    samples = Dict(:Direct => NamedTuple[], :Spectral => NamedTuple[])
                    for trial in 1:reps
                        order = isodd(trial) ? (:Direct, :Spectral) : (:Spectral, :Direct)
                        first_run = measure_pair(order[1], A, C)
                        second_run = measure_pair(order[2], A, C)
                        gap = maximum(abs, first_run.weights .- second_run.weights)
                        @assert gap <= first_run.residual_over_n + second_run.residual_over_n + 64eps(Float64)
                        for (method, result) in zip(order, (first_run, second_run))
                            record = Base.structdiff(result, (; weights=nothing))
                            data = (; record..., weight_gap=gap)
                            push!(samples[method], data)
                            printrow(trials, (label, trial, method, values(data)...))
                        end
                        flush(trials)
                    end
                    write_summary(summary, label, n, nnz(A), samples[:Direct], samples[:Spectral])
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    reps = length(ARGS) < 2 ? 5 : parse(Int, ARGS[2])
    output_dir = length(ARGS) < 3 ? joinpath(@__DIR__, "..", "..", "runs", "spectral") : ARGS[3]
    run_comparison(first(ARGS), reps, output_dir)
end
