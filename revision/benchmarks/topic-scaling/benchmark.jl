include(joinpath(@__DIR__, "..", "walks", "common_walks.jl"))

const SWEEP_NETWORKS = [
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797),
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]
const SWEEP_FORESTS = 500

function run_sweep(data_dir, output_dir, phase)
    threads = phase == "iterative" ? 1 : phase == "sampling" ? 10 : error("Invalid phase")
    Threads.nthreads() == threads || error("Use $threads Julia threads")
    BLAS.set_num_threads(1)
    matrices = random_topics()
    warm = synthetic_graph(40, 4)
    if phase == "sampling"
        timed_weights("Forest", warm, matrices[2], zeros(40), 20, 919)
        measure_common_walk(:ReducedTail, warm, matrices[2], zeros(40), 200, 919)
    else
        timed_weights("Iterative", warm, matrices[2], zeros(40), 0, 919)
    end
    mkpath(output_dir)
    if phase == "iterative"
        open(joinpath(output_dir, "topic-matrices.tsv"), "w") do io
            printrow(io, ("k", "row", "column", "value"))
            for k in TOPICS, j in 1:k, i in 1:k
                printrow(io, (k, i, j, matrices[k][i,j]))
            end
        end
        open(joinpath(output_dir, "run-info.txt"), "w") do io
            println(io, "Julia ", VERSION, ", one timed run per graph, k and method.")
            println(io, "Nested Gaussian topic matrices with seed ", C_SEED, ".")
            println(io, "Forest uses ", SWEEP_FORESTS, " samples, RandomWalk uses ", WALKS,
                    " nominal walks and prefix ", PREFIX_LENGTH, ", Iterative uses tolerance ", ETA, ".")
            println(io, "Timing includes setup, estimation and allocation.")
        end
    end
    open(joinpath(output_dir, "$phase.tsv"), "w") do raw
        printrow(raw, ("graph", "n", "m", "k", "method", "seconds", "nominal_samples",
                       "actual_samples", "residual_over_n", "threads"))
        for (index, (graph, filename, n, input_edges)) in enumerate(SWEEP_NETWORKS)
            A = read_snap(joinpath(data_dir, filename), n, input_edges)
            opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
            for k in TOPICS
                C = matrices[k]
                seed = SAMPLE_SEED + 1000index + 10k
                println("Timing ", graph, " k=", k, " ", phase)
                flush(stdout)
                if phase == "iterative"
                    _, seconds, residual, _, _ = timed_weights("Iterative", A, C, opinions, 0, seed)
                    @assert residual <= ETA
                    printrow(raw, (graph, n, nnz(A), k, "Iterative", seconds, 0, 0, residual, threads))
                else
                    _, seconds, _, _, _ = timed_weights("Forest", A, C, opinions, SWEEP_FORESTS, seed)
                    printrow(raw, (graph, n, nnz(A), k, "Forest", seconds, SWEEP_FORESTS,
                                   SWEEP_FORESTS, "NA", threads))
                    flush(raw)
                    run = measure_common_walk(:ReducedTail, A, C, opinions, WALKS, seed + 1)
                    printrow(raw, (graph, n, nnz(A), k, "RandomWalk", run.elapsed, WALKS, run.walks,
                                   "NA", threads))
                end
                flush(raw)
            end
            GC.gc()
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_sweep(ARGS...)
end
