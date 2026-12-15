include("common.jl")

const SWEEP_NETWORKS = [
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797),
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]
const SWEEP_FORESTS = 500

function run_sweep(data_dir, output_dir)
    matrices = random_topics()
    warm = synthetic_graph(40, 4)
    measure_allocation("Forest", warm, matrices[2], zeros(40), 20, 919)
    measure_common_walk(:ReducedTail, warm, matrices[2], zeros(40), 200, 919)
    mkpath(output_dir)
    open(joinpath(output_dir, "sampling.tsv"), "w") do raw
        printrow(raw, ("graph", "n", "m", "k", "method", "seconds", "nominal_samples",
                       "actual_samples", "residual_over_n", "threads"))
        for (index, (graph, filename, n, input_edges)) in enumerate(SWEEP_NETWORKS)
            A = read_snap(joinpath(data_dir, filename), n, input_edges)
            opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
            for k in TOPICS
                C = matrices[k]
                seed = SAMPLE_SEED + 1000index + 10k
                forest = measure_allocation("Forest", A, C, opinions, SWEEP_FORESTS, seed)
                printrow(raw, (graph, n, nnz(A), k, "Forest", forest.seconds, SWEEP_FORESTS,
                               SWEEP_FORESTS, "NA", Threads.nthreads()))
                walk = measure_common_walk(:ReducedTail, A, C, opinions, WALKS, seed + 1)
                printrow(raw, (graph, n, nnz(A), k, "RandomWalk", walk.elapsed, WALKS,
                               walk.walks, "NA", Threads.nthreads()))
                flush(raw)
            end
        end
    end
end

run_sweep(ARGS...)
