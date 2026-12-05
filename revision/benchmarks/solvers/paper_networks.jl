# julia --startup-file=no --history-file=no -t 1 paper_networks.jl DATA_DIRECTORY [REPETITIONS] [OUTPUT_DIRECTORY]
include("pokec.jl")

const PAPER_DATASETS = [
    ("Epinions", "soc-Epinions1.txt.gz", 75_879, 508_837, "https://snap.stanford.edu/data/soc-Epinions1.html"),
    ("Stanford", "web-Stanford.txt.gz", 281_903, 2_312_497, "https://snap.stanford.edu/data/web-Stanford.html"),
    ("Twitter", "munmun_twitter_social.txt.gz", 465_017, 834_797, "https://konect.unamur.be/networks/munmun_twitter_social/"),
    ("Pokec", "soc-pokec-relationships.txt.gz", POKEC_N, POKEC_M, "https://snap.stanford.edu/data/soc-pokec.html"),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948, "https://snap.stanford.edu/data/cit-Patents.html"),
]

function run_paper_networks(data_dir, reps, output_dir)
    Threads.nthreads() == 1 || error("Run with -t 1")
    reps > 0 || error("Repetitions must be positive")
    methods = filter(!=(:SparseLU), ALL_METHODS)
    validate_methods(methods)
    C = topic_matrix(2)
    warm = synthetic_graph(30, 4)
    reference, bound = tighter_reference(warm, C)
    for method in methods
        measure(method, warm, C, reference, bound)
    end
    for (_, file, _, _, _) in PAPER_DATASETS
        isfile(joinpath(data_dir, file)) || error("Missing dataset $file")
    end

    mkpath(output_dir)
    open(joinpath(output_dir, "paper-networks-run_info.txt"), "w") do info
        println(info, "Julia ", VERSION, ", ", Sys.ARCH, ", ", first(Sys.cpu_info()).model)
        println(info, "Julia threads 1, BLAS threads ", BLAS.get_num_threads(), ", trial rotations ", reps)
        println(info, "C = ", C, ", p = 1, q = 2, zero initial vector, iteration cap ", MAXITER)
        println(info, "Common acceptance criterion norm(v - B*y, 1)/n <= ", ETA)
        println(info, "A separate Jacobi reference per graph satisfies residual/n <= ", REFERENCE_ETA)
        println(info, "Total time includes system setup, solve, final residual check, and weight extraction.")
        println(info, "Input loading, reference construction, and shared downstream budget sorting are excluded.")
        println(info, "Table data use median total times and maximum observed infinity-norm weight difference from the reference.")
        open(joinpath(output_dir, "paper-networks-results.tsv"), "w") do summary
            printrow(summary, (
                "graph","n","m","k","target_weight_error","method","trials","certified_trials","status",
                "median_iterations","median_operator_evaluations","median_setup_ms","median_solve_ms",
                "median_verify_ms","median_total_ms","min_total_ms","max_weight_error_bound",
                "max_weight_gap_to_reference","lu_factor_nnz","reference_error_bound",
            ))
            open(joinpath(output_dir, "paper-networks-trials.tsv"), "w") do trials
                printrow(trials, (
                    "graph","n","m","k","target_weight_error","method","trial","status","certified",
                    "iterations","operator_evaluations","setup_ms","solve_ms","verify_ms","total_ms",
                    "weight_error_bound","weight_gap_to_reference","lu_factor_nnz","reference_error_bound",
                ))
                for (label, file, n, m, source) in PAPER_DATASETS
                    println("Loading ", label)
                    flush(stdout)
                    path = joinpath(data_dir, file)
                    A = label == "Pokec" ? first(read_pokec(path)) : read_snap(path, n, m)
                    println(info, label, " ", source, ", raw nodes ", n, ", raw edges ", m,
                            ", retained edges ", nnz(A), ", SHA-256 ", bytes2hex(open(sha256, path)))
                    flush(info)
                    benchmark!(summary, trials, info, label, A, 2, reps; candidates=methods)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    reps = length(ARGS) < 2 ? 3 : parse(Int, ARGS[2])
    output_dir = length(ARGS) < 3 ? joinpath(@__DIR__, "..", "..", "runs", "paper-solver-table") : ARGS[3]
    run_paper_networks(first(ARGS), reps, output_dir)
end
