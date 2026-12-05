# julia --startup-file=no --history-file=no -t 1 pokec.jl /path/to/soc-pokec-relationships.txt.gz [OUTPUT_DIRECTORY]
include("benchmark.jl")

const POKEC_N = 1_632_803
const POKEC_M = 30_622_564
const POKEC_METHODS = filter(!=(:SparseLU), ALL_METHODS)

function read_pokec(path)
    rows = Vector{Int}(undef, POKEC_M)
    cols = similar(rows)
    seen = falses(POKEC_N)
    raw_edges = retained = 0
    open(`gzip -dc $path`) do io
        for line in eachline(io)
            (isempty(line) || startswith(line, '#')) && continue
            endpoints = split(line)
            length(endpoints) == 2 || error("Expected two Pokec node IDs")
            u, v = parse(Int, endpoints[1]), parse(Int, endpoints[2])
            1 <= u <= POKEC_N && 1 <= v <= POKEC_N ||
                error("Unexpected Pokec node ID")
            seen[u] = seen[v] = true
            raw_edges += 1
            raw_edges <= POKEC_M || error("More Pokec edges than expected")
            if u != v
                retained += 1
                rows[retained], cols[retained] = u, v
            end
        end
    end
    raw_edges == POKEC_M && all(seen) || error("Incomplete Pokec graph")
    resize!(rows, retained)
    resize!(cols, retained)
    A = SparseArrays.sparse!(rows, cols, ones(retained), POKEC_N, POKEC_N, max)
    nnz(A) == retained || error("Repeated Pokec edges")
    return A, raw_edges - retained
end

function pokec_reference(A, C)
    sys = ScaledSystem(A, C, 1)
    for method in (:BiCGSTAB, :GMRES30)
        result = solve_method(method, sys, nothing, sys.n * REFERENCE_ETA)
        bound = true_residual!(similar(sys.rhs), sys, result.y) / sys.n
        if result.status == :converged && bound <= REFERENCE_ETA
            return weight_slice(sys, result.y, 2), bound, method
        end
    end
    error("Could not verify the Pokec reference")
end

function run_pokec(path, output_dir)
    Threads.nthreads() == 1 || error("Run with -t 1")
    validate_methods(POKEC_METHODS)
    C = topic_matrix(2)
    warm = synthetic_graph(30, 4)
    warm_reference, warm_bound = tighter_reference(warm, C)
    for method in POKEC_METHODS
        measure(method, warm, C, warm_reference, warm_bound)
    end

    println("Reading and checking official SNAP Pokec edges")
    flush(stdout)
    A, loops = read_pokec(path)
    sinks = count(iszero, vec(sum(A; dims=2)))
    @printf("Loaded %d vertices, %d loopless edges, %d removed loops, %d sinks\n",
            size(A, 1), nnz(A), loops, sinks)
    println("Computing a tighter reference solution")
    flush(stdout)
    reference, ref_bound, ref_method = pokec_reference(A, C)
    @printf("Reference verified with %s, residual/n %.4e\n", ref_method, ref_bound)
    flush(stdout)

    mkpath(output_dir)
    open(joinpath(output_dir, "pokec-run_info.txt"), "w") do info
        println(info, "Source https://snap.stanford.edu/data/soc-pokec.html")
        println(info, "Input SHA-256 ", bytes2hex(open(sha256, path)))
        println(info, "Raw nodes ", size(A, 1), ", raw edges ", POKEC_M,
                ", loops removed ", loops, ", retained edges ", nnz(A), ", sinks retained ", sinks)
        println(info, "Julia ", VERSION, ", ", Sys.ARCH, ", ", first(Sys.cpu_info()).model)
        println(info, "Julia threads 1, BLAS threads ", BLAS.get_num_threads(), ", one trial per method")
        println(info, "C = ", C, ", p = 1, q = 2, zero initial vector, iteration cap ", MAXITER)
        println(info, "Common acceptance criterion norm(v - B*y, 1)/n <= ", ETA)
        println(info, "Reference method ", ref_method, ", residual/n ", ref_bound)
        println(info, "Total time includes system setup, solve, final residual check, and weight extraction.")
        println(info, "Input loading, reference construction, and shared downstream budget sorting are excluded.")
        println(info, "Operator evaluations count matrix-free calls only. Gauss–Seidel sweeps are recorded separately.")
    end

    open(joinpath(output_dir, "pokec-results.tsv"), "w") do results
        printrow(results, (
            "graph", "n", "m", "k", "target_weight_error", "method", "status", "certified",
            "iterations", "operator_evaluations", "setup_ms", "solve_ms", "verify_ms",
            "total_ms", "weight_error_bound", "weight_gap_to_reference", "reference_error_bound",
        ))
        for method in POKEC_METHODS
            println("Running ", method)
            flush(stdout)
            data = measure(method, A, C, reference, ref_bound)
            printrow(results, (
                "Pokec", size(A, 1), nnz(A), 2, ETA, method, data.status, data.certified,
                data.iterations, data.operator_evaluations, data.setup_ms, data.solve_ms,
                data.verify_ms, data.total_ms, data.weight_error_bound, data.weight_gap_to_reference,
                ref_bound,
            ))
            flush(results)
            @printf("  %-12s  %7.2f s  %5d iterations  residual/n %.4e  %s\n",
                    method, data.total_ms / 1000, data.iterations, data.weight_error_bound, data.status)
            flush(stdout)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    output_dir = length(ARGS) < 2 ? joinpath(@__DIR__, "..", "..", "runs", "pokec-pilot") : ARGS[2]
    run_pokec(first(ARGS), output_dir)
end
