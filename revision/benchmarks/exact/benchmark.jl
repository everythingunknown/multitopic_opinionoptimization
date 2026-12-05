using Printf
using SHA

include(joinpath(@__DIR__, "..", "allocation", "benchmark.jl"))

const REPOSITORY_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const EXACT_DATASETS = filter(graph -> first(graph) != "Pokec", ALLOCATION_DATASETS)

function exact_emit(fields...)
    println(join(fields, '\t'))
    flush(stdout)
end

function exact_dataset(data_dir, label)
    index = findfirst(row -> first(row) == label, ALLOCATION_DATASETS)
    index === nothing && throw(ArgumentError("Unrecognized network $label"))
    _, filename, n, raw_m = ALLOCATION_DATASETS[index]
    graph_manifest = joinpath(REPOSITORY_ROOT, "results", "allocation", "graphs.tsv")
    records = [split(line, '\t') for line in readlines(graph_manifest)[2:end]]
    _, graph_file, checksum, nodes, raw_edges, edges, sinks =
        only(filter(row -> first(row) == label, records))
    @assert (filename, n, raw_m) == (graph_file, parse(Int, nodes), parse(Int, raw_edges))
    input = joinpath(data_dir, filename)
    if bytes2hex(open(sha256, input)) != checksum
        # The same edge payload can have a different gzip stream on another platform.
        source_manifest = joinpath(REPOSITORY_ROOT, "data", "sources.tsv")
        sources = [split(line, '\t'; keepempty=true) for line in readlines(source_manifest)[2:end]]
        source = only(filter(row -> row[2] == filename, sources))
        @assert bytes2hex(open(sha256, `gzip -dc $input`)) == last(source) "Unexpected edge payload for $label"
    end
    return (; input, index, n, raw_m, m=parse(Int, edges), sinks=parse(Int, sinks))
end

function exact_direct(A, C, opinions)
    n = size(A, 1)
    diagonal = repeat(1 .+ vec(sum(A; dims=2)), size(C, 1))
    operator = spdiagm(0 => diagonal) - kron(sparse(transpose(C)), copy(transpose(A)))
    rhs = [ones(n); zeros(n)]
    factor = lu(operator)
    x = factor \ rhs
    weights = x[n+1:2n] ./ n
    allocation = allocate_budget(weights, opinions)
    return (; operator, rhs, factor, x, weights, allocation)
end

function exact_test_graph()
    A = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.2, 0.8, 0.9, 0.3], 4, 4)
    return A, [-0.5, 0.1, 0.4, 0.9]
end

function check_exact()
    A, opinions = exact_test_graph()
    C = topic_matrix(2)
    target = exact_direct(A, C, opinions)
    reference = allocation_weights(A, C, 1, 2, REFERENCE_ETA)
    @assert norm(target.rhs - target.operator * target.x, 1) / size(A, 1) <= REFERENCE_ETA
    @assert norm(target.weights - reference.weights, Inf) <= REFERENCE_ETA
end

function rescore_exact(label, A, C, opinions, index, target, q_weights, reference, intervention)
    for (config_index, (method, count)) in enumerate(ALLOCATION_CONFIGS)
        method == "Reference" && continue
        seed = SAMPLE_SEED + 100_000 * index + 1_000 * config_index
        run = measure_allocation(method, A, C, opinions, count, seed)
        exact_stats = allocation_metrics(run, target, (; weights=q_weights))
        reference_stats = allocation_metrics(run, reference, intervention)
        exact_emit("METRIC", label, method, count,
            exact_stats.relative_loss, reference_stats.relative_loss,
            exact_stats.weight_gap_inf, reference_stats.weight_gap_inf,
            exact_stats.signed_gain, reference_stats.signed_gain)
    end
end

function run_exact(data_dir, label; rescore=false)
    dataset = exact_dataset(data_dir, label)
    (; input, index, n, raw_m, m) = dataset
    A = read_snap(input, n, raw_m)
    @assert nnz(A) == m
    C = topic_matrix(2)
    opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
    GC.gc()
    started = time_ns()
    target = exact_direct(A, C, opinions)
    seconds = (time_ns() - started) / 1e9

    residual = norm(target.rhs - target.operator * target.x, 1) / n
    @assert residual <= REFERENCE_ETA
    reference = measure_allocation("Reference", A, C, opinions, 0, 0)
    target_gap = norm(target.weights - reference.weights, Inf)
    @assert target_gap <= residual + reference.residual + 3e-16
    @printf("EXACT\t%s\t%.9f\t%.4f\t%.12g\t%.12g\t%.12g\n", label,
        seconds, seconds, residual, target_gap, reference.residual)
    flush(stdout)

    q_rhs = [zeros(n); ones(n)]
    q_x = target.factor \ q_rhs
    q_weights = q_x[n+1:2n] ./ n
    q_residual = norm(q_rhs - target.operator * q_x, 1) / n
    @assert q_residual <= REFERENCE_ETA
    intervention = allocation_weights(A, C, 2, 2, REFERENCE_ETA)
    q_gap = norm(q_weights - intervention.weights, Inf)
    @assert q_gap <= 2 * REFERENCE_ETA
    exact_emit("REFERENCE", label, dot(target.weights, target.allocation),
        dot(reference.weights, reference.allocation), q_gap, q_residual,
        dot(q_weights, target.allocation))
    rescore && rescore_exact(label, A, C, opinions, index, target, q_weights, reference, intervention)
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    check_exact()
    if ARGS == ["--check"]
        println("UMFPACK checks passed.")
    else
        Threads.nthreads() == 10 || error("Run measured benchmarks with -t 10")
        rescore = !isempty(ARGS) && first(ARGS) == "--rescore"
        args = rescore ? ARGS[2:end] : ARGS
        length(args) >= 2 || error("Usage: benchmark.jl [--rescore] DATA_DIR NETWORK [NETWORK...]")
        data_dir, labels... = args
        known_labels = first.(EXACT_DATASETS)
        all(label -> label in known_labels, labels) || error("UMFPACK networks: $(join(known_labels, ", "))")
        exact_emit("CONFIG", VERSION, first(Sys.cpu_info()).model, Threads.nthreads(), BLAS.get_num_threads(), "UMFPACK")
        for label in labels
            run_exact(data_dir, label; rescore)
        end
    end
end
