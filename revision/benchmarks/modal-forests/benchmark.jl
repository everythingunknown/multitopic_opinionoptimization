# julia --startup-file=no -t 10 forest_reuse.jl DATA_DIR [TRIALS] [FORESTS] [OUTPUT_DIR] [NETWORK...]
# julia --startup-file=no -t 1 forest_reuse.jl --check
const COMPANION = joinpath(@__DIR__, "..", "..")
include(joinpath(COMPANION, "benchmarks", "topic-scaling", "common.jl"))
include(joinpath(COMPANION, "src", "sampling.jl"))

const LOW_EIGENVALUE = 0.3
const MODE_COEFFICIENT = 4 / 7
const FOREST_DATASETS = [
    ("Gnutella", "p2p-Gnutella08.txt.gz", 6_301, 20_777),
    DATASETS...,
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]

function prepare_modal_graph(A, eigenvalue)
    n = size(A, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("Expected a nonempty square graph"))
    0 <= eigenvalue <= 1 || throw(ArgumentError("The low eigenvalue must lie in [0,1]"))
    adjacency = A isa SparseMatrixCSC{Float64,Int} ? A : SparseMatrixCSC{Float64,Int}(A)
    outgoing = dropzeros!(sparse(transpose(adjacency)))
    all(w -> isfinite(w) && w >= 0, nonzeros(outgoing)) && all(iszero, diag(outgoing)) ||
        throw(ArgumentError("Expected nonnegative loopless adjacency"))
    graph = PaperSampling.prepare_rows(outgoing)
    high_continue = graph.masses ./ (1 .+ graph.masses)
    low_continue = eigenvalue .* high_continue
    # Root probabilities are the resolvent times the diagonal root weights.
    inverse_root_weight = inv.(1 .+ (1 - eigenvalue) .* graph.masses)
    return (; n, graph, high_continue, low_continue, inverse_root_weight)
end

@inline function successor(rng, graph, vertex)
    return graph.destinations[PaperSampling.draw_edge(rng, graph, vertex)]
end

function modal_roots!(roots, next, graph, continuation, rng)
    fill!(roots, 0)
    @inbounds for start in eachindex(roots)
        current = start
        while iszero(roots[current])
            probability = continuation[current]
            if iszero(probability) || rand(rng) >= probability
                roots[current] = current
                break
            end
            next[current] = successor(rng, graph, current)
            current = Int(next[current])
        end
        # Latest successors implement loop erasure in the independent baseline.
        root = roots[current]
        current = start
        while iszero(roots[current])
            roots[current] = root
            current = Int(next[current])
        end
    end
    return nothing
end

function finish_cycle!(high_roots, low_next, retained, path, first, last, closing)
    # Wilson's abelian property makes this high-mode cycle order a valid
    # replay order in the low mode whenever every marked arrow is present.
    pop_in_both = true
    @inbounds for index in first:last
        vertex = path[index]
        if !iszero(low_next[vertex]) || !retained[vertex]
            pop_in_both = false
            break
        end
    end
    @inbounds for index in first:last
        vertex = path[index]
        # If the low mode misses this pop, its first unpopped arrow is final.
        if !pop_in_both && iszero(low_next[vertex])
            next_vertex = index == last ? closing : path[index + 1]
            low_next[vertex] = retained[vertex] ? next_vertex : vertex
        end
        high_roots[vertex] = 0
    end
    return nothing
end

function shared_arrows!(high_roots, low_next, retained, path, prepared, rng)
    fill!(high_roots, 0)
    fill!(low_next, 0)
    @inbounds for start in eachindex(high_roots)
        high_roots[start] > 0 && continue
        current = start
        depth = 0
        while high_roots[current] <= 0
            if high_roots[current] < 0
                first = -Int(high_roots[current])
                finish_cycle!(high_roots, low_next, retained, path, first, depth, current)
                depth = first - 1
            end
            high_probability = prepared.high_continue[current]
            # A single uniform drives both absorption events. Conditional on
            # high-mode continuation, the same arrow survives with rate λ.
            mark = iszero(high_probability) ? 1.0 : rand(rng)
            if mark >= high_probability
                high_roots[current] = current
                if iszero(low_next[current])
                    low_next[current] = current
                end
                break
            end
            depth += 1
            high_roots[current] = -depth
            path[depth] = current
            retained[current] = mark < prepared.low_continue[current]
            current = successor(rng, prepared.graph, current)
        end
        root = high_roots[current]
        for index in depth:-1:1
            vertex = path[index]
            high_roots[vertex] = root
            if iszero(low_next[vertex])
                low_next[vertex] = retained[vertex] ? current : vertex
            end
            current = Int(vertex)
        end
    end
    return nothing
end

function collect_shared_roots!(high_counts, low_counts, high_roots, low_next)
    @inbounds for start in eachindex(high_roots)
        high_counts[high_roots[start]] += 1
        root = start
        while low_next[root] != root
            root = Int(low_next[root])
        end
        current = start
        while low_next[current] != root
            next = Int(low_next[current])
            low_next[current] = root
            current = next
        end
        low_counts[root] += 1
    end
    return nothing
end

function modal_batch!(high_counts, low_counts, prepared, samples, seed, ::Val{:shared}, ::Type{Index}) where {Index}
    high_roots = zeros(Index, prepared.n)
    low_next = similar(high_roots)
    path = similar(high_roots)
    retained = Vector{Bool}(undef, prepared.n)
    rng = Xoshiro(seed)
    for _ in 1:samples
        shared_arrows!(high_roots, low_next, retained, path, prepared, rng)
        collect_shared_roots!(high_counts, low_counts, high_roots, low_next)
    end
    return nothing
end

function modal_batch!(high_counts, low_counts, prepared, samples, seed, ::Val{:separate}, ::Type{Index}) where {Index}
    roots = zeros(Index, prepared.n)
    next = similar(roots)
    rng_high = Xoshiro(seed)
    rng_low = Xoshiro(seed + 1)
    for _ in 1:samples
        modal_roots!(roots, next, prepared.graph, prepared.high_continue, rng_high)
        @inbounds for root in roots
            high_counts[root] += 1
        end
        modal_roots!(roots, next, prepared.graph, prepared.low_continue, rng_low)
        @inbounds for root in roots
            low_counts[root] += 1
        end
    end
    return nothing
end

function modal_forest_weights(A, samples, seed, strategy)
    samples > 0 || throw(ArgumentError("Expected a positive sample count"))
    prepared = prepare_modal_graph(A, LOW_EIGENVALUE)
    workers = min(Threads.nthreads(), samples)
    high_counts = zeros(Int, prepared.n, workers)
    low_counts = similar(high_counts)
    fill!(low_counts, 0)
    block, remainder = divrem(samples, workers)
    index_type = prepared.n <= typemax(Int32) ? Int32 : Int
    Threads.@threads for worker in 1:workers
        modal_batch!(view(high_counts, :, worker), view(low_counts, :, worker), prepared,
            block + (worker <= remainder), seed + 2 * (worker - 1), strategy, index_type)
    end
    weights = zeros(prepared.n)
    # With p=1 and q=2, the spectral coefficients are (-4/7, +4/7).
    scale = MODE_COEFFICIENT / (float(samples) * prepared.n)
    @inbounds for vertex in eachindex(weights)
        high_count = 0
        low_count = 0
        for worker in 1:workers
            high_count += high_counts[vertex, worker]
            low_count += low_counts[vertex, worker]
        end
        weights[vertex] = scale * (prepared.inverse_root_weight[vertex] * low_count - high_count)
    end
    return weights
end

function check_modal_forests()
    A = sparse([1, 1, 2, 3, 3], [2, 3, 3, 1, 2], [0.2, 0.8, 0.9, 0.3, 0.3], 4, 4)
    n = size(A, 1)
    prepared = prepare_modal_graph(A, LOW_EIGENVALUE)
    high_roots, low_next, path, separate_roots, next = ntuple(_ -> zeros(Int32, n), 5)
    retained = Vector{Bool}(undef, n)
    rng_shared = Xoshiro(617)
    rng_separate = Xoshiro(617)
    for _ in 1:1_000
        shared_arrows!(high_roots, low_next, retained, path, prepared, rng_shared)
        modal_roots!(separate_roots, next, prepared.graph, prepared.high_continue, rng_separate)
        @assert high_roots == separate_roots "Shared method changed the high-mode forest"
        @assert low_next[4] == 4 "Zero-out-degree vertex must absorb"
        for start in 1:n
            current = start
            for _ in 1:n
                current = low_next[current]
            end
            @assert low_next[current] == current "The low mode contains a cycle"
        end
    end
    C = topic_matrix(2)
    S = Diagonal(1 .+ vec(sum(A; dims=2)))
    rhs = [fill(1 / n, n); zeros(n)]
    exact = (transpose(kron(Matrix{Float64}(I, 2, 2), S) - kron(C, Matrix(A))) \ rhs)[n+1:2n]
    for strategy in (Val(:shared), Val(:separate))
        observed = modal_forest_weights(A, 100_000, 617, strategy)
        @assert maximum(abs, observed - exact) < 0.005 (strategy, observed, exact)
    end
    @assert all(iszero, modal_forest_weights(spzeros(4, 4), 10, 617, Val(:shared)))
    println("Forest checks passed for a weighted cyclic graph and a graph without edges.")
end

function measure_forest(method, A, C, opinions, samples, seed)
    GC.gc()
    started = time_ns()
    weights = if method == :Signed
        PaperSampling.forest_weights(A, C, 1, 2, samples, seed)
    elseif method == :Separate
        modal_forest_weights(A, samples, seed, Val(:separate))
    else
        modal_forest_weights(A, samples, seed, Val(:shared))
    end
    allocation = allocate_budget(weights, opinions)
    elapsed = (time_ns() - started) / 1e9
    @assert all(isfinite, weights) && sum(abs, allocation) <= BUDGET + 1e-10
    return (; weights, allocation, elapsed)
end

function run_forests(data_dir, trials, samples, output_dir, labels)
    trials > 0 && samples > 0 || throw(ArgumentError("TRIALS and FORESTS must be positive"))
    selected = filter(dataset -> first(dataset) in labels, FOREST_DATASETS)
    Set(first.(selected)) == Set(labels) || throw(ArgumentError("Unknown network in $(join(labels, ", "))"))
    BLAS.set_num_threads(1)
    check_modal_forests()
    C = topic_matrix(2)
    warm = sparse([1, 2, 3], [2, 3, 1], ones(3), 4, 4)
    methods = [:Signed, :Separate, :Shared]
    for method in methods
        measure_forest(method, warm, C, zeros(4), 30, 617)
    end
    mkpath(output_dir)
    open(joinpath(output_dir, "forest-run-info.txt"), "w") do out
        println(out, "Julia ", VERSION, ", ", Sys.ARCH, ", ", first(Sys.cpu_info()).model)
        println(out, "Julia threads ", Threads.nthreads(), ", BLAS threads ", BLAS.get_num_threads())
        println(out, "C = ", C, ", p = 1, q = 2, allocation budget = ", BUDGET)
        println(out, "Trials: ", trials, "; ", samples, " forests per trial (per mode for Separate and Shared).")
        println(out, "End-to-end time includes graph/alias setup, sampling, aggregation, and budget allocation.")
        println(out, "Input loading, opinion generation, and reference computation are excluded.")
        println(out, "Signed uses the revised signed Wilson sampler; Separate draws modes independently.")
        println(out, "Shared draws both modes from one marked Wilson cycle-popping process.")
        println(out, "The reference uses matrix-free Jacobi with verified residual/n <= ", REFERENCE_ETA, ".")
        println(out, "Graph order and seeds are fixed: opinion seed ", C_SEED, " + graph index; sampling seed ",
            SAMPLE_SEED, " + 100000 * graph index + 10000 * trial.")
        for (label, file, n, m) in selected
            println(out, label, ": ", file, ", ", n, " vertices and ", m, " raw edges")
        end
    end
    open(joinpath(output_dir, "forest-trials.tsv"), "w") do raw
        open(joinpath(output_dir, "forest-summary.tsv"), "w") do summary
            printrow(raw, ("graph", "n", "m", "trial", "method", "seconds", "weight_gap_inf",
                "squared_weight_gap", "relative_gain_loss"))
            printrow(summary, ("graph", "n", "m", "method", "median_seconds", "median_weight_gap_inf",
                "mean_squared_weight_gap", "median_relative_gain_loss"))
            for (index, (label, file, n, m)) in enumerate(selected)
                A = read_snap(joinpath(data_dir, file), n, m)
                reference, bound = tighter_reference(A, C)
                @assert bound <= REFERENCE_ETA
                opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
                optimum = dot(reference, allocate_budget(reference, opinions))
                @assert optimum > 0
                results = Dict(method => NTuple{4,Float64}[] for method in methods)
                for trial in 1:trials
                    for method in circshift(methods, 1 - trial)
                        seed = SAMPLE_SEED + 100_000 * index + 10_000 * trial
                        run = measure_forest(method, A, C, opinions, samples, seed)
                        gap = run.weights - reference
                        loss = (optimum - dot(reference, run.allocation)) / optimum
                        metrics = (run.elapsed, norm(gap, Inf), sum(abs2, gap), loss)
                        push!(results[method], metrics)
                        printrow(raw, (label, n, nnz(A), trial, method, metrics...))
                        flush(raw)
                        @printf("%s trial %d %s %.3f s\n", label, trial, method, run.elapsed)
                        flush(stdout)
                    end
                end
                for method in methods
                    entries = results[method]
                    printrow(summary, (label, n, nnz(A), method, median(getindex.(entries, 1)),
                        median(getindex.(entries, 2)), mean(getindex.(entries, 3)), median(getindex.(entries, 4))))
                end
                flush(summary)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS == ["--check"]
        check_modal_forests()
    else
        isempty(ARGS) && error("Use --check or specify DATA_DIR [TRIALS] [FORESTS] [OUTPUT_DIR] [NETWORK...]")
        trials = length(ARGS) < 2 ? 3 : parse(Int, ARGS[2])
        samples = length(ARGS) < 3 ? 2_000 : parse(Int, ARGS[3])
        output_dir = length(ARGS) < 4 ? joinpath(@__DIR__, "..", "..", "runs", "modal-forests") : ARGS[4]
        labels = length(ARGS) < 5 ? ["Gnutella", "Epinions", "Stanford", "Twitter"] : ARGS[5:end]
        run_forests(first(ARGS), trials, samples, output_dir, labels)
    end
end
