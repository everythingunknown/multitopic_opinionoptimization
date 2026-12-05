# julia --startup-file=no --history-file=no -t 10 benchmark.jl DATA_DIR [TRIALS] [WALKS] [OUTPUT_DIR]
const COMPANION = joinpath(@__DIR__, "..", "..")
include(joinpath(COMPANION, "benchmarks", "topic-scaling", "common.jl"))
include(joinpath(COMPANION, "src", "sampling.jl"))

const REUSE_DATASETS = [DATASETS...,
    ("Pokec", "soc-pokec-relationships.txt.gz", 1_632_803, 30_622_564),
    ("cit-Patents", "cit-Patents.txt.gz", 3_774_768, 16_518_948),
]

struct WalkBank{Index<:Integer}
    endpoints::Vector{Index}
    lengths::Vector{Int32}
    n::Int
    longest::Int
end

function draw_walk_batch!(endpoints, lengths, graph, absorption, n, sample_range, rng)
    longest = 0
    @inbounds for sample in sample_range
        vertex = rand(rng, 1:n)
        steps = 0
        while absorption[vertex] < 1 && rand(rng) >= absorption[vertex]
            edge = PaperSampling.draw_edge(rng, graph, vertex)
            vertex = graph.destinations[edge]
            steps += 1
        end
        endpoints[sample] = vertex
        lengths[sample] = steps
        longest = max(longest, steps)
    end
    return longest
end

function walk_bank(A, samples, seed)
    n = size(A, 1)
    n > 0 && size(A, 2) == n && samples > 0 || throw(ArgumentError("Invalid graph or sample count"))
    outgoing = dropzeros!(sparse(transpose(A)))
    all(w -> isfinite(w) && w >= 0, nonzeros(outgoing)) && all(iszero, diag(outgoing)) ||
        throw(ArgumentError("Expected a nonnegative loopless graph"))
    graph = PaperSampling.prepare_rows(outgoing)
    absorption = inv.(1 .+ graph.masses)
    index_type = n <= typemax(Int32) ? Int32 : Int
    endpoints = Vector{index_type}(undef, samples)
    lengths = Vector{Int32}(undef, samples)
    workers = min(Threads.nthreads(), samples)
    maxima = zeros(Int, workers)
    Threads.@threads for worker in 1:workers
        sample_range = (fld((worker - 1) * samples, workers) + 1):fld(worker * samples, workers)
        maxima[worker] = draw_walk_batch!(endpoints, lengths, graph, absorption, n,
            sample_range, Xoshiro(seed + worker - 1))
    end
    return WalkBank(endpoints, lengths, n, maximum(maxima))
end

function topic_coefficients(C, p, q, longest)
    current = zeros(size(C, 1))
    current[p] = 1.0
    next = similar(current)
    coefficients = Vector{Float64}(undef, longest + 1)
    coefficients[1] = current[q]
    for step in 1:longest
        mul!(next, transpose(C), current)
        coefficients[step + 1] = next[q]
        current, next = next, current
    end
    return coefficients
end

function replay_walks(bank, coefficients)
    samples = length(bank.endpoints)
    workers = min(Threads.nthreads(), samples)
    partial = zeros(bank.n, workers)
    Threads.@threads for worker in 1:workers
        sample_range = (fld((worker - 1) * samples, workers) + 1):fld(worker * samples, workers)
        @inbounds for sample in sample_range
            endpoint = bank.endpoints[sample]
            length_index = bank.lengths[sample] + 1
            partial[endpoint, worker] += coefficients[length_index]
        end
    end
    return vec(sum(partial; dims=2)) ./ samples
end

function length_distribution(bank)
    count_by_length = zeros(Int, bank.longest + 1)
    @inbounds for steps in bank.lengths
        count_by_length[steps + 1] += 1
    end
    return count_by_length ./ length(bank.lengths)
end

function report_trial!(out, label, query, trial, mode, samples, time_ms, bank_ms, weights, allocation,
                       reference, optimum, gain, variance_proxy, signed_proxy)
    gap = weights - reference
    @assert all(isfinite, weights) && sum(abs, allocation) <= BUDGET + 1e-10
    max_gap = norm(gap, Inf)
    squared_gap = sum(abs2, gap)
    loss = (optimum - gain) / optimum
    record = (label, query, trial, mode, samples, time_ms, bank_ms, max_gap, squared_gap,
              loss, variance_proxy, signed_proxy)
    printrow(out, record)
    return (; time_ms, bank_ms, max_gap, squared_gap, relative_gain_loss=loss, variance_proxy)
end

function compare_direct!(out, label, trial, A, queries, opinions, references, optima, samples, seed)
    rows = NamedTuple[]
    for (j, (query, C)) in enumerate(queries)
        GC.gc()
        started = time_ns()
        weights = PaperSampling.walk_weights(A, C, 1, 2, samples, seed + 100j)
        allocation = allocate_budget(weights, opinions)
        ms = (time_ns() - started) / 1e6
        push!(rows, report_trial!(out, label, query, trial, "Signed", samples, ms, 0.0, weights, allocation,
            references[j], optima[j], dot(references[j], allocation), "NA", "NA"))
    end
    return rows
end

function compare_reuse!(out, label, trial, A, queries, opinions, references, optima, samples, seed)
    GC.gc()
    started = time_ns()
    bank = walk_bank(A, samples, seed)
    bank_ms = (time_ns() - started) / 1e6
    frequencies = length_distribution(bank)
    rows = NamedTuple[]
    signed_proxies = Float64[]
    for (j, (query, C)) in enumerate(queries)
        GC.gc()
        started = time_ns()
        coefficients = topic_coefficients(C, 1, 2, bank.longest)
        weights = replay_walks(bank, coefficients)
        allocation = allocate_budget(weights, opinions)
        ms = (time_ns() - started) / 1e6
        ref_square = sum(abs2, references[j])
        proxy = dot(frequencies, abs2.(coefficients)) - ref_square
        signed_proxy = dot(frequencies, topic_coefficients(abs.(C), 1, 2, bank.longest)) - ref_square
        @assert proxy > 0 && proxy <= signed_proxy + 1e-15
        push!(signed_proxies, signed_proxy)
        push!(rows, report_trial!(out, label, query, trial, "Replay", samples, ms, bank_ms, weights, allocation,
            references[j], optima[j], dot(references[j], allocation), proxy, signed_proxy))
    end
    return rows, signed_proxies, bank.longest
end

function check_reuse()
    A = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.2, 0.8, 0.9, 0.3], 4, 4)
    bank = walk_bank(A, 150_000, 617)
    for C in (topic_matrix(2), [0.5 0.5 0; 0 0.5 0.5; 0 0 1], [0.5 -0.5; 0.5 0.5])
        sys = ScaledSystem(A, C, 1)
        B = Matrix{Float64}(I, length(sys.rhs), length(sys.rhs)) - kron(transpose(C), Matrix(sys.network))
        reference = weight_slice(sys, B \ sys.rhs, 2)
        weights = replay_walks(bank, topic_coefficients(C, 1, 2, bank.longest))
        @assert norm(weights - reference, Inf) < 0.003
    end
    empty_bank = walk_bank(spzeros(4,4), 20, 617)
    @assert empty_bank.longest == 0
    @assert iszero(replay_walks(empty_bank, topic_coefficients(topic_matrix(2), 1, 2, 0)))
end

function run_reuse(data_dir, output_dir, reps, samples)
    Threads.nthreads() == 10 || error("Run with -t 10 to match the manuscript's sampling benchmark")
    BLAS.set_num_threads(1)
    matrices = random_topics()
    queries = [("Fixed", topic_matrix(2)), [("Gaussian-k$k", matrices[k]) for k in TOPICS]...]
    check_reuse()
    warm = synthetic_graph(30, 4)
    opinions = zeros(30)
    reference, _, _, _ = iterative_weights(warm, queries[1][2], REFERENCE_ETA)
    optimum = dot(reference, allocate_budget(reference, opinions))
    compare_reuse!(devnull, "warm", 0, warm, queries[1:1], opinions, [reference], [optimum], 200, SAMPLE_SEED)
    compare_direct!(devnull, "warm", 0, warm, queries[1:1], opinions, [reference], [optimum], 200, SAMPLE_SEED)
    mkpath(output_dir)
    open(joinpath(output_dir, "trials.tsv"), "w") do per_query
        printrow(per_query, ("graph", "query", "trial", "method", "walks", "query_ms", "bank_ms",
            "max_weight_gap", "sum_squared_weight_gap", "relative_target_gain_loss", "replay_sample_variance_proxy",
            "signed_sample_variance_proxy"))
        open(joinpath(output_dir, "timings.tsv"), "w") do timing
            printrow(timing, ("graph", "trial", "walks", "bank_ms", "observed_max_walk_length", "fixed_signed_ms",
                "fixed_replay_ms", "all_signed_ms", "all_replay_ms", "fixed_sample_variance_ratio", "gaussian_k10_sample_variance_ratio"))
            for (index, (label, file, n, m)) in enumerate(REUSE_DATASETS)
                println("Loading ", label)
                flush(stdout)
                path = joinpath(data_dir, file)
                A = read_snap(path, n, m)
                opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
                references = [first(iterative_weights(A, C, REFERENCE_ETA)) for (_, C) in queries]
                optima = [dot(weights, allocate_budget(weights, opinions)) for weights in references]
                @assert all(>(0), optima)
                for trial in 1:reps
                    seed = SAMPLE_SEED + 100_000index + 1000trial
                    if isodd(trial)
                        cached, proxies, longest = compare_reuse!(per_query, label, trial, A, queries, opinions,
                            references, optima, samples, seed)
                        direct = compare_direct!(per_query, label, trial, A, queries, opinions, references,
                            optima, samples, seed)
                    else
                        direct = compare_direct!(per_query, label, trial, A, queries, opinions, references,
                            optima, samples, seed)
                        cached, proxies, longest = compare_reuse!(per_query, label, trial, A, queries, opinions,
                            references, optima, samples, seed)
                    end
                    bank_ms = cached[1].bank_ms
                    direct_ms = sum(r.time_ms for r in direct)
                    replay_ms = sum(r.time_ms for r in cached)
                    printrow(timing, (label, trial, samples, bank_ms, longest, direct[1].time_ms, cached[1].time_ms,
                        direct_ms, replay_ms, proxies[1]/cached[1].variance_proxy, proxies[end]/cached[end].variance_proxy))
                    flush(timing)
                    flush(per_query)
                    @printf("  %s trial %d: fixed %.3f / %.3f s; six queries %.3f / %.3f s (signed / reused)\n",
                        label, trial, direct[1].time_ms/1000, (bank_ms + cached[1].time_ms)/1000,
                        direct_ms/1000, (bank_ms + replay_ms)/1000)
                    flush(stdout)
                end
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    reps = length(ARGS) < 2 ? 3 : parse(Int, ARGS[2])
    samples = length(ARGS) < 3 ? WALKS : parse(Int, ARGS[3])
    output_dir = length(ARGS) < 4 ? (@__DIR__) : ARGS[4]
    run_reuse(first(ARGS), output_dir, reps, samples)
end
