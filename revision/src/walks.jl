using LinearAlgebra

function shared_prefix(outgoing, absorption, steps::Integer)
    steps >= 0 || throw(ArgumentError("The prefix length must be nonnegative"))
    n = length(absorption)
    states = Matrix{Float64}(undef, n, steps)
    mass = ones(n)
    temporary = similar(mass)
    for column in axes(states, 2)
        copyto!(view(states, :, column), mass)
        @. temporary = absorption * mass
        mul!(mass, outgoing, temporary)
    end
    return (; states, mass, survival=sum(mass)/n, steps)
end

function prefix_weights(absorption, prefix, coefficients)
    n = length(absorption)
    weights = zeros(n)
    if prefix.steps > 0
        mul!(weights, prefix.states, view(coefficients, 1:prefix.steps))
        @. weights = weights * absorption / n
    end
    return weights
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

const PREFIX_LENGTH = 8
const WALK_LENGTH_CACHE = 1024
const COMMON_NETWORKS = ("Epinions", "Stanford")

function common_graph(A)
    n = size(A, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("Expected a nonempty square graph"))
    outgoing = dropzeros!(sparse(transpose(A)))
    all(w -> isfinite(w) && w >= 0, nonzeros(outgoing)) && all(iszero, diag(outgoing)) ||
        throw(ArgumentError("Expected a nonnegative loopless graph"))
    sampler = PaperSampling.prepare_rows(outgoing)
    absorption = inv.(1 .+ sampler.masses)
    return (; n, outgoing, sampler, absorption)
end

function tail_starts(graph, prefix)
    iszero(prefix.steps) && return 1:graph.n
    outgoing = dropzeros!(SparseMatrixCSC(graph.n, 1, [1, graph.n+1], collect(1:graph.n), copy(prefix.mass)))
    return PaperSampling.prepare_rows(outgoing)
end

@inline draw_start(rng, starts::UnitRange) = rand(rng, starts)
@inline draw_start(rng, starts::PaperSampling.RowSampler) = starts.destinations[PaperSampling.draw_edge(rng, starts, 1)]

@inline function terminal_and_steps(rng, graph, starts)
    vertex = draw_start(rng, starts)
    steps = 0
    @inbounds while graph.absorption[vertex] < 1 && rand(rng) >= graph.absorption[vertex]
        edge = PaperSampling.draw_edge(rng, graph.sampler, vertex)
        vertex = graph.sampler.destinations[edge]
        steps += 1
    end
    return vertex, steps
end

function shared_walk_weights(A, C, p, q, samples::Integer, seed::Integer; steps::Integer=0, matched_variance=false)
    samples > 0 || throw(ArgumentError("Expected positive sample count"))
    graph = common_graph(A)
    prefix = shared_prefix(graph.outgoing, graph.absorption, steps)
    coefficients = topic_coefficients(C, p, q, steps + WALK_LENGTH_CACHE)
    weights = prefix_weights(graph.absorption, prefix, coefficients)
    iszero(prefix.survival) && return (; weights, walks=0, survival=0.0)
    walks = matched_variance ? max(1, ceil(Int, samples * prefix.survival)) : samples
    starts = tail_starts(graph, prefix)
    workers = min(Threads.nthreads(), walks)
    counts = zeros(graph.n, workers)
    Threads.@threads for worker in 1:workers
        rng = Xoshiro(seed + worker - 1)
        sample_count = fld(worker * walks, workers) - fld((worker - 1) * walks, workers)
        @inbounds for _ in 1:sample_count
            terminal, tail_steps = terminal_and_steps(rng, graph, starts)
            path_length = steps + tail_steps
            weight = path_length <= steps + WALK_LENGTH_CACHE ? coefficients[path_length+1] : (C^path_length)[p,q]
            counts[terminal, worker] += weight
        end
    end
    weights .+= (prefix.survival / walks) .* vec(sum(counts; dims=2))
    return (; weights, walks, survival=prefix.survival)
end

function measure_common_walk(method,A,C,opinions,samples,seed)
    GC.gc()
    started = time_ns()
    estimate = if method == :Signed
        (; weights=PaperSampling.walk_weights(A,C,1,2,samples,seed), walks=samples, survival=1.0)
    else
        steps = method == :Shared ? 0 : PREFIX_LENGTH
        shared_walk_weights(A,C,1,2,samples,seed; steps, matched_variance=(method==:ReducedTail))
    end
    allocation = allocate_budget(estimate.weights,opinions)
    elapsed = (time_ns()-started)/1e9
    @assert all(isfinite,estimate.weights) && sum(abs,allocation) <= BUDGET+1e-10
    return (; estimate..., allocation, elapsed)
end
