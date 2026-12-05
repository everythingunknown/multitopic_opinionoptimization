module PaperSampling

using LinearAlgebra
using Random
using SparseArrays

export forest_weights, walk_weights, check_sampling

# The released implementations are ForestSampling and RandomWalk in
# https://github.com/everythingunknown/multitopic_opinionoptimization/blob/main/multi_optimization.jl.
# This implementation uses the manuscript's transition law and samples the
# network edge and topic edge independently, without materializing their product.
struct RowSampler
    offsets::Vector{Int}
    destinations::Vector{Int}
    masses::Vector{Float64}
    accept::Vector{Float64}
    aliases::Vector{Int}
end

function prepare_rows(outgoing::SparseMatrixCSC{Float64,Int})
    offsets = outgoing.colptr
    destinations = rowvals(outgoing)
    weights = nonzeros(outgoing)
    n = size(outgoing, 2)
    masses = zeros(n)
    maxwidth = 0
    uniform = true
    for row in 1:n
        first = offsets[row]
        width = offsets[row + 1] - first
        maxwidth = max(maxwidth, width)
        for position in first:first + width - 1
            masses[row] += abs(weights[position])
            uniform &= abs(weights[position]) == abs(weights[first])
        end
    end
    all(isfinite, masses) || throw(ArgumentError("outgoing row mass overflowed"))
    if uniform
        return RowSampler(offsets, destinations, masses, Float64[], Int[])
    end

    # Walker alias tables, one table per outgoing row. Scratch is reused.
    accept = ones(length(weights))
    aliases = Vector{Int}(undef, length(weights))
    scaled = Vector{Float64}(undef, maxwidth)
    small = Int[]
    large = Int[]
    sizehint!(small, maxwidth)
    sizehint!(large, maxwidth)
    for row in 1:n
        first = offsets[row]
        width = offsets[row + 1] - first
        width <= 1 && continue
        empty!(small)
        empty!(large)
        for index in 1:width
            scaled[index] = (abs(weights[first + index - 1]) / masses[row]) * width
            push!(scaled[index] < 1 ? small : large, index)
        end
        while !isempty(small) && !isempty(large)
            under = pop!(small)
            over = pop!(large)
            position = first + under - 1
            accept[position] = scaled[under]
            aliases[position] = first + over - 1
            scaled[over] = scaled[over] + scaled[under] - 1
            push!(scaled[over] < 1 ? small : large, over)
        end
    end
    return RowSampler(offsets, destinations, masses, accept, aliases)
end

@inline function draw_edge(rng, sampler, vertex)
    @inbounds begin
        first = sampler.offsets[vertex]
        last = sampler.offsets[vertex + 1] - 1
        first == last && return first
        position = rand(rng, first:last)
        if !isempty(sampler.accept) && rand(rng) >= sampler.accept[position]
            position = sampler.aliases[position]
        end
        return position
    end
end

struct SamplingSystem
    graph::RowSampler
    topics::RowSampler
    negative::BitVector
    absorption::Vector{Float64}
    n::Int
    k::Int
end

function prepare_sampling(A::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real}, p, q, samples)
    n, k = size(A, 1), size(C, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("A must be nonempty and square"))
    k > 0 && size(C, 2) == k || throw(ArgumentError("C must be nonempty and square"))
    1 <= p <= k && 1 <= q <= k || throw(ArgumentError("p and q must be valid topic indices"))
    samples > 0 || throw(ArgumentError("samples must be positive"))

    # Store outgoing rows as columns for contiguous, indexed weighted draws.
    adjacency = A isa SparseMatrixCSC{Float64,Int} ? A : SparseMatrixCSC{Float64,Int}(A)
    network = dropzeros!(sparse(transpose(adjacency)))
    all(w -> isfinite(w) && w >= 0, nonzeros(network)) ||
        throw(ArgumentError("A must have finite nonnegative weights"))
    all(iszero, diag(network)) || throw(ArgumentError("A must have zero diagonal"))
    graph = prepare_rows(network)

    topic_network = dropzeros!(sparse(transpose(SparseMatrixCSC{Float64,Int}(C))))
    topics = prepare_rows(topic_network)
    all(mass -> isapprox(mass, 1.0; atol=1e-12, rtol=0), topics.masses) ||
        throw(ArgumentError("each row of C must have absolute sum 1"))
    negative = BitVector(<(0).(nonzeros(topic_network)))
    absorption = inv.(1 .+ graph.masses)
    return SamplingSystem(graph, topics, negative, absorption, n, k)
end

@inline function move(rng, sys, vertex, topic)
    network_edge = draw_edge(rng, sys.graph, vertex)
    topic_edge = draw_edge(rng, sys.topics, topic)
    @inbounds return sys.graph.destinations[network_edge], sys.topics.destinations[topic_edge], sys.negative[topic_edge]
end

function walk_batch!(counts, sys, p, q, samples, rng)
    @inbounds for _ in 1:samples
        vertex = rand(rng, 1:sys.n)
        topic = p
        negative = false
        while sys.absorption[vertex] < 1 && rand(rng) >= sys.absorption[vertex]
            vertex, topic, flip = move(rng, sys, vertex, topic)
            negative = xor(negative, flip)
        end
        if topic == q
            counts[vertex] += negative ? -1 : 1
        end
    end
    return nothing
end

@inline function forest_root!(roots, successors, start, sys, rng)
    # State 2*((topic-1)*n + vertex-1)+1 is on the positive layer.
    # The next even state is its negative-layer copy.
    current = start
    @inbounds while iszero(roots[current])
        topic_index, vertex_index = divrem((current - 1) >>> 1, sys.n)
        vertex = vertex_index + 1
        absorb = sys.absorption[vertex]
        if absorb == 1 || rand(rng) < absorb
            roots[current] = current
            break
        end
        next_vertex, next_topic, flip = move(rng, sys, vertex, topic_index + 1)
        next_layer = xor(iseven(current), flip)
        next = 2 * ((next_topic - 1) * sys.n + next_vertex - 1) + 1 + next_layer
        successors[current] = next
        current = next
    end

    # Latest successors implicitly erase loops, as in Wilson's algorithm.
    @inbounds root = roots[current]
    current = start
    @inbounds while iszero(roots[current])
        roots[current] = root
        current = Int(successors[current])
    end
    return Int(root)
end

function forest_batch!(counts, sys, p, q, samples, rng, ::Type{Index}) where {Index<:Integer}
    states = Base.checked_mul(2, Base.checked_mul(sys.n, sys.k))
    roots = zeros(Index, states)
    successors = similar(roots)
    target_offset = (p - 1) * sys.n
    source_offset = (q - 1) * sys.n

    for _ in 1:samples
        fill!(roots, 0)
        # Wilson may start with the needed states. Later starts only attach
        # new paths, so the positive p-block roots already have their final law.
        @inbounds for vertex in 1:sys.n
            if sys.absorption[vertex] == 1
                if p == q
                    counts[vertex] += 1
                end
                continue
            end
            start = 2 * (target_offset + vertex - 1) + 1
            root = forest_root!(roots, successors, start, sys, rng)
            destination = ((root - 1) >>> 1) + 1 - source_offset
            if 1 <= destination <= sys.n
                counts[destination] += isodd(root) ? 1 : -1
            end
        end
    end
    return nothing
end

function sample_batches(sample!, sys, p, q, samples, seed, ::Type{Count}, extra...) where {Count<:Integer}
    workers = min(Threads.nthreads(), samples)
    partial_counts = [zeros(Count, sys.n) for _ in 1:workers]
    base, remainder = divrem(samples, workers)
    Threads.@threads for worker in 1:workers
        # Streams belong to the work chunks, not to mutable thread IDs.
        rng = Xoshiro(seed + worker - 1)
        sample!(partial_counts[worker], sys, p, q, base + (worker <= remainder), rng, extra...)
    end

    weights = zeros(sys.n)
    for counts in partial_counts
        @inbounds @simd for i in eachindex(weights)
            weights[i] += counts[i]
        end
    end
    return weights
end

"""Estimate topic-q weights using independent signed walks started uniformly on topic p."""
function walk_weights(A, C, p::Integer, q::Integer, samples::Integer, seed::Integer)
    sys = prepare_sampling(A, C, p, q, samples)
    count_type = samples <= typemax(Int32) ? Int32 : Int
    weights = sample_batches(walk_batch!, sys, p, q, samples, seed, count_type)
    weights ./= samples
    return weights
end

"""Estimate topic-q weights using Wilson random rooted forests on the virtual Gremban graph."""
function forest_weights(A, C, p::Integer, q::Integer, samples::Integer, seed::Integer)
    sys = prepare_sampling(A, C, p, q, samples)
    states = Base.checked_mul(2, Base.checked_mul(sys.n, sys.k))
    index_type = states <= typemax(Int32) ? Int32 : Int
    weights = sample_batches(forest_batch!, sys, p, q, samples, seed, Int, index_type)
    weights ./= float(samples) * sys.n
    return weights
end

function check_sampling()
    # Unequal edge weights, a dangling vertex, and competing signs in C.
    A = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.2, 0.8, 0.9, 0.3], 4, 4)
    C = [0.3 -0.5 0.2; 0.1 0.4 -0.5; -0.4 0.2 0.4]
    n, k = size(A, 1), size(C, 1)
    W = Matrix(kron(C, Matrix(A)))
    D = Diagonal(vec(sum(abs, W; dims=2)))
    for (p, q) in ((1, 2), (2, 3), (3, 3))
        source = zeros(n * k)
        source[(p - 1) * n + 1:p * n] .= 1
        expected = (transpose(I + D - W) \ source)[(q - 1) * n + 1:q * n] ./ n
        for estimate in (forest_weights, walk_weights)
            observed = estimate(A, C, p, q, 30_000, 617)
            @assert maximum(abs, observed - expected) < 0.03 (estimate, p, q, observed, expected)
        end
    end
    empty = spzeros(n, n)
    @assert forest_weights(empty, C, 1, 1, 10, 617) == fill(1 / n, n)
    @assert forest_weights(empty, C, 1, 2, 10, 617) == zeros(n)
    @assert walk_weights(empty, C, 1, 2, 10, 617) == zeros(n)
    return true
end

end # module PaperSampling
