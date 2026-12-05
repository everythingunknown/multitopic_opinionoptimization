using LinearAlgebra
using SparseArrays

struct ExplicitSolver
    operator::SparseMatrixCSC{Float64,Int}
    inverse_denominator::Vector{Float64}
    source::Vector{Float64}
    current::Vector{Float64}
    next::Vector{Float64}
end

struct FactorizedSolver{TopicMatrix<:AbstractMatrix{Float64}}
    operator::SparseMatrixCSC{Float64,Int}
    topics::TopicMatrix
    inverse_denominator::Vector{Float64}
    source::Matrix{Float64}
    current::Matrix{Float64}
    next::Matrix{Float64}
    network_product::Matrix{Float64}
end

function prepare_inputs(A::AbstractMatrix{<:Real}, C::AbstractMatrix{<:Real}, p::Integer)
    n = size(A, 1)
    k = size(C, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("A must be nonempty and square"))
    k > 0 && size(C, 2) == k || throw(ArgumentError("C must be nonempty and square"))
    1 <= p <= k || throw(ArgumentError("p must identify a column of C"))

    adjacency = SparseMatrixCSC{Float64,Int}(A)
    dropzeros!(adjacency)
    all(weight -> 0 <= weight <= 1, nonzeros(adjacency)) ||
        throw(ArgumentError("A must have finite weights in [0, 1]"))
    all(iszero, diag(adjacency)) || throw(ArgumentError("A must have zero diagonal"))

    topics = if C isa SparseMatrixCSC
        dropzeros!(SparseMatrixCSC{Float64,Int}(C))
    else
        Matrix{Float64}(C)
    end
    row_masses = vec(sum(abs, topics; dims=2))
    all(mass -> isapprox(mass, 1.0; atol=1e-12, rtol=0.0), row_masses) ||
        throw(ArgumentError("each row of C must have absolute sum 1"))

    inverse_denominator = inv.(1 .+ vec(sum(adjacency; dims=2)))
    return adjacency, topics, inverse_denominator, n, k
end

function prepare_explicit(A, C, p)
    adjacency, topics, inverse_denominator, n, k = prepare_inputs(A, C, p)
    W = kron(sparse(topics), adjacency)
    operator = transpose(W) * spdiagm(0 => repeat(inverse_denominator, k))
    source = zeros(n * k)
    source[(p - 1) * n + 1:p * n] .= 1.0
    return ExplicitSolver(operator, inverse_denominator, source, similar(source), similar(source))
end

function prepare_factorized(A, C, p)
    adjacency, topics, inverse_denominator, n, k = prepare_inputs(A, C, p)
    operator = transpose(adjacency) * spdiagm(0 => inverse_denominator)
    source = zeros(n, k)
    source[:, p] .= 1.0
    return FactorizedSolver(
        operator, topics, inverse_denominator, source,
        similar(source), similar(source), similar(source),
    )
end

function multiply_operator!(next, prep::ExplicitSolver, current)
    mul!(next, prep.operator, current)
    return nothing
end

function multiply_operator!(next, prep::FactorizedSolver, current)
    # Columns are topics. The sparse operator is A' * (I + D_A)^(-1).
    mul!(prep.network_product, prep.operator, current)
    mul!(next, prep.network_product, prep.topics)
    return nothing
end

function solve!(prep::Union{ExplicitSolver,FactorizedSolver}, q::Integer, threshold::Real)
    n = length(prep.inverse_denominator)
    k = length(prep.source) ÷ n
    1 <= q <= k || throw(ArgumentError("q must identify a column of C"))
    isfinite(threshold) && threshold > 0 || throw(ArgumentError("threshold must be finite and positive"))

    current, next = prep.current, prep.next
    fill!(current, 0.0)
    iterations = 0
    while true
        multiply_operator!(next, prep, current)
        last_increment = 0.0
        # A linear index follows the same topic-major ordering in both workspaces.
        @inbounds for i in eachindex(next)
            next[i] += prep.source[i]
            last_increment += abs(next[i] - current[i])
        end
        iterations += 1
        if last_increment < threshold
            offset = (q - 1) * n
            weights = Vector{Float64}(undef, n)
            @inbounds for i in eachindex(weights)
                weights[i] = (prep.inverse_denominator[i] * next[offset + i]) / n
            end
            return (weights=weights, iterations=iterations, last_increment=last_increment)
        end
        current, next = next, current
    end
end

"""Bytes in retained solver data, excluding construction temporaries and returned weights."""
workspace_bytes(prep::Union{ExplicitSolver,FactorizedSolver}) = Base.summarysize(prep)

function selfcheck()
    # A nonsymmetric weighted graph with a zero-out-degree vertex.
    adjacency = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.75, 0.2, 0.5, 0.8], 4, 4)
    cases = (
        (adjacency, [0.6 -0.4; -0.3 0.7], 1, 2),
        (adjacency, [0.4 -0.6 0.0; 0.2 0.3 0.5; -0.2 0.0 0.8], 2, 1),
        # Eigenvalue 1/2 is defective. Factorized iteration needs no diagonalization.
        (adjacency, [0.5 0.5 0.0; 0.0 0.5 0.5; 0.0 0.0 1.0], 1, 3),
        (adjacency, sparse([1.0 0.0; 0.0 1.0]), 1, 2),
        (spzeros(4, 4), [0.6 -0.4; -0.3 0.7], 1, 1),
    )

    for (A, C, p, q) in cases
        n, k = size(A, 1), size(C, 1)
        W = Matrix(kron(sparse(C), A))
        D = Diagonal(vec(sum(abs, W; dims=2)))
        source = zeros(n * k)
        source[(p - 1) * n + 1:p * n] .= 1.0
        exact = transpose(I + D - W) \ source
        reference = exact[(q - 1) * n + 1:q * n] ./ n
        threshold = n * 1e-10
        explicit = prepare_explicit(A, C, p)
        factorized = prepare_factorized(A, C, p)
        direct_result = solve!(explicit, q, threshold)
        factor_result = solve!(factorized, q, threshold)
        @assert direct_result.last_increment < threshold
        @assert factor_result.last_increment < threshold
        @assert direct_result.iterations == factor_result.iterations
        @assert maximum(abs, direct_result.weights - reference) <= threshold / n + 16eps(Float64)
        @assert maximum(abs, factor_result.weights - reference) <= threshold / n + 16eps(Float64)
        @assert maximum(abs, direct_result.weights - factor_result.weights) <= 16eps(Float64)

        # Repeated calls reset the iterate and do not overwrite previously returned weights.
        direct_copy = copy(direct_result.weights)
        factor_copy = copy(factor_result.weights)
        @assert solve!(explicit, q, threshold) == direct_result
        @assert solve!(factorized, q, threshold) == factor_result
        solve!(explicit, mod1(q + 1, k), threshold)
        solve!(factorized, mod1(q + 1, k), threshold)
        @assert direct_result.weights == direct_copy
        @assert factor_result.weights == factor_copy
    end
    return true
end
