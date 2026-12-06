using SparseArrays

struct SweepResidualVerifier{Adjacency<:SparseMatrixCSC}
    adjacency::Adjacency
    topics::Matrix{Float64}
    degree_plus_one::Vector{Float64}
    source_roundoff::Vector{Float64}
    candidate::Matrix{Float64}
    incoming::Vector{Float64}
    constant_roundoff::Float64
    reduction_roundoff::Float64
end

function sweep_gamma(operations)
    scaled = ldexp(Float64(operations), -53)
    scaled < 0.5 || throw(ArgumentError("too many rounding operations to enclose"))
    return nextfloat(scaled / (1.0 - scaled))
end

function sweep_rational_upper(value)
    result = Float64(value)
    isfinite(result) || throw(ArgumentError("topic matrix bound is not finite"))
    while Rational{BigInt}(result) < value
        result = nextfloat(result)
    end
    return result
end

"""
Set up a verifier for the exact row normalization of `raw`. The float matrix
`C` may be a rounded approximation used by the iterative solver.
"""
function SweepResidualVerifier(A::SparseMatrixCSC, C::AbstractMatrix{Float64},
                               raw::AbstractMatrix{Float64})
    n = size(A, 1)
    k = size(C, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("adjacency must be nonempty and square"))
    k > 0 && size(C, 2) == k && size(raw) == size(C) ||
        throw(ArgumentError("C and raw must be nonempty square matrices of the same size"))
    all(isone, nonzeros(A)) || throw(ArgumentError("adjacency must have unit edge weights"))
    all(isfinite, C) && all(isfinite, raw) || throw(ArgumentError("topic inputs must be finite"))

    raw_exact = Rational{BigInt}.(raw)
    row_mass = sum(abs, raw_exact; dims=2)
    all(!iszero, row_mass) || throw(ArgumentError("raw topic rows must have positive mass"))
    C_exact = raw_exact ./ row_mass
    C_float_exact = Rational{BigInt}.(C)
    kappa = sweep_rational_upper(maximum(sum(abs, C_float_exact; dims=2)))
    xi = sweep_rational_upper(maximum(sum(abs, C_float_exact .- C_exact; dims=2)))

    degrees = zeros(Int, n)
    graph_roundoff = zeros(Float64, n)
    sources = rowvals(A)
    for node in 1:n
        edges = nzrange(A, node)
        gamma = sweep_gamma(length(edges) + k + 4)
        for edge in edges
            source = sources[edge]
            degrees[source] += 1
            graph_roundoff[source] = nextfloat(graph_roundoff[source] + gamma)
        end
    end
    maximum(degrees) < (1 << 52) || throw(ArgumentError("degree is too large to represent 1+d exactly"))
    degree_plus_one = Float64.(degrees .+ 1)

    diagonal_roundoff = sweep_gamma(3)
    source_roundoff = graph_roundoff
    for i in eachindex(degree_plus_one)
        graph_term = nextfloat(kappa * graph_roundoff[i])
        diagonal_term = nextfloat(diagonal_roundoff * degree_plus_one[i])
        normalization_term = nextfloat(xi * degrees[i])
        source_roundoff[i] = nextfloat(nextfloat(graph_term + diagonal_term) + normalization_term)
    end
    # Graph sums, residual additions and integer diagonal products are exact
    # when their results are subnormal. Each non-integer topic product can
    # incur an absolute underflow error, then at most k+1 subsequent additions.
    min_subnormal = nextfloat(0.0)
    underflow_operations = nextfloat(nextfloat((2.0 * n) * k) * k)
    underflow_slack = nextfloat(underflow_operations * min_subnormal)
    constant_roundoff = nextfloat(nextfloat(diagonal_roundoff * n) + underflow_slack)
    return SweepResidualVerifier(A, Matrix(C), degree_plus_one, source_roundoff,
        Matrix{Float64}(undef, n, k), zeros(k), constant_roundoff, sweep_gamma(n + k + 4))
end

function sweep_upper_reduction(computed, roundoff)
    return nextfloat(computed / prevfloat(1.0 - roundoff))
end

"""
Enclose the original residual on the stored candidate X. The normalized and
unnormalized bounds apply to the exact normalization of the raw topic matrix.
The source is all ones in the first topic, as in the scaling sweep.
"""
function sweep_original_residual(verifier::SweepResidualVerifier, X::AbstractMatrix{Float64})
    A = verifier.adjacency
    n = size(A, 1)
    k = size(verifier.topics, 1)
    size(X) == (n, k) || throw(DimensionMismatch("candidate must have n rows and k topics"))
    sources = rowvals(A)
    incoming = verifier.incoming
    residual_sum = 0.0
    error_sum = 0.0
    @inbounds for node in 1:n
        fill!(incoming, 0.0)
        for edge in nzrange(A, node)
            source = sources[edge]
            for t in 1:k
                incoming[t] += X[source, t]
            end
        end
        residual_row = 0.0
        candidate_row = 0.0
        for topic in 1:k
            mixed = 0.0
            for t in 1:k
                mixed += incoming[t] * verifier.topics[t, topic]
            end
            value = X[node, topic]
            rhs = topic == 1 ? 1.0 : 0.0
            residual = (rhs - verifier.degree_plus_one[node] * value) + mixed
            residual_row += abs(residual)
            candidate_row += abs(value)
        end
        residual_sum += residual_row
        error_sum += nextfloat(verifier.source_roundoff[node] * candidate_row)
    end
    if !isfinite(residual_sum) || !isfinite(error_sum)
        return (measured=Inf, bound=Inf, unnormalized_bound=Inf)
    end
    residual_upper = sweep_upper_reduction(residual_sum, verifier.reduction_roundoff)
    error_upper = sweep_upper_reduction(error_sum, verifier.reduction_roundoff)
    unnormalized_bound = nextfloat(nextfloat(residual_upper + error_upper) + verifier.constant_roundoff)
    return (
        measured=residual_sum / n,
        bound=nextfloat(unnormalized_bound / n),
        unnormalized_bound=unnormalized_bound,
    )
end

"""
Recover the unnormalized candidate from a topic-major scaled iterate and enclose
its residual. The returned X is scratch storage and is overwritten on the next call.
"""
function sweep_original_residual!(verifier::SweepResidualVerifier, y::AbstractVector{Float64})
    X = verifier.candidate
    n, k = size(X)
    length(y) == n * k || throw(DimensionMismatch("scaled iterate must have length nk"))
    @inbounds for topic in 1:k
        offset = (topic - 1) * n
        for node in 1:n
            X[node, topic] = y[offset + node] / verifier.degree_plus_one[node]
        end
    end
    return (; X, sweep_original_residual(verifier, X)...)
end
