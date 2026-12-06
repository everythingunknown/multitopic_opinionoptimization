using SparseArrays

struct Table1ResidualVerifier{Adjacency<:SparseMatrixCSC}
    adjacency::Adjacency
    degree_plus_one::Vector{Float64}
    absorption_multipliers::Vector{Float64}
    mass_multipliers::Vector{Float64}
    candidate::Matrix{Float64}
    operator_roundoff::Float64
    reduction_roundoff::Float64
end

function compj_gamma(operations)
    scaled = ldexp(Float64(operations), -53)
    scaled < 0.5 || throw(ArgumentError("too many rounding operations to enclose"))
    return nextfloat(scaled / (1.0 - scaled))
end

function Table1ResidualVerifier(A::SparseMatrixCSC)
    n = size(A, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("adjacency must be nonempty and square"))
    all(isone, nonzeros(A)) || throw(ArgumentError("adjacency must have unit edge weights"))
    degrees = zeros(Int, n)
    max_indegree = 0
    sources = rowvals(A)
    for node in 1:n
        incoming = nzrange(A, node)
        max_indegree = max(max_indegree, length(incoming))
        for edge in incoming
            degrees[sources[edge]] += 1
        end
    end
    maximum(degrees) < (1 << 49) ||
        throw(ArgumentError("degree is too large to represent 10(1+d) exactly"))
    degree_plus_one = Float64.(degrees .+ 1)
    absorption_multipliers = 10.0 .* degree_plus_one
    mass_multipliers = Float64.(1 .+ 2 .* degrees)
    return Table1ResidualVerifier(
        A, degree_plus_one, absorption_multipliers, mass_multipliers,
        Matrix{Float64}(undef, n, 2), compj_gamma(max_indegree + 4), compj_gamma(n + 4),
    )
end

function compj_upper_reduction(computed, roundoff)
    return nextfloat(computed / prevfloat(1.0 - roundoff))
end

"""
Enclose the original-system residual of the stored Float64 candidate X.

This helper is specialized to Table 1: the source is the all-ones vector in
topic 1, graph edges have exact unit weight, and C is the exact decimal matrix
[0.6 -0.4; -0.3 0.7]. It evaluates 10 r using the integer topic coefficients.
The unnormalized bound is suitable for comparisons in the stored X coordinates.
"""
function table1_original_residual(verifier::Table1ResidualVerifier, X::AbstractMatrix{Float64})
    A = verifier.adjacency
    n = size(A, 1)
    size(X) == (n, 2) || throw(DimensionMismatch("candidate must have n rows and two topics"))
    sources = rowvals(A)
    residual_mass = 0.0
    candidate_mass = 0.0
    @inbounds for node in 1:n
        incoming_topic1 = 0.0
        incoming_topic2 = 0.0
        for edge in nzrange(A, node)
            source = sources[edge]
            incoming_topic1 += X[source, 1]
            incoming_topic2 += X[source, 2]
        end
        x1 = X[node, 1]
        x2 = X[node, 2]
        multiplier = verifier.absorption_multipliers[node]
        r1 = (10.0 - multiplier * x1) + (6.0 * incoming_topic1 - 3.0 * incoming_topic2)
        r2 = (-multiplier * x2) + (-4.0 * incoming_topic1 + 7.0 * incoming_topic2)
        residual_mass += abs(r1) + abs(r2)
        candidate_mass += verifier.mass_multipliers[node] * (abs(x1) + abs(x2))
    end
    if !isfinite(residual_mass) || !isfinite(candidate_mass)
        return (measured=Inf, bound=Inf, unnormalized_bound=Inf)
    end
    residual_upper = compj_upper_reduction(residual_mass, verifier.reduction_roundoff)
    mass_upper = compj_upper_reduction(candidate_mass, verifier.reduction_roundoff)
    absolute_work = nextfloat(Float64(n) + mass_upper)
    operator_slack = nextfloat(verifier.operator_roundoff * absolute_work)
    unnormalized_bound = nextfloat(nextfloat(residual_upper / 10.0) + operator_slack)
    return (
        measured=residual_mass / (10.0 * n),
        bound=nextfloat(unnormalized_bound / n),
        unnormalized_bound=unnormalized_bound,
    )
end

"""
Recover the unnormalized candidate from a topic-major scaled iterate and enclose
its residual. The returned X is scratch storage and is overwritten on the next call.
"""
function table1_original_residual!(verifier::Table1ResidualVerifier, y::AbstractVector{Float64})
    X = verifier.candidate
    n = size(X, 1)
    length(y) == 2 * n || throw(DimensionMismatch("scaled iterate must have length 2n"))
    @inbounds for node in 1:n
        denominator = verifier.degree_plus_one[node]
        X[node, 1] = y[node] / denominator
        X[node, 2] = y[n + node] / denominator
    end
    return (; X, table1_original_residual(verifier, X)...)
end
