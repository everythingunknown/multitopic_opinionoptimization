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
