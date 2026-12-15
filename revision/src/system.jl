using LinearAlgebra, SparseArrays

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

mutable struct ScaledSystem
    network::SparseMatrixCSC{Float64,Int}
    topics::Matrix{Float64}
    inverse_denominator::Vector{Float64}
    rhs::Vector{Float64}
    network_product::Matrix{Float64}
    n::Int
    k::Int
    products::Int
end

function ScaledSystem(A, C, p)
    adjacency, topics, inverse_denominator, n, k = prepare_inputs(A, C, p)
    network = transpose(adjacency) * spdiagm(0 => inverse_denominator)
    rhs = zeros(n * k)
    rhs[(p - 1) * n + 1:p * n] .= 1.0
    return ScaledSystem(network, Matrix(topics), inverse_denominator, rhs, zeros(n, k), n, k, 0)
end

function multiply_M!(out, sys::ScaledSystem, y)
    mul!(sys.network_product, sys.network, reshape(y, sys.n, sys.k))
    mul!(reshape(out, sys.n, sys.k), sys.network_product, sys.topics)
    sys.products += 1
    return out
end

function apply_system!(out, sys::ScaledSystem, y)
    multiply_M!(out, sys, y)
    @inbounds @simd for i in eachindex(out, y)
        out[i] = y[i] - out[i]
    end
    return out
end

function true_residual!(out, sys::ScaledSystem, y)
    apply_system!(out, sys, y)
    total = 0.0
    @inbounds @simd for i in eachindex(out, sys.rhs)
        value = sys.rhs[i] - out[i]
        out[i] = value
        total += abs(value)
    end
    return total
end

function weight_slice(sys::ScaledSystem, y, q)
    values = @view y[(q - 1) * sys.n + 1:q * sys.n]
    return (values .* sys.inverse_denominator) ./ sys.n
end

function jacobi_solve(sys, stop; maxiter=5000)
    y = zeros(length(sys.rhs))
    proposed = similar(y)
    for iteration in 0:maxiter
        multiply_M!(proposed, sys, y)
        err = 0.0
        @inbounds @simd for i in eachindex(y, proposed, sys.rhs)
            err += abs(sys.rhs[i] - (y[i] - proposed[i]))
            proposed[i] += sys.rhs[i]
        end
        isfinite(err) || return (; y, iterations=iteration, status=:breakdown)
        err <= stop && return (; y, iterations=iteration, status=:converged)
        iteration == maxiter && return (; y, iterations=iteration, status=:limit)
        y, proposed = proposed, y
    end
end
