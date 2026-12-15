using LinearAlgebra
using SparseArrays

function prepare_gauss_seidel(sys::ScaledSystem)
    return kron(sparse(transpose(sys.topics)), sys.network)
end

function gauss_seidel_solve(sys::ScaledSystem, operator, stop; maxiter=5000)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    isfinite(stop) && stop >= 0 || throw(ArgumentError("stop must be finite and nonnegative"))

    y = zeros(length(sys.rhs))
    residual = copy(sys.rhs)
    if norm(residual, 1) <= stop || maxiter == 0
        residual_norm = true_residual!(residual, sys, y)
        status = !isfinite(residual_norm) ? :breakdown :
            residual_norm <= stop ? :converged : :limit
        return (; y, iterations=0, status)
    end

    rows = rowvals(operator)
    values = nonzeros(operator)
    for iteration in 1:maxiter

        @inbounds for column in eachindex(y)
            correction = residual[column]
            iszero(correction) && continue
            y[column] += correction
            residual[column] = 0.0
            for entry in nzrange(operator, column)
                residual[rows[entry]] += values[entry] * correction
            end
        end

        residual_norm = norm(residual, 1)

        if residual_norm <= stop || !isfinite(residual_norm) ||
           iteration % 16 == 0 || iteration == maxiter
            residual_norm = true_residual!(residual, sys, y)
            if !isfinite(residual_norm)
                return (; y, iterations=iteration, status=:breakdown)
            elseif residual_norm <= stop
                return (; y, iterations=iteration, status=:converged)
            end
        end
    end
    return (; y, iterations=maxiter, status=:limit)
end
