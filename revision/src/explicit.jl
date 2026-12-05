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
        # With loopless A, B = I - M has unit diagonal. Updating y[column]
        # by residual[column] clears that residual and affects rows in M's column.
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
        # Refresh the accumulated residual periodically and certify every exit.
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

function prepare_lu(sys::ScaledSystem)
    operator = prepare_gauss_seidel(sys)
    return lu(I - operator; check=false)
end

lu_factor_nnz(factor) = nnz(factor)

function lu_solve(sys::ScaledSystem, factor, stop)
    isfinite(stop) && stop >= 0 || throw(ArgumentError("stop must be finite and nonnegative"))
    if !issuccess(factor)
        y = zeros(length(sys.rhs))
        residual_norm = true_residual!(similar(y), sys, y)
        status = residual_norm <= stop ? :converged : :breakdown
        return (; y, iterations=0, status)
    end

    y = factor \ sys.rhs
    residual = similar(y)
    residual_norm = true_residual!(residual, sys, y)
    iterations = 1
    if !isfinite(residual_norm)
        return (; y, iterations, status=:breakdown)
    end

    # Refine only when the true residual misses the target, keeping the best solve.
    while residual_norm > stop && iterations < 3
        candidate = y + (factor \ residual)
        candidate_norm = true_residual!(residual, sys, candidate)
        iterations += 1
        if !isfinite(candidate_norm) || candidate_norm >= residual_norm
            break
        end
        y = candidate
        residual_norm = candidate_norm
    end
    status = residual_norm <= stop ? :converged : :limit
    return (; y, iterations, status)
end
