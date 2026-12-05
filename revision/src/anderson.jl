using LinearAlgebra: Symmetric, cholesky!, dot, issuccess, ldiv!, mul!, norm

function record_anderson_pair!(residual_deltas, mapped_deltas, gram, column, count,
                               y, previous_y, residual, previous_residual,
                               residual_norm, previous_norm)
    squared_change = 0.0
    @inbounds @simd for i in eachindex(residual)
        squared_change += abs2(residual[i] - previous_residual[i])
    end
    scale = sqrt(squared_change)
    if !isfinite(scale) || scale <= 32 * eps(Float64) * max(residual_norm, previous_norm)
        return false
    end

    inv_scale = inv(scale)
    @inbounds @simd for i in eachindex(residual)
        residual_change = residual[i] - previous_residual[i]
        residual_deltas[i, column] = residual_change * inv_scale
        mapped_deltas[i, column] = (y[i] - previous_y[i] + residual_change) * inv_scale
    end

    updated = view(residual_deltas, :, column)
    for j in 1:max(count, column)
        entry = dot(updated, view(residual_deltas, :, j))
        gram[column, j] = entry
        gram[j, column] = entry
    end
    return true
end

function fit_anderson_coefficients!(coefficients, factor_workspace, gram,
                                    residual_deltas, residual, count)
    rhs = view(coefficients, 1:count)
    normal_matrix = view(factor_workspace, 1:count, 1:count)
    for j in 1:count
        rhs[j] = dot(view(residual_deltas, :, j), residual)
        for i in 1:j
            normal_matrix[i, j] = gram[i, j]
        end
        # History columns have unit norm, so this ridge is scale-independent.
        normal_matrix[j, j] += 1e-10
    end
    factor = cholesky!(Symmetric(normal_matrix, :U); check=false)
    issuccess(factor) || return false
    ldiv!(factor, rhs)
    coefficient_norm = norm(rhs)
    return isfinite(coefficient_norm) && coefficient_norm <= 1e4 * norm(residual)
end

function anderson_solve(sys, stop; depth::Int=5, maxiter::Int=5000)
    depth >= 0 || throw(ArgumentError("Anderson depth must be nonnegative"))
    maxiter >= 0 || throw(ArgumentError("Anderson iteration limit must be nonnegative"))
    isfinite(stop) && stop >= 0 || throw(ArgumentError("Residual tolerance must be finite and nonnegative"))

    size_y = length(sys.rhs)
    y = zeros(Float64, size_y)
    residual = similar(y)
    residual_norm = true_residual!(residual, sys, y)
    isfinite(residual_norm) || return (; y, iterations=0, status=:breakdown)
    residual_norm <= stop && return (; y, iterations=0, status=:converged)
    maxiter == 0 && return (; y, iterations=0, status=:limit)

    proposed_y = similar(y)
    proposed_residual = similar(y)
    previous_y = similar(y)
    previous_residual = similar(y)
    previous_norm = residual_norm

    history_size = min(depth, maxiter - 1)
    residual_deltas = Matrix{Float64}(undef, size_y, history_size)
    mapped_deltas = similar(residual_deltas)
    gram = Matrix{Float64}(undef, history_size, history_size)
    factor_workspace = similar(gram)
    coefficients = Vector{Float64}(undef, history_size)
    count = 0
    column = 1

    for iteration in 1:maxiter
        if iteration > 1 && history_size > 0
            stored = record_anderson_pair!(residual_deltas, mapped_deltas, gram, column, count,
                                           y, previous_y, residual, previous_residual,
                                           residual_norm, previous_norm)
            if stored
                count = max(count, column)
                column = column == history_size ? 1 : column + 1
            end
        end

        @. proposed_y = y + residual
        accelerated = false
        if count > 0
            if fit_anderson_coefficients!(coefficients, factor_workspace, gram,
                                           residual_deltas, residual, count)
                # Type II: g(y) - (Δy + Δf)γ, with the same scaling in both histories.
                mul!(proposed_y, view(mapped_deltas, :, 1:count), view(coefficients, 1:count), -1.0, 1.0)
                accelerated = true
            else
                count = 0
                column = 1
            end
        end

        proposed_norm = true_residual!(proposed_residual, sys, proposed_y)
        if accelerated && (!isfinite(proposed_norm) || (proposed_norm >= residual_norm && proposed_norm > stop))
            # A plain fixed-point step contracts the residual for the benchmark system.
            count = 0
            column = 1
            @. proposed_y = y + residual
            proposed_norm = true_residual!(proposed_residual, sys, proposed_y)
        end
        if !isfinite(proposed_norm)
            return (; y, iterations=iteration - 1, status=:breakdown)
        end
        if proposed_norm <= stop
            return (; y=proposed_y, iterations=iteration, status=:converged)
        end

        previous_y, y, proposed_y = y, proposed_y, previous_y
        previous_residual, residual, proposed_residual = residual, proposed_residual, previous_residual
        previous_norm, residual_norm = residual_norm, proposed_norm
    end

    return (; y, iterations=maxiter, status=:limit)
end
