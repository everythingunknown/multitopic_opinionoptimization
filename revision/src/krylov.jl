using LinearAlgebra

function check_krylov_limits(stop, maxiter)
    isfinite(stop) && stop > 0 || throw(ArgumentError("stop must be finite and positive"))
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    return nothing
end

function gmres_candidate!(candidate, y, basis, hessenberg, projected_rhs, coefficients, steps)
    active_coefficients = @view coefficients[1:steps]
    copyto!(active_coefficients, @view(projected_rhs[1:steps]))
    triangular = UpperTriangular(@view hessenberg[1:steps, 1:steps])
    ldiv!(triangular, active_coefficients)
    copyto!(candidate, y)
    mul!(candidate, @view(basis[:, 1:steps]), active_coefficients, 1.0, 1.0)
    return nothing
end

function gmres_solve(sys, stop::Real; restart::Integer=30, maxiter::Integer=5000)
    check_krylov_limits(stop, maxiter)
    restart > 0 || throw(ArgumentError("restart must be positive"))
    dimension = length(sys.rhs)
    y = zeros(dimension)
    residual = copy(sys.rhs)
    iterations = 0
    sum(abs, residual) <= stop && return (; y, iterations, status=:converged)
    iszero(maxiter) && return (; y, iterations, status=:limit)

    width = min(restart, maxiter, dimension)
    basis = Matrix{Float64}(undef, dimension, width + 1)
    hessenberg = Matrix{Float64}(undef, width + 1, width)
    cosine = Vector{Float64}(undef, width)
    sine = similar(cosine)
    projected_rhs = Vector{Float64}(undef, width + 1)
    coefficients = Vector{Float64}(undef, width)
    work = similar(y)
    candidate = similar(y)

    while iterations < maxiter
        initial_norm = norm(residual)
        @views basis[:, 1] .= residual ./ initial_norm
        projected_rhs[1] = initial_norm
        steps = min(width, maxiter - iterations)

        for column in 1:steps
            apply_system!(work, sys, @view(basis[:, column]))
            iterations += 1
            unprojected_norm = norm(work)

            # Two passes of modified Gram–Schmidt guard against lost orthogonality.
            fill!(@view(hessenberg[1:column, column]), 0.0)
            for pass in 1:2, row in 1:column
                direction = @view basis[:, row]
                projection = dot(direction, work)
                hessenberg[row, column] += projection
                axpy!(-projection, direction, work)
            end
            subdiagonal = norm(work)
            hessenberg[column + 1, column] = subdiagonal
            exhausted = subdiagonal <= eps(Float64) * unprojected_norm
            if !exhausted && column < steps
                @views basis[:, column + 1] .= work ./ subdiagonal
            end

            for row in 1:column - 1
                upper = hessenberg[row, column]
                lower = hessenberg[row + 1, column]
                hessenberg[row, column] = cosine[row] * upper + sine[row] * lower
                hessenberg[row + 1, column] = -sine[row] * upper + cosine[row] * lower
            end
            diagonal = hessenberg[column, column]
            rotation_norm = hypot(diagonal, subdiagonal)
            rotation_norm > 0 && isfinite(rotation_norm) ||
                return (; y, iterations, status=:breakdown)

            cosine[column] = diagonal / rotation_norm
            sine[column] = subdiagonal / rotation_norm
            hessenberg[column, column] = rotation_norm
            hessenberg[column + 1, column] = 0.0
            projected_rhs[column + 1] = -sine[column] * projected_rhs[column]
            projected_rhs[column] *= cosine[column]

            # The projected 2-norm screens candidates. Only the true 1-norm certifies a stop.
            if abs(projected_rhs[column + 1]) <= stop || exhausted || column == steps
                gmres_candidate!(candidate, y, basis, hessenberg, projected_rhs, coefficients, column)
                measured = true_residual!(residual, sys, candidate)
                measured <= stop && return (; y=candidate, iterations, status=:converged)
                if exhausted || column == steps
                    copyto!(y, candidate)
                    if !isfinite(measured) || (exhausted && norm(residual) >= initial_norm)
                        return (; y, iterations, status=:breakdown)
                    end
                    break
                end
            end
        end
    end
    return (; y, iterations, status=:limit)
end

usable_dot(value) = isfinite(value) && !iszero(value)

function refresh_bicgstab!(residual, shadow, sys, y)
    measured = true_residual!(residual, sys, y)
    copyto!(shadow, residual)
    return measured
end

function bicgstab_solve(sys, stop::Real; maxiter::Integer=5000)
    check_krylov_limits(stop, maxiter)
    y = zeros(length(sys.rhs))
    residual = copy(sys.rhs)
    iterations = 0
    sum(abs, residual) <= stop && return (; y, iterations, status=:converged)
    iszero(maxiter) && return (; y, iterations, status=:limit)

    shadow = copy(residual)
    direction = similar(y)
    direction_product = similar(y)
    intermediate = similar(y)
    intermediate_product = similar(y)
    fresh = true
    rho_previous = alpha = omega = 1.0

    while iterations < maxiter
        rho = dot(shadow, residual)
        beta = fresh ? 0.0 : (rho / rho_previous) * (alpha / omega)
        if !usable_dot(rho) || !isfinite(beta)
            measured = refresh_bicgstab!(residual, shadow, sys, y)
            measured <= stop && return (; y, iterations, status=:converged)
            fresh && return (; y, iterations, status=:breakdown)
            fresh = true
            continue
        end

        if fresh
            copyto!(direction, residual)
        else
            @. direction = residual + beta * (direction - omega * direction_product)
        end
        apply_system!(direction_product, sys, direction)
        iterations += 1
        denominator = dot(shadow, direction_product)
        alpha = rho / denominator
        if !usable_dot(denominator) || !usable_dot(alpha)
            measured = refresh_bicgstab!(residual, shadow, sys, y)
            measured <= stop && return (; y, iterations, status=:converged)
            fresh && return (; y, iterations, status=:breakdown)
            fresh = true
            continue
        end

        @. intermediate = residual - alpha * direction_product
        if sum(abs, intermediate) <= stop
            axpy!(alpha, direction, y)
            measured = refresh_bicgstab!(residual, shadow, sys, y)
            measured <= stop && return (; y, iterations, status=:converged)
            fresh = true
            continue
        end

        apply_system!(intermediate_product, sys, intermediate)
        denominator = dot(intermediate_product, intermediate_product)
        omega = dot(intermediate_product, intermediate) / denominator
        if !usable_dot(denominator) || !usable_dot(omega)
            # Retain the completed BiCG step and restart from its verified residual.
            axpy!(alpha, direction, y)
            measured = refresh_bicgstab!(residual, shadow, sys, y)
            measured <= stop && return (; y, iterations, status=:converged)
            isfinite(measured) || return (; y, iterations, status=:breakdown)
            fresh = true
            continue
        end

        @. y += alpha * direction + omega * intermediate
        @. residual = intermediate - omega * intermediate_product
        estimated = sum(abs, residual)
        if estimated <= stop || iterations % 50 == 0
            measured = true_residual!(intermediate, sys, y)
            measured <= stop && return (; y, iterations, status=:converged)
            isfinite(measured) || return (; y, iterations, status=:breakdown)

            # If rounding has decoupled the recursive residual, start a new BiCGSTAB cycle.
            gap = 0.0
            @inbounds for i in eachindex(residual)
                gap += abs(residual[i] - intermediate[i])
            end
            if estimated <= stop || gap > 0.1 * measured
                copyto!(residual, intermediate)
                copyto!(shadow, intermediate)
                fresh = true
                continue
            end
        end

        rho_previous = rho
        fresh = false
    end

    measured = true_residual!(intermediate, sys, y)
    status = if measured <= stop
        :converged
    elseif isfinite(measured)
        :limit
    else
        :breakdown
    end
    return (; y, iterations, status)
end
