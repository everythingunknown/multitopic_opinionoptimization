# Julia 1.11.5, 1 solver thread and 1 BLAS thread.
# From the repository root:
# julia --startup-file=no -t 1 benchmarks/certified-iterative/benchmark.jl DATA [NETWORK...]
include(joinpath(@__DIR__, "..", "exact", "benchmark.jl"))
include("residual.jl")

const OPINION_SCALE = Int64(1) << 52
const BUDGET_UNITS = Int64(BUDGET) * OPINION_SCALE

function opinion_units(opinions)
    return map(opinions) do opinion
        -1 <= opinion <= 1 || throw(ArgumentError("Opinion must lie in [-1, 1]"))
        scaled = ldexp(opinion, 52)
        isinteger(scaled) || error("Expected the archived Float64 opinion generator")
        Int64(scaled)
    end
end

function budget_prefix(weights, opinions)
    n = length(weights)
    scores = abs.(weights)
    prefix_size = min(n, 2 * Int(BUDGET) + 1)
    while true
        order = partialsortperm(scores, 1:prefix_size; rev=true)
        remaining = BUDGET_UNITS
        ids = Int[]
        amounts = Int64[]
        for (h, i) in enumerate(order)
            iszero(weights[i]) && break
            direction = weights[i] > 0 ? 1 : -1
            capacity = OPINION_SCALE - direction * opinions[i]
            amount = min(remaining, capacity)
            if !iszero(amount)
                push!(ids, i)
                push!(amounts, direction * amount)
                remaining -= amount
            end
            if remaining == 0
                h == prefix_size && h < n && break
                previous_gap = h == 1 ? Inf : prevfloat(scores[order[h - 1]] - scores[i])
                next_gap = h == n ? Inf : prevfloat(scores[i] - scores[order[h + 1]])
                margin = min(scores[i], previous_gap, next_gap)
                return (; ids, amounts, remaining, cutoff=h, margin)
            end
        end
        if prefix_size == n || (remaining > 0 && iszero(scores[last(order)]))
            return (; ids, amounts, remaining, cutoff=0, margin=0.0)
        end
        prefix_size = min(n, 2 * prefix_size)
    end
end

# The archive's BiCGSTAB recurrence, with a checkpoint after each completed update.
function bicgstab_checkpoints(sys, checkpoint; limit=MAXITER)
    y = zeros(length(sys.rhs))
    residual = copy(sys.rhs)
    shadow = copy(residual)
    direction = similar(y)
    direction_product = similar(y)
    intermediate = similar(y)
    intermediate_product = similar(y)
    fresh = true
    rho_previous = alpha = omega = 1.0
    steps = 0

    checkpoint(y, steps) && return (; steps, status=:converged)
    while steps < limit
        rho = dot(shadow, residual)
        beta = fresh ? 0.0 : (rho / rho_previous) * (alpha / omega)
        if !usable_dot(rho) || !isfinite(beta)
            fresh && return (; steps, status=:breakdown)
            refresh_bicgstab!(residual, shadow, sys, y)
            fresh = true
            continue
        end
        if fresh
            copyto!(direction, residual)
        else
            @. direction = residual + beta * (direction - omega * direction_product)
        end

        apply_system!(direction_product, sys, direction)
        steps += 1
        alpha = rho / dot(shadow, direction_product)
        if !usable_dot(alpha)
            fresh && return (; steps, status=:breakdown)
            refresh_bicgstab!(residual, shadow, sys, y)
            fresh = true
            continue
        end

        @. intermediate = residual - alpha * direction_product
        apply_system!(intermediate_product, sys, intermediate)
        omega = dot(intermediate_product, intermediate) / dot(intermediate_product, intermediate_product)
        if !usable_dot(omega)
            axpy!(alpha, direction, y)
            checkpoint(y, steps) && return (; steps, status=:converged)
            measured = refresh_bicgstab!(residual, shadow, sys, y)
            isfinite(measured) || return (; steps, status=:breakdown)
            fresh = true
            continue
        end

        @. y += alpha * direction + omega * intermediate
        @. residual = intermediate - omega * intermediate_product
        checkpoint(y, steps) && return (; steps, status=:converged)

        if steps % 50 == 0
            measured = true_residual!(intermediate, sys, y)
            isfinite(measured) || return (; steps, status=:breakdown)
            gap = sum(abs(residual[i] - intermediate[i]) for i in eachindex(residual))
            if gap > 0.1 * measured
                copyto!(residual, intermediate)
                copyto!(shadow, intermediate)
                fresh = true
                continue
            end
        end
        rho_previous = rho
        fresh = false
    end
    return (; steps, status=:iteration_limit)
end

function certified_allocation(A, C, opinions::AbstractVector; limit=MAXITER)
    C == topic_matrix(2) || throw(ArgumentError("The verifier requires the Table 1 topic matrix"))
    length(opinions) == size(A, 1) || throw(DimensionMismatch("Expected one opinion per vertex"))
    sys = ScaledSystem(A, C, 1)
    verifier = Table1ResidualVerifier(A)
    exact_opinions = opinion_units(opinions)
    status = Ref(:pending)
    eta = Ref(Inf)
    residual = Ref(Inf)
    allocation = Ref{Any}(nothing)

    function checkpoint(y, step)
        all(isfinite, y) || return false
        check = table1_original_residual!(verifier, y)
        eta[] = check.bound
        residual[] = check.measured
        weights = view(check.X, :, 2)
        tolerance_met = eta[] <= ETA
        if !tolerance_met && maximum(abs, weights) <= check.unnormalized_bound
            return false
        end
        candidate = budget_prefix(weights, exact_opinions)
        if candidate.cutoff > 0 && candidate.margin > check.unnormalized_bound
            status[] = :certified_optimal
        elseif tolerance_met
            status[] = :tolerance_met
        else
            return false
        end
        allocation[] = candidate
        return true
    end

    outcome = bicgstab_checkpoints(sys, checkpoint; limit)
    stopping = outcome.status == :converged ? status[] : outcome.status
    return (; status=stopping, iterations=outcome.steps, residual=residual[], eta=eta[],
        allocation=allocation[], solver_products=sys.products)
end

function run_network(label, A, index)
    C = topic_matrix(2)
    opinions = 2 .* rand(Xoshiro(C_SEED + index), size(A, 1)) .- 1
    GC.gc()
    started = time_ns()
    run = certified_allocation(A, C, opinions)
    elapsed = (time_ns() - started) / 1e9
    a = run.allocation
    if isnothing(a)
        exact_emit(label, run.status, elapsed, run.iterations, MAXITER,
            run.residual, run.eta, "NA", "NA", "NA", "NA", "NA", run.solver_products, C_SEED + index)
    else
        @assert sum(abs, a.amounts) == BUDGET_UNITS - a.remaining
        @assert length(unique(a.ids)) == length(a.amounts)
        exact_emit(label, run.status, elapsed, run.iterations, MAXITER,
            run.residual, run.eta, (BUDGET_UNITS - a.remaining) / OPINION_SCALE,
            iszero(a.remaining), length(a.ids), a.cutoff, a.margin / size(A, 1),
            run.solver_products, C_SEED + index)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Usage: benchmark.jl DATA [NETWORK...]")
    BLAS.set_num_threads(1)
    Threads.nthreads() == 1 || error("Run this single-threaded experiment with -t 1")
    # Unit-weight warm-up covers both solver and certificate before any reported timing.
    warmup = sparse([1, 1, 2, 3], [2, 3, 3, 1], ones(4), 4, 4)
    certified_allocation(warmup, topic_matrix(2), [0.0, 0.25, 0.5, 0.75]; limit=10)
    println(join(("graph", "status", "time_s", "iterations", "iteration_limit",
        "residual_over_n", "certified_error_bound", "budget_spent", "budget_full", "support",
        "cutoff_h", "certificate_margin", "solver_products", "opinion_seed"), '\t'))
    labels = length(ARGS) == 1 ? first.(ALLOCATION_DATASETS) : ARGS[2:end]
    for label in labels
        ds = exact_dataset(first(ARGS), label)
        A = read_snap(ds.input, ds.n, ds.raw_m)
        @assert nnz(A) == ds.m
        run_network(label, A, ds.index)
    end
end
