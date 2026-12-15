function measure_allocation(method, A, C, opinions, samples, seed)
    GC.gc()
    start = time_ns()
    estimate = if method == "Forest"
        weights = PaperSampling.forest_weights(A, C, 1, 2, samples, seed)
        (; weights, actual_samples=samples, survival="NA", residual="NA", iterations="NA", sweeps="NA")
    elseif method == "RandomWalk"
        result = shared_walk_weights(A, C, 1, 2, samples, seed; steps=PREFIX_LENGTH, matched_variance=true)
        (; result.weights, actual_samples=result.walks, result.survival,
            residual="NA", iterations="NA", sweeps="NA")
    else
        error("Unknown allocation method $method")
    end
    allocation = allocate_budget(estimate.weights, opinions)
    seconds = (time_ns() - start) / 1e9
    spent = sum(abs, allocation)
    @assert all(isfinite, estimate.weights) && spent <= BUDGET + 1e-10
    @assert all(i -> -1-1e-12 <= opinions[i] + allocation[i] <= 1+1e-12, eachindex(opinions))
    return (; estimate..., allocation, seconds, spent)
end
