# julia --startup-file=no --history-file=no -t 1 scripts/check.jl
include(joinpath(@__DIR__, "..", "benchmarks", "topic-scaling", "common.jl"))
include(joinpath(@__DIR__, "..", "src", "sampling.jl"))

BLAS.set_num_threads(1)
@assert selfcheck()
validate_methods(filter(!=(:SparseLU), ALL_METHODS))
@assert PaperSampling.check_sampling()

A = synthetic_graph(12, 2)
C = random_topics()[2]
weights, bound, _, _ = iterative_weights(A, C, ETA)
@assert length(weights) == size(A, 1)
@assert bound <= ETA
println("Paired Jacobi, six iterative solvers, both samplers, and the fixed-tolerance hybrid passed.")
