include("common.jl")

function exact_direct(A, C, opinions)
    n = size(A, 1)
    diagonal = repeat(1 .+ vec(sum(A; dims=2)), size(C, 1))
    operator = spdiagm(0 => diagonal) - kron(sparse(transpose(C)), copy(transpose(A)))
    rhs = [ones(n); zeros(n)]
    factor = lu(operator)
    x = factor \ rhs
    weights = x[n+1:2n] ./ n
    allocation = allocate_budget(weights, opinions)
    return (; operator, rhs, factor, x, weights, allocation)
end

function exact_test_graph()
    A = sparse([1, 1, 2, 3], [2, 3, 3, 1], [0.2, 0.8, 0.9, 0.3], 4, 4)
    return A, [-0.5, 0.1, 0.4, 0.9]
end

function run_exact(data_dir, label)
    dataset = exact_dataset(data_dir, label)
    (; input, index, n, raw_m, m) = dataset
    A = read_snap(input, n, raw_m)
    @assert nnz(A) == m
    C = topic_matrix()
    opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
    GC.gc()
    started = time_ns()
    target = exact_direct(A, C, opinions)
    seconds = (time_ns() - started) / 1e9

    residual = norm(target.rhs - target.operator * target.x, 1) / n
    @assert residual <= REFERENCE_ETA

    exact_emit(label, seconds, residual, dot(target.weights, target.allocation))
end

if abspath(PROGRAM_FILE) == @__FILE__
    exact_emit("network", "seconds", "residual", "gain")
    for label in ARGS[2:end]
        run_exact(ARGS[1], label)
    end
end
