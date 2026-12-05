using SuiteSparse_jll: libklu

include(joinpath(@__DIR__, "benchmark.jl"))
include(joinpath(@__DIR__, "solve_modes.jl"))

function pokec_residual(Atrans, h, x1, x2)
    X = hcat(x1, x2)
    residual = h .* X - (Atrans * X) * topic_matrix(2)
    residual[:, 1] .-= 1
    return sum(abs, residual) / length(h)
end

function check_pokec()
    warm, opinions = exact_test_graph()
    h = 1 .+ vec(sum(warm; dims=2))
    Atrans = copy(transpose(warm))
    z1, z03, _ = solve_modes(Atrans, h)
    x1, x2 = (3z1+4z03)/7, (4z03-4z1)/7
    @assert pokec_residual(Atrans, h, x1, x2) <= 1e-14
    exact = exact_direct(warm, topic_matrix(2), opinions)
    @assert norm(x2 / length(h) - exact.weights, Inf) <= REFERENCE_ETA
end

function read_pokec_transpose(dataset)
    (; input, n, raw_m, m, sinks) = dataset
    # The SNAP Pokec file uses contiguous one-based node IDs.
    rows = Vector{Int}(undef, raw_m)
    cols = similar(rows)
    d = zeros(Float64, n)
    seen = falses(n)
    count_edges = 0
    open(`gzip -dc $input`) do io
        for line in eachline(io)
            (isempty(line) || startswith(line, '#')) && continue
            edge = split(line)
            i, j = parse(Int, edge[1]), parse(Int, edge[2])
            seen[i] = seen[j] = true
            i == j && continue
            count_edges += 1
            rows[count_edges] = j
            cols[count_edges] = i
            d[i] += 1
        end
    end
    @assert count_edges == m && all(seen)
    resize!(rows, count_edges)
    resize!(cols, count_edges)
    Atrans = SparseArrays.sparse!(rows, cols, ones(count_edges), n, n, max)
    @assert nnz(Atrans) == count_edges && count(iszero, d) == sinks
    return Atrans, d .+ 1
end

function run_pokec_exact(data_dir)
    dataset = exact_dataset(data_dir, "Pokec")
    (; n, m, sinks, index) = dataset
    exact_emit("GRAPH", "Pokec", n, m, sinks)
    exact_emit("PHASE", "load")
    Atrans, h = read_pokec_transpose(dataset)
    opinions = 2 .* rand(Xoshiro(C_SEED + index), n) .- 1
    GC.gc()
    z1, z03, seconds = solve_modes(Atrans, h; report=true)
    exact_emit("PHASE", "extract_and_allocate")
    started = time_ns()
    x1, x2 = (3z1 + 4z03)/7, (4z03 - 4z1)/7
    weights = x2 / n
    allocation = allocate_budget(weights, opinions)
    seconds += (time_ns() - started) / 1e9
    exact_emit("TIMED", seconds)

    exact_emit("PHASE", "verify")
    residual = pokec_residual(Atrans, h, x1, x2)
    @assert isfinite(residual) && residual <= REFERENCE_ETA
    exact_emit("RESULT", "Pokec", seconds, residual, dot(weights, allocation), sum(abs, allocation))
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    check_pokec()
    if ARGS == ["--check"]
        println("KLU shifted-system checks passed.")
    else
        Threads.nthreads() == 10 || error("Run measured benchmarks with -t 10")
        length(ARGS) == 1 || error("Usage: run_pokec.py DATA_DIR")
        exact_emit("CONFIG", VERSION, first(Sys.cpu_info()).model, Threads.nthreads(),
            BLAS.get_num_threads(), "KLU_BTF_STATIC_DEGREE")
        run_pokec_exact(only(ARGS))
    end
end
