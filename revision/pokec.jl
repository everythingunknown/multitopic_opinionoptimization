using SuiteSparse_jll: libklu
include("exact.jl")

struct KluSymbolicStats
    symmetry::Float64
    estimated_flops::Float64
    lnz::Float64
    unz::Float64
    column_counts::Ptr{Float64}
    n::Int64
    nnz::Int64
    rows::Ptr{Int64}
    cols::Ptr{Int64}
    block_bounds::Ptr{Int64}
    off_block_nnz::Int64
    blocks::Int64
    largest_block::Int64
end

struct KluNumericStats
    n::Int64
    blocks::Int64
    lnz::Int64
    unz::Int64
end

function solve_modes(Atrans, h; report=false)
    status(name) = report && exact_emit("PHASE", name)
    n = length(h)
    started = time_ns()
    status("build")
    operator = spdiagm(0 => h) - Atrans
    colptr = operator.colptr .- 1
    rowval = rowvals(operator) .- 1
    entries = nonzeros(operator)
    report && exact_emit("OPERATOR", n, nnz(operator))

    common = zeros(UInt64, 32)
    @assert ccall((:klu_l_defaults, libklu), Cint, (Ptr{Cvoid},), common) == 1

    common[3] = reinterpret(UInt64, 0.02)

    status("symbolic")
    started_symbolic = time_ns()
    degree = diff(colptr)
    @inbounds for row in rowval
        degree[row+1] += 1
    end
    permutation = sortperm(degree) .- 1
    symbolic = Ref(ccall((:klu_l_analyze_given, libklu), Ptr{Cvoid},
        (Int64, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Int64}, Ptr{Cvoid}),
        n, colptr, rowval, permutation, permutation, common))
    symbolic[] == C_NULL && error("KLU symbolic analysis failed")
    try
        stats = unsafe_load(Ptr{KluSymbolicStats}(symbolic[]))
        @assert stats.n == n && stats.nnz == nnz(operator) && 0 < stats.largest_block <= n
        report && exact_emit("SYMBOLIC", (time_ns() - started_symbolic) / 1e9, stats.blocks, stats.largest_block,
            stats.off_block_nnz, stats.lnz + stats.unz, stats.estimated_flops)

        solutions = Vector{Vector{Float64}}()
        for lambda in (1.0, 0.3)
            if lambda != 1.0
                status("refactor_setup")
                @inbounds for col in 1:n
                    for index in colptr[col]+1:colptr[col+1]
                        rowval[index] == col-1 || (entries[index] *= lambda)
                    end
                end
            end
            report && exact_emit("MODE", lambda)
            status("numeric")
            started_numeric = time_ns()
            factor = Ref(ccall((:klu_l_factor, libklu), Ptr{Cvoid},
                (Ptr{Int64}, Ptr{Int64}, Ptr{Float64}, Ptr{Cvoid}, Ptr{Cvoid}),
                colptr, rowval, entries, symbolic[], common))
            factor[] == C_NULL && error("KLU numeric factorization failed")
            try
                stats = unsafe_load(Ptr{KluNumericStats}(factor[]))
                @assert stats.n == n && stats.lnz >= n && stats.unz >= n
                report && exact_emit("FACTOR", lambda, (time_ns() - started_numeric) / 1e9, stats.lnz + stats.unz)
                status("solve")
                rhs = ones(n)
                solved = ccall((:klu_l_solve, libklu), Cint,
                    (Ptr{Cvoid}, Ptr{Cvoid}, Int64, Int64, Ptr{Float64}, Ptr{Cvoid}),
                    symbolic[], factor[], n, 1, rhs, common)
                @assert solved == 1 && all(isfinite, rhs)
                push!(solutions, rhs)
            finally
                ccall((:klu_l_free_numeric, libklu), Cint, (Ref{Ptr{Cvoid}}, Ptr{Cvoid}), factor, common)
            end
        end
        return solutions[1], solutions[2], (time_ns() - started) / 1e9
    finally
        ccall((:klu_l_free_symbolic, libklu), Cint, (Ref{Ptr{Cvoid}}, Ptr{Cvoid}), symbolic, common)
    end
end

function pokec_residual(Atrans, h, x1, x2)
    X = hcat(x1, x2)
    residual = h .* X - (Atrans * X) * topic_matrix()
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
    exact = exact_direct(warm, topic_matrix(), opinions)
    @assert norm(x2 / length(h) - exact.weights, Inf) <= REFERENCE_ETA
end

function read_pokec_transpose(dataset)
    (; input, n, raw_m, m, sinks) = dataset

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

check_pokec()
isempty(ARGS) || run_pokec_exact(only(ARGS))
