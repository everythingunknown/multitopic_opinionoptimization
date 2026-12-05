# Public prefixes of SuiteSparse KLU 2.3's klu_l_symbolic and klu_l_numeric.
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

    # Aligned storage for the KLU 2.3 control struct used by Julia 1.11.5.
    common = zeros(UInt64, 32)
    @assert ccall((:klu_l_defaults, libklu), Cint, (Ptr{Cvoid},), common) == 1
    # Allocate conservatively; the factor still retains all computed entries.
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
