# julia --startup-file=no -t 1 benchmark.jl DATA_DIRECTORY [REPETITIONS] [OUTPUT_DIRECTORY]
# DATA_DIRECTORY must contain the official SNAP .txt.gz files listed in datasets below.
# julia --startup-file=no -t 1 benchmark.jl --check runs only the small exact checks.
using LinearAlgebra, SparseArrays, Statistics, Random, Printf, SHA
include(joinpath(@__DIR__, "..", "..", "src", "system.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "krylov.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "anderson.jl"))
include(joinpath(@__DIR__, "..", "..", "src", "explicit.jl"))

const ETA = 1e-10
const REFERENCE_ETA = 1e-13
const MAXITER = 5000
const LU_ORDER_LIMIT = 15000
const LU_NNZ_LIMIT = 250000
const ALL_METHODS = [
    :Jacobi, :GMRES30, :BiCGSTAB, :Anderson3, :Anderson8, :GaussSeidel, :SparseLU,
]

function read_snap(path, n, m)
    starts = Int[]
    ends = Int[]
    open(`gzip -dc $path`) do io
        for line in eachline(io)
            (isempty(line) || startswith(line, '#') || startswith(line, '%')) && continue
            u, v = parse.(Int, split(line))
            push!(starts, u)
            push!(ends, v)
        end
    end
    ids = sort!(unique(vcat(starts, ends)))
    length(ids) == n && length(starts) == m || error("Unexpected data size for $path")
    index = Dict(id => i for (i, id) in enumerate(ids))
    rows = Int[]
    cols = Int[]
    for (u, v) in zip(starts, ends)
        if u != v
            push!(rows, index[u])
            push!(cols, index[v])
        end
    end
    A = sparse(rows, cols, ones(length(rows)), n, n, max)
    nnz(A) == length(rows) || error("Unexpected repeated edges in $path")
    return A
end

function synthetic_graph(n, d)
    rng = Xoshiro(20261203 + d)
    rows = Int[]
    cols = Int[]
    selected = Set{Int}()
    for i in 1:n
        empty!(selected)
        while length(selected) < d
            j = rand(rng, 1:n)
            if j != i && !(j in selected)
                push!(selected, j)
                push!(rows, i)
                push!(cols, j)
            end
        end
    end
    return sparse(rows, cols, ones(length(rows)), n, n)
end

function topic_matrix(k)
    k == 2 && return [0.6 -0.4; -0.3 0.7]
    # Same dense signed topic matrices as in the previous R2(a) benchmark.
    rng = Xoshiro(20261203 + k)
    return [i == j ? 0.60 : (rand(rng, Bool) ? 1 : -1) * 0.40 / (k - 1)
            for i in 1:k, j in 1:k]
end

function prepare_method(method, sys)
    method == :GaussSeidel && return prepare_gauss_seidel(sys)
    method == :SparseLU && return prepare_lu(sys)
    return nothing
end

function solve_method(method, sys, prepared, stop)
    method == :Jacobi && return jacobi_solve(sys, stop; maxiter=MAXITER)
    method == :GMRES30 && return gmres_solve(sys, stop; restart=30, maxiter=MAXITER)
    method == :BiCGSTAB && return bicgstab_solve(sys, stop; maxiter=MAXITER)
    method == :Anderson3 && return anderson_solve(sys, stop; depth=3, maxiter=MAXITER)
    method == :Anderson8 && return anderson_solve(sys, stop; depth=8, maxiter=MAXITER)
    method == :GaussSeidel && return gauss_seidel_solve(sys, prepared, stop; maxiter=MAXITER)
    method == :SparseLU && return lu_solve(sys, prepared, stop)
    error("Unknown method $method")
end

function validate_methods(methods=ALL_METHODS)
    BLAS.set_num_threads(1)
    A = sparse([1,1,2,2,3,4], [2,3,3,4,1,3], [0.75,0.2,0.5,0.3,0.8,0.1], 5, 5)
    for C in (topic_matrix(2), [0.5 0.5 0.0; 0.0 0.5 0.5; 0.0 0.0 1.0])
        n = size(A, 1)
        W = Matrix(kron(sparse(C), A))
        H = I + Diagonal(vec(sum(abs, W; dims=2))) - W
        reference_sys = ScaledSystem(A, C, 1)
        exact_x = transpose(H) \ reference_sys.rhs
        q = size(C, 1)
        exact_weight = exact_x[(q - 1)*n+1:q*n] / n
        for method in methods
            sys = ScaledSystem(A, C, 1)
            prepared = prepare_method(method, sys)
            result = solve_method(method, sys, prepared, n * ETA)
            r = similar(result.y)
            certificate = true_residual!(r, sys, result.y) / n
            scaled_y = reshape(result.y, n, sys.k)
            unscaled_x = vec(sys.inverse_denominator .* scaled_y)
            @assert isapprox(r, sys.rhs - transpose(H) * unscaled_x; atol=1e-13)
            @assert result.status == :converged (method, result.status, certificate)
            @assert certificate <= ETA (method, certificate)
            @assert maximum(abs, weight_slice(sys, result.y, q) - exact_weight) <= certificate + 1e-14
        end
    end
    println("Small dense-reference checks passed, including defective C.")
end

function tighter_reference(A,C)
    sys = ScaledSystem(A,C,1)
    output = jacobi_solve(sys, sys.n * REFERENCE_ETA; maxiter=20000)
    scratch = similar(sys.rhs)
    certificate = true_residual!(scratch, sys, output.y) / sys.n
    output.status == :converged && certificate <= REFERENCE_ETA ||
        error("Unable to certify the tighter Jacobi reference: $certificate")
    return weight_slice(sys, output.y, 2), certificate
end

function measure(method, A, C, reference, ref_bound)
    GC.gc()
    begin_setup = time_ns()
    sys = ScaledSystem(A,C,1)
    prepared = prepare_method(method, sys)
    begin_solve = time_ns()
    result = solve_method(method, sys, prepared, sys.n * ETA)
    begin_check = time_ns()
    r = similar(sys.rhs)
    certificate = true_residual!(r, sys, result.y) / sys.n
    # Check the result in the common original-system norm before stopping the timer.
    certified = isfinite(certificate) && certificate <= ETA
    weights = weight_slice(sys, result.y, 2)
    end_check = time_ns()

    weight_gap = maximum(abs, weights .- reference)
    if certified
        @assert weight_gap <= certificate + ref_bound + 64eps(Float64)
    end
    fill = method == :SparseLU ? lu_factor_nnz(prepared) : 0
    return (
        status=result.status,
        certified,
        iterations=result.iterations,
        operator_evaluations=sys.products,
        setup_ms=(begin_solve - begin_setup) / 1e6,
        solve_ms=(begin_check - begin_solve) / 1e6,
        verify_ms=(end_check - begin_check) / 1e6,
        total_ms=(end_check - begin_setup) / 1e6,
        weight_error_bound=certificate,
        weight_gap_to_reference=weight_gap,
        lu_factor_nnz=fill,
    )
end

printrow(io, fields) = println(io, join(fields, '\t'))

function benchmark!(summary, trials, info, label, A, k, reps; candidates=ALL_METHODS)
    C = topic_matrix(k)
    n = size(A,1)
    m = nnz(A)
    expanded_nnz = m * count(!iszero, C) + n * k
    lu_allowed = n*k <= LU_ORDER_LIMIT && expanded_nnz <= LU_NNZ_LIMIT
    methods = lu_allowed ? candidates : filter(!=(:SparseLU), candidates)
    if !lu_allowed && :SparseLU in candidates
        println(info, "$label k=$k: sparse LU skipped by the predeclared dimension/fill-risk budget.")
    end
    @printf("\n%s k=%d (%d vertices, %d edges)\n", label, k, n, m)
    flush(stdout)
    reference, ref_bound = tighter_reference(A,C)
    collected = Dict(method => [] for method in methods)
    for rep in 1:reps
        order = circshift(methods, 2 * (rep - 1))
        for method in order
            result = measure(method,A,C,reference,ref_bound)
            push!(collected[method], result)
            printrow(trials, (label,n,m,k,ETA,method,rep,values(result)...,ref_bound))
            flush(trials)
        end
    end
    for method in candidates
        if !haskey(collected, method)
            printrow(summary, (label,n,m,k,ETA,method,0,0,"skipped",fill("NA",10)...,ref_bound))
            continue
        end
        data = collected[method]
        successes = count(d -> d.certified, data)
        med(key) = median(getproperty.(data,key))
        maxof(key) = maximum(getproperty.(data,key))
        state = successes == reps ? "passed" : join(unique(getproperty.(data,:status)), ',')
        printrow(summary, (
            label,n,m,k,ETA,method,reps,successes,state,
            med(:iterations),med(:operator_evaluations),med(:setup_ms),med(:solve_ms),
            med(:verify_ms),med(:total_ms),minimum(getproperty.(data,:total_ms)),
            maxof(:weight_error_bound),maxof(:weight_gap_to_reference),maxof(:lu_factor_nnz),ref_bound,
        ))
        @printf("  %-12s  %8.2f ms  %6.0f iterations  residual/n %.2e  %d/%d\n",
                method, med(:total_ms), med(:iterations), maxof(:weight_error_bound), successes, reps)
    end
    flush(summary)
    flush(info)
    flush(stdout)
end

function main()
    Threads.nthreads() == 1 || error("Run with -t 1")
    validate_methods()
    ARGS == ["--check"] && return
    archive_root = joinpath(@__DIR__, "..", "..")
    data_dir = isempty(ARGS) ? joinpath(archive_root, "data") : ARGS[1]
    reps = length(ARGS) < 2 ? 3 : parse(Int,ARGS[2])
    output_dir = length(ARGS) < 3 ? joinpath(archive_root, "runs", "solver-exploratory") : ARGS[3]
    reps > 0 || error("Repetitions must be positive")

    # Warm the measurement path before recording any trials.
    warm = synthetic_graph(30,4)
    reference, ref_bound = tighter_reference(warm,topic_matrix(2))
    for method in ALL_METHODS
        measure(method,warm,topic_matrix(2),reference,ref_bound)
    end

    datasets = [
        ("Gnutella08", "p2p-Gnutella08.txt.gz", 6301, 20777, (2,8)),
        ("Epinions1", "soc-Epinions1.txt.gz", 75879, 508837, (2,8)),
        ("web-Stanford", "web-Stanford.txt.gz", 281903, 2312497, (2,4)),
    ]
    for (_,file,_,_,_) in datasets
        isfile(joinpath(data_dir,file)) || error("Missing SNAP file $file in $data_dir")
    end
    mkpath(output_dir)
    open(joinpath(output_dir,"run_info.txt"),"w") do info
        println(info, "Julia ",VERSION,", ",Sys.ARCH,", ",first(Sys.cpu_info()).model)
        println(info, "Julia threads 1, BLAS threads ",BLAS.get_num_threads(),", trial rotations ",reps)
        println(info, "Common system B y = v, B = I - M; accept if norm(v - B y, 1)/n <= ",ETA)
        println(info, "Zero initial vector; same topic pair p=1,q=2; Jacobi reference tolerance ",REFERENCE_ETA)
        println(info, "Loopless SNAP graphs, retained zero-out-degree vertices, dense signed C")
        println(info, "Jacobi, GMRES(30), BiCGSTAB, safeguarded Type-II Anderson(3)/(8) use a matrix-free operator.")
        println(info, "Gauss-Seidel and sparse LU form the sparse expanded operator; LU uses UMFPACK.")
        println(info, "LU limit $LU_ORDER_LIMIT unknowns and $LU_NNZ_LIMIT input nonzeros before fill-in.")
        println(info, "Reported total times include method setup, solver, final common residual check, and weight extraction.")
        println(info, "Input loading, reference construction, and shared downstream budget sorting are excluded.")
        println(info, "operator_evaluations counts factorized operator calls, including any checks. GS sweeps are separate.")

        open(joinpath(output_dir,"results.tsv"),"w") do summary
            printrow(summary, (
                "graph","n","m","k","target_weight_error","method","trials","certified_trials","status",
                "median_iterations","median_operator_evaluations","median_setup_ms","median_solve_ms",
                "median_verify_ms","median_total_ms","min_total_ms","max_weight_error_bound",
                "max_weight_gap_to_reference","lu_factor_nnz","reference_error_bound",
            ))
            open(joinpath(output_dir,"trials.tsv"),"w") do trials
                printrow(trials, (
                    "graph","n","m","k","target_weight_error","method","trial","status","certified",
                    "iterations","operator_evaluations","setup_ms","solve_ms","verify_ms","total_ms",
                    "weight_error_bound","weight_gap_to_reference","lu_factor_nnz","reference_error_bound",
                ))
                for (label,file,n,m,topics) in datasets
                    path = joinpath(data_dir,file)
                    A = read_snap(path,n,m)
                    println(info, "$label: ", nnz(A), " retained edges, input SHA-256 ",bytes2hex(open(sha256,path)))
                    for k in topics
                        benchmark!(summary,trials,info,label,A,k,reps)
                    end
                end
                benchmark!(summary,trials,info,"Synthetic-d12",synthetic_graph(1000,12),2,reps)
            end
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
