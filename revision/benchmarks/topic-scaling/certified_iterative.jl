# Shared candidate generator, budget-prefix certificate and exact graph loader.
include(joinpath(@__DIR__, "..", "certified-iterative", "benchmark.jl"))
include("certified_residual.jl")

const CERTIFIED_SWEEP_HEADER = (
    "graph", "n", "m", "k", "method", "seconds", "nominal_samples",
    "actual_samples", "residual_over_n", "threads", "status", "iterations",
    "iteration_limit", "certified_error_bound", "budget_spent", "cutoff_h",
    "certificate_margin", "solver_products", "opinion_seed",
)

function certify_topic_sweep(A, C, raw, opinions; limit=MAXITER)
    sys = ScaledSystem(A, C, 1)
    verifier = SweepResidualVerifier(A, C, raw)
    exact_opinions = opinion_units(opinions)
    status = Ref(:pending)
    eta = Ref(Inf)
    residual = Ref(Inf)
    allocation = Ref{Any}(nothing)

    function checkpoint(y, _)
        all(isfinite, y) || return false
        check = sweep_original_residual!(verifier, y)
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

function check_archived_topics(matrices)
    manifest = joinpath(REPOSITORY_ROOT, "results", "topic-scaling", "topic-matrices.tsv")
    records = readlines(manifest)[2:end]
    @assert length(records) == sum(abs2, TOPICS)
    for record in records
        k, i, j, value = split(record, '\t')
        @assert isequal(matrices[parse(Int, k)][parse(Int, i), parse(Int, j)],
                        parse(Float64, value)) "Topic matrices differ from the original sweep"
    end
end

function write_topic_sweep_metadata(output_dir, matrices)
    open(joinpath(output_dir, "topic-matrices.tsv"), "w") do io
        printrow(io, ("k", "row", "column", "value"))
        for k in TOPICS, j in 1:k, i in 1:k
            printrow(io, (k, i, j, matrices[k][i, j]))
        end
    end
    open(joinpath(output_dir, "run-info.txt"), "w") do io
        println(io, "Julia ", VERSION, ", one timed run per graph, k and method.")
        println(io, "Nested Gaussian topic matrices with seed ", C_SEED, ".")
        println(io, "Forest uses ", SWEEP_FORESTS, " samples; RandomWalk uses ", WALKS,
                " nominal walks and prefix ", PREFIX_LENGTH, ".")
        println(io, "Iterative uses weight tolerance ", ETA, " and the exact allocation",
                " certificate, with a limit of ", MAXITER, " BiCGSTAB steps.")
        println(io, "The original-system residual is enclosed for the exact row normalization",
                " of the generated Float64 Gaussian entries.")
        println(io, "Timing includes setup, estimation and allocation, with certificate",
                " checks included in Iterative.")
    end
end

function run_certified_topic_sweep(data_dir, output_dir)
    Threads.nthreads() == 1 || error("Use one Julia thread for the Iterative sweep")
    BLAS.set_num_threads(1)
    gaussian = randn(Xoshiro(C_SEED), maximum(TOPICS), maximum(TOPICS))
    matrices = random_topics()
    check_archived_topics(matrices)
    warmup = sparse([1, 1, 2, 3], [2, 3, 3, 1], ones(4), 4, 4)
    for k in TOPICS
        certify_topic_sweep(warmup, matrices[k], gaussian[1:k, 1:k], zeros(4); limit=10)
    end

    mkpath(output_dir)
    write_topic_sweep_metadata(output_dir, matrices)
    open(joinpath(output_dir, "iterative.tsv"), "w") do io
        printrow(io, CERTIFIED_SWEEP_HEADER)
        for (index, (graph, _, _, _)) in enumerate(SWEEP_NETWORKS)
            ds = exact_dataset(data_dir, graph)
            A = read_snap(ds.input, ds.n, ds.raw_m)
            @assert nnz(A) == ds.m
            opinion_seed = C_SEED + index
            opinions = 2 .* rand(Xoshiro(opinion_seed), ds.n) .- 1
            for k in TOPICS
                raw = gaussian[1:k, 1:k]
                println("Timing ", graph, " k=", k, " iterative")
                flush(stdout)
                GC.gc()
                started = time_ns()
                result = certify_topic_sweep(A, matrices[k], raw, opinions)
                seconds = (time_ns() - started) / 1e9
                a = result.allocation
                budget_spent = isnothing(a) ? "NA" : (BUDGET_UNITS - a.remaining) / OPINION_SCALE
                h = isnothing(a) ? "NA" : a.cutoff
                margin = isnothing(a) ? "NA" : a.margin / ds.n
                if !isnothing(a)
                    @assert sum(abs, a.amounts; init=Int64(0)) == BUDGET_UNITS - a.remaining
                end
                printrow(io, (graph, ds.n, ds.m, k, "Iterative", seconds, 0, 0, result.residual,
                    Threads.nthreads(), result.status, result.iterations, MAXITER, result.eta,
                    budget_spent, h, margin, result.solver_products, opinion_seed))
                flush(io)
                isnothing(a) && error("Sweep failed on $graph k=$k with status $(result.status)")
            end
            GC.gc()
        end
    end
end
