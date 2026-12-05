# Exact shared prefix and reusable (terminal, length) statistics for absorbing walks.
include(joinpath(@__DIR__, "reusable_walks.jl"))
include(joinpath(@__DIR__, "graph_prefix.jl"))

const PREFIX_LENGTH = 8
const WALK_LENGTH_CACHE = 1024
const COMMON_NETWORKS = ("Epinions", "Stanford")

function common_graph(A)
    n = size(A, 1)
    n > 0 && size(A, 2) == n || throw(ArgumentError("Expected a nonempty square graph"))
    outgoing = dropzeros!(sparse(transpose(A)))
    all(w -> isfinite(w) && w >= 0, nonzeros(outgoing)) && all(iszero, diag(outgoing)) ||
        throw(ArgumentError("Expected a nonnegative loopless graph"))
    sampler = PaperSampling.prepare_rows(outgoing)
    absorption = inv.(1 .+ sampler.masses)
    return (; n, outgoing, sampler, absorption)
end

function tail_starts(graph, prefix)
    iszero(prefix.steps) && return 1:graph.n
    outgoing = dropzeros!(SparseMatrixCSC(graph.n, 1, [1, graph.n+1], collect(1:graph.n), copy(prefix.mass)))
    return PaperSampling.prepare_rows(outgoing)
end

@inline draw_start(rng, starts::UnitRange) = rand(rng, starts)
@inline draw_start(rng, starts::PaperSampling.RowSampler) = starts.destinations[PaperSampling.draw_edge(rng, starts, 1)]

@inline function terminal_and_steps(rng, graph, starts)
    vertex = draw_start(rng, starts)
    steps = 0
    @inbounds while graph.absorption[vertex] < 1 && rand(rng) >= graph.absorption[vertex]
        edge = PaperSampling.draw_edge(rng, graph.sampler, vertex)
        vertex = graph.sampler.destinations[edge]
        steps += 1
    end
    return vertex, steps
end

function shared_walk_weights(A, C, p, q, samples::Integer, seed::Integer; steps::Integer=0, matched_variance=false)
    samples > 0 || throw(ArgumentError("Expected positive sample count"))
    graph = common_graph(A)
    prefix = shared_prefix(graph.outgoing, graph.absorption, steps)
    coefficients = topic_coefficients(C, p, q, steps + WALK_LENGTH_CACHE)
    weights = prefix_weights(graph.absorption, prefix, coefficients)
    iszero(prefix.survival) && return (; weights, walks=0, survival=0.0)
    walks = matched_variance ? max(1, ceil(Int, samples * prefix.survival)) : samples
    starts = tail_starts(graph, prefix)
    workers = min(Threads.nthreads(), walks)
    counts = zeros(graph.n, workers)
    Threads.@threads for worker in 1:workers
        rng = Xoshiro(seed + worker - 1)
        sample_count = fld(worker * walks, workers) - fld((worker - 1) * walks, workers)
        @inbounds for _ in 1:sample_count
            terminal, tail_steps = terminal_and_steps(rng, graph, starts)
            path_length = steps + tail_steps
            weight = path_length <= steps + WALK_LENGTH_CACHE ? coefficients[path_length+1] : (C^path_length)[p,q]
            counts[terminal, worker] += weight
        end
    end
    weights .+= (prefix.survival / walks) .* vec(sum(counts; dims=2))
    return (; weights, walks, survival=prefix.survival)
end

function length_histogram(bank::WalkBank)
    # Columns correspond to lengths, rows to the terminal vertices.
    column_count = bank.longest + 1
    endpoint = bank.endpoints
    index_type = column_count <= typemax(Int32) ? Int32 : Int
    columns = index_type.(bank.lengths) .+ one(index_type)
    count_type = length(endpoint) <= typemax(Int32) ? Int32 : Int
    return sparse(endpoint, columns, fill(one(count_type), length(endpoint)), bank.n, column_count)
end

function histogram_weights(histogram, C, p, q, samples)
    coefficients = topic_coefficients(C, p, q, size(histogram,2)-1)
    return (histogram * coefficients) ./ samples
end

function check_common_walks()
    toy = WalkBank(Int32[2,2,2,3], Int32[0,1,1,1], 4, 1)
    counts = length_histogram(toy)
    @assert sum(counts) == 4 && counts[2,1] == 1 && counts[2,2] == 2 && counts[3,2] == 1
    @assert nnz(counts) == 3 && sum(counts[4,:]) == 0
    A = sparse([1,1,2,3], [2,3,3,1], [0.2,0.8,0.9,0.3], 4, 4)
    C_cases = (topic_matrix(2), [0.5 0.5 0; 0 0.5 0.5; 0 0 1], [0.5 -0.5; 0.5 0.5])
    bank = walk_bank(A, 100_003, 718)
    histogram = length_histogram(bank)
    graph = common_graph(A)
    prefix = shared_prefix(graph.outgoing, graph.absorption, 4)
    @assert sum(histogram) == 100_003
    for C in C_cases, q in 1:2
        n,k = size(A,1), size(C,1)
        sys = ScaledSystem(A,C,1)
        B = Matrix{Float64}(I,n*k,n*k) - kron(transpose(C),Matrix(sys.network))
        exact = weight_slice(sys, B \ sys.rhs, q)
        topic_tail = (C^prefix.steps)[1:1, :]
        exact_tail = weight_slice(sys, B \ vec(reshape(prefix.mass,n,1) * topic_tail), q)
        head = prefix_weights(graph.absorption, prefix, topic_coefficients(C,1,q,prefix.steps-1))
        @assert norm(head+exact_tail-exact,Inf) < 1e-14
        replay = replay_walks(bank, topic_coefficients(C,1,q,bank.longest))
        pooled = histogram_weights(histogram,C,1,q,100_003)
        @assert norm(replay-pooled,Inf) < 1e-12
        uncut = shared_walk_weights(A,C,1,q,100_003,718)
        @assert norm(uncut.weights-replay,Inf) < 1e-14
        tail = shared_walk_weights(A,C,1,q,100_003,718; steps=4,matched_variance=true)
        @assert 0 < tail.walks < uncut.walks
        @assert norm(tail.weights-exact,Inf) < 0.004
    end
    empty = shared_walk_weights(spzeros(4,4),topic_matrix(2),1,1,10,718; steps=1,matched_variance=true)
    @assert empty.walks == 0 && empty.weights == fill(0.25,4)
    println("Common-walk checks passed (histogram, same paths, exact reference and zero tail).")
end

function measure_common_walk(method,A,C,opinions,samples,seed)
    GC.gc()
    started = time_ns()
    estimate = if method == :Signed
        (; weights=PaperSampling.walk_weights(A,C,1,2,samples,seed), walks=samples, survival=1.0)
    else
        steps = method == :Shared ? 0 : PREFIX_LENGTH
        shared_walk_weights(A,C,1,2,samples,seed; steps, matched_variance=(method==:ReducedTail))
    end
    allocation = allocate_budget(estimate.weights,opinions)
    elapsed = (time_ns()-started)/1e9
    @assert all(isfinite,estimate.weights) && sum(abs,allocation) <= BUDGET+1e-10
    return (; estimate..., allocation, elapsed)
end

function benchmark_common_walks(data_dir,out_dir,reps,samples)
    Threads.nthreads() == 10 || error("Run timing with -t 10")
    reps > 0 && samples > 0 || throw(ArgumentError("Positive trial and sample counts required"))
    BLAS.set_num_threads(1)
    check_common_walks()
    matrices = random_topics()
    cases = [("Fixed",topic_matrix(2)),("Gaussian-k8",matrices[8])]
    methods = [:Signed,:Shared,:Tail,:ReducedTail]
    warm = synthetic_graph(30,4)
    for method in methods
        measure_common_walk(method,warm,cases[1][2],zeros(30),1000,718)
    end
    mkpath(out_dir)
    write_common_walk_info(out_dir, reps, samples)
    open(joinpath(out_dir,"walk-trials.tsv"),"w") do raw
        printrow(raw,("graph","case","trial","method","walks","survival","seconds","max_weight_gap",
            "squared_weight_gap","relative_gain_loss"))
        open(joinpath(out_dir,"walk-summary.tsv"),"w") do out
            printrow(out,("graph","case","method","walks","survival","median_seconds","median_max_weight_gap",
                "mean_squared_weight_gap","median_relative_gain_loss"))
            for (index,(label,file,n,m)) in enumerate(REUSE_DATASETS)
                label in COMMON_NETWORKS || continue
                A = read_snap(joinpath(data_dir,file),n,m)
                opinions = 2 .* rand(Xoshiro(C_SEED+index),n) .- 1
                for (case,C) in cases
                    ref, bound, _, _ = iterative_weights(A,C,REFERENCE_ETA)
                    @assert bound <= REFERENCE_ETA
                    optimum = dot(ref,allocate_budget(ref,opinions))
                    @assert optimum > 0
                    results = Dict(method => NTuple{6,Float64}[] for method in methods)
                    for trial in 1:reps, method in circshift(methods,trial-1)
                        seed = SAMPLE_SEED+100_000index+1000trial
                        run = measure_common_walk(method,A,C,opinions,samples,seed)
                        gap = run.weights-ref
                        loss = (optimum-dot(ref,run.allocation))/optimum
                        row = (run.walks,run.survival,run.elapsed,norm(gap,Inf),sum(abs2,gap),loss)
                        push!(results[method],row)
                        printrow(raw,(label,case,trial,method,row...))
                        flush(raw)
                        @printf("%s %s trial %d %-11s %.4f s (%d walks)\n",label,case,trial,method,run.elapsed,run.walks)
                        flush(stdout)
                    end
                    for method in methods
                        rows = results[method]
                        printrow(out,(label,case,method,median(getindex.(rows,1)),median(getindex.(rows,2)),
                            median(getindex.(rows,3)),median(getindex.(rows,4)),mean(getindex.(rows,5)),median(getindex.(rows,6))))
                    end
                    flush(out)
                end
            end
        end
    end
end

function write_common_walk_info(out_dir, reps, samples)
    open(joinpath(out_dir,"walk-info.txt"),"w") do info
        println(info,"Julia ",VERSION,", ",Sys.ARCH,", ",first(Sys.cpu_info()).model)
        println(info,"Julia threads 10, BLAS threads 1, ",reps," rotated trials per configuration.")
        println(info,"p=1, q=2, budget=",BUDGET,", base walks=",samples,", prefix length=",PREFIX_LENGTH)
        println(info,"Cases: manuscript fixed C and k=8 Gaussian topic-count matrix (seed ",C_SEED,").")
        println(info,"The common graph prefix is evaluated exactly in the truncated-series sense, in Float64.")
        println(info,"The tail starts proportionally to G^s*1 and is scaled by survival after s steps.")
        println(info,"ReducedTail takes ceil(base walks * survival) independent tail samples.")
        println(info,"Timed: graph/sampler setup, prefix when applicable, estimation and allocation.")
        println(info,"Excluded: graph loading, reference computation, pre-run GC and error calculation.")
        println(info,"Reference residual/n <= ",REFERENCE_ETA,", sampling seed base ",SAMPLE_SEED,".")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    if ARGS == ["--check"]
        check_common_walks()
    else
        isempty(ARGS) && error("Use --check or specify DATA_DIR [TRIALS] [WALKS] [OUTPUT_DIR]")
        reps = length(ARGS) < 2 ? 3 : parse(Int,ARGS[2])
        samples = length(ARGS) < 3 ? WALKS : parse(Int,ARGS[3])
        out_dir = length(ARGS) < 4 ? joinpath(@__DIR__,"common-results") : ARGS[4]
        benchmark_common_walks(first(ARGS),out_dir,reps,samples)
    end
end
