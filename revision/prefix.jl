include("common.jl")

function benchmark_prefix(label)
    d=exact_dataset(ARGS[1],label)
    A=read_snap(d.input,d.n,d.raw_m)
    @assert nnz(A)==d.m
    C=topic_matrix()
    opinions=2 .* rand(Xoshiro(C_SEED+d.index),d.n) .- 1
    ref=fixed_spectral(A,:BiCGSTAB,REFERENCE_ETA).weights
    modes=label in COMMON_NETWORKS ? [:Shared,:Tail,:ReducedTail] : [:ReducedTail]
    times=Dict(mode=>Float64[] for mode in modes)
    errors=Dict(mode=>Float64[] for mode in modes)
    draws=Dict{Symbol,Int}()
    for rep in 1:3
        seed=SAMPLE_SEED+100000*d.index+8000+100*(rep-1)
        for mode in circshift(modes,rep-1)
            run=measure_common_walk(mode,A,C,opinions,WALKS,seed)
            push!(times[mode],run.elapsed)
            push!(errors[mode],norm(run.weights-ref,Inf))
            draws[mode]=run.walks
        end
    end
    for mode in modes
        s=mode==:Shared ? 0 : PREFIX_LENGTH
        exact_emit(label,mode,s,draws[mode],median(times[mode]),median(errors[mode]))
    end
end

let A=synthetic_graph(256,4)
    fixed_spectral(A,:BiCGSTAB,REFERENCE_ETA)
    for mode in (:Shared,:Tail,:ReducedTail)
        measure_common_walk(mode,A,topic_matrix(),zeros(256),10000,12345)
    end
end
exact_emit("network","method","s","walks","median_seconds","median_weight_gap")
for label in ARGS[2:end]
    benchmark_prefix(label)
end
