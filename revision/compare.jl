include("common.jl")

function compare(label)
    A=loadgraph(label)
    ref,cert=tighter_reference(A,topic_matrix())
    for rep=1:3, method in circshift(ALL_METHODS,2*(rep-1))
        GC.gc()
        t=time_ns()
        sol=fixed_spectral(A,method,ETA)
        sec=(time_ns()-t)/1e9
        gap=maximum(abs,sol.weights-ref)
        @assert gap <= sol.err+cert+1e-14
        exact_emit(label,method,rep,sec,sol.err,cert,gap,join(sol.it,","))
    end
end
let A=synthetic_graph(50,4)
    for m in ALL_METHODS
        sol=fixed_spectral(A,m,ETA)
        @assert norm(sol.weights-tighter_reference(A,topic_matrix())[1],Inf)<ETA
    end
end
exact_emit("network","method","rep","seconds","residual","ref_residual","gap","steps")
for label in ARGS[2:end]
    compare(label)
end
