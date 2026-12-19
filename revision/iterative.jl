include("common.jl")

function test_small()
    A=synthetic_graph(256,4)
    for (C,raw) in [(topic_matrix(),nothing); [(random_topics()[k],randn(Xoshiro(C_SEED),10,10)[1:k,1:k]) for k in TOPICS]]
        sol=spectral(A,C,zeros(256),raw)
        sys=ScaledSystem(A,C,1)
        y=jacobi_solve(sys,256e-14).y
        @assert sum(abs,weight_slice(sys,y,2)-sol.check.X[:,2]/256)<=sol.check.bound+2e-14
    end
end
function process(label,sweep)
    d=exact_dataset(ARGS[1],label)
    A=read_snap(d.input,d.n,d.raw_m)
    @assert nnz(A)==d.m
    seed=C_SEED+(sweep ? findfirst(==(label),("Stanford","Twitter","Pokec","cit-Patents")) : d.index)
    opinions=2 .* rand(Xoshiro(seed),d.n) .- 1
    for k in (sweep ? TOPICS : (2,))
        raw=sweep ? randn(Xoshiro(C_SEED),10,10)[1:k,1:k] : nothing
        C=sweep ? random_topics()[k] : topic_matrix()
        times=Float64[]
        sol=nothing
        for rep in 1:3
            sol=nothing
            GC.gc()
            started=time_ns()
            sol=spectral(A,C,opinions,raw)
            push!(times,(time_ns()-started)/1e9)
        end
        dt=median(times)
        a=sol.a
        @assert sum(abs,a.amounts;init=Int64(0))==BUDGET_UNITS-a.remaining
        exact_emit(label,k,"Iterative",dt,sol.status,sol.it,sol.check.measured,sol.check.bound,
            (BUDGET_UNITS-a.remaining)/OPINION_SCALE,a.cutoff,a.margin/d.n,sol.basis_cond,join(sol.steps,","),seed)
        if !sweep
            open(joinpath("results",label*".allocation"),"w") do io
                for (id,amt) in zip(a.ids,a.amounts)
                    println(io,id,"\t",amt)
                end
            end
        end
    end
end
mkpath("results")
test_small()
exact_emit("graph","k","method","seconds","status","rounds","residual","bound","budget","cutoff","margin","cond","steps","seed")
for name in ARGS[3:end]
    process(name,ARGS[2]=="sweep")
end
