include("common.jl")

const ALLOCATION_FOREST_BUDGETS = (100, 500, 2_000)
const ALLOCATION_WALK_BUDGETS = (200_000, 2_000_000, 20_000_000)
const ALLOCATION_CONFIGS = [
    [("Forest", samples) for samples in ALLOCATION_FOREST_BUDGETS]...,
    [("RandomWalk", samples) for samples in ALLOCATION_WALK_BUDGETS]...,
]

function allocation_metrics(run, target, intervention)
    signed_gain = dot(target.weights, run.allocation)
    optimum = dot(target.weights, target.allocation)
    loss = optimum - signed_gain
    @assert loss >= -64eps(Float64)*max(1.0, abs(optimum))
    loss = max(0.0, loss)
    gap = run.weights - target.weights
    return (; optimum, signed_gain, loss, relative_loss=optimum > 0 ? loss / optimum : "NA",
        weight_gap_inf=norm(gap, Inf), squared_weight_gap=sum(abs2, gap),
        q_equilibrium_change=dot(intervention.weights, run.allocation),
        q_innate_mean_change=sum(run.allocation) / length(run.allocation))
end

function evaluate(label)
    C=topic_matrix()
    d=exact_dataset(ARGS[1],label)
    A=loadgraph(label)
    opinions=2 .* rand(Xoshiro(C_SEED+d.index),d.n) .- 1
    ref=fixed_spectral(A,:BiCGSTAB,REFERENCE_ETA)
    refq=fixed_spectral(A,:BiCGSTAB,REFERENCE_ETA;p=2)
    x=allocate_budget(ref.weights,opinions)
    target=(;weights=ref.weights,allocation=x)
    check=allocation_metrics(target,target,refq)
    path=joinpath("results",label*".allocation")
    if isfile(path)
        cert=zeros(d.n)
        for line in eachline(path)
            i,u=parse.(Int,split(line))
            cert[i]=ldexp(Float64(u),-52)
        end
        @assert maximum(abs,cert-x)<1e-10
    end
    exact_emit(label,"Reference",0,0,0,0,0,check.q_equilibrium_change,check.optimum,ref.err,refq.err)
    for (idx,(method,nominal)) in enumerate(ALLOCATION_CONFIGS)
        seed=SAMPLE_SEED+100000*d.index+1000*(idx+2)
        sol=measure_allocation(method,A,C,opinions,nominal,seed)
        m=allocation_metrics(sol,target,refq)
        exact_emit(label,method,nominal,sol.actual_samples,sol.seconds,m.weight_gap_inf,m.relative_loss,
            m.q_equilibrium_change,m.optimum,ref.err,refq.err)
    end
end
let A=synthetic_graph(256,4)
    for (method,num) in (("Forest",50),("RandomWalk",10000))
        measure_allocation(method,A,topic_matrix(),zeros(256),num,123)
    end
    fixed_spectral(A,:BiCGSTAB,REFERENCE_ETA)
end
exact_emit("network","method","base","draws","seconds","gap","loss","q","opt","residual","qresidual")
for label in ARGS[2:end]
    evaluate(label)
end
