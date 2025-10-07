using Graphs
using SparseArrays
using SparseArrays
using PyCall
using LinearAlgebra
using Distributions
using Printf
using DataStructures
using Plots
using ProgressMeter
using Base.Threads
using Random


function is_symmetric(A::AbstractMatrix)
    return A == A'
end

mutable struct MyGraph
    n::Int
    m::Int
    D :: SparseMatrixCSC{Float64, Int}  
    A :: SparseMatrixCSC{Float64, Int} 
    P :: SparseMatrixCSC{Float64, Int}
    L :: SparseMatrixCSC{Float64, Int} 
end

function MyGraph(n::Int)
    D = spzeros(Int, n, n)
    A = spzeros(Int, n, n)
    P = spzeros(Float64, n, n)
    L = spzeros(Float64, n, n)
    return MyGraph(n,0,D,A,P,L)
end

function read_graph(n::Int, filename::String)
    t1 = time()
    g = DiGraph(n)
    seen = Set{Tuple{Int, Int}}()

    total_lines = countlines(filename)

    open(filename, "r") do f
        p = Progress(total_lines; desc="Reading graph", dt=0.5)  # update per 0.5s
        for (line_num, line) in enumerate(eachline(f))
            line = strip(line)
            if isempty(line) || startswith(line, "#") || startswith(line, "%")
                next!(p)
                continue
            end      
            tokens = split(line)
            if length(tokens) < 2
                next!(p)
                continue
            end
            u, v = parse.(Int, tokens[1:2])
            # Ignore self loop
            if u == v || u < 1 || u > n || v < 1 || v > n
                next!(p)
                continue
            end
            edge = (u,v)
            if !(edge in seen)
                add_edge!(g, u, v)
                push!(seen, edge)
            end
            next!(p)
        end
    end

    A = adjacency_matrix(g)
    d = vec(sum(abs.(A), dims=2))

    mask = findall(==(0), d)            
    d[mask] .= 1
    println("Erased isolated nodes = ", length(mask))

    A = A + sparse(mask, mask, ones(length(mask)), size(A,1), size(A,2))

    D = Diagonal(d)
    P = Diagonal(1.0 ./ diag(D)) * A
    L = D - A

    # println("symmetric: $(is_symmetric(A))")

    graph = MyGraph(n)
    graph.A = copy(A)
    graph.D = copy(D)
    graph.P = copy(P)
    graph.L = copy(L)
    graph.m = sum(A)

    t2 = time()
    println("Graph ready in Main Memory! n = $(graph.n) m = $(graph.m) Time Cost = $(t2-t1)s")
    return graph
end

function row_sum_test()
    #A = [0 1 -1; -1 0 1; -1 1 0]
    A = [0 1 1; 1 0 0; 0 1 0]
    d = vec(sum(abs.(A), dims=2))
    D = Diagonal(d)
    I_plus_D_inv = Diagonal(1.0 ./ (1.0 .+ d))
    M = A' * I_plus_D_inv
    R = I_plus_D_inv * inv(I(3) - M)
    column_sum_R = vec(sum(abs.(R), dims=1))
    println("$column_sum_R")
end

function main(network::Int)
    n = network
    C = [0.6  0.4; 0.3 0.7] # the MIDS matrix
    p = 1 # target topic
    q = 2 # modified topic
    filename = "./network/"*string(network)*".txt" 
    g = read_graph2(network,filename)
    #D_W = Diagonal(sum(abs.(W), dims=2)[:]) 
    #IL = I(k*n) + D_W - W
    i_p = (p-1)*n
    i_q = (q-1)*n
end

function Iterative(g::MyGraph,k::Int,C::AbstractMatrix,u::Vector,p::Int,q::Int,epsilon::Float64,mu::Float64)
    W = kron(C,g.A)
    i_p = (p-1)*g.n
    i_q = (q-1)*g.n
    D_W = Diagonal(sum(abs.(W), dims=2)[:]) 
    vec_D_W = diag(D_W)
    println("min_D_W = $(minimum(vec_D_W)), max_D_W = $(maximum(vec_D_W))")
    D_W_inv = Diagonal(1.0 ./ (1.0.+diag(D_W)))
    M = copy(W') * D_W_inv
    rho_p = zeros(g.n)
    y = zeros(g.n * k)
    y_new = zeros(g.n * k)
    v = zeros(g.n * k)
    v[i_p+1 : i_p+g.n] .= 1
    v = Vector(v)
    t = 0
    res = 1e10
    prog = ProgressUnknown("Iterating"; dt=0.5)
    t1 = time()
    while true
        y_new = M * y + v
        t += 1
        res = norm(y_new-y,1)
        next!(prog; showvalues = [(:iter, t), (:res, res)])

        if res < epsilon
            break
        end
        y = y_new
    end
    finish!(prog)  
    y_new = D_W_inv * y_new
    rho_p = y_new[i_q+1:i_q+g.n] ./ g.n
    t2 = time()
    println("Iterative time = $(t2-t1)")
    return rho_p,t2-t1
end

function Exact(g::MyGraph,k::Int,C::AbstractMatrix,u::Vector,p::Int,q::Int,epsilon::Float64,mu::Float64)
    t1 = time()
    W = kron(C,g.A)
    D_W = Diagonal(sum(abs.(W), dims=2)[:]) 
    i_p = (p-1)*g.n
    i_q = (q-1)*g.n
    IL = I(k*g.n) + D_W - W
    IL_inv = inv(Matrix(IL))
    rows = i_p+1 : i_p+g.n
    tmp      = sum(IL_inv[rows, :]; dims=1)              # 1×(k*n)
    col_sums = dropdims(tmp; dims=1)                     # vector
    rho_p    = col_sums[i_q+1 : i_q+g.n] ./ g.n
    t2 = time()
    println("Exact time = $(t2-t1)")
    return rho_p, t2-t1
end

function forest_sample(rowval, colptr, nzval, d, n::Int)
    InForest = [false for j = 1:n]
    Next = [-1 for j = 1:n]
    rootindex = zeros(Int, n)
    for i = 1:n 
        u = i
        while !InForest[u]
            seed = rand()
            if seed <= 1 / (1 + d[u])
                InForest[u] = true
                Next[u] = -1
                rootindex[u] = u
            else
                Next[u] = RandomSuccessor(rowval,colptr,nzval,d,n,u)
                u = Next[u]     
            end
        end
        rootnow = rootindex[u]
        u = i
        while !InForest[u]
            InForest[u] = true
            rootindex[u] = rootnow
            u = Next[u]
        end
    end
    return rootindex
end
function RandomSuccessor(rowval, colptr, nzval, d, n::Int, v::Int)
    cs = colptr[v]; ce = colptr[v+1] - 1
    total = 0.0
    @inbounds for p in cs:ce
        total += abs(nzval[p])
    end
    u = rand() * total
    acc = 0.0
    chosen = cs
    @inbounds for p in cs:ce
        acc += abs(nzval[p])
        if u <= acc
            chosen = p
            break
        end
    end
    return rowval[chosen]
end
function Gremban(W::SparseMatrixCSC{Float64, Int})
    t1 = time()
    W_plus = max.(W, 0)   
    W_minus = min.(W, 0)  
    D_W = Diagonal(sum(abs.(W), dims=2)[:]) 
    In = I(size(W, 1)) 
    block_11 = In + D_W - W_plus
    block_12 = W_minus
    block_21 = W_minus
    block_22 = In + D_W - W_plus
    S = [
        block_11 block_12;
        block_21 block_22
    ]
    t2 = time()
    t = t2 - t1
    println("Time cost for Gremban extension = $(t)")
    return S
end

function ForestSampling(g::MyGraph, k::Int, C::AbstractMatrix, u::Vector,
                           p::Int, q::Int, tau::Int, mu::Float64)
    t1 = time()
    n  = g.n
    tp = (p-1)*n
    tq = (q-1)*n

    W = kron(C, g.A)
    S = Gremban(W)
    dS = vec(sum(abs.(S), dims=2))
    S  = sparse(transpose(S))
    indices = S.rowval
    indptr  = S.colptr
    nzval   = S.nzval

    println("Threads: ", nthreads())
    rho_loc = [zeros(n) for _ in 1:nthreads()]

    @threads for alpha in 1:tau
        tid = threadid()
        rootindex = forest_sample(indices, indptr,nzval,dS,size(S,1))
        for i in tp+1:tp+n
            j = rootindex[i]
            rj = j
            sgn = 1
            if rj > k*n
                sgn = -sgn
                rj -= k*n
            end
            if tq+1 <= rj <= tq+n
                rho_loc[tid][rj - tq] += sgn
            end
        end
    end
    rho = zeros(n)
    for t in 1:nthreads()
        @inbounds rho .+= rho_loc[t]
    end

    rho ./= (tau * g.n)

    t2 = time()
    println("Forest-Sampling time = $(t2-t1)s")
    return rho,t2-t1
end

function absorbed_random_walk_weighted(rowval, colptr, nzval, d, start)
    v = start
    sign_ = 1
    while true
        if d[v] == 0
            return v, sign_
        end

        if rand() < 1 / (1 + d[v])
            return v, sign_
        end

        cs = colptr[v]; ce = colptr[v+1] - 1
        total = 0.0
        @inbounds for p in cs:ce
            total += abs(nzval[p])
        end
        u = rand() * total
        acc = 0.0
        chosen = cs
        @inbounds for p in cs:ce
            acc += abs(nzval[p])
            if u <= acc
                chosen = p
                break
            end
        end

        v  = rowval[chosen]
        sign_ *= sign(nzval[chosen])   
    end
end
function RandomWalk(g::MyGraph, k::Int, C::AbstractMatrix, u::Vector,
                          p::Int, q::Int, tau::Int, mu::Float64, max_steps::Int=10^6)
    n  = g.n
    tp = (p-1)*n
    tq = (q-1)*n
    W  = sparse(kron(C, g.A))
    dw = vec(sum(abs.(W), dims=2))
    W  = sparse(transpose(W))
    f  = 1.0 ./ (1.0 .+ dw)

    indices = W.rowval
    indptr  = W.colptr
    nzval   = W.nzval

    T = nthreads()
    println("[RW]: tau = $tau")
    println("[RW]: Threads count = $T")
    local_rho = [zeros(Float64, n) for _ in 1:T]
    base = div(tau, T)
    rem  = tau % T
    chunk_start(i) = (i-1)*base + min(i-1, rem) + 1
    chunk_len(i)   = base + (i <= rem ? 1 : 0)
    chunk_end(i)   = chunk_start(i) + chunk_len(i) - 1

    counter = Atomic{Int}(0)

    prog = ProgressUnknown("Sampling RW"; dt=0.5)

    ta = time()

    @threads for tid in 1:T
        acc = local_rho[tid]
        s = chunk_start(tid); e = chunk_end(tid)
        for _ in s:e
            start = tp + rand(1:n)
            target, sign = absorbed_random_walk_weighted(indices, indptr, nzval, dw, start)
            if tq+1 <= target <= tq+n
                acc[target - tq] += sign
            end
            val = Threads.atomic_add!(counter, 1) + 1
  
            if val % max(1, tau ÷ 200) == 0 || val == tau
                next!(prog; showvalues=[(:done, val), (:total, tau)])
            end
        end
    end

    finish!(prog)  

    rho = zeros(n)
    for acc in local_rho
        @inbounds @simd for j in 1:n
            rho[j] += acc[j]
        end
    end

    rho ./= tau
    tb = time()
    t = tb - ta
    println("Random walk-Sampling time = $(t)s")
    return rho, t
end
function inDegree(g::MyGraph, relation::Int)
    n = g.n
    At = sparse(transpose(g.A))
    D_in = vec(sum(abs.(At), dims=2))
    return D_in .* relation
end
function myRandom(g::MyGraph, relation::Int)
    n = g.n
    min = 0.0
    max = 1.0
    return  rand(Uniform(min, max), n) .* relation
end
function Budget(rho::AbstractVector, mu::Real, u::AbstractVector)
    @assert length(rho) == length(u) "rho and u must have the same length"
    n = length(rho)

    T = promote_type(eltype(rho), eltype(u), typeof(float(mu)))
    delta = zeros(T, n)
    rem = T(mu) 

    order = sortperm(eachindex(rho); by = i -> abs(rho[i]), rev = true)

    for i in order
        rem <= 0 && break
        r = rho[i]
        r == 0 && continue

        desired = r > 0 ? one(T) : -one(T)
        ui = clamp(T(u[i]), -one(T), one(T))
        need = desired - ui            
        absneed = abs(need)
        absneed == 0 && continue

        step = sign(need) * min(absneed, rem)
        delta[i] = step
        rem -= abs(step)
    end

    return delta
end
function generate_innate_opinion(n::Int, distribution::Int, min::Float64, max::Float64)
    if distribution == 1
        values = rand(Uniform(min, max), n)
    elseif distribution == 2
        mean_value = (min + max) / 2
        values = rand(Normal(mean_value, 1), n)
        values = clamp.(values, min, max)
    elseif distribution == 3
        λ = 1.0 / (max - min)
        values = rand(Exponential(1/λ), n) .+ min  
        values = clamp.(values, min, max)
    else
        throw(ArgumentError("Invalid distribution type."))
    end
    max_value = maximum(values)
    min_value = minimum(values)
    mean_value = mean(values)
    println("Innate Opinions - Max: $max_value, Min: $min_value, Mean: $mean_value, Sum: $(sum(values))")
    return values 
end
function EfficiencyExperiment(network::Int)
    n = network
    relation = -1 # negitive related topics
    C = [0.6  -0.4; -0.3 0.7] # the negitive MIDS matrix
    #C = [0.8  -0.2; -0.2 0.8] # the negitive MIDS matrix
    #C = [0.6  0.4; 0.3 0.7] # the positive MIDS matrix
    p = 1 # target topic
    q = 2 # modified topic
    filename = "./network/"*string(network)*".txt" 
    g = read_graph(network,filename)
    u = generate_innate_opinion(n,1,-1.0,1.0)
    k = 2
    epsilon = 1e-4
    mu = 100.0
    l = 2000
    tau = ceil(Int, log(2 * g.n) / (2 * epsilon^2))
    if tau > 20000000
        println("CUT TAU")
        tau = 20000000
    end

    rho1 = zeros(g.n)
    t1 = 0
    rho2 = zeros(g.n)
    t2 = 0
    rho3 = zeros(g.n)
    t3 = 0
    rho4 = zeros(g.n)
    t4 = 0
    
    if n > 30000
        println("[WARNING]: n>30000 is too large for EXACT!")
    else
        rho1,t1 = Exact(g,k,C,u,p,q,epsilon,mu)
    end
    
    rho2,t2 = Iterative(g,k,C,u,p,q,epsilon * n,mu)
    rho3,t3 = ForestSampling(g,k,C,u,p,q,l,mu)
    rho4,t4 = RandomWalk(g,k,C,u,p,q,tau,mu)
    #rho5 = inDegree(g,relation)
    #rho6 = myRandom(g,relation)

    delta1 = Budget(rho1,mu,u)
    delta2 = Budget(rho2,mu,u)
    delta3 = Budget(rho3,mu,u)
    delta4 = Budget(rho4,mu,u)
    #delta5 = Budget(rho5,mu,u)
    #delta6 = Budget(rho6,mu,u)

    F1 = sum(delta1 .* rho1)
    F2 = sum(delta2 .* rho1)
    F3 = sum(delta3 .* rho1)
    F4 = sum(delta4 .* rho1)
    #F5 = sum(delta5 .* rho1)
    #F6 = sum(delta6 .* rho1)

    if n < 30000
        EFF1 = (F1 - F1) / F1
        EFF2 = (F1 - F2) / F1
        EFF3 = (F1 - F3) / F1
        EFF4 = (F1 - F4) / F1
        #EFF5 = (F1 - F5) / F1
        #EFF6 = (F1 - F6) / F1
    else
        EFF1 = 1
        EFF2 = 1
        EFF3 = 1
        EFF4 = 1
    end

    #println("[Value] EXACT = $F1, Iterative = $F2, ForestSampling = $F3, RandomWalk = $F4, inDegree = $F5, Random = $F6")
    #println("[Overlap] EXACT = $EFF1, Iterative = $EFF2, ForestSampling = $EFF3, RandomWalk = $EFF4, inDegree = $EFF5, Random = $EFF6")

    #println("[Value] EXACT = $F1, Iterative = $F2, ForestSampling = $F3, RandomWalk = $F4, inDegree = $F5, Random = $F6")
    #println("[Overlap] EXACT = $EFF1, Iterative = $EFF2, ForestSampling = $EFF3, RandomWalk = $EFF4, inDegree = $EFF5, Random = $EFF6")
    println("$network Exact $t1 Forest $t3 $EFF3 Walk $t4 $EFF4 Iterative $t2 $EFF2")

    open("result table.txt", "a") do io 
        println(io, "$network\t Exact $t1\t Forest $t3 $EFF3\t Walk $t4 $EFF4\t Iterative $t2 $EFF2")  
    end
end
function ErrorExperiment(network::Int)
    n = network
    relation = -1 # negitive related topics
    C = [0.6  -0.4; -0.3 0.7] # the negitive MIDS matrix
    #C = [0.8  -0.2; -0.2 0.8] # the negitive MIDS matrix
    #C = [0.6  0.4; 0.3 0.7] # the positive MIDS matrix
    p = 1 # target topic
    q = 2 # modified topic
    filename = "./network/"*string(network)*".txt" 
    g = read_graph(network,filename)
    u = generate_innate_opinion(n,1,-1.0,1.0)
    k = 2
    epsilon = 1e-10 * g.n
    mu = 100.0
    l = 500  # 500 2000 20000
    tau =  2000000   # 2* 10*6    10*7   10*8
    
    rho_exact,t0 = Iterative(g,k,C,u,p,q,epsilon,mu) 
    println("max_rho_exact = $(maximum(rho_exact)), min_rho_exact = $(minimum(rho_exact))")

    l = 500  # 500 2000 20000
    tau =  2000000   # 2* 10*6    10*7   10*8
    rho_1_1,t_1_1 = ForestSampling(g,k,C,u,p,q,l,mu)
    rho_2_1,t_2_1 = RandomWalk(g,k,C,u,p,q,tau,mu)
    #println("error_Forest_500 = $(norm(rho_exact-rho_1_1,Inf)) ,error_RW_2000000  $(norm(rho_exact-rho_2_1,Inf))")
    println("error_Forest_500 = $(norm(rho_exact-rho_1_1,Inf)) ,error_RW_2000000  $(norm(rho_exact-rho_2_1,Inf))")
    l = 2000  # 500 2000 20000
    tau =  20000000   # 2* 10*6    10*7   10*8
    rho_1_2,t_1_2 = ForestSampling(g,k,C,u,p,q,l,mu)
    rho_2_2,t_2_2 = RandomWalk(g,k,C,u,p,q,tau,mu)
    #println("error_Forest_2000 = $(norm(rho_exact-rho_1_2,Inf)) ,error_RW_20000000  $(norm(rho_exact-rho_2_2,Inf))")
    println("error_Forest_2000 = $(norm(rho_exact-rho_1_2,Inf)) ,error_RW_20000000  $(norm(rho_exact-rho_2_2,Inf))")
    l = 20000  # 500 2000 20000
    tau =  200000000   # 2* 10*6    10*7   10*8
    rho_1_3 = zeros(g.n) ; t_1_3 = 0
    #rho_1_3,t_1_3 = ForestSampling(g,k,C,u,p,q,l,mu)
    rho_2_3,t_2_3 = RandomWalk(g,k,C,u,p,q,tau,mu)
    #println("error_Forest_20000 = $(norm(rho_exact-rho_1_3,Inf)) ,error_RW_200000000  $(norm(rho_exact-rho_2_3,Inf))")
    println("error_Forest_20000 = $(norm(rho_exact-rho_1_3,Inf)) ,error_RW_200000000  $(norm(rho_exact-rho_2_3,Inf))")
    open("error table2.txt", "a") do io 
        println(io, "$network\t Iterative $t0\t Forest $t_1_1 $(norm(rho_exact-rho_1_1,Inf)) $t_1_2 $(norm(rho_exact-rho_1_2,Inf)) $t_1_3 $(norm(rho_exact-rho_1_3,Inf))\t RandomWalk $t_2_1 $(norm(rho_exact-rho_2_1,Inf)) $t_2_2 $(norm(rho_exact-rho_2_2,Inf)) $t_2_3 $(norm(rho_exact-rho_2_3,Inf))")  
    end
end


#network = 874
network = 2539
#network = 6301
#network = 23370
#network = 23628
#network = 75879
#network = 281903
#network = 465017
#network = 1632803
#network = 3774768


EfficiencyExperiment(network)
#ErrorExperiment(network)