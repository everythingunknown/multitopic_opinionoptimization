mutable struct Recurrence{T}
    lambda::T
    w::Vector{T}
    r::Vector{T}
    p::Vector{T}
    v::Vector{T}
    s::Vector{T}
    t::Vector{T}
    rho::T
    alpha::T
    omega::T
    steps::Int
    done::Bool
end
function Recurrence(n,x::T) where T
    Recurrence(x,zeros(T,n),ones(T,n),zeros(T,n),zeros(T,n),zeros(T,n),zeros(T,n),
        one(T),one(T),one(T),0,false)
end
function shift!(out,R,x,a)
    mul!(out,R,x)
    @. out=x-a*out
end
function stepmode!(b,R,threshold)
    b.done && return
    rho=sum(b.r)
    iszero(rho) && error("BiCGSTAB rho breakdown")
    beta=b.steps==0 ? zero(rho) : (rho/b.rho)*(b.alpha/b.omega)
    @. b.p=b.r+beta*(b.p-b.omega*b.v)
    shift!(b.v,R,b.p,b.lambda)
    b.alpha=rho/sum(b.v)
    isfinite(b.alpha) || error("BiCGSTAB alpha breakdown")
    @. b.s=b.r-b.alpha*b.v
    if sum(abs,b.s)<=threshold
        @. b.w+=b.alpha*b.p
        copyto!(b.r,b.s)
    else
        shift!(b.t,R,b.s,b.lambda)
        b.omega=dot(b.t,b.s)/real(dot(b.t,b.t))
        isfinite(b.omega) && !iszero(b.omega) || error("BiCGSTAB omega breakdown")
        @. b.w+=b.alpha*b.p+b.omega*b.s
        @. b.r=b.s-b.omega*b.t
    end
    b.rho=rho
    b.steps+=1
    if sum(abs,b.r)<=threshold
        shift!(b.r,R,b.w,b.lambda)
        @. b.r=1-b.r
        b.done=sum(abs,b.r)<=threshold
    end
end
function collect_mode!(W,col,b)
    @views W[:,col].=real.(b.w)
    if !isreal(b.lambda)
        @views W[:,col+1].=imag.(b.w)
    end
end
function one_mode!(j,cols,blocks,W,network,threshold)
    b=blocks[j]
    stepmode!(b,network,threshold)
    collect_mode!(W,cols[j],b)
    nothing
end
function parallel_modes!(cols,blocks,W,network,threshold)
    last=length(blocks)
    if last==1 || Threads.nthreads()==1
        for j in eachindex(blocks)
            one_mode!(j,cols,blocks,W,network,threshold)
        end
    else
        @sync begin
            for j=1:last-1
                Threads.@spawn one_mode!(j,cols,blocks,W,network,threshold)
            end
            one_mode!(last,cols,blocks,W,network,threshold)
        end
    end
end
function spectral(A,C,opinions,raw=nothing)
    sys=ScaledSystem(A,C,1)
    n,k=sys.n,sys.k
    F=eigen(C)
    basis_cond=cond(F.vectors)
    @assert basis_cond<1e6
    K=F.vectors[1,:] .* inv(F.vectors)
    threshold=n*ETA/sum(abs,K)
    blocks=Union{Recurrence{Float64},Recurrence{ComplexF64}}[]
    coeff=zeros(k,k)
    cols=Int[]
    c=1
    for (r,lambda) in enumerate(F.values)
        imag(lambda)<0 && continue
        push!(cols,c)
        if isreal(lambda)
            push!(blocks,Recurrence(n,real(lambda)))
            coeff[c,:].=real.(K[r,:])
            c+=1
        else
            push!(blocks,Recurrence(n,lambda))
            coeff[c,:].=2 .* real.(K[r,:])
            coeff[c+1,:].=-2 .* imag.(K[r,:])
            c+=2
        end
    end
    @assert c==k+1
    verifier=isnothing(raw) ? Table1ResidualVerifier(A) : SweepResidualVerifier(A,C,raw)
    exact_opinions=opinion_units(opinions)
    Y=zeros(n,k)
    W=zeros(n,k)
    for it=1:MAXITER
        parallel_modes!(cols,blocks,W,sys.network,threshold)
        mul!(Y,W,coeff)
        check=isnothing(raw) ? table1_original_residual!(verifier,vec(Y)) : sweep_original_residual!(verifier,vec(Y))
        @assert isfinite(check.bound)
        weights=view(check.X,:,2)
        if check.bound<=ETA || maximum(abs,weights)>check.unnormalized_bound
            a=budget_prefix(weights,exact_opinions)
            cert=a.cutoff>0 && a.margin>check.unnormalized_bound
            if cert || check.bound<=ETA
                return (;status=cert ? :certified_optimal : :tolerance_met, it, check, a, basis_cond,
                    steps=[b.steps for b in blocks])
            end
        end
        if all(b->b.done,blocks)
            error("Original-system check failed after all modes stopped")
        end
    end
    error("Iteration limit")
end

function fixed_spectral(A,method,eps;p=1)
    C=topic_matrix()
    sys=ScaledSystem(A,C,p)
    n=sys.n
    F=eigen(C)
    K=F.vectors[p,:] .* inv(F.vectors)
    tol=n*eps/sum(abs,K)
    W=zeros(n,2)
    it=Int[]
    for (r,lambda) in enumerate(F.values)
        S=ScaledSystem(sys.network,fill(lambda,1,1),sys.inverse_denominator,ones(n),zeros(n,1),n,1,0)
        res=solve_method(method,S,prepare_method(method,S),tol)
        @assert res.status==:converged (method,r,res.status,res.iterations)
        W[:,r]=res.y
        push!(it,res.iterations)
    end
    y=vec(W*K)
    err=true_residual!(similar(y),sys,y)/n
    @assert err <= eps (method,err)
    return (;weights=weight_slice(sys,y,2),err,it)
end
