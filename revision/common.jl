using LinearAlgebra, SparseArrays, Statistics, Random, Printf

BLAS.set_num_threads(1)
include("src/system.jl")
include("src/krylov.jl")
include("src/anderson.jl")
include("src/gauss_seidel.jl")
include("src/sampling.jl")
include("src/walks.jl")
include("src/graphs.jl")
include("src/residual.jl")
include("src/spectral.jl")

const ETA = 1e-10
const REFERENCE_ETA = 1e-13
const MAXITER = 5000

const TOPICS = (2, 4, 6, 8, 10)
const C_SEED = 202612031
const SAMPLE_SEED = 202612032
const WALKS = 20_000_000
const BUDGET = 100.0

include("src/allocation.jl")
include("src/measure.jl")

const ALL_METHODS = [:Jacobi, :GMRES30, :BiCGSTAB, :Anderson3, :Anderson8, :GaussSeidel]
topic_matrix() = [0.6 -0.4; -0.3 0.7]
printrow(io, fields) = println(io, join(fields, '\t'))

function random_topics()
    draws = randn(Xoshiro(C_SEED), maximum(TOPICS), maximum(TOPICS))
    return Dict(k => let C = draws[1:k, 1:k]
        C ./ sum(abs, C; dims=2)
    end for k in TOPICS)
end

function exact_emit(fields...)
    println(join(fields, '\t'))
    flush(stdout)
end

function prepare_method(method, sys)
    method == :GaussSeidel && return prepare_gauss_seidel(sys)
    return nothing
end

function solve_method(method, sys, prepared, stop)
    method == :Jacobi && return jacobi_solve(sys, stop; maxiter=MAXITER)
    method == :GMRES30 && return gmres_solve(sys, stop; restart=30, maxiter=MAXITER)
    method == :BiCGSTAB && return bicgstab_solve(sys, stop; maxiter=MAXITER)
    method == :Anderson3 && return anderson_solve(sys, stop; depth=3, maxiter=MAXITER)
    method == :Anderson8 && return anderson_solve(sys, stop; depth=8, maxiter=MAXITER)
    method == :GaussSeidel && return gauss_seidel_solve(sys, prepared, stop; maxiter=MAXITER)
    error("Unknown method $method")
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
