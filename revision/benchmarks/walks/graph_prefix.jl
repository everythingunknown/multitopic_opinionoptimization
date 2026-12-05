using LinearAlgebra

function shared_prefix(outgoing, absorption, steps::Integer)
    steps >= 0 || throw(ArgumentError("The prefix length must be nonnegative"))
    n = length(absorption)
    states = Matrix{Float64}(undef, n, steps)
    mass = ones(n)
    temporary = similar(mass)
    for column in axes(states, 2)
        copyto!(view(states, :, column), mass)
        @. temporary = absorption * mass
        mul!(mass, outgoing, temporary)
    end
    return (; states, mass, survival=sum(mass)/n, steps)
end

function prefix_weights(absorption, prefix, coefficients)
    n = length(absorption)
    weights = zeros(n)
    if prefix.steps > 0
        mul!(weights, prefix.states, view(coefficients, 1:prefix.steps))
        @. weights = weights * absorption / n
    end
    return weights
end
