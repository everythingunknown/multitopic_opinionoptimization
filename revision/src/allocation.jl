function allocate_budget(weights, opinions)
    change = zeros(length(weights))
    balance = BUDGET
    for i in sortperm(abs.(weights); rev=true)
        direction = sign(weights[i])
        (iszero(direction) || balance <= 0) && break
        amount = min(balance, 1 - direction * opinions[i])
        change[i] = direction * amount
        balance -= amount
    end
    return change
end

const OPINION_SCALE = Int64(1) << 52
const BUDGET_UNITS = Int64(BUDGET) * OPINION_SCALE

function opinion_units(opinions)
    return map(opinions) do opinion
        -1 <= opinion <= 1 || throw(ArgumentError("Opinion must lie in [-1, 1]"))
        scaled = ldexp(opinion, 52)
        isinteger(scaled) || error("Nonintegral opinion units")
        Int64(scaled)
    end
end

function budget_prefix(weights, opinions)
    n = length(weights)
    scores = abs.(weights)
    prefix_size = min(n, 2 * Int(BUDGET) + 1)
    while true
        order = partialsortperm(scores, 1:prefix_size; rev=true)
        remaining = BUDGET_UNITS
        ids = Int[]
        amounts = Int64[]
        for (h, i) in enumerate(order)
            iszero(weights[i]) && break
            direction = weights[i] > 0 ? 1 : -1
            capacity = OPINION_SCALE - direction * opinions[i]
            amount = min(remaining, capacity)
            if !iszero(amount)
                push!(ids, i)
                push!(amounts, direction * amount)
                remaining -= amount
            end
            if remaining == 0
                h == prefix_size && h < n && break
                previous_gap = h == 1 ? Inf : prevfloat(scores[order[h - 1]] - scores[i])
                next_gap = h == n ? Inf : prevfloat(scores[i] - scores[order[h + 1]])
                margin = min(scores[i], previous_gap, next_gap)
                return (; ids, amounts, remaining, cutoff=h, margin)
            end
        end
        if prefix_size == n || (remaining > 0 && iszero(scores[last(order)]))
            return (; ids, amounts, remaining, cutoff=0, margin=0.0)
        end
        prefix_size = min(n, 2 * prefix_size)
    end
end
