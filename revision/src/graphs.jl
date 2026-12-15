const NETWORKS = [
    ("FilmTrust", "librec-filmtrust-trust.txt.gz", 874, 1853, 1853, 265),
    ("AdolescentHealth", "moreno_health.txt.gz", 2539, 12969, 12969, 226),
    ("Gnutella", "p2p-Gnutella08.txt.gz", 6301, 20777, 20777, 3836),
    ("TwitterLists", "ego-twitter.txt.gz", 23370, 33101, 33101, 22432),
    ("Google", "google-modern.txt.gz", 23628, 39242, 39242, 23497),
    ("Epinions", "soc-Epinions1.txt.gz", 75879, 508837, 508837, 15538),
    ("Stanford", "web-Stanford.txt.gz", 281903, 2312497, 2312497, 172),
    ("Twitter", "munmun_twitter_social.txt.gz", 465017, 834797, 834797, 462515),
    ("Pokec", "soc-pokec-relationships.txt.gz", 1632803, 30622564, 30622564, 200110),
    ("cit-Patents", "cit-Patents.txt.gz", 3774768, 16518948, 16518947, 1685423),
]

function exact_dataset(data_dir, label)
    index = findfirst(row -> first(row) == label, NETWORKS)
    _, filename, n, raw_m, m, sinks = NETWORKS[index]
    return (; input=joinpath(data_dir, filename), index, n, raw_m, m, sinks)
end

function read_snap(path, n, m)
    starts = Int[]
    ends = Int[]
    open(`gzip -dc $path`) do io
        for line in eachline(io)
            (isempty(line) || startswith(line, '#') || startswith(line, '%')) && continue
            u, v = parse.(Int, split(line))
            push!(starts, u)
            push!(ends, v)
        end
    end
    ids = sort!(unique(vcat(starts, ends)))
    length(ids) == n && length(starts) == m || error("Unexpected data size for $path")
    index = Dict(id => i for (i, id) in enumerate(ids))
    rows = Int[]
    cols = Int[]
    for (u, v) in zip(starts, ends)
        if u != v
            push!(rows, index[u])
            push!(cols, index[v])
        end
    end
    A = sparse(rows, cols, ones(length(rows)), n, n, max)
    nnz(A) == length(rows) || error("Unexpected repeated edges in $path")
    return A
end

function synthetic_graph(n, d)
    rng = Xoshiro(20261203 + d)
    rows = Int[]
    cols = Int[]
    selected = Set{Int}()
    for i in 1:n
        empty!(selected)
        while length(selected) < d
            j = rand(rng, 1:n)
            if j != i && !(j in selected)
                push!(selected, j)
                push!(rows, i)
                push!(cols, j)
            end
        end
    end
    return sparse(rows, cols, ones(length(rows)), n, n)
end

function loadgraph(label)
    d=exact_dataset(ARGS[1],label)
    A=read_snap(d.input,d.n,d.raw_m)
    @assert nnz(A)==d.m
    return A
end
