#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p results
python3 fetch.py data
networks='FilmTrust AdolescentHealth Gnutella TwitterLists Google Epinions Stanford Twitter Pokec cit-Patents'
julia --startup-file=no -t 10 iterative.jl data default $networks >results/main.tsv
julia --startup-file=no -t 10 sample.jl data $networks >results/sample.tsv
julia --startup-file=no -t 1 compare.jl data Epinions Stanford Twitter Pokec cit-Patents >results/compare.tsv
julia --startup-file=no -t 10 iterative.jl data sweep Stanford Twitter Pokec cit-Patents >results/iterative-certified.tsv
julia --startup-file=no -t 10 scaling.jl data results
julia --startup-file=no -t 10 prefix.jl data Epinions Stanford Twitter Pokec cit-Patents >results/prefix.tsv
julia --startup-file=no -t 10 walk_comparison.jl data results/walks 3 20000000
julia --startup-file=no -t 10 exact.jl data FilmTrust AdolescentHealth Gnutella TwitterLists Google Epinions Stanford Twitter cit-Patents >results/exact.tsv
python3 pokec.py data >results/pokec.tsv
