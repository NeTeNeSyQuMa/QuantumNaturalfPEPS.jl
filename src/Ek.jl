# rows (dim = 1) or columns (dim = 2) of the smallest rectangle around the changed sites
patch_range(flip_term, dim) = UnitRange(extrema(site[dim] for (site, _) in flip_term)...)

# log-amplitude of the sample S′, which differs from the sample of the environments only at the sites rows × columns.
# envs_r and envs_l are the environments of all strips with length(rows) rows (get_strip_envs), `arrays` the network of the sample (get_arrays).
function get_logψ_patch(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, S′::Matrix{Int64}, rows, columns, envs_r, envs_l, arrays)
    (; sites, above, below) = arrays
    env = last(columns) == size(peps, 2) ? ones(eltype(peps), 1, 1) : envs_r[first(rows), last(columns)]
    for j in reverse(columns)
        env = contract_column(env, above[first(rows)][j], mirror.(at_spin.(sites[rows, j], S′[rows, j])), below[last(rows)][j])
    end
    ψ = first(columns) == 1 ? only(env) : sum(env .* envs_l[first(rows), first(columns)-1])
    if real(ψ) < 0
        ψ = complex(ψ) # for the logarithm
    end
    f_top = first(rows) == 1 ? 0 : env_top[first(rows)-1].f
    f_down = last(rows) == size(peps, 1) ? 0 : env_down[end-last(rows)+1].f
    return log(ψ) + f_top + f_down
end

# log-amplitudes of the sample with the changes of every term, entries that `logψ_flipped` already has are kept
function get_logψ_flipped(peps::AbstractPEPS, Ek_terms, env_top::Vector{Environment}, env_down::Vector{Environment},
                          sample::Matrix{Int64}, logψ::Number;
                          trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1])),
                          h_envs_r=nothing, h_envs_l=nothing, fourb_envs_r=nothing, fourb_envs_l=nothing, logψ_flipped=nothing,
                          trial_amplitudes=nothing, timer=TimerOutput(), arrays=get_arrays(peps, env_top, env_down))

    if logψ_flipped === nothing
        logψ_flipped = Dict{Any, Number}()
    end
    # amplitudes of the trial state for the flipped samples (low-rank updates from `sample` for a Gaussian state)
    if trial_amplitudes === nothing
        trial_amplitudes = trial_amplitude_cache(trial_state, sample)
    end

    # environments for each number of rows, computed when the first term needs them
    envs = Dict{Int, Any}()
    if h_envs_r !== nothing && h_envs_l !== nothing
        envs[1] = (h_envs_r, h_envs_l)
    end
    if fourb_envs_r !== nothing && fourb_envs_l !== nothing
        envs[2] = (fourb_envs_r, fourb_envs_l)
    end

    max_rows = 3 # the cost of a strip grows exponentially with its rows
    if any(length(patch_range(flip_term, 1)) > max_rows for flip_term in keys(Ek_terms) if flip_term != ())
        @warn(
            "Some off-diagonal interactions do not fit inside the supported " *
            "local PEPS patches (up to three rows); using exact full-PEPS " *
            "contractions. This includes periodic seam-crossing terms in an " *
            "open rectangular PEPS representation.",
        )
    end

    for flip_term in keys(Ek_terms)
        if flip_term == ()
            logψ_flipped[()] = logψ
        elseif !haskey(logψ_flipped, flip_term)
            S′ = QuantumNaturalGradient.apply_flip_site(sample, flip_term)
            rows, columns = patch_range(flip_term, 1), patch_range(flip_term, 2)
            if length(rows) > max_rows
                logψ_peps = logψ_exact(peps, S′)
            else
                envs_r, envs_l = get!(envs, length(rows)) do
                    @timeit timer "strip_envs" get_strip_envs(peps, env_top, env_down, sample, length(rows); arrays)
                end
                logψ_peps = @timeit timer "flipped_peps" get_logψ_patch(peps, env_top, env_down, S′, rows, columns, envs_r, envs_l, arrays)
            end
            logψ_flipped[flip_term] = logψ_peps + log(get_amplitude(trial_amplitudes, vec(S′)))
        end
    end

    return logψ_flipped
end

function get_Ek(peps::AbstractPEPS, ham::OpSum, sample; kwargs...)
    hilbert = siteinds(peps)
    ham_op = TensorOperatorSum(ham, hilbert)
    return get_Ek(peps, ham_op, sample; kwargs...)
end

function get_Ek(peps::AbstractPEPS, ham_op::TensorOperatorSum, sample; env_top=Array{Environment}(undef, size(sample,1)-1), kwargs...)
    # get the environment tensors
    logψ, env_top, env_down = get_logψ_and_envs(peps, sample, env_top) # compute the environments of the peps according to that sample
    return get_Ek(peps, ham_op, env_top, env_down, sample, logψ; kwargs...)
end


function get_Ek(peps::AbstractPEPS, ham_op::TensorOperatorSum, env_top::Vector{Environment}, env_down::Vector{Environment}, sample::Matrix{Int64}, logψ::Number; trial_state=IdentityState(dim(siteinds(peps)[1])), h_envs_r=nothing, h_envs_l=nothing, fourb_envs_r=nothing, fourb_envs_l=nothing, logψ_flipped=nothing, Ek_terms=nothing, kwargs...)
    if Ek_terms === nothing
        Ek_terms = QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, sample; get_flip_sites=true)
    end
    logψ_flipped = get_logψ_flipped(peps, Ek_terms, env_top, env_down, sample, logψ; trial_state, h_envs_r, h_envs_l, fourb_envs_r, fourb_envs_l, logψ_flipped, kwargs...)
    
    Ek = 0
    for flip_term in keys(Ek_terms)
        if flip_term == ()
            Ek += Ek_terms[flip_term]
        else
            Ek += Ek_terms[flip_term] * exp(logψ_flipped[flip_term] - logψ)
        end
    end

    return convert_if_real(Ek)
end

#= 
    Trial state variants
=#

function get_Ek_Slater(GS::GaussianState, H_BdG_exact::Hermitian, S::Matrix{Int64}; 
    timer=TimerOutput(), 
    parity_sector::Int = 0,
    SlaterConnections::Union{Nothing,Dict{Tuple{Int, Int}, SlaterConnection}}=nothing)

    Ek = zero(ComplexF64)
    j_prime = collect(vec(S))

    SlaterConnections = isnothing(SlaterConnections) ? get_Slater_Ek_terms(H_BdG_exact) : SlaterConnections

    amp_cache = trial_amplitude_cache(GS, j_prime) # relative to the sample, so that every amplitude below is one 2×2 Pfaffian
    S_jprime = get_amplitude(amp_cache, j_prime)

    # Only configurations differing by at most two occupations can contribute
    # for quadratic BdG Hamiltonians.

    # diagonal contribution j = j_prime
    for a in eachindex(j_prime)
        if j_prime[a] == 1 && haskey(SlaterConnections, (a, a))
            Ek += SlaterConnections[(a, a)].t
        end
    end

    # off-diagonal contributions for nonzero connectivity only
    # only loop over i<j pairs to avoid double counting and also note that we can use: t_ij = t_ji* and Δ_ij = -Δ_ji
    j = copy(j_prime)
    @timeit timer "off-diagonal H_BdG_exact elements" for (a, b) in keys(SlaterConnections)
        a==b && continue # skip diagonal terms, already included above

        ja = j_prime[a] 
        jb = j_prime[b]
        particles_between_ab = sum(@view j_prime[(a+1):(b-1)])
        fsign = isodd(particles_between_ab) ? -1 : 1

        coeff = zero(ComplexF64)
        if ja == 0 && jb == 1 # hopping from b to a such that we have nonzero overlap: <j'| t_ab c_a^† c_b |j> = sign * t_ab * S_j
            coeff = conj(SlaterConnections[(a, b)].t)
        elseif ja == 1 && jb == 0 # hopping from a to b such that we have nonzero overlap: <j'| t_ba c_b^† c_a |j> = sign * t_ba * S_j
            coeff = SlaterConnections[(a, b)].t
        elseif ja == 0 && jb == 0 # pairing of a and b such that we have nonzero overlap: <j'| Δ_ab c_a c_b |j> = sign * Δ_ab * S_j
            coeff = conj(SlaterConnections[(a, b)].Δ)
        else # pairing of a and b such that we have nonzero overlap: <j'| Δ_ab* c†_a c†_b |j> = sign * conj(Δ_ab) * S_j
            coeff = SlaterConnections[(a, b)].Δ
        end

        h_elem = fsign * coeff
        iszero(h_elem) && continue

        # create allowed configuration j by flipping the occupations at a and b compared to j_prime
        j[a] = 1 - ja
        j[b] = 1 - jb
        S_j = get_amplitude(amp_cache, j)

        Ek += h_elem * exp(log(S_j) - log(S_jprime))

        # restore j to j_prime for the next iteration
        j[a] = ja
        j[b] = jb
    end

    return convert_if_real(Ek)
end
