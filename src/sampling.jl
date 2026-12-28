function generate_double_layer_env_row(peps_row, sites, maxdim; cutoff=1e-13)
    bra = noprime.(prime.(conj(peps_row)), sites') # TODO: Improve this
    bra = MPO(bra)
    ket = MPO(peps_row)

    E_mpo = contract(bra, ket; maxdim, cutoff)
    E_mps = MPS(E_mpo[:])
    
    return Environment(E_mps; normalize=true)
end

function generate_double_layer_env_row(peps_row, sites, peps_double_env, maxdim; cutoff=1e-13)
    bra = noprime.(prime.(conj(peps_row)), sites') # TODO: Improve this

    E_mpo = MPO(peps_row .* bra)
    E_mps = contract_row(E_mpo, peps_double_env.env; maxdim, cutoff) # This costs (D^2 * maxdim) ^ 3, expensive!

    return Environment(E_mps, peps_double_env.f; normalize=true)
end

function generate_double_layer_envs(peps::AbstractPEPS)
    Lx = size(peps, 1)
    
    maxdim = peps.double_contract_dim
    cutoff = peps.double_contract_cutoff
    sites = siteinds(peps)

    # for every row we calculate the double layer environment
    double_layer_envs = Vector{Environment}(undef, Lx - 1)
    double_layer_envs[end] = generate_double_layer_env_row(peps[Lx, :], sites[Lx, :], maxdim; cutoff)

    for i in Lx-1:-1:2
        double_layer_envs[i-1] = generate_double_layer_env_row(peps[i, :], sites[i, :], double_layer_envs[i], maxdim; cutoff)
    end
    return double_layer_envs
end

# adds the double layer environments to the PEPS
function update_double_layer_envs!(peps::AbstractPEPS)
    peps.double_layer_envs = generate_double_layer_envs(peps) 
end

# The double layer below every row, with the spins of the next row left open: the boundary for a row that is drawn with a message
# of the trial state (see `prepare_sampling!`). It is a vector of the environments, like the double layer without open spins.
# tensors[i, j][t+1]: the rows i+1, ..., Lx at the column j with the spin t at the site (i+1, j). Legs: up (ket), left, right, up (bra).
# The last row alone is not here, see `get_column`.
struct OpenDoubleLayer{T} <: AbstractVector{Environment}
    envs::Vector{Environment}
    tensors::Matrix{NTuple{2,Array{T,4}}}
end
Base.size(layer::OpenDoubleLayer) = size(layer.envs)
Base.getindex(layer::OpenDoubleLayer, i::Int) = layer.envs[i]

# Every row lies on top of the double layer below it. An open spin has two values: the open rows get twice the dimension.
function OpenDoubleLayer(peps::AbstractPEPS, envs::Vector{Environment})
    Lx, Ly = size(peps)
    T = mapreduce(eltype, promote_type, peps.tensors) # the tensors can have different number types
    maxdim, cutoff = 2peps.double_contract_dim, peps.double_contract_cutoff
    tensors = Matrix{NTuple{2,Array{T,4}}}(undef, Lx-2, Ly)
    foreach_thread(Lx-2) do i
        spins = [siteind(peps, i+1, j) for j in 1:Ly]
        open_spins = sim.(spins)
        # the delta gives the ket, the bra and the open leg the same spin
        row = [peps[i+1, j] * delta(T, spins[j], spins[j]', open_spins[j]) * prime(conj(peps[i+1, j])) for j in 1:Ly]
        layer = Environment(contract_row(MPO(row), envs[i+1].env; maxdim, cutoff)).env # normalized
        for j in 1:Ly
            up = commoninds(peps[i, j], peps[i+1, j])
            both = as_array(layer[j], up, row_bonds(layer, j-1), row_bonds(layer, j), prime.(up), [open_spins[j]])
            tensors[i, j] = (both[:, :, :, :, 1], both[:, :, :, :, 2])
        end
    end
    return OpenDoubleLayer(envs, tensors)
end

###########################################
# Sampling
###########################################


# calculates the the ket layer for the smaplings and applies (if available) already sampled rows (from above)
function get_ket(peps, i, env_top=nothing)
    ket = MPO(peps[i, :])
    if i == 1
        return ket
    end
    @assert env_top != nothing "env_top is not defined"
    return contract_row(ket, env_top[i-1].env; maxdim=peps.sample_dim, cutoff=peps.sample_cutoff)
end

# calculates the unsampled contractions along a row (from right to left the sites are contracted along the physical Index)
function calculate_unsampled_Env_row(ket, bra, peps, i, sites)
    Ly = size(peps, 2) 
    E = Vector{ITensor}(undef, Ly-1)
    bra = noprime.(bra, sites')

    if i == size(peps, 1)
        E[end] = bra[end] * ket[end]
        for j in Ly-1:-1:2
            E[j-1] = E[j] * ket[j] * bra[j]
        end
        return E
    end

    E[end] = bra[end] * peps.double_layer_envs[i].env[end] * ket[end]
    for j in Ly-1:-1:2
        E[j-1] = E[j] * ket[j] * peps.double_layer_envs[i].env[j] * bra[j]
    end
    return E
end

# returns the phys_dimxphys_sim matrix ρ_r which is needed to sample from. Also updates sigma (used to store the contraction of already sampled sites from the left edge to the current site)

#= 
LR:

This function computes the local reduced density matrix for a strictly single site (i,j) out of a 2D PEPS. 
It assumes that all spins to the "left" of column j in the current row i have already been sampled, 
and all spins in the rows completely above row i have also been sampled.

E: An array of "right environments". It contains the contraction of all the columns strictly to the right of j (pre-computed bounding boxes).
=#
function get_reduced_ρ(ket_j, bra_j, peps, i, j, E, sigma)
   
    if i != size(peps, 1)
        uncombined_double_layer = peps.double_layer_envs[i].env[j]
        sigma = sigma * ket_j * peps.double_layer_envs[i].env[j] * bra_j
    else
        sigma = sigma * ket_j * bra_j
    end

    if j == size(peps, 2)
        ρ_r = sigma
        return ρ_r, sigma
    end

    ρ_r = sigma * E[j]
    return ρ_r, sigma
end

# The tensors of the column j of a row that is drawn, as a matrix. For the spin s of this row and the t-th value below it, the entry
# [s+1, t] is the ket with the legs (left, down, right) and the double layer below it with the legs of `OpenDoubleLayer`. The double layer
# gets the factor exp(-h σ) of the next row, which takes the field h of this site out of the message again
function get_column(ket, peps, i, j, message, n_below)
    Lx, Ly = size(peps)
    layer = peps.double_layer_envs
    left, right, spin = row_bonds(ket, j-1), row_bonds(ket, j), [siteind(peps, i, j)]
    if i == Lx-1
        # Both spins of a value are fixed and no row is below them: the ket and the last row are one layer, without a truncation. A
        # truncated last row keeps the spins with a large |amplitude|² of the PEPS. Where they have almost no weight in the message,
        # the rest of the sum was wrong or even negative.
        last_row = peps[Lx, :]
        left, right = [left; row_bonds(last_row, j-1)], [right; row_bonds(last_row, j)]
        both = as_array(ket[j] * last_row[j], left, Index{Int}[], right, spin, [siteind(peps, Lx, j)])
        factors = without_field(message.cache.start.field[row_major_site(Lx, j, Ly)])
        return [(both[:, :, :, s, t], fill(factors[t], 1, 1, 1, 1)) for s in axes(both, 4), t in 1:2]
    end
    down, below = Index{Int}[], fill(ones(eltype(ket[j]), 1, 1, 1, 1), n_below) # nothing is below the last row
    if i < Lx
        down = commoninds(peps[i, j], peps[i+1, j])
        below = without_field(message.cache.start.field[row_major_site(i+1, j, Ly)]) .* layer.tensors[i, j]
    end
    kets = as_array(ket[j], left, down, right, spin)
    return [(ket_s, below_t) for ket_s in eachslice(kets; dims=4), below_t in below]
end

# E[:, a]: the contraction of the columns on one side of a row, if the next column has the value a. All open bonds are one leg.
# Adds this next column, `column[a]` are its tensors. After that a product E * weights is the sum over its values a, for every value
# of the column behind it
function add_column(E, column; from_left)
    return stack(enumerate(vec(column))) do (a, (ket, below))
        from_left ? (ket = mirror(ket)) : (below = mirror(below))
        vec(contract_column(view(E, :, a), ket, (below,), conj(ket)))
    end
end

# One row of the PEPS before its spins are drawn. The PEPS is summed over the spins that are not drawn yet, with the weights that the
# trial state gives them (its message). They form a chain of the columns: a column has the values a = 1 + s + k t, with the spin s of
# this row, which has k values, and the spin t of the next row. The spins further below have equal weights. In the last row t is the
# number of up spins up to this column, or a = 1 + s if this number is not fixed.
struct UnsampledRow{K,C,R}
    ket::K # the row with the sampled rows above
    columns::C # columns[j][a]: the tensors of the column j with the value a (see `get_column`)
    right::R # right[j][:, b]: the columns j+1, ..., Ly with the value b of the column j+1, summed over the values of the others
    right_weights::Vector{Vector{Float64}} # the same sum of the weights alone, here with the field of step 4 (see `spin_weights`)
end

function UnsampledRow(ket, peps, i, message)
    Ly = size(peps, 2)
    chain = [column_links(message, j) for j in 1:Ly]
    n_below = length(chain[1].alone) ÷ dim(siteind(peps, i, 1)) # so many values of a column have the same spin in this row
    columns = [get_column(ket, peps, i, j, message, n_below) for j in 1:Ly]
    right = Vector{Matrix{<:Number}}(undef, Ly) # the tensors of a row can have different number types
    right_weights = Vector{Vector{Float64}}(undef, Ly)
    right[Ly], right_weights[Ly] = ones(eltype(ket[1]), 1, 1), [1.0]
    for j in Ly:-1:2
        (; links, peps_links, alone) = chain[j] # links ./ alone: the weights of the values of the column j+1, given the value of the column j
        E = add_column(right[j] * transpose(peps_links ./ alone), columns[j]; from_left=false)
        right[j-1] = E ./ maximum(abs, E) # to avoid numerical issues
        right_weights[j-1] = links ./ alone * right_weights[j]
    end
    return UnsampledRow(ket, columns, right, right_weights)
end

# The sampled columns of a row. `values`: the values that the next column can have. E[:, b]: the contraction of the sampled columns
# for the value values[b] of the next one, the mean over the values a of the last of them with the weights links[a, b]
function sampled_columns(E, links)
    weights = sum(links; dims=1)
    values = findall(>(0), vec(weights))
    E = E * (links[:, values] ./ weights[:, values])
    return (; values, E=E ./ maximum(abs, E)) # to avoid numerical issues
end
sampled_columns(row::UnsampledRow, message) = sampled_columns(ones(eltype(row.ket[1]), 1, 1), column_links(message, 0).links)

# For every value of the spin of column j: the mean of |amplitude|² of the PEPS over the spins that are not drawn yet, up to a common
# factor. The PEPS contains the field of step 4 already: the sum with the PEPS has the weights without it (`peps_links`). The sum of
# the weights alone has them with the field, like the weight of the trial state in `sample_ρr`. The field of the site j itself is in both and cancels. The links to the next column know all spins
# that are drawn so far. Those further to the right know only the rows above, because `row.right` is made once per row.
# Also returned: a function that gives the sampled columns when the spin of column j is drawn
function spin_weights(row::UnsampledRow, message, (; values, E), j)
    (; links, peps_links) = column_links(message, j)
    with_j = add_column(E, row.columns[j][values]; from_left=true)
    of_peps = sum(peps_links[values, :] .* (transpose(with_j) * row.right[j]); dims=2)
    of_message = links[values, :] * row.right_weights[j]
    k = size(row.columns[j], 1)
    with_spin = [findall(a -> mod1(a, k) == s, values) for s in 1:k]
    weights = map(with_spin) do a
        total = sum(of_message[a])
        return total > 0 ? sum(of_peps[a]) / total : zero(eltype(of_peps)) # 0: this spin cannot lead to the fixed number of up spins
    end
    draw(s) = (a = with_spin[s+1]; sampled_columns(with_j[:, a], links[values[a], :]))
    return weights, draw
end

row_major_site(i::Int, j::Int, Ly::Int) = (i - 1) * Ly + j
col_major_site(i::Int, j::Int, Lx::Int) = i + (j - 1) * Lx

# samples from ρ_r and updates pc
function sample_ρr(
    ρ_r,
    S,
    r,
    c;
    trial_state::AbstractTrialState=IdentityState(size(ρ_r, 1)),
    trial_sampling_cache=nothing,
    trial_part=0,
)
    # prepare prob vector for PEPS
    k = size(ρ_r, 1) 
    T = real(eltype(ρ_r))
    p = Vector{T}(undef, k)
    diagonal = [ρ_r[i, i] for i in 1:k]
    diagonal_scale = maximum(abs, diagonal)
    imaginary_tolerance =
        100 * eps(T) * max(diagonal_scale, one(T)) + 1e-6 * diagonal_scale
    for i in 1:k
        z = diagonal[i]
        abs(imag(z)) <= imaginary_tolerance || throw(ArgumentError(
            "ρ_r diagonal is not real: z=$z, tolerance=$imaginary_tolerance",
        ))
        p[i] = abs(real(z))
    end

    # prepare prob vector for trial state
    current_site_key = col_major_site(r, c, size(S,1)) # use column major ordering here
    p_trial = Vector{T}(undef, k)
    if trial_sampling_cache isa GutzwillerSamplingCache
        k == 2 || throw(DimensionMismatch(
            "Gutzwiller-projected spin sampling requires local dimension 2, got $k",
        ))
        next_site(trial_sampling_cache) == current_site_key || throw(ArgumentError(
            "the proposal of the Gutzwiller projected state expects site " *
            "$(next_site(trial_sampling_cache)), got $current_site_key",
        ))
        p_trial .= projected_conditional_probabilities(trial_sampling_cache)
    elseif trial_sampling_cache isa GaussianSamplingCache
        k == 2 || throw(DimensionMismatch(
            "Gaussian occupation sampling requires local dimension 2, got $k",
        ))
        next_site(trial_sampling_cache) == current_site_key || throw(ArgumentError(
            "Gaussian Schur cache expects site $(next_site(trial_sampling_cache)), got $current_site_key",
        ))
        # conditional instead of joint probabilities: the same weights up to the common factor P(s_<)
        p_trial .= gaussian_conditional_probabilities(trial_sampling_cache)
    else
        occ_dict = Dict{Int, Int}()
        for i in 1:size(S, 1), j in 1:size(S, 2)
            if i < r || (i == r && j < c)
                occ_dict[col_major_site(i, j, size(S, 1))] = S[i, j]
            end
        end
        for i in 1:k
            occ_dict[current_site_key] = i-1
            p_trial[i] = get_prob(trial_state, occ_dict) # P(spins drawn so far and this one). `sample_p` normalizes, which gives the conditional probability. Used for IdentityState (always 1) and for trial states without a fast sampling method, e.g. several flavours per site
        end
    end
    
    p_final = p .* p_trial
    if trial_part > 0
        # With a message, a small part of the probability is that of the trial state alone (see `get_sample_with_message`). Not for a spin that the PEPS
        # excludes: the amplitude would be zero, and the contractions that follow are not defined
        alone = p_trial .* (p .> max(PROBABILITY_FLOOR, 100eps(T)) * maximum(p))
        sum(alone) > 0 && (p_final .= (1 - trial_part) .* p_final ./ sum(p_final) .+ trial_part .* alone ./ sum(alone))
        # A dead end: the spins drawn so far cannot be completed to a configuration with an amplitude. If Sz is not conserved, the
        # sweep can notice this only at the last site, because its weights do not know the fixed number of up spins in advance
        iszero(p_final) && return nothing
    end

    i = sample_p(p_final, normalize=true)
    if trial_sampling_cache isa GutzwillerSamplingCache
        condition_projected_gaussian!(trial_sampling_cache, i - 1)
    elseif trial_sampling_cache isa GaussianSamplingCache
        condition_gaussian!(trial_sampling_cache, i - 1)
    end
    return i-1, p_final[i]
end

_direct_sampling_cache(::AbstractTrialState, _) = nothing
# one mode per PEPS site; parton states with several flavours per site keep the get_prob path
_direct_sampling_cache(state::GaussianState, order) =
    state.n_flavours == 1 && length(order) == state.N ? GaussianSchurSamplingCache(state; order) : nothing
_direct_sampling_cache(state::GaussianSuperposition, order) =
    all(GS -> GS.n_flavours == 1 && length(order) == GS.N, state.states) ? GaussianSuperpositionSamplingCache(state; order) : nothing
_direct_sampling_cache(state::FrozenTrialState, order) =
    _direct_sampling_cache(state.state, order)

function sample_p(probs::Vector{T}; normalize=true) where T<:Real
    if normalize
        probs ./= sum(probs)
    end
    r = rand()
    psum = 0
    for (i, p) in enumerate(probs)
        psum += p
        if psum > r
            return i
        end
    end
    error("probs is not normalized sum(probs)=$(sum(probs))")
end

# the order in which get_sample draws the sites, as their column-major numbers
_sampling_order(peps::AbstractPEPS) = [col_major_site(i, j, size(peps, 1)) for i in 1:size(peps, 1) for j in 1:size(peps, 2)]

# largest field that `peps_field` returns for a site, and largest lean of a tensor in `peps_lean`. With the message and a fixed number of
# up spins `prepare_sampling!` shifts the field of all sites by the same number, so the field in the proposal can be larger
const LARGEST_PEPS_FIELD = 5.0

"""
    peps_field(peps)

The field of the PEPS alone on every site, in the order in which `get_sample` draws the sites: `h = log(m / (1 - m)) / 2`
with the probability `m` of spin up on the site in the PEPS, with all other sites traced out. A trial state that is
sampled together with the PEPS can put this field into its proposal (step 4, see `GutzwillerSamplingCache`).

The probabilities need the double-layer environments of the PEPS from below and from above. The ones from below are
those of `peps`. The ones from above are those from below of the PEPS with its rows reversed, contracted here with the
same dimension.

The field is limited to `±$(LARGEST_PEPS_FIELD)`: a PEPS that fixes the spin of a site (a product state) would give
an infinite field, and the truncated contraction can return a probability slightly outside of 0 to 1. Where the
probability is not finite (the traced norm of the PEPS is zero or not finite), the field is `0`.
"""
function peps_field(peps::AbstractPEPS)
    below = peps.double_layer_envs
    above = generate_double_layer_envs(PEPS(peps.tensors[end:-1:1, :], peps.bond_dim; peps.double_contract_dim, peps.double_contract_cutoff))
    Lx, Ly = size(peps)
    sites = siteinds(peps)
    h = zeros(Lx * Ly)
    foreach_thread(Lx) do i
        bra = [prime(conj(peps[i, j])) for j in 1:Ly]
        traced(j) = noprime(bra[j], sites[i, j]')
        # Applies the tensors of column j to a vector, one after the other. Contracted with each other first, they would be
        # a matrix with as many rows and as many columns as the vector has entries.
        function apply_column(vector, j, bra_j)
            i < Lx && (vector *= below[i].env[j])
            vector *= peps[i, j]
            i > 1 && (vector *= above[Lx-i+1].env[j])
            return vector * bra_j
        end
        left = [ITensor(1.0)]
        for j in 1:Ly-1
            push!(left, apply_column(left[j], j, traced(j)))
        end
        right = [ITensor(1.0)]
        for j in Ly:-1:2
            pushfirst!(right, apply_column(right[1], j, traced(j)))
        end
        for j in 1:Ly
            s = sites[i, j]
            ρ = apply_column(left[j], j, bra[j] * right[j]) # the density matrix of the site, not normalized
            m = real(ρ[s=>1, s'=>1] / sum(ρ[s=>k, s'=>k] for k in 1:dim(s)))
            # no finite probability (the traced norm of the PEPS is zero or not finite): no preference, the field stays 0
            isfinite(m) || continue
            h[row_major_site(i, j, Ly)] = clamp(log(max(m, 0.0) / max(1 - m, 0.0)) / 2, -LARGEST_PEPS_FIELD, LARGEST_PEPS_FIELD)
        end
    end
    return h
end

# How far the tensors of the PEPS lean to spin up: a factor exp(λ σ / 2) on every site adds λ
function peps_lean(peps::AbstractPEPS)
    lean(i, j) = log(norm(get_projected(peps, 0, i, j)) / norm(get_projected(peps, 1, i, j)))
    return mean(clamp(lean(i, j), -LARGEST_PEPS_FIELD, LARGEST_PEPS_FIELD) for i in 1:size(peps, 1), j in 1:size(peps, 2))
end

"""
    prepare_sampling!(trial_state, peps; field=trial_state.peps_field, message=trial_state.peps_message)

Prepares the trial state for drawing samples together with `peps`, once after the parameters of the two have
changed. A [`GutzwillerProjectedState`](@ref) builds the start data of its sweeps here: with the field of the PEPS in
them (`field=true`), without a field (`field=false`), or with a given field. A given field has one value per site, in
the order in which `get_sample` draws the sites, as [`peps_field`](@ref) returns it. With `message=true` the double
layer of `peps` is replaced by one with open spins (`OpenDoubleLayer`), which the message of the state needs, and the
mean of the field is replaced by the lean of the PEPS (`peps_lean`) if the number of up spins is fixed. With
`message=false` the open spins of an earlier call are taken out again. A `peps` without a double layer gets one here,
with a warning. A later `update_double_layer_envs!` discards the open spins, so it has to come before this call. Other
trial states need no preparation.

Call it again after every change of the parameters or of the settings, before another state is drawn with the same
`peps`, and before the state is drawn with another PEPS. Without this call the state draws without the field:
`get_sample` then builds the start data when it first needs them. As long as `peps` has open spins, every
`GutzwillerProjectedState` draws with the message.
"""
prepare_sampling!(::AbstractTrialState, peps; kwargs...) = nothing
prepare_sampling!(state::FrozenTrialState, peps; kwargs...) = prepare_sampling!(state.state, peps; kwargs...)
function prepare_sampling!(state::GutzwillerProjectedState, peps::AbstractPEPS; field::Union{Bool,AbstractVector{<:Real}}=state.peps_field, message::Bool=state.peps_message)
    h = field === true ? peps_field(peps) : field === false ? nothing : field
    # With a fixed number of up spins a factor exp(λ σ / 2) on every site of the PEPS changes nothing in the state. The message knows this
    # number only in the last row, so it needs this λ in place of the mean of the field
    message && !isnothing(h) && _up_spins(state.parent, state.Nup) != UP_SPINS_NOT_FIXED && (h = h .- mean(h) .+ peps_lean(peps))
    set_sweep_start!(state, _sampling_order(peps), h)
    envs = copy(peps.double_layer_envs) # a plain vector, also if the open spins of an earlier call are there
    peps.double_layer_envs = message ? OpenDoubleLayer(peps, envs) : envs
    return nothing
end

# The contractions of a row in `get_sample` depend only on the spins of the rows above, which many samples share on small lattices
# and in the first rows. The moves of `resample=true` depend only on all spins. `SharedRows` keeps both for all samples of one call
# of a driver, that is for one set of parameters. An entry is kept when its spins are drawn for the second time, so there are never
# more of one kind and row than half the samples.
struct SharedRows
    contractions::Dict{Tuple{Symbol,Matrix{Int}},Any}
    lock::ReentrantLock
end
SharedRows() = SharedRows(Dict{Tuple{Symbol,Matrix{Int}},Any}(), ReentrantLock())

share_row(contract, ::Nothing, key) = contract()
function share_row(contract, shared_rows::SharedRows, key)
    (; contractions) = shared_rows
    drawn_before, contraction = lock(() -> (haskey(contractions, key), get!(contractions, key, nothing)), shared_rows.lock)
    contraction === nothing || return contraction
    contraction = contract() # without the lock: two threads may compute the same, which costs time but changes nothing
    drawn_before && lock(() -> contractions[key] = contraction, shared_rows.lock)
    return contraction
end

# generates a sample of a given peps along with pc and the top environments
#= 
    The sample has column-major ordering: S = [s1 s3; s2 s4] 
    vec(S) = [s1, s2, s3, s4] where s1 is the occupation of site (1,1), s2 of site (2,1), s3 of site (1,2) and s4 of site (2,2)
=#
function get_sample(peps::AbstractPEPS; mode::Symbol=:full, alg="densitymatrix", timer=TimerOutput(), trial_state::AbstractTrialState=IdentityState(dim(siteinds(peps)[1,1])), shared_rows=nothing)
    S = Array{Int64}(undef, size(peps)) # uses row major ordering
    
    env_top = Array{Environment}(undef, size(peps, 1)-1)
    sites = siteinds(peps)
    ρ_r = ITensor()
    trial_sampling_cache = _direct_sampling_cache(trial_state, _sampling_order(peps))
    if trial_sampling_cache isa GutzwillerSamplingCache && peps.double_layer_envs isa OpenDoubleLayer
        # A sweep can end where neither spin has a weight (see `sample_ρr`). It is then drawn again. The expectation values stay the
        # same: the amplitude is zero there, and the probabilities of all other samples grow by one common factor
        for _ in 1:MAX_DEAD_ENDS
            sample = get_sample_with_message(peps, trial_sampling_cache; mode, alg, timer, trial_state, shared_rows)
            sample === nothing || return sample
            trial_sampling_cache = _direct_sampling_cache(trial_state, _sampling_order(peps))
        end
        error("$MAX_DEAD_ENDS sweeps in a row ended at a site where neither spin has a weight")
    end
    
    logpc = 0
    # we loop through every row (This uses row-major ordering)
    for i in 1:size(peps, 1)
        sigma = 1
        ket, bra, E = share_row(shared_rows, (:ket, S[1:i-1, :])) do
            ket = @timeit timer "env_sample" get_ket(peps, i, env_top)
            bra = prime.(conj(ket[:]))

            # we then calculate the unsampled environment (in one row)
            E = @timeit timer "env_row" calculate_unsampled_Env_row(ket, bra, peps, i, sites[i, :])
            return ket, bra, E
        end

        # then we loop through the different sites in one row
        for j in 1:size(peps, 2)
            
            # calculate the phys_dimxphys_dim matrix from which we sample
            ρ_r, sigma = get_reduced_ρ(ket[j], bra[j], peps, i, j, E, sigma)
            
            # sample from ρ_r
            S[i, j], pc = sample_ρr(
                ρ_r,
                S,
                i,
                j;
                trial_state,
                trial_sampling_cache,
            )
            logpc += log(pc)
            
            # after the sampling of the current site, it is fixed and its contraction with the aleady sampled sites is stored in sigma
            site = siteind(peps, i, j)
            sigma = sigma * get_projector(S[i, j], sites[i, j]) * get_projector(S[i, j], sites[i, j]') 
            sigma ./= pc # we divide by pc to avoid numerical issues
        end
        
        if mode === :fast
            # the sampled bra is used to generate the top environments
            ket = ket .* [get_projector(S[i, j], siteind(peps, i, j)) for j in 1:size(peps, 2)]
            if i == 1
                env_top[i] = Environment(MPS(ket.data); normalize=true)
            elseif i != size(peps, 1) 
                env_top[i] = Environment(MPS(ket.data), env_top[i-1].f; normalize=true)
            end

        elseif mode === :full
            if i == 1
                peps_projected_1 = get_projected(peps, S, 1, :)
                @timeit timer "env_top" env_top[1] = share_row(() -> generate_env_row(peps_projected_1, peps.contract_dim; alg, cutoff=peps.contract_cutoff), shared_rows, (:env_top, S[1:1, :]))
            elseif i != size(peps, 1) 
                peps_projected_row = get_projected(peps, S, i, :)
                @timeit timer "env_top" env_top[i] = share_row(() -> generate_env_row(peps_projected_row, peps.contract_dim; env_row_above=env_top[i-1], alg, cutoff=peps.contract_cutoff), shared_rows, (:env_top, S[1:i, :]))
            end  
        end
    end
    
    return S, logpc, env_top
end

# A sweep that hits a dead end is drawn again, at most this many times. This is very rare. It can happen if the number of up
# spins is fixed (`Nup`) but the parton Hamiltonian does not conserve Sz
const MAX_DEAD_ENDS = 100 

# `get_sample` with a message of the trial state (see `prepare_sampling!`). Returns nothing if the sweep ends at a dead end
function get_sample_with_message(peps::AbstractPEPS, trial_sampling_cache; mode, alg, timer, trial_state, shared_rows)
    Lx, Ly = size(peps)
    S = Array{Int64}(undef, Lx, Ly)
    env_top = Array{Environment}(undef, Lx-1)
    # The truncated contraction of a row can by accident give a weight close to zero to a spin that is not rare. Configurations with
    # it would almost never be drawn. On average one spin of a sample is therefore drawn from the trial state alone.
    # Measured: this costs at most 0.005 of the share of effective samples on nine states from 6x6 to 12x12. On 3x3 and 2x4 with random
    # parameters it costs 0.02 in the median and at most 0.11
    trial_part = 1 / length(S)
    logpc = 0
    for i in 1:Lx
        message = GutzwillerMessage(trial_sampling_cache, [[row_major_site(row, j, Ly) for row in i:min(i+1, Lx)] for j in 1:Ly])
        row = share_row(shared_rows, (:ket, S[1:i-1, :])) do # together, because the bonds of the unsampled sites are those of ket
            ket = @timeit timer "env_sample" get_ket(peps, i, env_top)
            return @timeit timer "env_row" UnsampledRow(ket, peps, i, message)
        end
        sampled = sampled_columns(row, message)

        for j in 1:Ly
            weights, draw = spin_weights(row, message, sampled, j)
            # draw the spin with these weights times those of the trial state
            drawn = sample_ρr(
                Diagonal(Complex{real(eltype(peps))}.(weights)), # in the precision of the PEPS, for the check of the imaginary part
                S,
                i,
                j;
                trial_state,
                trial_sampling_cache,
                trial_part,
            )
            drawn === nothing && return nothing
            S[i, j], pc = drawn
            logpc += log(pc)
            sampled = draw(S[i, j])
        end

        i == Lx && continue
        if mode === :fast
            bra = MPS((row.ket .* [get_projector(S[i, j], siteind(peps, i, j)) for j in 1:Ly]).data)
            env_top[i] = Environment(bra, i == 1 ? 0. : env_top[i-1].f; normalize=true)
        elseif mode === :full
            env_top[i] = @timeit timer "env_top" share_row(shared_rows, (:env_top, S[1:i, :])) do
                generate_env_row(get_projected(peps, S, i, :), peps.contract_dim; env_row_above=i == 1 ? nothing : env_top[i-1], alg, cutoff=peps.contract_cutoff)
            end
        end
    end
    return S, logpc, env_top
end

#= 
    Trial state variants
=#


# generates a sample of a Gaussian state along with pc (sites in row-major order, conditional probabilities from GaussianSchurSamplingCache)
function get_sample(GS::GaussianState; timer=TimerOutput())
    L = Int(sqrt(GS.N)) # TODO: this only works for square lattices, we should make this more general

    S = Array{Int64}(undef, L, L)
    cache = GaussianSchurSamplingCache(GS; order=[col_major_site(i, j, L) for i in 1:L for j in 1:L])

    logpc = 0
    # we loop through every row
    for i in 1:L
        # then we loop through the different sites in one row
        for j in 1:L
            # sample from Slater wave function
            p_final = gaussian_conditional_probabilities(cache)
            k = sample_p(p_final, normalize=true)
            condition_gaussian!(cache, k - 1)
            S[i, j] = k - 1
            logpc += log(p_final[k])
        end
    end

    return S, logpc
end
