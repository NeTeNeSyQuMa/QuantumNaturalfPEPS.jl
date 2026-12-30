# the entries of the environments are all normalized by the absolute value of the biggest entrie of the first ITensor
# to get the true environtment: contract with the MPS and afterwards multiply by exp(f)
mutable struct Environment
    env::MPS
    f::Real
    function Environment(env::MPS, f::Real; normalize=true)
        env = new(env, f)
        if normalize
            normalize!(env)
        end
        return env
    end
    Environment(env; kwargs...) = Environment(env, 0.; kwargs...)
end
convert_eltype(::Type{S}, t::ITensor) where S = itensor(S.(t.tensor))
Environment(::Type{S}, env::Environment) where S = Environment(convert_eltype.(S, env.env), real(S)(env.f); normalize=false)


Base.getindex(env::Environment, i::Int) = env.env[i]
Base.reverse(env::Environment) = ReverseEnvironment(env)
ITensorMPS.maxlinkdim(env::Environment) = maxlinkdim(env.env)
ITensorMPS.maxlinkdim(envs::Vector{Environment}) = maximum(maxlinkdim.(envs))

struct ReverseEnvironment
    env::Environment
end
Base.getindex(env::ReverseEnvironment, i::Int) = reverse(env).env[end-i+1]
Base.getproperty(x::ReverseEnvironment, y::Symbol) = getproperty(reverse(x), y)
Base.reverse(env::ReverseEnvironment) = getfield(env, :env)

function normalize!(env::Environment)
    #If it is orthogonal, normalizing the MPS is cheap
    if env.env.llim == 0 && env.env.rlim == 2
        norm_ = norm(env.env[1])
        env.env[1] ./= norm_
        env.f += log(norm_)
    else
        for env_i in env.env
            norm_ = max_norm(env_i)
            env_i ./= norm_
            env.f += log(norm_)
        end
        env.env.llim = 0
        env.env.rlim = length(env.env) + 1
    end
    return env
end

# Computes the environments and log(<ψ|S>)
function get_logψ_and_envs(peps::AbstractPEPS, S::Array{Int64,2}, env_top=Array{Environment}(undef, size(S,1)-1);
                           alg="densitymatrix", overwrite=nothing, kwargs...)
    
    Lx = size(peps, 1)
    if overwrite === nothing
        # if env_top is given and the bond dimension is sufficient, we do not need to calculate it again
        overwrite = !(isassigned(env_top, Lx-1) && maxlinkdim(env_top[Lx-1].env) >= peps.contract_dim)   
    end
    first_row = overwrite === false ? Lx : Int(overwrite) # `overwrite` can be a row: env_top is right above it
    
    env_down = Array{Environment}(undef, size(peps, 1) - 1)

    peps_projected = get_projected(peps, S)
    
    if first_row <= 1
        env_top[1] = generate_env_row(peps_projected[1, :], peps.contract_dim; alg, cutoff=peps.contract_cutoff)
    end
    env_down[1] = generate_env_row(peps_projected[Lx, :], peps.contract_dim; alg, cutoff=peps.contract_cutoff)
    
    # for every row we calculate the environments once from the top down and once from the bottom up
    for i in 2:Lx-1
        i_prime = Lx+1-i 
        if first_row <= i
            env_top[i] = generate_env_row(peps_projected[i, :], peps.contract_dim; env_row_above=env_top[i-1], alg, cutoff=peps.contract_cutoff)
        end
        env_down[i] = generate_env_row(peps_projected[i_prime, :], peps.contract_dim; env_row_above=env_down[i-1], alg, cutoff=peps.contract_cutoff)
    end

    # Check if maximal bond dimension is reached
    max_bond = max(maxlinkdim(env_top), maxlinkdim(env_down))
    if max_bond == peps.contract_dim && peps.show_warning
        @warn "horizontal environments at maximal bond dimension $max_bond"
    end
    
    # once we calculated all environments we calculate <ψ|S> using the environments
    return get_logψ(env_top, env_down; kwargs...), env_top, env_down, max_bond
end

# calculates the environments for a given row and contracts that with env_row_above
function generate_env_row(peps_projected, contract_dim; env_row_above=nothing, alg="densitymatrix", cutoff=1e-13)
    norm_shift = 0
    if env_row_above === nothing
        peps_projected = MPS(copy.(peps_projected)) # the environment is normalized in place, the projected tensors stay as they are
    else
        peps_projected = contract_row(MPO(peps_projected), env_row_above.env; maxdim=contract_dim, alg, cutoff)
        norm_shift = env_row_above.f
    end

    return Environment(peps_projected, norm_shift; normalize=true)
end

function get_logψ(env_top::Vector{Environment}, env_down::Vector{Environment}; pos=max(length(env_top)÷2, 1)) # max: on a two-row lattice length(env_top)÷2 would be 0
    #ψS = contract(env_top[pos].env.*env_down[end-pos+1].env)[1]
    #logψS = log(Complex(ψS))
    # the dot renames the link indices of its first MPS in place, and several threads may share env_top: copy it
    logψS = _log_or_not_dot(copy(env_top[pos].env), env_down[end-pos+1].env, true; dag=false)
    return logψS + env_top[pos].f + env_down[end-pos+1].f
end

function logψ_exact_D1(peps::AbstractPEPS, sample)
    peps.bond_dim == 1 || throw(ArgumentError(
        "logψ_exact_D1 requires bond dimension one",
    ))
    size(sample) == size(peps) || throw(DimensionMismatch(
        "sample size $(size(sample)) does not match PEPS size $(size(peps))",
    ))

    # Every virtual index has dimension one, so the projected PEPS contraction
    # is just a product of one selected tensor entry per site. Accumulating the
    # logarithms avoids both the high-order intermediates created by the generic
    # exact contraction and underflow on large lattices.
    log_amplitude = 0.0 + 0.0im
    for column in 1:size(peps, 2), row in 1:size(peps, 1)
        tensor = peps[row, column]
        physical_index = siteind(peps, row, column)
        coordinates = map(inds(tensor)) do index
            index => (index == physical_index ? sample[row, column] + 1 : 1)
        end
        local_amplitude = tensor[coordinates...]
        iszero(local_amplitude) && return ComplexF64(-Inf, 0.0)
        log_amplitude += log(complex(local_amplitude))
    end
    return log_amplitude
end

function logψ_exact(peps, sample)
    peps.bond_dim == 1 && return logψ_exact_D1(peps, sample)
    proj = get_projected(peps, sample)
    con = contract_peps_exact(proj)
    return log(Complex(con))
end

# From here on the tensors are plain arrays with a fixed order of the legs. A leg over the edge of the lattice has the size 1.

# The network around a configuration: sites[i, j] is a tensor of the PEPS with the legs (up, left, right, down, spin),
# above[i][j] and below[i][j] are tensors of the boundaries above and below row i with the legs (left bond, leg to the PEPS, right bond),
# legs[i, j] are the indices of the tensor (i, j): one list for each of up, left, right, down.
# The functions below make them again if they do not get them as `arrays`.
function get_arrays(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment})
    Lx, Ly = size(peps)
    # both sites of a bond must have its indices in the same order: always the one of the site that is above or left
    bond(a, b) = checkbounds(Bool, peps.tensors, b...) ? commoninds(peps[min(a, b)...], peps[max(a, b)...]) : Index{Int}[]
    legs = [[bond((i, j), next) for next in ((i-1, j), (i, j-1), (i, j+1), (i+1, j))] for i in 1:Lx, j in 1:Ly]
    sites = [as_array(peps[i, j], legs[i, j]..., [siteind(peps, i, j)]) for i in 1:Lx, j in 1:Ly]
    boundary((; env), open_legs) = [as_array(env[j], row_bonds(env, j-1), open_legs[j], row_bonds(env, j)) for j in 1:Ly]
    edge = fill(ones(eltype(peps), 1, 1, 1), Ly)
    above = [i == 1 ? edge : boundary(env_top[i-1], first.(legs[i, :])) for i in 1:Lx]
    below = [i == Lx ? edge : boundary(env_down[Lx-i], last.(legs[i, :])) for i in 1:Lx]
    return (; legs, sites, above, below)
end
at_spin(site, s) = @view site[:, :, :, :, s+1]
# left and right exchanged
mirror(boundary::AbstractArray{<:Number,3}) = permutedims(boundary, (3, 2, 1))
mirror(site::AbstractArray{<:Number,4}) = permutedims(site, (1, 3, 2, 4))

# environments left and right of every site in its row, as matrices [row, column]
get_all_horizontal_envs(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, S::Matrix{Int64}; kwargs...) =
    get_strip_envs(peps, env_top, env_down, S, 1; kwargs...)

# the same for every pair of neighbouring rows, as matrices [upper row, column]
get_all_4b_envs(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, S::Matrix{Int64}; kwargs...) =
    get_strip_envs(peps, env_top, env_down, S, 2; kwargs...)

# Environments of all strips of `nr_rows` neighbouring rows, as matrices [first row, column]:
# envs_r[i, j] contains the columns j+1, ..., Ly and envs_l[i, j] the columns 1, ..., j. Their legs as matrices:
# (bond of the boundary above and the bonds of all rows, bond of the boundary below)
function get_strip_envs(peps::AbstractPEPS, env_top::Vector{Environment}, env_down::Vector{Environment}, S::Matrix{Int64}, nr_rows::Int;
                        arrays=get_arrays(peps, env_top, env_down))
    (; sites, above, below) = arrays
    Ly = size(peps, 2)
    envs_r = Matrix{Matrix{eltype(peps)}}(undef, size(peps, 1)-nr_rows+1, Ly-1)
    envs_l = similar(envs_r)
    for i in axes(envs_r, 1)
        rows = i:i+nr_rows-1
        tensors(j) = at_spin.(sites[rows, j], S[rows, j])
        right = left = ones(eltype(peps), 1, 1)
        for j in 1:Ly-1
            envs_l[i, j] = left = contract_column(left, mirror(above[i][j]), tensors(j), mirror(below[last(rows)][j]))
            envs_r[i, Ly-j] = right = contract_column(right, above[i][Ly-j+1], mirror.(tensors(Ly-j+1)), below[last(rows)][Ly-j+1])
        end
    end
    return envs_r, envs_l
end

# Contracts `env` with one column of a strip: boundary above, the PEPS tensors of the rows, boundary below. "Near" is the side of `env`:
# the boundaries have the legs (far bond, leg to the PEPS, near bond), the tensors (up, near bond, far bond, down).
# `env` comes first: every intermediate tensor then has the open bonds of one side only,
# a column contracted on its own has those of both sides.
function contract_column(env, above, tensors, below)
    far = size(above, 1) # all far bonds so far. They come first in X, then the leg down to the next tensor and its near bond
    X = reshape(above, :, size(above, 3)) * reshape(env, size(above, 3), :)
    for tensor in tensors
        up, near, next, down = size(tensor)
        X = multiply_layers(reshape(X, far, up * near, :), reshape(tensor, up * near, next * down))
        far *= next
    end
    return reshape(X, far, :) * transpose(reshape(below, size(below, 1), :))
end
