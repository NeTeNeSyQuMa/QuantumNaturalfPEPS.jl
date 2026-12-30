# Define AbstractPEPS and PEPS
abstract type AbstractPEPS end

# TODO: Remove shift as argument
mutable struct PEPS <: AbstractPEPS
    tensors::Matrix{ITensor}
    double_layer_envs
    bond_dim::Integer
    
    sample_dim::Integer
    sample_cutoff::Real
    contract_dim::Integer
    contract_cutoff::Real
    double_contract_dim::Integer
    double_contract_cutoff::Real
    show_warning::Bool

    mask::Matrix

    function PEPS(tensors::Matrix{ITensor}, bond_dim::Integer; sample_dim=bond_dim, contract_dim=3*bond_dim, double_contract_dim=max(bond_dim, 4),
                                                               sample_cutoff=1e-13, contract_cutoff=1e-13, double_contract_cutoff=1e-13,
                                                               shift=false, show_warning=false, mask=ones(size(tensors)))
        peps = new(tensors, nothing, bond_dim, sample_dim, sample_cutoff, contract_dim, contract_cutoff, double_contract_dim, double_contract_cutoff, show_warning, mask)
        return shift!(peps, shift)
    end
end

function PEPS(::Type{S}, peps::PEPS) where {S<:Number}
    tensors = convert_eltype.(S, peps.tensors)
    if getfield(peps, :double_layer_envs) === nothing
        double_layer_envs = nothing
    else
        double_layer_envs = Environment.(S, peps.double_layer_envs)
    end
    new_peps = PEPS(
        tensors,
        peps.bond_dim;
        sample_dim           = peps.sample_dim,
        sample_cutoff        = peps.sample_cutoff,
        contract_dim         = peps.contract_dim,
        contract_cutoff      = peps.contract_cutoff,
        double_contract_dim  = peps.double_contract_dim,
        double_contract_cutoff = peps.double_contract_cutoff,
        shift                = false,
        show_warning         = peps.show_warning,
        mask                 = peps.mask
    )
    new_peps.double_layer_envs = double_layer_envs
    return new_peps
end

maxbonddim(peps::AbstractPEPS) = peps.bond_dim

Base.size(peps::AbstractPEPS, args...) = size(peps.tensors, args...)
Base.getindex(peps::AbstractPEPS, args...) = getindex(peps.tensors, args...)
Base.setindex!(peps::AbstractPEPS, v, i::Int, j::Int) = (peps.tensors[i, j] = v)
Base.show(io::IO, peps::AbstractPEPS) = print(io, "$(typeof(peps))(L=$(size(peps)), bond_dim=$(peps.bond_dim), sample_dim=$(peps.sample_dim), contract_dim=$(peps.contract_dim), double_contract_dim=$(peps.double_contract_dim))")
Base.eltype(peps::AbstractPEPS) = eltype(peps.tensors[1, 1])

function Base.getproperty(x::AbstractPEPS, y::Symbol)
    if y === :double_layer_envs
        double_layer_envs = getfield(x, :double_layer_envs)
        if double_layer_envs === nothing
            @warn "$(typeof(x)): Double layer environments generated automatically"
            double_layer_envs = generate_double_layer_envs(x)
            setfield!(x, :double_layer_envs, double_layer_envs)
        end
        return double_layer_envs
    elseif y === :tensors
        tensors = getfield(x, :tensors)
        if tensors === nothing # For alternative PEPS implementation
            #@warn "$(typeof(x)): Tensors generated automatically"
            tensors = generate_tensors(x)
            setfield!(x, :tensors, tensors)
        end
        return tensors
    else
        return getfield(x, y)
    end
end

all_params(peps::AbstractPEPS) = peps.tensors[:]
function set_params!(peps::AbstractPEPS, tensors)
    peps.tensors = reshape(tensors, size(peps.tensors))
    peps.double_layer_envs = nothing
end

Base.convert(::Type{Vector}, peps::AbstractPEPS; kwargs...) = vec(peps; kwargs...)
function Base.vec(peps::AbstractPEPS; mask=peps.mask, use_row_major_ordering=false) # Flattens the tensors into a vector (using Column major ordering) NOTE: Why was it even row major before? Everything else is column major...
    type = eltype(peps)
    θ = Vector{type}(undef, length(peps; mask))
    pos = 1

    if use_row_major_ordering
        for i in 1:size(peps, 1), j in 1:size(peps, 2)
            if mask[i,j] != 0
                shift = prod(dim.(inds(peps[i,j])))
                x = @view θ[pos:pos+shift-1]
                permute_reshape_and_copy!(x, peps[i, j], (siteind(peps, i, j), linkinds(peps, i, j)...))
                pos = pos+shift
            end
        end
        return θ
    end

    # Note: Remove in 1 month or so
    # @warn "(Backward compatibility) Using column-major ordering for vec(peps) and write!(peps). This change was implemented on 22.06.2026. If you want to restart a previous simulation with a saved vec(peps) object, you must set set the keyword argument use_row_major_ordering=true." maxlog=1

    for j in 1:size(peps, 2), i in 1:size(peps, 1)
        if mask[i,j] != 0
            shift = prod(dim.(inds(peps[i,j])))
            x = @view θ[pos:pos+shift-1]
            permute_reshape_and_copy!(x, peps[i, j], (siteind(peps, i, j), linkinds(peps, i, j)...))
            pos = pos+shift
        end
    end
    return θ
end

function Base.length(peps::AbstractPEPS; mask=peps.mask)
    x = 0
    for i in 1:size(peps, 1)
        for j in 1:size(peps, 2)
            if mask[i,j]!=0
                x += length(ITensors.tensor(peps.tensors[i,j]))
            end
        end
    end
    return x
end

# column major version of write!
function write!(peps::AbstractPEPS, θ::Vector{T}; reset_double_layer=true, mask=peps.mask, use_row_major_ordering=false) where T# Writes the vector θ into the tensors.
    @assert eltype(peps) == T "The type of the PEPS is $(eltype(peps)) and the type of the vector θ is $T. They must be the same type."
    pos = 1

    if use_row_major_ordering
        for i in 1:size(peps, 1), j in 1:size(peps, 2)
            if mask[i,j] != 0
                shift = prod(dim.(inds(peps[i,j])))
                θi = @view θ[pos:(pos+shift-1)]
                pos += shift

                # If peps is not in the right order define new tensor
                if inds(peps[i,j])[1] != siteind(peps, i, j) || inds(peps[i,j])[2:end] != linkinds(peps, i, j)
                    peps[i, j] = ITensor(θi, (siteind(peps, i, j), linkinds(peps, i, j)...))
                
                else # If in the right order, copy the values
                    peps[i, j][:] = reshape(θi, dim.(inds(peps[i,j])))
                end
                
            end
        end
    else
        # @warn "(Backward compatibility) Using column-major ordering for vec(peps) and write!(peps). This change was implemented on 22.06.2026. If you want to restart a previous simulation with a saved vec(peps) object, you must set set the keyword argument use_row_major_ordering=true." maxlog=1
        for j in 1:size(peps, 2), i in 1:size(peps, 1)
            if mask[i,j] != 0
                shift = prod(dim.(inds(peps[i,j])))
                θi = @view θ[pos:(pos+shift-1)]
                pos += shift

                # If peps is not in the right order define new tensor
                if inds(peps[i,j])[1] != siteind(peps, i, j) || inds(peps[i,j])[2:end] != linkinds(peps, i, j)
                    peps[i, j] = ITensor(θi, (siteind(peps, i, j), linkinds(peps, i, j)...))
                
                else # If in the right order, copy the values
                    peps[i, j][:] = reshape(θi, dim.(inds(peps[i,j])))
                end
                
            end
        end
    end

    if reset_double_layer
        peps.double_layer_envs = nothing
    end
end

ITensors.siteinds(type, Lx, Ly) = [siteind(type; addtags="nx=$i,ny=$j") for i in 1:Lx, j in 1:Ly]

# initializes a PEPS
PEPS(type, Lx::Int64, Ly::Int64; kwargs...) = PEPS(type, siteinds(type, Lx, Ly); kwargs...)
function PEPS(::Type{S}, type, Lx::Int64, Ly::Int64; kwargs...) where {S<:Number}
    hilbert = siteinds(type, Lx, Ly)
    return PEPS(S, hilbert; kwargs...)
end

PEPS(hilbert::Matrix{Index{Int64}}; kwargs...) = PEPS(Float64, hilbert; kwargs...)

"""
    PEPS(S, hilbert::Matrix{Index{Int64}}; bond_dim::Int64=1, tensor_init=random_unitary, kwargs...) where {S<:Number}
    tensor_init: function that initializes the tensors, default=random_unitary other options: randomITensor
"""
function PEPS(::Type{S}, hilbert::Matrix{Index{Int64}}; bond_dim::Int64=1, tensor_init=random_unitary, kwargs...) where {S<:Number}
    tensors = isoPEPS_tensor_init(S, hilbert, bond_dim; tensor_init)
    return PEPS(tensors, bond_dim; kwargs...)
end

"""
    near_uniform_peps([S,] hilbert::Matrix{Index{Int64}}; bond_dim, noise=0.3, α=3.0, kwargs...)

A PEPS close to the uniform product state, as the start of an optimization together with a trial state:
```
    T[s, k₁, …, k₄] = δ(k₁ = … = k₄ = 1) + noise * R[s, k₁, …, k₄]
```
Every tensor is 1 in the first state of all its bonds, for every physical state `s`. This part alone gives every
configuration the same amplitude, so the joint state is exactly the trial state.

`R` are normal random numbers with the decaying spectrum `k^(-α)` on every bond (`multiply_algebraic_spectrum!`),
which keeps the PEPS well contractable (arXiv:2503.12557). The random part is needed: the exactly uniform PEPS cannot
be optimized. Its derivatives in all entangling directions vanish, so it stays a product state.

# Arguments
- `S=Float64`: the element type of the tensors.
- `hilbert`: the site indices.

# Keyword arguments
- `bond_dim`: the bond dimension.
- `noise=0.3`: the size of the random part. Measured for the spinless Hubbard model with bond dimension 2 on the 3×3
  and 3×4 lattices: with 0.03 and 0.1 the first steps of the optimization are unstable (the natural gradient amplifies
  the noise), with 0.3 and 1.0 they are not.
- `α=3.0`: the exponent of the spectrum per bond, which is 1.5 per leg as in arXiv:2503.12557.
- All other keyword arguments are passed to `PEPS`.
"""
function near_uniform_peps(::Type{S}, hilbert::Matrix{Index{Int64}}; bond_dim::Int64, noise::Real=0.3, α::Real=3.0, kwargs...) where {S<:Number}
    normal_tensor(::Type{ElT}, ingoing_inds, outgoing_inds) where {ElT<:Number} =
        ITensor(randn(ElT, dim.(ingoing_inds)..., dim.(outgoing_inds)...), ingoing_inds..., outgoing_inds...)
    peps = PEPS(S, hilbert; bond_dim, tensor_init=normal_tensor, kwargs...)
    multiply_algebraic_spectrum!(peps, α)
    for i in 1:size(peps, 1), j in 1:size(peps, 2)
        site = siteind(peps, i, j)
        links = Tuple(linkinds(peps, i, j))
        tensor = noise .* Array(peps[i, j], site, links...)
        tensor[:, ones(Int, length(links))...] .= 1 # the entries with all bonds in their first state
        peps[i, j] = ITensor(tensor, site, links...)
    end
    return peps
end
near_uniform_peps(hilbert::Matrix{Index{Int64}}; kwargs...) = near_uniform_peps(Float64, hilbert; kwargs...)

# alternative initializer that initializes the peps as an isopeps
#   |
#   v /
# ->[]->
#   |
#   v
function isoPEPS_tensor_init(::Type{S}, hilbert, bond_dim; tensor_init=random_unitary) where {S<:Number}
    Lx, Ly = size(hilbert)

    h_links, v_links = init_Links(hilbert; bond_dim)

    # filling the matrix of tensors with random unitary ITensors wich share the same indices with their neighbours
    tensors = Array{ITensor}(undef, Lx, Ly)
    for i in 1:Lx
        for j in 1:Ly
            outgoing_inds = Vector{Index{Int64}}()
            ingoing_inds = Vector{Index{Int64}}()
            push!(ingoing_inds, hilbert[i, j])


            if j != Ly
                push!(outgoing_inds, h_links[i,j])
            end
            if i != Lx
                push!(outgoing_inds, v_links[i,j])
            end
            if j != 1
                push!(ingoing_inds, h_links[i,j-1])
            end
            if i != 1
                push!(ingoing_inds, v_links[i-1,j])
            end

            tensors[i,j] = tensor_init(S, ingoing_inds, outgoing_inds)
        end
    end
    return tensors
end

function get_links(sites::Matrix{Index{Int64}}, h_links, v_links, i, j; insert_dummy_inds=false, bond_dim=1)
    Lx, Ly = size(sites)
    # Define Indices
    inds = Index{Int64}[]
    dummy = Index{Int64}[]

    push!(inds, sites[i, j])

    if j != Ly
        push!(inds, h_links[i,j])
    elseif insert_dummy_inds
        ind = Index(bond_dim, "dummyedge_h_link, $(i);$(j)")
        push!(inds, ind)
        push!(dummy, ind)
    end
    if i != Lx
        push!(inds, v_links[i,j])
    elseif insert_dummy_inds
        ind = Index(bond_dim, "dummyedge_v_link, $(i);$(j)")
        push!(inds, ind)
        push!(dummy, ind)
    end
    if j != 1
        push!(inds, h_links[i,j-1])
    elseif insert_dummy_inds
        ind = Index(bond_dim, "dummyedge_h_link, $(i);$(j)")
        push!(inds, ind)
        push!(dummy, ind)
    end
    if i != 1
        push!(inds, v_links[i-1,j])
    elseif insert_dummy_inds
        ind = Index(bond_dim, "dummyedge_v_link, $(i);$(j)")
        push!(inds, ind)
        push!(dummy, ind)
    end
    if insert_dummy_inds
        return inds, dummy
    end

    return inds
end


function PEPS_tensor_init(::Type{S}, hilbert, bond_dim; tensor_init=randomITensor) where {S<:Number}
    Lx, Ly = size(hilbert)

    h_links, v_links = init_Links(hilbert; bond_dim)

    # filling the matrix of tensors with random unitary ITensors wich share the same indices with their neighbours
    tensors = Array{ITensor}(undef, Lx, Ly)
    for i in 1:Lx, j in 1:Ly
        inds = get_links(hilbert, h_links, v_links, i, j)
        tensors[i, j] = tensor_init(S, inds)
    end
    return tensors
end

function init_Links(hilbert::Matrix{Index{Int64}}; bond_dim::Int64=1)
    Lx, Ly = size(hilbert)
    # initializing bond indices
    h_links = Matrix{Index{Int64}}(undef, Lx, Ly-1)
    v_links = Matrix{Index{Int64}}(undef, Lx-1, Ly)
    for i in 1:Lx
        for j in 1:Ly-1
            h_links[i,j] = Index(bond_dim, "h_link, $(i);$(j) -> $(i);$(j+1)")
        end
    end
    for i in 1:Lx-1
        for j in 1:Ly
            v_links[i,j] = Index(bond_dim, "v_link, $(i);$(j) -> $(i+1);$(j)")
        end
    end
    return h_links, v_links
end

function ITensors.siteind(peps::AbstractPEPS, i, j)
    Lx, Ly = size(peps)
    if Lx == 1 && Ly == 1
        return firstind(peps[1, 1])
    elseif Lx == 1
        return uniqueind(peps[i,j], peps[i,j%Ly + 1], peps[i, (j-2+Ly)%Ly+1])
    elseif Ly == 1
        return uniqueind(peps[i,j], peps[i%Lx+1, j], peps[(i-2+Lx)%Lx+1, j])
    end
    # the index that no neighbour has, as `uniqueind` finds it, but without its many small arrays: every sample asks for it often
    neighbours = (peps[i%Lx+1, j], peps[(i-2+Lx)%Lx+1, j], peps[i,j%Ly + 1], peps[i, (j-2+Ly)%Ly+1])
    for index in inds(peps[i,j])
        any(neighbour -> hasind(neighbour, index), neighbours) || return index
    end
    error("the tensor at ($i, $j) has no physical index")
end

sitedims(peps::AbstractPEPS) = [dim(siteind(peps, i, j)) for i in 1:size(peps, 1), j in 1:size(peps, 2)]
sitedims(peps::AbstractPEPS, i, j) = dim(siteind(peps, i, j))
sitedim(peps::AbstractPEPS) = sitedims(peps, 1, 1)

ITensorMPS.linkinds(peps::AbstractPEPS, i, j) = filter!(!=(siteind(peps, i, j)), collect(inds(peps[i ,j])))

ITensors.siteinds(peps::AbstractPEPS) = [siteind(peps, i, j) for i in 1:size(peps, 1), j in 1:size(peps, 2)]

# returns the exact inner product of 2 peps (only used for testing purposes)
function inner_peps(psi::AbstractPEPS, psi2::AbstractPEPS)
    x = 1
    for i in 1:size(psi)[1]
        for j in 1:size(psi)[2]
            x *= psi[i,j]*psi2[i,j]*delta(siteind(psi,i,j), siteind(psi2,i,j))
        end
    end
    return x[1]
end

function get_projector(::Type{S}, i::Int, index; shift=1) where {S<:Number}
    @assert index.space >= i+shift "The dimension is $(index.space) but the requested index is $(i+shift)"
    return onehot(S, index=>i+shift)
end

get_projector(i::Int, index; kwargs...) = get_projector(Int64, i, index; kwargs...)


function get_projected(peps::AbstractPEPS, S::Matrix{Int64}, i, j)
    if i === Colon() && j === Colon()
        return [get_projected(peps, S[i, j], i, j) for i in 1:size(peps, 1), j in 1:size(peps, 2)]
    elseif i === Colon()
        return [get_projected(peps, S[i, j], i, j) for i in 1:size(peps, 1)]
    elseif j === Colon()
        return [get_projected(peps, S[i, j], i, j) for j in 1:size(peps, 2)]
    end
    return get_projected(peps, S[i, j], i, j)
end

get_projected(peps::AbstractPEPS, Sij::Int64, i::Int64, j::Int64) = peps[i,j] * get_projector(Sij, siteind(peps, i, j))
get_projected(peps::AbstractPEPS, S::Matrix{Int64}) = get_projected(peps, S, :, :)

# The PEPS as the samples of one batch read it. They need the site indices and the projected tensors many times, and the
# parameters do not change meanwhile: both are computed once here, the tensors for every spin. Nobody may change them.
struct ProjectedPEPS{P<:AbstractPEPS} <: AbstractPEPS
    peps::P
    siteinds::Matrix{Index{Int64}}
    projected::Matrix{Vector{ITensor}} # projected[i, j][spin + 1]
end
function ProjectedPEPS(peps::AbstractPEPS)
    sites = siteinds(peps)
    projected = [[get_projected(peps, spin, site[1], site[2]) for spin in 0:dim(sites[site])-1] for site in CartesianIndices(sites)]
    return ProjectedPEPS(peps, sites, projected)
end
Base.getproperty(peps::ProjectedPEPS, name::Symbol) = getproperty(getfield(peps, :peps), name)
ITensors.siteind(peps::ProjectedPEPS, i, j) = getfield(peps, :siteinds)[i, j]
get_projected(peps::ProjectedPEPS, Sij::Int64, i::Int64, j::Int64) = getfield(peps, :projected)[i, j][Sij+1]

function contract_peps_exact(peps)
    x = 1
    for i in 1:size(peps, 1)
        for j in 1:size(peps, 2)
            x *= peps[i,j]
        end
    end

    return x[1]
end

function write_Tensor!(peps, tensor, i, j)
    @assert eltype(tensor) == eltype(peps) "The type of the PEPS and the tensor must be the same type $(eltype(tensor)) != $(eltype(peps))"
    indices = Vector{Index}()    
    if j != 1
        push!(indices, commoninds(peps[i,j], peps[i,j-1])...)
    end
    if i != size(peps, 1)
        push!(indices, commoninds(peps[i,j], peps[i+1,j])...)
    end
    if j != size(peps, 2)
        push!(indices, commoninds(peps[i,j], peps[i,j+1])...)
    end
    if i != 1
        push!(indices, commoninds(peps[i,j], peps[i-1,j])...)
    end
    push!(indices, siteind(peps, i, j))
    
    if typeof(tensor)==ITensor
        replaceind!.(Ref(tensor), inds(tensor), indices)
    else
        tensor = ITensor(tensor, indices)
    end

    perm = NDTensors.getperm(inds(peps[i,j]), indices)
    if perm == 1:length(indices) # if the orders already match
        peps[i,j] = tensor # assign directly
    else
        peps[i,j] = ITensor(permutedims(tensor.tensor, perm))
    end
end

# Writes Array of Tensors into fPEPS with a pattern e.g.
# pattern = [1 2 3
#            3 4 5]
# fPEPS has the following tensors in its bulk: 1 2 3 1 2 3 ...
#                                              3 4 5 3 4 5 ...
#                                              1 2 3 1 2 3 ... 
function iPEPS_to_fPEPS(iPEPS, Lx, Ly, pattern; vectors=:random)
    T = eltype(iPEPS[1])
    samplecut = marginalcut = bdim = size(iPEPS[1], 1)
    contract_dim = 3*bdim
    hilbert = siteinds("S=1/2", Lx, Ly)

    peps = PEPS(T, hilbert; bond_dim=bdim, sample_dim=samplecut, double_contract_dim=marginalcut, contract_dim, shift=false, show_warning=true)
    
    return iPEPS_to_fPEPS!(peps, iPEPS, Lx, Ly, pattern; vectors)
end

function iPEPS_to_fPEPS!(peps::PEPS, iPEPS, Lx, Ly, pattern; vectors=:random)
    peps.double_layer_envs = nothing
    iPEPS_to_fPEPS_bulk!(peps, iPEPS, pattern)
    if vectors != :none
        iPEPS_to_fPEPS_boundary!(peps, iPEPS, pattern; vectors)
    end
    return peps
end

function iPEPS_to_fPEPS_bulk!(peps::PEPS, iPEPS, pattern)
    for i in 2:size(peps, 1)-1
        for j in 2:size(peps, 2)-1
            x = pattern[(i-2)%(size(pattern,1))+1, (j-2)%(size(pattern,2))+1]
            write_Tensor!(peps, iPEPS[x], i, j)
        end
    end
end

# vectors can be either: Array{Vector, 2*size(peps, 1) + 2*size(peps, 2) + 4} -> will be used subsequently to contract boundary Tensors
#                        Array{Vector, 4} -> will be used subsequently to contract boundary Tensors. A different Vector will be used for 
#                                            different contract-direction. 1: left, 2: down, 3: right, 4: up
#                        :random          -> generates random Vectors for contraction
#                        :four            -> generates 4 random Vectors. A different Vector will be used for different contract-directions.
#                        :ones            -> generates 4 one-valued vectors
#                        :none            -> border peps stay random
function iPEPS_to_fPEPS_boundary!(peps, iPEPS, pattern; vectors=:random)
    if !isa(vectors, AbstractArray)
        vectors = generate_vectors(peps, iPEPS, vectors)
    end

    isFour = length(vectors)==4

    indices = Index.(size(iPEPS[1]))
    for j in [1,size(peps, 2)]
        for i in 1:size(peps, 1)
            x = pattern[(i-2+size(pattern,1))%size(pattern,1) + 1, (j-2+size(pattern,2))%size(pattern,2) + 1]
            j == 1 ? y = 1 : y = 3
            if isFour
                ipeps_ten = itensor(iPEPS[x], indices)*itensor(vectors[y], indices[y])
            else
                ipeps_ten = itensor(iPEPS[x], indices)*itensor(popfirst!(vectors), indices[y])
            end
            if i == 1 || i == size(peps, 1)
                i == 1 ? y = 4 : y = 2
                if isFour
                    ipeps_ten *= itensor(vectors[y], indices[y])
                else
                    ipeps_ten *= itensor(popfirst!(vectors), indices[y])
                end
            end
            peps[i,j] = write_Tensor!(peps, ipeps_ten, i, j)
        end
    end

    for j in 2:size(peps, 2)-1
        for i in [1, size(peps, 1)]
            x = pattern[(i-2+size(pattern,1))%size(pattern,1) + 1, (j-2+size(pattern,2))%size(pattern,2) + 1]
            i == 1 ? y = 4 : y = 2
            if isFour
                ipeps_ten = itensor(iPEPS[x], indices)*itensor(vectors[y], indices[y])
            else
                ipeps_ten = itensor(iPEPS[x], indices)*itensor(popfirst!(vectors), indices[y])
            end
            peps[i,j] = write_Tensor!(peps, ipeps_ten, i, j)
        end
    end
end

function generate_vectors(peps, iPEPS, vector_type)
    if vector_type == :random
        return [rand(maxbonddim(peps)) for i in 1:2*size(peps, 1) + 2*size(peps, 2) + 4]
    elseif vector_type == :four
        return [rand(maxbonddim(peps)) for i in 1:4]
    elseif vector_type == :ones
        return [ones(maxbonddim(peps)) for i in 1:4]
    else
        throw(ArgumentError("Unrecognized vector_type: $vector_type"))
    end
end