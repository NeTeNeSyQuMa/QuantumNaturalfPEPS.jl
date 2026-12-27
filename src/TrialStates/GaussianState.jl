"""
    GaussianAmplitudeCache

The amplitudes of a fermionic Gaussian state `|ψ⟩`, relative to one reference configuration `r` with a large amplitude.

Let `a_m = f_m` on the empty and `a_m = f†_m` on the occupied modes of `r`, so that `r` has no excitation `a†_m`. Then
```
    |ψ⟩ = ⟨r|ψ⟩ exp(1/2 Σ_mn Z[m,n] a†_m a†_n) |r⟩,    ⟨s|ψ⟩ = ± ⟨r|ψ⟩ Pf(Z[F,F]),
```
where `F` are the modes on which the configuration `s` differs from `r`. The sign comes from the order of the fermions.

# Fields
- `reference::Vector{Int}`: The reference configuration `r` (0 or 1 for every mode).
- `Z::Matrix{ComplexF64}`: The skew-symmetric matrix `Z`. The signs are included: `Z[m,n]` is multiplied by -1 for every occupied mode of `r` before `m` and before `n`.
- `amplitude::ComplexF64`: The amplitude `⟨r|ψ⟩`.

"""
struct GaussianAmplitudeCache
    reference::Vector{Int}
    Z::Matrix{ComplexF64}
    amplitude::ComplexF64
end

# For every parameter ηᵢ the nonzero entries (row, column, value) of ∂H_BdG/∂ηᵢ (see `_hamiltonian_derivatives`)
const HamiltonianDerivatives = Vector{Vector{Tuple{Int,Int,ComplexF64}}}

"""
    GaussianLogGradientCache

Data for the log-derivatives of the amplitudes (see `get_Ok` and `quasiparticle_log_gradient`).

# Fields
- `quasiparticles`: The operators `Σ_m (u[m] f†_m + v[m] f_m)` that create a quasiparticle on the state, as columns `(u, v)` (`2N × N`). For a quasiparticle that the state contains already, this is the operator that removes it.
- `energies::Vector{Float64}`: The energies that these operators add, negative if they remove a quasiparticle.
- `hamiltonian_derivatives::HamiltonianDerivatives`: For every parameter `ηᵢ` the nonzero entries `(row, column, value)` of `∂H_BdG/∂ηᵢ` (see `_hamiltonian_derivatives`).

"""
struct GaussianLogGradientCache
    quasiparticles::Union{Matrix{Float64},Matrix{ComplexF64}}
    energies::Vector{Float64}
    hamiltonian_derivatives::HamiltonianDerivatives
end

"""
    SlaterConnection

A struct to store the connection information for the nonzero matrix elements of a quadratic Hamiltonian in the occupation number basis.

# Fields
- `t::Union{ComplexF64, Float64}`: the hopping `T[i, j]` between the modes `i <= j`, or the on-site term for `i == j`.
- `Δ::Union{ComplexF64, Float64}`: the pairing `D[i, j]`.

The pair `(i, j)` is the key of the dictionary that `get_Slater_Ek_terms` returns.

"""
struct SlaterConnection
    t::Union{ComplexF64, Float64}
    Δ::Union{ComplexF64, Float64}
end

"""
    GaussianState

A struct representing a fermionic Gaussian state, defined by its covariance matrix Γ in the Majorana basis and the corresponding Bogoliubov-de Gennes Hamiltonian H_BdG in the Dirac basis (qp-ordered).
The struct also includes the variational parameters η used to construct H_BdG.

# Fields
- `Γ::Matrix{Float64}`: The covariance matrix of the Gaussian state in the Majorana basis (qq-ordered).
- `H_BdG_func::Function`: The function to construct the Bogoliubov-de Gennes Hamiltonian matrix in the Dirac basis (qp-ordered) that defines the Gaussian state. **Important: This function must follow the column-major order as ITensors uses column-major order.**
- `η::AbstractVector{<:Number}`: The vector of variational parameters used to construct H_BdG, which can be optimized during the training process.
- `N::Int`: The number of sites.
- `parity_sector::Int`: The parity sector of the state, which can be either 0 (even) or 1 (odd).
- `target_state::Int`: Which state of the sector: the lowest one (0), the first excited one (1) and so on.
- `target_Sz::Union{Nothing,Real}`: The magnetization of the state, or `nothing` if it is not fixed.
- `n_flavours::Int`: The number of parton flavours per lattice site.
- `occ_ref::Vector{Int}`: The occupation (0 or 1) of every quasiparticle, which `select_quasiparticles` picks from `parity_sector`, `target_state` and `target_Sz`.
- `cache_gradients::Bool`: Whether the data for the log-derivatives are built.
- `loggrad_cache::Union{Nothing,GaussianLogGradientCache}`: The data for the log-derivatives of the amplitudes with respect to the variational parameters (`nothing` if `cache_gradients=false`).
- `amplitude_cache::GaussianAmplitudeCache`: The amplitudes relative to a reference configuration.

"""
mutable struct GaussianState <: AbstractTrialState
    Γ::Matrix{Float64} # covariance matrix in the Majorana basis
    H_BdG_func::Function # function to construct the Bogoliubov-de Gennes Hamiltonian matrix in the Dirac basis (qp-ordered)
    η::AbstractVector{<:Number} # MF parameters
    N::Int # number of sites
    parity_sector::Int # parity sector of the state: either 0 (even) or 1 (odd)
    target_state::Int # ground state (0), first excited state (1) and so on up to the Nth mode
    target_Sz::Union{Nothing,Real} # total magnetization sector, or nothing for unconstrained filling
    n_flavours::Int # interleaved parton flavours per physical site
    occ_ref::Vector{Int} # quasiparticle occupation reference. Important for selecting the correct Bogoliubov vacuum.
    cache_gradients::Bool # whether the log-gradient data is built for variational optimization
    loggrad_cache::Union{Nothing,GaussianLogGradientCache} # data for the log-derivatives Ok of the amplitudes
    amplitude_cache::GaussianAmplitudeCache # Cache for efficient amplitude calculations

    function GaussianState(
        H_BdG_func::Function,
        N::Int;
        η=Float64[],
        parity_sector::Int=0,
        target_state::Int=0,
        target_Sz::Union{Nothing,Real}=nothing,
        n_flavours::Int=1,
        cache_gradients::Bool=true,
    )
        Γ, occ_ref, loggrad_cache, amplitude_cache = build_gaussian_state_data(
            H_BdG_func, η, N, cache_gradients, nothing, parity_sector; target_state, target_Sz, n_flavours,
        )
        new(
            Γ,
            H_BdG_func,
            η,
            N,
            parity_sector,
            target_state,
            target_Sz,
            n_flavours,
            occ_ref,
            cache_gradients,
            loggrad_cache,
            amplitude_cache,
        )
    end
end

"""
    GaussianState(H_BdG_func, Lx, Ly; kwargs...)

Gaussian state on an `Lx × Ly` lattice for a builder with the signature `H_BdG_func(η, Lx, Ly)`,
such as `build_general_H_BdG_2D_NN`. Use it for non-square lattices, where the `(η, N)` method of
the builder cannot know `Lx` and `Ly`.

The builder is wrapped as `(η, N) -> H_BdG_func(η, Lx, Ly)` and passed with `N = Lx * Ly` to
`GaussianState(H_BdG_func, N; kwargs...)`; all keyword arguments (`η`, `parity_sector`, ...) are passed on.
This assumes one mode per site, i.e. `n_flavours = 1`.
"""
GaussianState(H_BdG_func::Function, Lx::Int, Ly::Int; kwargs...) =
    GaussianState((η, _) -> H_BdG_func(η, Lx, Ly), Lx * Ly; kwargs...)

getParity(GS::GaussianState) = getParity(GS.Γ)
getParity(Γ::AbstractMatrix{<:Real}) = pfaffian(2 * Γ) > 0 ? 0 : 1
Parameters(GS::GaussianState) = GS.η

# Gaussian (Pfaffian) amplitudes ⟨s|ψ⟩ are complex in general, so a joint PEPS×Gaussian wavefunction is complex even when the PEPS is real.
Base.eltype(::GaussianState) = ComplexF64

"""
    write!(GS::GaussianState, η::AbstractVector{<:Number})

Updates the variational parameters `η` of the Gaussian state `GS` and recompute the covariance matrix `Γ` and the log-gradient data accordingly.
Real parameters stay real and complex ones stay complex (see `parameters_like`).

"""
function write!(GS::GaussianState, η::AbstractVector{<:Number})
    η = parameters_like(GS.η, η)
    # the derivatives of H_BdG do not depend on η (see `build_H_BdG_derivatives`): they are computed once
    derivatives = isnothing(GS.loggrad_cache) ? nothing : GS.loggrad_cache.hamiltonian_derivatives
    GS.Γ, GS.occ_ref, GS.loggrad_cache, GS.amplitude_cache = build_gaussian_state_data(
        GS.H_BdG_func, η, GS.N, GS.cache_gradients, derivatives, GS.parity_sector; GS.target_state, GS.target_Sz, GS.n_flavours,
    )
    GS.η = η
    return nothing
end

# Everything that a GaussianState computes from its parameters η, with a single diagonalization of H_BdG.
# `derivatives` are the nonzero entries of ∂H_BdG/∂ηᵢ, or `nothing` if they are not known yet.
function build_gaussian_state_data(H_BdG_func, η, N, cache_gradients, derivatives, parity_sector; kwargs...)
    quasiparticles, energies, occ_ref = select_quasiparticles(H_BdG_func(η, N), parity_sector; kwargs...)
    Γ = _covariance_matrix(quasiparticles)
    amplitude_cache = build_amplitude_cache(conj(quasiparticles), Γ) # their adjoints give zero on the state
    @assert mod(sum(amplitude_cache.reference), 2) == parity_sector "The reference configuration does not have the parity of the state."
    cache_gradients || return Γ, occ_ref, nothing, amplitude_cache

    isnothing(derivatives) && (derivatives = _hamiltonian_derivatives(H_BdG_func, η, N))
    return Γ, occ_ref, GaussianLogGradientCache(quasiparticles, energies, derivatives), amplitude_cache
end

###########################################################################################################

"""
    build_general_H_BdG_2D_NN(η::AbstractVector{<:Number}, Lx::Int, Ly::Int)

Function that builds a general mean-field Bogoliubov-de Gennes Hamiltonian matrix with nearest-neighbor (NN) hopping and pairing terms.
The overall number of mean-field parameters is maximal, so we have:
- `Lx * Ly` parameters for the chemical potential μ at each site
- `Ly * (Lx - 1)` hopping / pairing in x direction
- `Lx * (Ly - 1)` hopping / pairing in y direction

In total this gives us `5 * Lx * Ly - 2 * (Lx + Ly)` parameters, which is the maximal number of parameters for a quadratic Hamiltonian with only NN terms on a 2D lattice.

The ordering of the vector of variational parameters `η` is as follows:
- `η[1 : Lx*Ly]`: chemical potential μ for each site
- `η[Lx*Ly + 1 : Lx*Ly + Ly*(Lx-1)]`: hopping in x-direction
- `η[Lx*Ly + Ly*(Lx-1) + 1 : Lx*Ly + Ly*(Lx-1) + Lx*(Ly-1)]`: hopping in y-direction
- `η[Lx*Ly + Ly*(Lx-1) + Lx*(Ly-1) + 1 : Lx*Ly + Ly*(Lx-1) + Lx*(Ly-1) + Ly*(Lx-1)]`: pairing in x-direction
- `η[Lx*Ly + Ly*(Lx-1) + Lx*(Ly-1) + Ly*(Lx-1) + 1 : end]`: pairing in y-direction

The ordering of the sites is as follows and follows the column-major ordering of ITensors:
```
    --→ y       1 -- 4 -- 7
    |           |    |    |
    ↓           2 -- 5 -- 8
    x           |    |    |
                3 -- 6 -- 9
```

This is `build_general_H_BdG_2D_NN_fixed_Sz` with one flavour.

# Returns
- `H_BdG::Hermitian`: The Bogoliubov-de Gennes Hamiltonian matrix `H_BdG = [T D; D' -Tᵀ]`

"""
build_general_H_BdG_2D_NN(η::AbstractVector{<:Number}, Lx::Int, Ly::Int) = build_general_H_BdG_2D_NN_fixed_Sz(η, Lx, Ly, 1)
build_general_H_BdG_2D_NN(η::AbstractVector{<:Number}, N::Int) = build_general_H_BdG_2D_NN(η, Int(sqrt(N)), Int(sqrt(N)))

"""
    build_general_H_BdG_2D_NN_fixed_Sz(η, Lx, Ly, n_flavours)

Function that builds a general mean-field Bogoliubov-de Gennes Hamiltonian matrix with nearest-neighbor (NN) hopping
and pairing terms for a given parton flavour number by fixing the flavour sector.
This function should be used, when a parton description of a spin lattice model is wanted with a fixed flavour sector.

For a spin-S system on an `L = Lx * Ly` lattice the number of parton species is `n_flavours = 2S+1`.
The number of interleaved parton modes is `N = n_flavours * Lx * Ly`.

This function sets all matrix elements to zero, that changes the total flavour count of the system.
Example (spin-1/2 system):
- the term `c†_{i,↑} c_{j,↓}` is not allowed, because it changes the total Sz by 1 (from ↓=0 to ↑=1)

# Arguments
- `η::AbstractVector{<:Number}`: The vector of variational parameters used to construct H_BdG, which can be optimized during the training process.
- `Lx::Int`: The number of lattice sites in the x-direction of the original lattice (spin model).
- `Ly::Int`: The number of lattice sites in the y-direction of the original lattice (spin model).
- `n_flavours::Int`: The number of parton flavours.

# Returns
- `H_BdG::Hermitian`: `[T D; D' -Tᵀ]`, with size `(2N, 2N)` and `N = n_flavours * Lx * Ly`.

# Note
This only makes sure that the Sz sector is preserved, which sector you land in is decided in `select_quasiparticles`.
"""
function build_general_H_BdG_2D_NN_fixed_Sz(η::AbstractVector{<:Number}, Lx::Int, Ly::Int, n_flavours::Int)
    N = n_flavours * Lx * Ly

    n_flavours >= 1 || throw(ArgumentError(
        "n_flavours must be positive, got $n_flavours",
    ))
    expected_parameters = get_max_num_MF_params_NN_parton(Lx, Ly, n_flavours)
    length(η) == expected_parameters || throw(DimensionMismatch(
        "expected $expected_parameters mean-field parameters for " *
        "Lx=$Lx, Ly=$Ly, n_flavours=$n_flavours; got $(length(η))",
    ))

    # offsets into η for each parameter block: μ, then hopping x/y, then pairing x/y
    o_hx = N
    o_hy = o_hx + n_flavours * get_max_num_hopping_x_NN(Lx, Ly)
    o_px = o_hy + n_flavours * get_max_num_hopping_y_NN(Lx, Ly)
    o_py = o_px + n_flavours * get_max_num_hopping_x_NN(Lx, Ly)

    xbond(i) = i - div(i, Lx) # x-bond index for site i (1..N)
    #=
        For the hopping, we only allow hopping between same flavours.
        So for a parton mode p=(i,f), the only allowed hopping is to p'=(j,f) with j a NN of i.
        For the hopping this is: p -> p + n_flavours (x direction) and p -> p + n_flavours*Lx (y direction).

        Boundary terms (every L-th bond: i % Lx == 0) are removed.

        η[ o + (xbond(i) - 1) * n_flavours + f ]
            ↑        ↑                       ↑
            |        bond b, 0-based         flavour slot inside the bond's block
            start of the x-hopping (o_hx) or x-pairing (o_px) block in η
    =#
    xband(o) = [let i = parton_site(p, n_flavours)
                    i % Lx == 0 ? zero(eltype(η)) : η[o + (xbond(i) - 1) * n_flavours + parton_flavour(p, n_flavours)]
                end
                for p in 1:(N - n_flavours)]
    yband(o) = [ η[o + p] for p in 1:(N - n_flavours*Lx) ]

    μs = η[1:N]
    hopping_x, hopping_y = xband(o_hx), yband(o_hy)
    pairing_x, pairing_y = xband(o_px), yband(o_py)

    dx, dy = n_flavours, n_flavours * Lx

    # Constructing T and D blocks
    T = diagm(
        0 => μs,
        dx => hopping_x,
        dy => hopping_y,
        -dx => conj.(hopping_x),
        -dy => conj.(hopping_y)
    )

    #=
        For the pairing, only flavour-neutral pairings are allowed, i.e. c_i,↑ c_j,↓ or c_i,↓ c_j,↑ (+ h.c.).
        Flavour reversal (i,f) -> (i, n_flavours+1-f), e.g. for spin-1/2: (i,↑) -> (i,↓) and (i,↓) -> (i,↑). Also for spin-1: (i,+) -> (i,-), (i,0) -> (i,0), (i,-) -> (i,+).

        (parton_site(p,n_flavours) - 1) * n_flavours   +   (n_flavours + 1 - parton_flavour(p, n_flavours))
            └──────── parton site block ────────┘              └──────── = n_flavours+1−f ───────┘
                                                                partner flavour in the same block
    =#
    partner = [ (parton_site(p, n_flavours) - 1) * n_flavours + (n_flavours + 1 - parton_flavour(p, n_flavours)) for p in 1:N ]

    # Only the upper bands are built, so subtracting the transpose fills the lower half and makes D antisymmetric (D[m,m'] = -D[m',m]) by construction.
    D_up = diagm(N, N,
        dx => -pairing_x,
        dy => -pairing_y
    )[:, partner]
    D = D_up - transpose(D_up)

    #=
        Example for spin-1/2 (n_flavours=2) on a 2x2 lattice:
        partner = [2,1,4,3] -> lookup table ( e.g. parton 1=(1,↑) has partner 2=(1,↓), parton 3=(2,↑) has partner 4=(2,↓) and so on...)

              1↑  1↓  2↑  2↓                        1↑  1↓  2↑  2↓
        1↑ [  .   .  -p₁  .  ]              1↑ [  .   .   .  -p₁ ]
        1↓ [  .   .   .  -p₂ ]   ─────→     1↓ [  .   .  -p₂  .  ]
        2↑ [  .   .   .   .  ] [:,partner]  2↑ [  .   .   .   .  ]
        2↓ [  .   .   .   .  ]              2↓ [  .   .   .   .  ]
    =#

    H_BdG = Matrix{eltype(η)}([T D; D' -transpose(T)])
    return Hermitian(H_BdG)
end
build_general_H_BdG_2D_NN_fixed_Sz(η::AbstractVector{<:Number}, N::Int, n_flavours::Int) = build_general_H_BdG_2D_NN_fixed_Sz(η, Int(sqrt(N)), Int(sqrt(N)), n_flavours)

parton_site(m::Int, n_flavours::Int) = (m - 1) ÷ n_flavours + 1 # original site index of a parton mode
parton_flavour(m::Int, n_flavours::Int) = mod1(m, n_flavours)   # flavour index of a parton mode (1..n_flavours)

"""
    get_max_num_MF_params_NN_parton(Lx, Ly, n_flavours)

Number of free mean-field parameters of `build_general_H_BdG_2D_NN_fixed_Sz`:

- Per parton: `n_flavours` (one on-site potential).
- Per NN bond: `n_flavours` hoppings (one per flavour) and `n_flavours` flavour-neutral pairings.

On-site pairing is not part of the ansatz, so there are no per-site pairing parameters.

Sites and bonds are counted on the **original** (spin) lattice `Lx * Ly`, not on the interleaved
parton lattice — the flavour multiplicity is already contained in the per-flavour counts above.
At `n_flavours = 1` this reduces exactly to `get_max_num_MF_params_NN(Lx, Ly)`.

# Arguments
- `Lx::Int`: The number of lattice sites in the x-direction of the original lattice (spin model)
- `Ly::Int`: The number of lattice sites in the y-direction of the original lattice (spin model)
- `n_flavours::Int`: Number of parton flavours (2S+1 for spin-S systems)
"""
function get_max_num_MF_params_NN_parton(Lx::Int, Ly::Int, n_flavours::Int)
    L = Lx * Ly
    n_bonds = get_max_num_hopping_x_NN(Lx, Ly) + get_max_num_hopping_y_NN(Lx, Ly)

    return L * n_flavours + 2 * n_flavours * n_bonds
end


# helper functions for maximal number of parameters for 2D NN Hamiltonian
get_max_num_MF_params_NN(Lx::Int, Ly::Int) = 5 * Lx * Ly - 2 * (Lx + Ly)
get_max_num_hopping_x_NN(Lx::Int, Ly::Int) = Ly * (Lx - 1)
get_max_num_hopping_y_NN(Lx::Int, Ly::Int) = Lx * (Ly - 1)

"""
    build_H_BdG_derivatives(H_BdG_func::Function, η::AbstractVector{<:Number}, N::Int)

Builds the derivative matrices dH/dη for the BdG Hamiltonian.
Returns a vector of matrices corresponding to the derivatives with respect to each variational parameter in `η`

`H_BdG_func` is assumed to be **affine** in `η`, i.e. `H(η) = A(η) + B(η̄) + H(0)` with `A`, `B` linear —
which every mean-field parametrization here is: each parameter enters a fixed set of matrix entries
linearly (possibly conjugated on the transposed entry). The Jacobian columns are therefore exact finite
differences against `H(0)` and need no AD:

    ∂H/∂Re ηₐ = H(eₐ) - H(0),   ∂H/∂Im ηₐ = H(i·eₐ) - H(0),

and for complex `η` the returned matrix is the Wirtinger derivative `∂H/∂ηₐ = ½(∂H/∂Re ηₐ - i ∂H/∂Im ηₐ)`.

"""
function build_H_BdG_derivatives(H_BdG_func::Function, η::AbstractVector{<:Number}, N::Int)
    S = eltype(η)
    e = zeros(S, length(η))
    H0 = Matrix(H_BdG_func(e, N))   # affine offset H(0)

    dHs = Vector{Matrix{eltype(H0)}}(undef, length(η))
    for a in eachindex(η)
        e[a] = one(S)
        dH = Matrix(H_BdG_func(e, N)) .- H0         # ∂H/∂Re ηₐ
        if S <: Complex
            e[a] = im * one(S)
            dH_im = Matrix(H_BdG_func(e, N)) .- H0  # ∂H/∂Im ηₐ
            dH = 0.5 .* (dH .- im .* dH_im)         # Wirtinger ∂H/∂ηₐ
        end
        e[a] = zero(S)
        dHs[a] = dH
    end

    return dHs
end

"""
    get_prob(GS::GaussianState, occ_dict::Dict{Int, Int})

Calculate the probability of observing a specific occupation configuration `occ_dict` in the Gaussian state `GS`.

The probability is computed using the covariance matrix `Γ` and the occupation projector matrix `M` corresponding to the specified occupation configuration (see `build_occ_projector_matrix`).

The formula uses Eq. (20) from Bravyi (https://arxiv.org/abs/quant-ph/0404180):

(TODO: Add our future paper maybe)

```
P(s_A) = <Ψ| P̂ |Ψ> = Tr(ρ * P̂) = sqrt(abs(det(Γ_AA + M_AA / 2)))
```
where `P̂` is the occupation projector defined by `occ_dict` and `A` are the Majorana modes of its sites.

# Keyword Arguments
- `GS::GaussianState`: The Gaussian state for which to compute the probability.
- `occ_dict::Dict{Int, Int}`: A dictionary mapping site indices to occupation numbers (e.g. Dict(2 => 0) means site 2 is unoccupied) for the sites being measured.
                              This must not contain all sites, as one can also construct joint probabilities with only specifying a subset of sites.

# Returns
- `Float64`: The joint probability amplitude `P(s)`, where `s ∈ (s1,s2,...,sN)` is a subset of occupation configurations of all `N` sites.

"""
function get_prob(GS::GaussianState, occ_dict::Dict{Int, Int})
    measured_modes = [mode for site in keys(occ_dict) for mode in (2site - 1, 2site)]
    M = build_occ_projector_matrix(Dict(enumerate(values(occ_dict))), length(occ_dict))
    return sqrt(abs(det(GS.Γ[measured_modes, measured_modes] .+ M ./ 2)))
end

"""
    get_prob(GS::GaussianState, occ_string::Vector{Int})

# Keyword Arguments
- `GS::GaussianState`: The Gaussian state for which to compute the probability.
- `occ_string::Vector{Int}`: A vector of occupation numbers (0 or 1) for each site, of length `N`.

# Returns
- `Float64`: The full probability amplitude `P(s1,s2,...,sN)`, where `(s1,s2,...,sN)` is the occupation configuration of all `N` sites.

"""
get_prob(GS::GaussianState, occ_string::Vector{Int}) = get_prob(GS, Dict(enumerate(occ_string)))

"""
    GaussianSchurSamplingCache(GS::GaussianState; order=1:GS.N)

Direct-sampling cache for the occupations of a Gaussian state, measured one site at a time in `order`
(the counterpart of `GutzwillerSamplingCache` for Gutzwiller-projected states).

With `det(2Γ_AA M_AA - I) = det(2Γ_AA + M_AA)`, the joint probability of `get_prob` for the measured sites `A`
is `P(s_A) = sqrt|det(Γ_AA + M_AA/2)|`. By the Schur complement, the next site `t` has the conditional probability
```
    P(n_t | s_A) = sqrt|det(Γᶜ_tt + M_t/2)|,   Γᶜ = Γ_RR - Γ_RA (Γ_AA + M_AA/2)⁻¹ Γ_AR,
```
where `Γᶜ` is the covariance matrix of the unmeasured modes `R` conditioned on `s_A`. Fixing `n_t` is a rank-2
update of `Γᶜ`, O(N²) per site instead of a 2N×2N determinant per site and outcome. The conditional probabilities
differ from the joint ones of `get_prob` only by the common factor `P(s_A)`, so the normalized sampling weights
are the same.
"""
mutable struct GaussianSchurSamplingCache
    covariance::Matrix{Float64} # modes in sampling order; the unmeasured block is conditioned on the measured sites
    sites::Vector{Int}             # sampling order
    measured::Int                  # number of sites measured so far
end

function GaussianSchurSamplingCache(
    GS::GaussianState;
    order::AbstractVector{<:Integer}=collect(1:GS.N),
)
    sites = collect(Int, order)
    sort(sites) == collect(1:GS.N) || throw(ArgumentError(
        "sampling order must be a permutation of 1:$(GS.N)",
    ))
    modes = Vector{Int}(undef, 2length(sites))
    for (position, site) in enumerate(sites)
        modes[2position - 1] = 2site - 1
        modes[2position] = 2site
    end
    return GaussianSchurSamplingCache(GS.Γ[modes, modes], sites, 0)
end

next_site(cache::GaussianSchurSamplingCache) = cache.sites[cache.measured + 1]

# Γᶜ_tt + M_t/2 of the next site t for the occupation n, as (k11, k12, k21, k22)
function _conditional_block(cache::GaussianSchurSamplingCache, n::Integer)
    a = 2cache.measured + 1
    b = a + 1
    s_j = 1 - 2n
    Γ = cache.covariance
    return Γ[a, a], Γ[a, b] + s_j / 2, Γ[b, a] - s_j / 2, Γ[b, b]
end

"""
    gaussian_conditional_probabilities(cache::GaussianSchurSamplingCache)

The conditional probabilities `[P(0 | s_A), P(1 | s_A)]` of the next site of `cache`.
"""
function gaussian_conditional_probabilities(cache::GaussianSchurSamplingCache)
    cache.measured < length(cache.sites) || throw(ArgumentError("all sites have already been measured"))
    return map(0:1) do n
        k11, k12, k21, k22 = _conditional_block(cache, n)
        sqrt(abs(k11 * k22 - k12 * k21))
    end
end

"""
    condition_gaussian!(cache::GaussianSchurSamplingCache, n)

Fixes the occupation `n` of the next site of `cache` (Schur complement of its 2×2 block).
"""
function condition_gaussian!(cache::GaussianSchurSamplingCache, n::Integer)
    n in (0, 1) || throw(ArgumentError("occupation must be 0 or 1, got $n"))
    cache.measured < length(cache.sites) || throw(ArgumentError("all sites have already been measured"))
    k11, k12, k21, k22 = _conditional_block(cache, n)
    det_K = k11 * k22 - k12 * k21
    iszero(det_K) && throw(ArgumentError("cannot condition on an occupation of zero probability"))

    Γ = cache.covariance
    a = 2cache.measured + 1
    b = a + 1
    dim = size(Γ, 1)
    # Γᶜ_RR -= Γᶜ_Rt K⁻¹ Γᶜ_tR  with  K⁻¹ = [k22 -k12; -k21 k11] / det K
    @inbounds for c in b+1:dim
        x1 = (k22 * Γ[a, c] - k12 * Γ[b, c]) / det_K
        x2 = (k11 * Γ[b, c] - k21 * Γ[a, c]) / det_K
        for r in b+1:dim
            Γ[r, c] -= Γ[r, a] * x1 + Γ[r, b] * x2
        end
    end
    # keep the conditioned covariance matrix exactly antisymmetric, so rounding cannot accumulate over the sites
    @inbounds for c in b+1:dim, r in b+1:c
        v = (Γ[r, c] - Γ[c, r]) / 2
        Γ[r, c] = v
        Γ[c, r] = -v
    end
    cache.measured += 1
    return cache
end

"""
    build_occ_projector_matrix(occ_dict::Dict{Int, Int}, N::Int)

Builds the matrix M for the occupation projector `P_j(θ) ∼ exp(i/2 θᵀ M θ)`, where `M` is a block-diagonal matrix with 2x2 blocks corresponding to the sites in `occ_dict`. Each block is defined as:
```
[ 0  s_j]
[-s_j  0]
```
where `s_j = 1 - 2*n_j` and `n_j` is the occupation number for site `j`. The resulting matrix `M` has dimensions `2N x 2N`, where `N` is the total number of sites.

Note: This is already in the Majorana basis and uses the convention:
```
c_j  = 1/2 (γ_2j-1 - iγ_2j)
c†_j = 1/2 (γ_2j-1 + iγ_2j)
```
where `γ_2j-1` and `γ_2j` are the Majorana operators corresponding to site `j`.

"""
function build_occ_projector_matrix(occ_dict::Dict{Int, Int}, N::Int)
    M_j = zeros(Int8, 2N, 2N)

    for (site_colmajor, n_j) in occ_dict
        s_j = 1 - 2*n_j
        row = 2*site_colmajor - 1
        M_j[row, row + 1] = s_j
        M_j[row + 1, row] = -s_j
    end

    return M_j
end

"""
    get_amplitude(cache::GaussianAmplitudeCache, occ_string::AbstractVector{<:Integer})

Returns the amplitude `⟨s|ψ⟩` for a fermionic Gaussian state |Ψ>, from the modes on which `s` differs from the reference
configuration of `cache` (see `GaussianAmplitudeCache`).

# Keyword Arguments
- `cache::GaussianAmplitudeCache`: The amplitudes relative to a reference configuration.
- `occ_string::AbstractVector{<:Integer}`: The configuration `s`.
                            A vector of occupation numbers (0 or 1) for each site, of length `N`.
                            The ordering of the occupation string is: `[n_1, n_2, ..., n_N]` where `n_j` is the occupation number for site `j`.

# Returns
- `ComplexF64`: The amplitude `⟨s|ψ⟩`, where `s=(s1,s2,...,sN)` is the occupation configuration of all `N` sites.

"""
function get_amplitude(cache::GaussianAmplitudeCache, occ_string::AbstractVector{<:Integer})
    F = _flipped_modes(cache, occ_string)
    Z = cache.Z
    isodd(length(F)) && return zero(ComplexF64) # parity selection rule
    isempty(F) && return cache.amplitude
    length(F) == 2 && return cache.amplitude * Z[F[1], F[2]]
    length(F) == 4 && return cache.amplitude *
        (Z[F[1], F[2]] * Z[F[3], F[4]] - Z[F[1], F[3]] * Z[F[2], F[4]] + Z[F[1], F[4]] * Z[F[2], F[3]])
    return cache.amplitude * pfaffian(Z[F, F])
end
function get_amplitude(GS::GaussianState, occ_string::Vector{Int})
    return get_amplitude(GS.amplitude_cache, occ_string)
end

# the modes on which the configuration differs from the reference configuration
function _flipped_modes(cache::GaussianAmplitudeCache, occ_string::AbstractVector{<:Integer})
    length(occ_string) == length(cache.reference) || throw(DimensionMismatch(
        "the configuration has $(length(occ_string)) sites, the Gaussian state $(length(cache.reference))",
    ))
    return [m for m in eachindex(cache.reference) if occ_string[m] != cache.reference[m]]
end

"""
    change_reference(cache::GaussianAmplitudeCache, occ_string)

The same amplitudes relative to the configuration `s = occ_string` as new reference. Configurations that differ from `s` in
a few occupations (the flipped configurations of a local energy) then need only a Pfaffian of this small size.

With the modes `F` on which `s` differs from the old reference and the others `K`, the new matrix is
```
    Z'[F,F] = Z[F,F]⁻¹,   Z'[F,K] = -Z[F,F]⁻¹ Z[F,K],   Z'[K,K] = Z[K,K] - Z[K,F] Z[F,F]⁻¹ Z[F,K].
```
If the amplitude of `s` is zero, or so small that more than half of the digits would be lost, `cache` is returned.
"""
function change_reference(cache::GaussianAmplitudeCache, occ_string::AbstractVector{<:Integer})
    F = _flipped_modes(cache, occ_string)
    amplitude = get_amplitude(cache, occ_string)
    (isempty(F) || iszero(amplitude)) && return cache
    Z_FF = lu!(cache.Z[F, F]; check=false)
    issuccess(Z_FF) || return cache
    Z_FF_inv = inv(Z_FF)
    maximum(abs, Z_FF_inv) < 1 / sqrt(eps(Float64)) || return cache

    K = setdiff(eachindex(cache.reference), F)
    Z_FK = cache.Z[F, K]
    W = Z_FF_inv * Z_FK
    Z = similar(cache.Z)
    Z[F, F] = Z_FF_inv
    Z[F, K] = -W
    Z[K, F] = transpose(W)
    Z[K, K] = cache.Z[K, K] + transpose(Z_FK) * W
    # the included signs count the occupied modes before a mode, which change with every flipped mode before it
    Z = _include_signs(Z, occ_string .!= cache.reference)
    return GaussianAmplitudeCache(collect(Int, occ_string), Z, amplitude)
end

# Z[m,n] times -1 for every mode before m and before n that is marked in `modes`, exactly skew-symmetric
function _include_signs(Z::AbstractMatrix, modes::AbstractVector{Bool})
    signs = [isodd(before) ? -1 : 1 for before in cumsum(modes) .- modes]
    return signs .* (Z .- transpose(Z)) ./ 2 .* transpose(signs)
end

trial_amplitude_cache(GS::GaussianState, sample) = change_reference(GS.amplitude_cache, vec(sample))

"""
    build_amplitude_cache(annihilators, Γ)

Builds the `GaussianAmplitudeCache` for `get_amplitude(cache::GaussianAmplitudeCache, occ_string)`.

The reference configuration is built mode by mode: every mode takes its more likely occupation, given the occupations of
the modes before it. Every factor of its probability is at least 1/2, so its amplitude is never zero. It has the parity
of the state.

The columns `(a, b)` of `annihilators` are the operators `Σ_m (a[m] f_m + b[m] f†_m)` that give zero on the state, and `Γ`
is its covariance matrix. Written as `Σ_m (A[m] a_m + B[m] a†_m)`, they are the columns of `A` and `B`. Applied to the
exponential form of the state they give `Z = B A⁻¹`, and `|⟨r|ψ⟩|² = |det A|`. The phase of the state is free: `⟨r|ψ⟩ > 0`.
"""
function build_amplitude_cache(annihilators::AbstractMatrix, Γ::AbstractMatrix{<:Real})
    N = size(annihilators, 2)
    conditional_state = GaussianSchurSamplingCache(copy(Γ), collect(1:N), 0)
    reference = map(1:N) do _
        occupation = argmax(gaussian_conditional_probabilities(conditional_state)) - 1
        condition_gaussian!(conditional_state, occupation)
        return occupation
    end
    f, f_dagger = annihilators[1:N, :], annihilators[N+1:2N, :]
    occupied = reference .== 1
    A = ifelse.(occupied, f_dagger, f)
    B = ifelse.(occupied, f, f_dagger)
    return GaussianAmplitudeCache(reference, _include_signs(B / A, occupied), exp(logabsdet(A)[1] / 2))
end

# The overlap ⟨a|b⟩ of two Gaussian states with its phase. Relative to a common reference configuration both states are
# exponentials with the matrices A and B, and ⟨a|b⟩ is conj(⟨r|a⟩) ⟨r|b⟩ Σ_F conj(Pf A[F,F]) Pf B[F,F] over all sets F of
# modes. This sum is one Pfaffian. The result is 0 if |b⟩ has (almost) no weight on the reference configuration of |a⟩.
function gaussian_overlap(a::GaussianAmplitudeCache, b::GaussianAmplitudeCache)
    b = change_reference(b, a.reference)
    b.reference == a.reference || return zero(ComplexF64)
    n = length(a.reference)
    sign = iseven(n * (n - 1) ÷ 2) ? 1 : -1
    return sign * conj(a.amplitude) * b.amplitude * pfaffian([conj(a.Z) I(n); -I(n) -b.Z])
end

"""
    get_Slater_Ek_terms(H_BdG::Hermitian)

Given a BdG Hamiltonian, returns the terms that contribute to the local energy for a given sample.
For quadratic Hamiltonians, only configurations differing by at most two occupations can contribute as one only as terms:
- c_i^† c_j     (hopping j -> i)
- c_i c_j^†     (hopping i -> j)
- c_i c_j       (pairing i,j)
- c_i^† c_j^†   (pairing i,j)

# Returns
- A Dictionary of `SlaterConnection` objects representing the nonzero matrix elements of the Hamiltonian.

"""
function get_Slater_Ek_terms(H_BdG::Hermitian)
    N = size(H_BdG, 1) ÷ 2
    T = H_BdG[1:N, 1:N]
    D = H_BdG[1:N, N+1:end]

    connections = Dict{Tuple{Int, Int}, SlaterConnection}()

    for i in 1:N, j in i:N
        t = T[i, j]
        Δ = D[i, j]

        # Recall t_ij = t_ji* and Δ_ij = -Δ_ji
        if !iszero(t) || !iszero(Δ)
            connections[(i, j)] = SlaterConnection(t, Δ)
        end
    end

    return connections
end

# For every parameter ηᵢ the nonzero entries (row, column, value) of the derivative ∂H_BdG/∂ηᵢ of a Hamiltonian of `N`
# modes. The Hamiltonian is affine in η (see `build_H_BdG_derivatives`), so the derivatives do not depend on η: they are
# built once for a state, one parameter at a time, and only their few nonzero entries are kept.
# A complex ηᵢ counts as two real parameters, because the Hermitian Hamiltonian contains ηᵢ and conj(ηᵢ): first come the
# derivatives with respect to the real parts of all parameters, then those with respect to their imaginary parts.
# Every derivative must be a BdG matrix itself. Σᵢ η[i] K[i] with Hermitian K[i] is one for real parameters only, because
# Hermitian(im * K[i]) is none: such a builder is refused for complex parameters.
function _hamiltonian_derivatives(H_BdG_func::Function, η::AbstractVector{<:Number}, N::Int)
    directions = eltype(η) <: Real ? (1,) : (1, im)
    parameters = zeros(eltype(η), length(η))
    H_at_zero = Matrix(H_BdG_func(parameters, N))
    swapped = [N+1:2N; 1:N] # particles and holes exchanged: a BdG matrix is H = -conj(H[swapped, swapped])
    derivatives = map([(i, direction) for direction in directions for i in eachindex(η)]) do (i, direction)
        parameters[i] = direction # the real or imaginary part of ηᵢ is 1, all other parameters are zero
        dH = Matrix(H_BdG_func(parameters, N)) .- H_at_zero
        parameters[i] = 0
        defect = maximum(abs, dH .+ conj.(dH[swapped, swapped]))
        defect <= residual_tol(dH) || throw(ArgumentError(
            "the derivative of H_BdG with respect to the $(direction == 1 ? "real" : "imaginary") part of parameter $i is not of " *
            "the form [T D; D' -Tᵀ] (deviation $defect). A Hermitian builder for complex parameters is K + K' with " *
            "K = Σᵢ η[i] * K[i], and every K[i] of the form [T D; E -Tᵀ] with antisymmetric D and E",
        ))
        return [(index[1], index[2], ComplexF64(dH[index])) for index in findall(!iszero, dH)]
    end
    return convert(HamiltonianDerivatives, derivatives) # without parameters the list has the element type Any
end

#=
    The log-derivatives of an amplitude of a Gaussian state |ψ⟩. Let a†_k be the operator that creates the quasiparticle
    k with the energy E_k, from the eigenvector w_k = (u_k, v_k) of H_BdG. The change dH = 1/2 Ψ† dH_BdG Ψ of the
    Hamiltonian creates two quasiparticles on the state, with the weights C[k, l] = w_k† dH_BdG (conj(v_l), conj(u_l)).
    The new state lies E_k + E_l above |ψ⟩, so in first order

        |dψ⟩ = -Σ_{k<l} C[k, l] / (E_k + E_l) a†_k a†_l |ψ⟩,

    and d log(amplitude) = ⟨S|dψ⟩ / ⟨S|ψ⟩ for the configuration S of the modes. This needs

        c[k, l] = ⟨S| a†_k a†_l |ψ⟩ / ⟨S|ψ⟩.

    ⟨S| f†_m = 0 for an empty mode m, and ⟨S| f_m = 0 for an occupied one. The coefficients of all other f†_m
    and f_m are the rows `selected` of w_l for the operator a†_l, and the rows conj(w_k)[others] for the operator a_k,
    in which u and v have changed places. So with W = (w_1, ...) and

        K = conj(W[others, :])⁻¹ W[selected, :],

    ⟨S| (a†_l - Σ_k K[k, l] a_k) = 0. Used for a†_k, and with a_m |ψ⟩ = 0, this gives
    c[k, l] = Σ_m K[m, k] ⟨S| a_m a†_l |ψ⟩ / ⟨S|ψ⟩ = K[l, k].
    Collecting the terms, d log(amplitude) = tr(Y dH_BdG) with Y = (conj(v); conj(u)) weights W† and
    weights[l, k] = -K[l, k] / (2 (E_l + E_k)).

    Y is 2N × 2N, and the derivatives meet only a few of its entries. So it is not formed: the function returns the
    two factors `left` and `right` (N rows each) with Y[i, j] = Σ_k left[k, i] right[k, j].
    A pair with E_k + E_l = 0 (zero modes) leaves |dψ⟩ open. It is left out: the smallest change that solves the equation.
=#
function _quasiparticle_gradient_weights(W::AbstractMatrix, energies::Vector{Float64}, occupied::Vector{Int})
    N = length(energies)
    is_occupied = falses(N)
    is_occupied[occupied] .= true
    selected = vcat(findall(is_occupied), N .+ findall(.!is_occupied))
    others = mod1.(selected .+ N, 2N)
    pair_energies = energies .+ energies'
    # A practical limit, far above the error of the energies. A pair below it counts as a pair of zero modes here, although the
    # state resolves it. Its log-derivatives would have the size 1 / (pair energy): right as a formula, but any real step is far
    # larger than the splitting. The relative cut-off of a solver then removes all other directions, also those of a PEPS, and
    # the optimization stands still. This happens for a start with hopping 1 and all other parameters of the size 1e-8.
    tolerance = 1e-7 * max(1, maximum(abs, energies))
    factorization = lu!(conj(W[others, :]); check=false)
    # This determinant is the squared amplitude of S. If a pivot is only rounding, the amplitude is zero: no log-derivatives.
    # Measured for N = 4 to 40: at most 26 N eps for a zero amplitude, at least 2e-5 for the others.
    minimum(abs, diag(factorization.factors)) > 1000 * N * eps(Float64) || return Matrix(adjoint(W)), zeros(eltype(W), N, 2N)
    K = factorization \ W[selected, :]
    weights = ifelse.(abs.(pair_energies) .> tolerance, K ./ (-2 .* pair_energies), zero(eltype(K)))
    return Matrix(adjoint(W[[N+1:2N; 1:N], :])), weights * adjoint(W)
end

# tr(Y ∂H/∂ηᵢ) for every parameter, over the nonzero entries (row, column, value) of the derivatives. Y is given by its
# two factors, Y[column, row] = Σ_k left[k, column] right[k, row], and only the entries that meet a derivative are
# formed. Measured for a GWGS with pairing at 12x12: 107 ms in place of 194 ms per sample with the full Y. The factors
# of a GWGS without pairing have only the hopping block, and the other entries of the derivatives do not count.
function _contract_derivatives(left::Matrix{T}, right::Matrix{T}, derivatives::HamiltonianDerivatives) where {T}
    n_rows = size(left, 2)
    gradient = zeros(ComplexF64, length(derivatives))
    @inbounds for (i, dH) in enumerate(derivatives), (row, column, value) in dH
        max(row, column) <= n_rows || continue
        entry = zero(T)
        @simd for k in axes(left, 1)
            entry += left[k, column] * right[k, row]
        end
        gradient[i] += entry * value
    end
    return gradient
end

"""
    quasiparticle_log_gradient(quasiparticles, energies, occupied, hamiltonian_derivatives)

The log-derivatives `∂ log(amplitude) / ∂ηᵢ = tr(Y ∂H_BdG/∂ηᵢ)` of the configuration with the `occupied` modes, for the
Gaussian state on which the operators `quasiparticles` create quasiparticles with the `energies` (columns `(u, v)`, see
`GaussianLogGradientCache`). `GaussianState` and the Gutzwiller projected state with pairing share it.
"""
quasiparticle_log_gradient(quasiparticles::AbstractMatrix, energies::Vector{Float64}, occupied::Vector{Int}, hamiltonian_derivatives::HamiltonianDerivatives) =
    _contract_derivatives(_quasiparticle_gradient_weights(quasiparticles, energies, occupied)..., hamiltonian_derivatives)

"""
    log_gradient(state, S)

The derivatives of the logarithm of the amplitude of the configuration `S`, one for every real parameter. For complex parameters
there are two, see `nr_log_derivatives`. They are complex numbers: the imaginary part is the change of the phase. The free
phase of the state is chosen such that the change `dψ` of the state is orthogonal to `ψ`; another choice adds the same
imaginary number for all configurations.
A configuration without amplitude gets zeros: next to a PEPS it can be drawn, but it has no weight.

Two quasiparticles whose energies add up to less than 1e-7 (relative to the largest energy, if that is above 1) are left out like
zero modes. Their part of the true derivative is huge, of the size 1 / (sum of their energies), but it holds only for steps that
are smaller than this sum. With it the optimization would stand still.
"""
function log_gradient(GS::GaussianState, S::AbstractArray{<:Integer})
    cache = GS.loggrad_cache
    cache === nothing && throw(ArgumentError(
        "the Gaussian log-gradient data is disabled for this state; construct it with cache_gradients=true",
    ))
    return quasiparticle_log_gradient(cache.quasiparticles, cache.energies, findall(==(1), vec(S)), cache.hamiltonian_derivatives)
end

"""
    sz_per_mode(N, n_flavours)

The Sz carried by each of the `N` parton modes: `[S, S-1, …, -S]` for `n_flavours = 2S+1`, repeated
over the lattice sites in the interleaved mode ordering.

Returns a vector of length `N` with the Sz values for each mode.
E.g. for spin-1/2 (n_flavours=2) on a 2x2 lattice (N=8), the modes are ordered as:
```
1↑, 1↓, 2↑, 2↓, 3↑, 3↓, 4↑, 4↓
```
and the Sz values are:
```
[ 1/2, -1/2, 1/2, -1/2, 1/2, -1/2, 1/2, -1/2 ]
```
"""
sz_per_mode(N::Int, n_flavours::Int) = [(n_flavours + 1) / 2 - parton_flavour(m, n_flavours) for m in 1:N]

"""
    sz_operator_BdG(N, n_flavours)

The Sz operator in the BdG basis is diagonal with the Sz values for each mode in the upper block and their negatives in the lower block.

"""
function sz_operator_BdG(N::Int, n_flavours::Int)
    s = sz_per_mode(N, n_flavours)
    return Diagonal(vcat(s, -s))
end

"""
    align_bogoliubov_to_Sz(H_BdG, E, M, n_flavours; deg_tol=1e-8, comm_tol=1e-8)

Rotate `M` inside each degenerate quasiparticle multiplet so that its columns are Ŝz eigenvectors, and
return the energies `E` and the rotated `M`. A no-op for `n_flavours == 1`, where Ŝz ≡ 0.

`[H_BdG, Ŝz] = 0` guarantees that a *simultaneous* eigenbasis of the two exists — it does not guarantee
that `eigen` hands you one. Inside a degenerate eigenspace the eigensolver is free to return any basis,
and it generally returns superpositions of the ±Sz partners. A spin-symmetric mean field has a fully
degenerate quasiparticle spectrum, so this is the normal case rather than an edge case: without this
rotation the charges `q` in `select_occ_ref_by_target_Sz` come out fractional (e.g. `2q = ±0.40` for a
uniform spin-1/2 mean field whose `‖[H, Ŝz]‖` is exactly 0) and the quantisation assert there fires,
blaming the Hamiltonian for what is really a basis choice.

Only degenerate multiplets are touched, so the spectrum is untouched and `M` stays a valid Bogoliubov
transformation. Columns `1:N` are rotated by a unitary `W` that is block diagonal over the multiplets
and columns `N+1:2N` by `conj(W)` — exactly what the particle-hole structure `M = [X  C(X)]` requires,
since `C(X·W) = C(X)·conj(W)`.

# Keyword Arguments
- `deg_tol`: Relative tolerance (to the spectral scale) for treating neighbouring levels as degenerate.

"""
function align_bogoliubov_to_Sz(H_BdG::Hermitian, E::AbstractVector, M::AbstractMatrix, n_flavours::Int;
                                deg_tol=1e-8, comm_tol=1e-8)
    N = size(M, 1) ÷ 2
    n_flavours == 1 && return E, M   # Ŝz ≡ 0, every basis is an Ŝz eigenbasis

    Sz_op = sz_operator_BdG(N, n_flavours)
    scale = max(maximum(abs, @view E[1:N]), one(real(eltype(E))))
    comm = H_BdG * Sz_op - Sz_op * H_BdG # commutator [H, Ŝz]

    #=
        Sz conservation has to be checked here, on H itself, and not downstream on the quasiparticle
        charges: after the rotation below, the charges of a degenerate multiplet are eigenvalues of the
        *projected* Ŝz and so come out quantised by construction — a mean field with ‖[H, Ŝz]‖ = 0.8
        was seen to yield charges of exactly ±1. The commutator is both the real precondition and the
        cheaper test (Sz_op is diagonal, so this is O(N²) against the O(N³) diagonalization).
    =#
    commutator_norm = norm(comm, Inf)
    commutator_norm <= comm_tol * scale || throw(ArgumentError(
        "the BdG Hamiltonian does not conserve Sz " *
        "(‖[H, Ŝz]‖=$commutator_norm)",
    ))

    W = Matrix{eltype(M)}(I, N, N)

    # we walk through the sorted quasiparticle energies and rotate each degenerate multiplet into an Ŝz eigenbasis
    k = 1
    while k <= N
        j = k
        while j < N && abs(E[j+1] - E[k]) <= deg_tol * scale # skip over degenerate multiplet
            j += 1
        end
        if j > k # degenerate multiplet found, rotate it into an Ŝz eigenbasis
            Mc = @view M[:, k:j] # the degenerate multiplet of quasiparticle modes
            Sz_block = Mc' * Sz_op * Mc
            if E[k] <= SMALL_LEVEL * scale && norm(Sz_block - Diagonal(Sz_block), Inf) < residual_tol(Sz_block)
                # Small levels that have a definite Sz already (see `_split_small_levels`) are only sorted by it. The
                # eigensolver could mix a particle and a hole of the same Sz.
                order = sortperm(real(diag(Sz_block)))
                W[k:j, k:j] = I(j - k + 1)[:, order]
                E = [E[1:k-1]; E[k:j][order]; E[j+1:N+k-1]; E[N+k:N+j][order]; E[N+j+1:end]]
            else
                W[k:j, k:j] = _eigen_robust(Hermitian(Sz_block)).vectors
            end
        end
        k = j + 1
    end

    M_aligned = similar(M)
    M_aligned[:, 1:N] = @view(M[:, 1:N]) * W
    M_aligned[:, N+1:2N] = @view(M[:, N+1:2N]) * conj(W)
    return E, M_aligned
end

"""
    select_occ_ref_by_target_Sz(M, E, parity_sector, parity_vac, target_Sz, target_state, n_flavours)

Pick the quasiparticle occupation reference that puts the Bogoliubov state in the Sz sector `target_Sz`, at the `target_state`-th lowest quasiparticle energy cost.

Here `Sz = Σ_m s_m n_m` is the total magnetization, with `s_m ∈ {S, S-1, …, -S}` the Sz carried and `n_m` the occupation of parton mode `m`.

The state has the correlation matrix `G_dirac = M * Diagonal([occ; 1 .- occ]) * M'`, whose diagonal is the parton
occupation.
With `M = [U conj(V); V conj(U)]` that reads:

```
    n_m(occ) = Σ_k [ occ[k]·|U[m,k]|² + (1 - occ[k])·|V[m,k]|² ]
```
and
```
    Sz(occ) = Sz_vac + Σ_k occ[k]·q[k],   Sz_vac = Σ_m s_m Σ_k |V[m,k]|²,
                                          q[k]   = Σ_m s_m (|U[m,k]|² - |V[m,k]|²)
```
for a quasiparticle occupation reference `occ`.

Each quasiparticle carries a definite Sz charge `q[k]` (one of the `±s_m`).

# Choosing the reference

Minimise `Σ occ[k]·E[k]` subject to `Σ occ[k]·q[k] = target_Sz - Sz_vac` and the parity constraint
`sum(occ) ≡ parity_sector + parity_vac (mod 2)`.

Occupying quasiparticles never changes their number's parity independently of Sz, so the Sz sector and `parity_sector` stay independent knobs.

`target_state` walks up the energy ladder *inside* that sector: `0` is the cheapest admissible `occ`,
`1` the next cheapest, and so on. Each `occ` is a distinct quasiparticle configuration, so the ranking
is over the many-body states of the sector, not over single modes — unlike the `target_Sz === nothing`
path in `select_quasiparticles`, which just fills `2·target_state` extra modes by index.

# Keyword Arguments
- `M::AbstractMatrix`: The Bogoliubov transformation matrix.
- `E::AbstractVector`: The quasiparticle energies.
- `parity_sector::Int`: The parity sector to select (0 or 1).
- `parity_vac::Int`: The parity of the vacuum state (0 or 1).
- `target_Sz::Real`: The target Sz sector (total magnetization) to select.
- `target_state::Int`: Which state of the sector to take: 0 = lowest energy, 1 = first excited, …
- `n_flavours::Int`: The number of flavours (2S+1 for spin-S systems).

# Optional Keyword Arguments
- `charge_tol::Real`: Tolerance for checking quantisation of quasiparticle charges.
- `deg_warn_tol::Real`: Tolerance for warning that the selected state is degenerate with the next one up.

"""
function select_occ_ref_by_target_Sz(M::AbstractMatrix, E::AbstractVector, parity_sector::Int, parity_vac::Int,
                              target_Sz::Real, target_state::Int, n_flavours::Int; charge_tol=1e-8, deg_warn_tol=1e-8)
    N = size(M, 1) ÷ 2
    Sz_arr = sz_per_mode(N, n_flavours) # [S, S-1, …, -S] for n_flavours = 2S+1

    U, V = get_bogoliubov_blocks(M)
    Ua, Va = abs2.(U), abs2.(V)

    Sz_vac = sum(Sz_arr .* vec(sum(Va, dims=2))) # The vacuum Sz is the sum of the Sz of the occupied modes in the Bogoliubov vacuum (the negative-energy modes).
    q = vec(transpose(Sz_arr) * (Ua .- Va)) # The Sz charge q of each quasiparticle = the Sz it adds (particle part U) minus the Sz it removes (hole part V).

    #=
        The Sz charges are quantised in half-integer units, so 2q is an integer. This is a
        post-condition on the *basis*, not a test of the Hamiltonian: Sz conservation is asserted on
        H itself in `align_bogoliubov_to_Sz`, which must have run on M before it gets here — without
        that rotation a perfectly Sz-conserving mean field still lands fractional charges here, and
        with it a broken one can still land quantised ones. What this catches is an unrotated M
        reaching us (a caller that skipped the alignment) or a multiplet the degeneracy tolerance
        failed to group.
    =#
    Q = round.(Int, 2 .* q)
    charge_deviation = maximum(abs, 2 .* q .- Q)
    charge_deviation < charge_tol || throw(ArgumentError(
        "quasiparticle Sz charges are not quantized (maximum deviation " *
        "$charge_deviation); the Bogoliubov basis is not Sz-aligned",
    ))

    target = round(Int, 2 * (target_Sz - Sz_vac)) # The target Sz sector in half-integer units, relative to the vacuum Sz. The factor of 2 is because the quasiparticle charges are quantised in half-integer units.
    abs(2 * (target_Sz - Sz_vac) - target) < charge_tol || throw(ArgumentError(
        "target_Sz=$target_Sz is not reachable from vacuum Sz=$Sz_vac in " *
        "half-integer steps",
    ))

    parity_target = (parity_sector + parity_vac) % 2
    Es = @view E[1:N] # The quasiparticle energies of the first N modes (the positive-energy modes)

    # --- k-best min-cost DP (Dynamic programming) over (accumulated 2·Sz, parity of the occupied count) -------------
    lo = sum(min.(Q, 0))        # The lowest possible 2·Sz that can be reached by occupying quasiparticles (the sum of the negative charges)
    hi = sum(max.(Q, 0))        # The highest possible 2·Sz that can be reached by occupying quasiparticles (the sum of the positive charges)
    W = hi - lo + 1             # The width of the DP table in the Sz dimension, which is the range of possible 2·Sz values that can be reached by occupying quasiparticles.
    idx_of(qs) = qs - lo + 1    # The index in the DP table corresponding to a given 2·Sz value `qs`. The DP table is indexed from 1 to W, so we shift the range [lo, hi] to [1, W].

    #=
        cost[idx, parity, r] = the r-th cheapest energy, ascending in r, over the configurations of the
        modes processed so far that reach charge `idx` with occupied-count parity `parity`.
        r=1 is the cheapest, r=2 is the second cheapest, etc.

        One rank more than requested is carried (R = target_state + 2). The extra slot is never
        selected, it only lets us see whether the selected state is degenerate with the next one up —
        the case in which the reference is not unique and can jump between optimization steps.
    =#
    K = target_state + 1            # The rank of the target state in the Sz sector, 1-based.
    R = K + 1                       # Next rank after the target state, used to check for degeneracy.
    cost = fill(Inf, W, 2, R)       # The DP table of costs, initialized to Inf. For each Sz sector index (1 to W), we store the parity (0 or 1) and the R cheapest energies.
    cost[idx_of(0), 1, 1] = 0.0     # The cost of reaching Sz=0 with even parity and rank 1 is 0, because the empty configuration has zero energy and zero Sz. This is the base case of the DP.
    took = falses(N, W, 2, R)       # stores whether the k-th mode was occupied (true) or not (false) for the r-th cheapest configuration reaching (idx, parity). This is used to reconstruct the occupation reference later.
    p_rank = zeros(Int, N, W, 2, R) # stores the rank of the predecessor configuration that led to the r-th cheapest configuration reaching (idx, parity). This is used to reconstruct the occupation reference later.

    for k in 1:N # loop over the quasiparticle modes, adding one mode at a time to the DP table
        prev = cost
        cost = fill(Inf, W, 2, R) # reset the cost table for the next mode
        for idx in 1:W, parity in 1:2
            #=
                The configurations reaching (idx, parity) occur in 2 scenarios:

                1. those that leave mode k empty (already ranked at (idx, parity) in `prev`)
                2. those that occupy it (ranked at the predecessor state, plus Es[k]).

                Both lists are sorted, so merging their heads R times yields the R best of the union.
            =#
            idx0, par0 = idx - Q[k], 3 - parity  # predecessor: occupying one more quasiparticle flips the parity (1 based so 3 - parity gives correctly 1 (even) or 2 (odd))
            is_allowed = 1 <= idx0 <= W          # the predecessor has a valid DP index, so we can take it
            i = j = 1                            # merge heads into the skip list / the allowed list
            for r in 1:R
                a = prev[idx, parity, i] # the i-th cheapest configuration that leaves mode k empty
                b = (is_allowed && j <= R) ? prev[idx0, par0, j] + Es[k] : Inf # the j-th cheapest configuration that occupies mode k, if allowed
                (isfinite(a) || isfinite(b)) || break   # both lists exhausted
                # take the cheaper of the two, and save which one we took
                if a <= b
                    cost[idx, parity, r] = a
                    p_rank[k, idx, parity, r] = i
                    i += 1
                else
                    cost[idx, parity, r] = b
                    took[k, idx, parity, r] = true
                    p_rank[k, idx, parity, r] = j
                    j += 1
                end
            end
        end
    end

    target_index = idx_of(target)
    reachable = 1 <= target_index <= W &&
                isfinite(cost[target_index, parity_target + 1, 1])
    reachable || throw(ArgumentError(
        "target_Sz=$target_Sz is unreachable in parity sector $parity_sector; " *
        "the unconstrained reachable range is " *
        "[$(Sz_vac + lo / 2), $(Sz_vac + hi / 2)]",
    ))
    isfinite(cost[target_index, parity_target + 1, K]) || throw(ArgumentError(
        "target_state=$target_state does not exist in the Sz=$target_Sz, " *
        "parity=$parity_sector sector",
    ))

    # --- reconstruct the reference -----------------------------------------------------------
    occ_ref = zeros(Int, N)
    idx, parity, r = idx_of(target), parity_target + 1, K
    for k in N:-1:1
        t = took[k, idx, parity, r]
        r = p_rank[k, idx, parity, r]   # descend to the predecessor's rank before moving the state
        if t
            occ_ref[k] = 1 # occupy mode k
            idx -= Q[k] # move to the predecessor's Sz index
            parity = 3 - parity # flip parity when a mode is occupied
        end
    end

    # A selected state that is degenerate with the next one up makes the choice arbitrary, and the
    # amplitudes discontinuous from one write! to the next.
    e_sel = cost[idx_of(target), parity_target + 1, K]
    e_next = cost[idx_of(target), parity_target + 1, R]
    if isfinite(e_next) && abs(e_next - e_sel) < deg_warn_tol * max(1.0, maximum(abs, Es))
        @warn "select_occ_ref_by_target_Sz: the Sz=$(target_Sz), target_state=$(target_state) reference is degenerate with the next state of the sector. It is not unique and may jump between optimization steps."
    end

    return occ_ref
end

"""
    get_Sz_from_Γ(Γ, n_flavours)
    get_Sz_from_Γ(GS::GaussianState)

Returns the `⟨Ŝz⟩ = Σ_m s_m n_m` of a Gaussian state, from its covariance matrix.

In the Majorana (qq-ordered) convention we use, the parton mode occupations is given by:
```
    n_m = ⟨c†_m c_m⟩ = 1/2 - Γ[2m-1, 2m]
```

# Note:

This is an expectation value and it is a sharp quantum number only when the state actually sits in an
Sz sector e.g. was build using the `target_Sz` keyword.

"""
function get_Sz_from_Γ(Γ::AbstractMatrix{<:Real}, n_flavours::Int)
    N = size(Γ, 1) ÷ 2 # number of parton modes
    return sum(sz_per_mode(N, n_flavours)[m] * (0.5 - Γ[2m-1, 2m]) for m in 1:N)
end
get_Sz_from_Γ(GS::GaussianState) = get_Sz_from_Γ(GS.Γ, GS.n_flavours)


"""
    get_Γ_from_H_BdG(H_BdG::Hermitian, parity_sector; target_state=0, target_Sz=nothing, n_flavours=1) -> Γ, occ_ref

The covariance matrix `Γ` in the Majorana basis (qq-ordered) of the state that `select_quasiparticles` picks, and the occupations of its quasiparticles.
"""
function get_Γ_from_H_BdG(H_BdG::Hermitian, parity_sector::Int; kwargs...)
    quasiparticles, _, occ_ref = select_quasiparticles(H_BdG, parity_sector; kwargs...)
    return _covariance_matrix(quasiparticles), occ_ref
end

"""
    select_quasiparticles(H_BdG::Hermitian, parity_sector; target_state=0, target_Sz=nothing, n_flavours=1) -> quasiparticles, energies, occ_ref

Diagonalizes the Bogoliubov-de Gennes Hamiltonian matrix `H_BdG = [T D; D† -Tᵀ]` (qp-ordered, `2N x 2N`) and picks one of its states: the one with the parity `parity_sector` and, if it is given, the magnetization `target_Sz`. `target_state` counts the states of this sector from the lowest one.

Returns the operators that create or remove a quasiparticle on this state with their energies (see `GaussianLogGradientCache`), and the occupation `occ_ref` (0 or 1) of the quasiparticles in the state. For several flavours the quasiparticles have a definite Sz.
"""
function select_quasiparticles(
    H_BdG::Hermitian,
    parity_sector::Int;
    target_state::Int=0,
    target_Sz::Union{Nothing,Real}=nothing,
    n_flavours::Int=1,
)
    N = size(H_BdG, 1) ÷ 2
    target_state >= 0 || throw(ArgumentError(
        "target_state must be nonnegative, got $target_state",
    ))
    parity_sector in (0, 1) || throw(ArgumentError(
        "parity_sector must be 0 (even) or 1 (odd), got $parity_sector",
    ))
    n_flavours >= 1 || throw(ArgumentError(
        "n_flavours must be positive, got $n_flavours",
    ))
    N % n_flavours == 0 || throw(ArgumentError(
        "N=$N modes is not divisible by n_flavours=$n_flavours",
    ))

    E, M = bogoliubov(H_BdG; n_flavours)
    E, M = align_bogoliubov_to_Sz(H_BdG, E, M, n_flavours)

    parity_vac = getParity(_covariance_matrix(M[:, 1:N])) # parity of the vacuum of M
    occ_ref = if target_Sz === nothing
        nfill = mod(parity_sector + parity_vac, 2) + 2 * target_state
        nfill <= N || throw(ArgumentError(
            "target_state=$target_state is incompatible with parity_sector=" *
            "$parity_sector for N=$N",
        ))
        [k > N - nfill ? 1 : 0 for k in 1:N]
    else
        select_occ_ref_by_target_Sz(M, E, parity_sector, parity_vac, target_Sz, target_state, n_flavours)
    end
    # column k of M creates the quasiparticle k, column N + k removes it
    selected = [occ_ref[k] == 1 ? N + k : k for k in 1:N]
    return M[:, selected], E[selected], occ_ref
end

"""
    _covariance_matrix(annihilators)

The covariance matrix in the Majorana basis of the Gaussian state on which the operators `annihilators` give zero
(columns `(a, b)` for `Σ_m (a[m] f_m + b[m] f†_m)`, orthonormal).

The mode `m` has the two Majorana modes `γ_{2m-1} = f_m + f†_m` and `γ_{2m} = -i (f_m - f†_m)`, and
`Γ[j, k] = -(i/2) ⟨γ_j γ_k⟩` for `j ≠ k`. This matrix is real and antisymmetric, and `Γ[2m-1, 2m] = 1/2 - ⟨n_m⟩`.
With `Ψ = (f_1, ..., f†_1, ...)` and the matrix `R` of the operators, `⟨Ψ Ψ†⟩ = conj(R R†)`. So with the rows
`q_j` of the Majorana modes in the basis of these operators, `⟨γ_j γ_k⟩ = q_j · conj(q_k)`.

The matrix `Γ` of a `GaussianState` has `γ_{2m} = i (f_m - f†_m)` and `Γ[j, k] = (i/2) ⟨γ_j γ_k⟩` (see `get_correlators`).
This is the matrix for the complex conjugate of the annihilators, that is for its operators `quasiparticles` themselves.
"""
function _covariance_matrix(annihilators::AbstractMatrix{<:Number})
    n_modes = size(annihilators, 2)
    majorana_rows = Matrix{ComplexF64}(undef, 2n_modes, n_modes)
    for m in 1:n_modes
        f, f_dagger = view(annihilators, m, :), view(annihilators, n_modes + m, :)
        majorana_rows[2m-1, :] .= conj.(f) .+ conj.(f_dagger)
        majorana_rows[2m, :] .= im .* (conj.(f_dagger) .- conj.(f))
    end
    covariance_matrix = imag.(majorana_rows * adjoint(majorana_rows)) ./ 2
    return (covariance_matrix .- transpose(covariance_matrix)) ./ 2 # exactly antisymmetric
end

function transform_H_to_majorana_qq(H_BdG::AbstractMatrix)
    N = size(H_BdG, 1) ÷ 2

    # bring to qq-ordering
    perm = begin
        p = zeros(Int, 2N)
        p[1:2:2N] = 1:N
        p[2:2:2N] = N+1:2N
        p
    end
    H_qq = H_BdG[perm, perm]

    # Transform H from the Dirac basis to the Majorana basis (qq-ordered) using the transformation matrix Ω
    Ω0 = [1 1; im -im] ./ sqrt(2)
    Ω = kron(I(N), Ω0) # Extend to all sites

    H_majorana = Ω * H_qq * Ω'

    # Majorana generator
    h = 2 .* imag(H_majorana)

    return real.(h)
end

"""
    get_bogoliubov_blocks(M::AbstractMatrix)

Extract the `U` and `V` blocks from the Bogoliubov transformation matrix `M = [U conj(V); V conj(U)]`.
"""
function get_bogoliubov_blocks(M::AbstractMatrix)
    N = div(size(M, 1), 2)
    U = M[1:N, 1:N]
    V = M[N+1:end, 1:N]
    return U, V
end

"""
    residual_tol(A...)

ε-and-n-scaled tolerance for the decomposition residual checks in the Bogoliubov/Bloch-Messiah path
(LAPACK-style backward error): `c · n · ε · max(1, ‖A‖∞, ...)`, using the max-entry norm so the bound
tracks matrix size, floating-point precision, and operand scale instead of a fixed constant. 
The safety factor `c = 1e6` is deliberately generous: several residuals sit downstream of `eigen` on (near-)degenerate
spectra, which amplifies rounding well beyond the `n·ε` of a single backward-stable factorization. 
Real bugs (wrong sign/transpose/index) produce O(1) residuals, so the margin remains several orders of magnitude.

- Backward Stability: 
    LAPACK routines are mathematically designed to be backward stable. 
    This means they produce an answer x̂ that is the exact solution to a slightly perturbed system (A + E)x̂ = b + f.

- Motivation of all terms:
    - `n`: The size of the matrix. Larger matrices can accumulate more rounding errors.
    - `ε`: The machine epsilon for the floating-point type. This represents the relative precision of the floating-point representation.
    - `max(1, ‖A‖∞, ...)`: The maximum of 1 and the infinity norm of the matrix A. This scales the tolerance based on the magnitude of the matrix entries.
    - `c`: A safety factor to account for additional numerical errors that may arise in subsequent computations, especially when dealing with near-degenerate spectra.
        - The factor of 1e6 is chosen by trial and error / heuristics
        - Higher c values make the tolerance more loose, while lower values make it stricter.
        - Example: 
            - For a matrix A with size n=1000, machine epsilon ε≈1e-16 (for Float64), and ‖A‖∞≈10, the tolerance would be:
                - tol = 1e6 * 1000 * 1e-16 * max(1, 10) ≈ 1e-7
                - tol = 1e4 * 1000 * 1e-16 * max(1, 10) ≈ 1e-9
            - This means that if the residual of a computation is less than this value, it is considered acceptable.
        - For our degenerate / zero mode cases, we need a very loose tolerance to avoid false positives in the residual checks. 
            - If the tolerance is too strict, we may incorrectly flag a correct computation as having a large residual due to numerical noise.
"""
function residual_tol(As::AbstractMatrix...)
    T = promote_type(map(A -> real(float(eltype(A))), As)...)
    n = maximum(max(size(A)...) for A in As) # max(m, n) matches the perturbation bounds for rectangular operands
    scale = max(one(T), maximum(norm(A, Inf) for A in As))
    return 1e6 * n * eps(T) * scale
end

function _svd_robust(A)
    # LAPACK's divide-and-conquer SVD (gesdd, Julia's default) is unreliable on matrices whose
    # singular values are all equal, such as [X C(X)] in bogoliubov (nearly unitary, σ = 1): it
    # now and then fails to converge (LAPACKException(1)), and for some inputs it returns
    # singular vectors that are not orthogonal, without an error (12×12 mean field, 2026-10-24:
    # ‖U'U − 1‖ = 1). The input decides, the number of BLAS threads only changes which inputs
    # do it. QR iteration (gesvd) is correct on those inputs. So: gesdd, and if it throws or its
    # U or V is not orthogonal, gesvd, whose result is checked as well. Where gesdd is correct
    # the result is the same as before.
    orthonormal(F) = norm(F.U' * F.U - I, Inf) < residual_tol(F.U) &&
                     norm(F.V' * F.V - I, Inf) < residual_tol(F.V)
    F = try
        svd(A)
    catch err
        err isa LinearAlgebra.LAPACKException || rethrow()
        @warn "svd: gesdd did not converge (LAPACKException($(err.info))), using QR iteration"
        nothing
    end
    F !== nothing && orthonormal(F) && return F
    F === nothing || @warn "svd: gesdd returned non-orthogonal singular vectors, using QR iteration"
    F = svd(A; alg = LinearAlgebra.QRIteration())
    orthonormal(F) || error("svd: neither gesdd nor gesvd gave orthogonal singular vectors")
    return F
end

function _eigen_robust(H::Union{Hermitian,Symmetric})
    # Julia's default eigensolver (LAPACK syevr) can return eigenvectors that are not orthogonal if levels are
    # nearly equal: the deviation was up to 2e-4 for mean fields with zero modes (2026-12-15). The divide-and-conquer
    # solver (syevd) was orthogonal on all of them. So: syevr, and if its eigenvectors are not orthogonal, syevd, whose
    # result is checked as well. Where syevr is correct the result is the same as before.
    orthonormal(F) = norm(F.vectors' * F.vectors - I, Inf) < residual_tol(F.vectors)
    F = eigen(H)
    orthonormal(F) && return F
    @warn "eigen: syevr returned non-orthogonal eigenvectors, using divide and conquer (syevd)"
    F = Eigen(LinearAlgebra.LAPACK.syevd!('V', 'U', Matrix(H))...)
    orthonormal(F) || error("eigen: neither syevr nor syevd gave orthogonal eigenvectors")
    return F
end

# Levels below this share of the largest level can belong to the group of the zero modes (see `zero_mode_threshold`).
const SMALL_LEVEL = 1e-4

"""
    bogoliubov(H::Hermitian; n_flavours=1)

Return the spectrum and canonical transform that diagonalize the fermionic quadratic Hamiltonian `H`.

The Bogoliubov matrix `M = [U conj(V); V conj(U)]` satisfies `M' * H * M == diagm(vcat(E, -E))`, and the
returned vector `E` contains the positive eigenvalues in descending order.

Degenerate spectra are handled robustly by splitting the modes into two groups:

- **Nonzero modes** (`|E| > zero_tol`). Their `+E` / `-E` eigenspaces are distinct, but a near-degenerate
  `±E` pair at very small `|E|` is mixed by the eigensolver and would break the particle-hole pairing.
  We therefore orthogonalize `[X  C(X)]` through its SVD (polar) factor, which absorbs that mixing as a
  subspace rotation and restores the canonical structure.
- **Exact zero modes** (`|E| <= zero_tol`). Here `+E` and `-E` coincide, so `[X  C(X)]` becomes rank
  deficient and the SVD step is ill-defined. The zero-mode subspace is invariant under particle-hole
  conjugation, so we instead rebuild a particle-hole symmetric (Majorana) basis of it and pair the
  Majoranas into fermions. With several flavours (`n_flavours > 1`) the zero modes get a definite Sz.
  Levels that are small but not zero (see `zero_mode_threshold`) belong to this group as well. In the new basis `H` is a
  small matrix of the size of these levels. It is diagonalized on its own, so that they get their own energies, too.

This guarantees the canonical (anti)commutation relations by construction, so the resulting `M` is always a
valid Bogoliubov transformation and is well-conditioned for the subsequent Bloch-Messiah decomposition.
"""
function bogoliubov(H::Hermitian; n_flavours::Int=1)
    N = div(size(H, 1), 2)
    return _bogoliubov(H, sz_per_mode(N, n_flavours), 1e-11 * maximum(abs, H)) # the same floor as in zero_mode_threshold
end

# `charges` is the Sz of every mode. Entries of H up to `noise` count as rounding errors.
function _bogoliubov(H::Hermitian, charges::AbstractVector, noise::Real)
    N = div(size(H, 1), 2)
    has_charges = any(!iszero, charges)

    # Particle-hole conjugation C: [X_u; X_v] -> [conj(X_v); conj(X_u)]. C is the antiunitary
    # symmetry of the BdG Hamiltonian (C H C⁻¹ = -H): it maps an eigenvector at energy +E to
    # one at -E. Hence M = [X  C(X)], with X the N quasiparticle (creation) vectors built from
    # the non-negative part of the spectrum.
    _ph_conj(X) = vcat(conj.(X[N+1:end, :]), conj.(X[1:N, :]))

    E0, M0 = _eigen_robust(H)
    zero_tol = zero_mode_threshold(E0)

    # Split the spectrum into strictly positive modes and exact zero modes (|E| <= zero_tol).
    pos_idx = findall(>(zero_tol), E0)
    pos_idx = pos_idx[sortperm(E0[pos_idx]; rev=true)] # descending energy
    zero_idx = findall(x -> abs(x) <= zero_tol, E0)

    n_zero_pairs = N - length(pos_idx)
    @assert 2 * n_zero_pairs == length(zero_idx) "Zero-mode subspace has odd dimension ($(length(zero_idx))); adjust zero_tol=$zero_tol."

    # Nonzero modes: orthogonalize [X  C(X)] via its SVD (polar) factor. This is full rank away
    # from exact zero modes and robustly repairs near-degenerate ±E pairs that the eigensolver mixed.
    X = M0[:, pos_idx]
    if !isempty(pos_idx)
        F = _svd_robust(hcat(X, _ph_conj(X)))
        X = (F.U * F.V')[:, 1:length(pos_idx)]
    end

    if n_zero_pairs > 0
        Dblock = @view H[1:N, N+1:end]
        if maximum(abs, Dblock) < residual_tol(H)
            # Number-conserving Hamiltonian (no pairing, up to the tolerance of the unitarity check of M below: a larger
            # pairing must not be neglected here, or M fails that check): the zero modes are particle-hole *pairs*
            # ([u;0] particle / [0;v] hole), not genuine Majoranas. Treating them as Majoranas would mix
            # particle and hole and give a non-integer ⟨N⟩. Instead we keep them as ordinary single-particle
            # orbitals: take the particle u-vectors (an orthonormal basis of the upper block of the zero
            # subspace = ker(T)) and fill exactly half of the degenerate Fermi-level orbitals — the lower
            # half stay empty (particle modes), the upper half are occupied (their hole conjugates) — so the
            # Bogoliubov vacuum is the definite-N, particle-hole-symmetric half-filled ground state.
            Z = M0[:, zero_idx]
            u_basis = _svd_robust(Z[1:N, :]).U[:, 1:n_zero_pairs] # orthonormal particle orbitals
            orbital_charges = zeros(n_zero_pairs)
            if has_charges
                # With several flavours every orbital must have a definite Sz before one half is filled: a filled
                # mixture of up and down cannot be rotated into Sz eigenvectors afterwards. The orbitals are sorted
                # by Sz and every second one is filled, so that the spins are balanced.
                orbital_charges, W = _eigen_robust(Hermitian(u_basis' * Diagonal(charges) * u_basis))
                u_basis = u_basis * W
            end
            # Levels that are small but not zero: their orbitals are those of the hopping within the same Sz. A level
            # above zero stays empty and a level below zero is filled.
            levels = zeros(n_zero_pairs)
            hopping = u_basis' * H[1:N, 1:N] * u_basis
            if maximum(abs, hopping) > noise
                sz_doubled = round.(Int, 2 .* orbital_charges)
                for sector in unique(sz_doubled)
                    orbitals = findall(==(sector), sz_doubled)
                    levels[orbitals], W = _eigen_robust(Hermitian(hopping[orbitals, orbitals]))
                    u_basis[:, orbitals] = u_basis[:, orbitals] * W
                end
            end
            small = sort(findall(>(noise), abs.(levels)); by=k -> -abs(levels[k])) # descending energy
            exact = findall(<=(noise), abs.(levels))
            has_charges && (exact = exact[vcat(1:2:end, 2:2:end)])
            m = length(exact) ÷ 2
            particles = vcat(u_basis, zeros(eltype(u_basis), N, n_zero_pairs))
            X = hcat(X, (levels[k] > 0 ? particles[:, [k]] : _ph_conj(particles[:, [k]]) for k in small)...)
            X = hcat(X, particles[:, exact[1:m]], _ph_conj(particles[:, exact[m+1:end]]))
            mixed_levels = maximum(abs, Dblock) > noise
        else
            # Exact zero modes: the E = 0 eigenspace is mapped onto itself by C and makes [X  C(X)] rank
            # deficient, so we rebuild a particle-hole symmetric (Majorana) basis and pair them into fermions.
            Z = M0[:, zero_idx]
            if has_charges
                # Zero modes with a definite Sz ≠ 0 are no Majoranas: C maps the charge q to -q, so the modes with q > 0
                # and their C-images are already fermions. One of the two is taken in turn, so that the spins are balanced.
                # Only the modes with q = 0 (integer spin) are left for the Majorana basis. The charges are multiples of 1/2.
                Z = Matrix(qr(Z).Q)
                zero_mode_charges, W = _eigen_robust(Hermitian(Z' * Diagonal(vcat(charges, -charges)) * Z))
                Z = Z * W
                charged = Z[:, zero_mode_charges .> 1/4]
                X = hcat(X, charged[:, 1:2:end], _ph_conj(charged[:, 2:2:end]))
                Z = Z[:, abs.(zero_mode_charges) .< 1/4]
            end
            isempty(Z) || (X = hcat(X, _zero_mode_fermions(Z, _ph_conj)))
            mixed_levels = true
        end

        if mixed_levels
            block = length(pos_idx)+1:N
            X[:, block] = _split_small_levels(X[:, block], H, charges, noise)
        end
    end

    M = hcat(X, _ph_conj(X))

    # E = diag(M' H M) so that E[k] = -E[k+N] exactly.
    E = real.(diag(M' * H * M))

    # contains U'U + V'V = I and UᵀV + VᵀU = 0
    @assert norm(M' * M - I, Inf) < residual_tol(M) "Bogoliubov M is not unitary."

    return E, M
end

# The modes `X` were built as zero modes of `H`. In their basis `H` is a small BdG matrix. If its entries are larger than
# rounding errors, the levels are small but not zero, and `X` mixes them. Divided by its largest entry the matrix has
# levels of the order 1, so it is diagonalized like any other, and zero modes among larger levels are found again there.
function _split_small_levels(X::AbstractMatrix, H::Hermitian, charges::AbstractVector, noise::Real)
    N, n = length(charges), size(X, 2)
    M = hcat(X, vcat(conj.(X[N+1:end, :]), conj.(X[1:N, :]))) # [X  C(X)] as in _bogoliubov
    H_small = M' * H * M
    scale = maximum(abs, H_small)
    scale > noise || return X

    swapped = [n+1:2n; 1:n]
    H_small = (H_small + H_small') / (2 * scale) # exactly Hermitian and particle-hole symmetric
    H_small = (H_small - conj(H_small[swapped, swapped])) / 2
    isreal(H_small) && (H_small = real(H_small)) # a real Hamiltonian keeps real modes
    charges_small = [round(2 * dot([charges; -charges], abs2.(x))) / 2 for x in eachcol(X)] # multiples of 1/2
    _, M_small = _bogoliubov(Hermitian(H_small), charges_small, noise / scale)
    return M * M_small[:, 1:n]
end

"""
    zero_mode_threshold(E; rel_floor=1e-11, rel_ceiling=$SMALL_LEVEL)

Choose, from the spectrum `E` of a BdG Hamiltonian, the energy below which a mode is treated as a zero
mode. A fixed absolute tolerance is not generic and we use the meaningful scale: `‖H‖ ≈ maximum(|E|)`

# Keyword Arguments
- `E`: The spectrum of the BdG Hamiltonian.
- `rel_floor`: The relative tolerance below which a mode is considered a machine-zero.
- `rel_ceiling`: The relative tolerance above which a mode is considered part of the bulk spectrum.

# Example
```julia
E = [-1.0, -0.01, -0.00002, 0.00002, 0.01, 1.0]
```
Here, `maximum(|E|)=1.0`, so `rel_floor·‖H‖=1e-11` and `rel_ceiling·‖H‖=1e-4`.
This means that the mode at `±0.00002` is treated together with the zero modes (see `_split_small_levels`), while the modes at `±0.01` and `±1.0` are part of the bulk spectrum.

"""
function zero_mode_threshold(E::AbstractVector; rel_floor=1e-11, rel_ceiling=SMALL_LEVEL)
    scale = maximum(abs, E)
    scale == 0 && return float(one(scale))          # H ≡ 0: handled by the caller's even-count check
    a = sort(abs.(E))
    k = count(<(rel_ceiling * scale), a)            # number of near-zero candidates
    k == 0 && return rel_floor * scale              # gapped: only machine-zeros are zero modes
    while k < length(a) && a[k+1] - a[k] <= rel_floor * scale
        k += 1                                      # equal up to rounding (±E, degenerate levels): these stay together
    end
    bottom = k < length(a) ? a[k+1] : scale         # bottom of the bulk spectrum
    return sqrt(a[k] * bottom)                      # cut in the middle of the gap (log scale)
end

"""
    _zero_mode_fermions(Z, _ph_conj)

Build the fermionic zero-mode creation vectors, one per pair of the orthonormal zero-energy
eigenvectors stored as columns of `Z`. The zero-mode subspace is invariant under particle-hole
conjugation `C`, so we first construct a particle-hole symmetric (Majorana) basis `ω` satisfying
`C(ω) = ω`. The Majorana condition `A·conj(w) = w` is the `+1` eigenspace of the antiunitary involution
`T(w) = A·conj(w)`; representing `T` as a real symmetric involution on `(Re w, Im w)` lets us obtain that
basis exactly (to machine precision) and robustly via a single real symmetric eigendecomposition. The
Majoranas are then paired into complex fermions `c† = (γ₁ + i γ₂)/√2`, whose columns, together with their
`C`-images, satisfy the CAR exactly.
"""
function _zero_mode_fermions(Z::AbstractMatrix, _ph_conj)
    # Re-orthonormalize the zero-mode eigenvectors. For a degenerate eigenvalue cluster (all the
    # zero modes share E = 0), LAPACK's MRRR driver (syevr, used by `eigen` for real-symmetric
    # matrices) can return eigenvectors that span the correct subspace but are not mutually
    # orthonormal — by as much as ~1e-4 on some BLAS builds (e.g. OpenBLAS on Linux), while being
    # orthonormal to machine precision on others (Windows). Everything below assumes Z'Z = I (the
    # null space is exactly particle-hole invariant, so A is unitary only for orthonormal Z). A QR
    # orthonormalization preserves the span (Z stays in the null space) and makes the construction
    # platform independent.
    Z = Matrix(qr(Z).Q)
    # Particle-hole operator restricted to the zero-mode subspace (in the Z basis): a vector
    # ω with coordinates w is Majorana (C-real) iff A * conj(w) = w. A is symmetric unitary,
    # so T(w) = A * conj(w) is an antiunitary involution (T² = I).
    A = Z' * _ph_conj(Z)
    A = (A + transpose(A)) / 2 # enforce the exact symmetry expected of a PH involution
    @assert norm(A' * A - I, Inf) < residual_tol(A) "Particle-hole operator is not unitary on the zero-mode subspace."

    dim = size(A, 1)
    # Real representation of T on (Re w, Im w): writing w = wr + i·wi and A = Ar + i·Ai,
    # T(w) = (Ar·wr + Ai·wi) + i·(Ai·wr − Ar·wi), i.e. the real symmetric involution below.
    # Its +1 eigenspace (dimension `dim`) is exactly the orthonormal Majorana (C-real) basis.
    Ar, Ai = real.(A), imag.(A)
    Tmat = Symmetric([Ar Ai; Ai -Ar])
    F = _eigen_robust(Tmat)
    plus = findall(>(0), F.values) # eigenvalues are ±1; keep the C-real (+1) subspace
    @assert length(plus) == dim "Zero-mode real structure has wrong +1 multiplicity ($(length(plus)) vs $dim)."
    R = F.vectors[:, plus] # (2·dim) × dim, orthonormal real columns

    # Order the Majoranas so that each fermion below pairs a "real-type" mode (top block of R dominant,
    # giving a real B-column) with an "imaginary-type" mode (bottom block dominant, giving an i·real
    # B-column). For a real Hamiltonian Tmat is block diagonal, so every +1 eigenvector is purely [v;0]
    # or [0;w] and the two types come in equal number. Pairing one of each makes c† = (γ₁ + iγ₂)/√2 real,
    # which keeps the Bogoliubov M — and hence every amplitude ⟨s|ψ⟩ — real (up to one global phase).
    # The naive consecutive pairing instead mixes same-type Majoranas: the state stays physically real
    # (Γ is real) but ⟨s|ψ⟩ picks up spurious per-configuration phases, which surface as a complex local
    # energy once a (real) PEPS modulates the amplitudes and breaks the eigenstate cancellation.
    top = vec(sum(abs2, @view(R[1:dim, :]); dims=1))
    bot = vec(sum(abs2, @view(R[dim+1:end, :]); dims=1))
    real_cols = [j for j in axes(R, 2) if top[j] >= bot[j]]
    imag_cols = [j for j in axes(R, 2) if top[j] <  bot[j]]
    order = Int[]
    for k in 1:max(length(real_cols), length(imag_cols))
        k <= length(real_cols) && push!(order, real_cols[k])
        k <= length(imag_cols) && push!(order, imag_cols[k])
    end
    R = R[:, order]
    B = R[1:dim, :] .+ im .* R[dim+1:end, :] # orthonormal Majorana modes (columns, in Z basis)

    Zm = Z * B # Majorana zero modes in the original 2N-dimensional space

    # Pair consecutive Majoranas into fermionic creation operators c† = (γ₁ + i γ₂)/√2 (now real-type with
    # imaginary-type, see above).
    return (Zm[:, 1:2:end] .+ im .* Zm[:, 2:2:end]) ./ sqrt(2)
end

"""
    skew_canonical_form(P::AbstractMatrix)

Return a pair `(S, X)` where `X = transpose(S)*P*S` is the canonical form for `P` (See: https://doi.org/10.1007/BF02906230).
"""
function skew_canonical_form(P::AbstractMatrix)
    # Check skew-symmetry
    @assert norm(transpose(P) + P, Inf) < residual_tol(P) "P should be skew-symmetric"

    W = P'P
    @assert ishermitian(W)

    E, Φ = eigen(Hermitian(W); sortby = (x -> -real(x)))
    alphas = sqrt.(abs.(E))
    T = real(float(eltype(P)))
    alpha_scale = max(one(T), maximum(alphas))
    alpha_tol = 10sqrt(eps(T)) * alpha_scale
    basis_tol = 10sqrt(eps(T))

    # sort indices by magnitude descending to make pairing stable
    idx_sorted = sortperm(alphas, rev = true)
    nonzero_idx = [i for i in idx_sorted if !isapprox(alphas[i], 0.0; atol=alpha_tol)]
    zero_idx = [i for i in idx_sorted if isapprox(alphas[i], 0.0; atol=alpha_tol)]

    # ensure we have an even number of nonzero modes (otherwise pairing impossible)
    if isodd(length(nonzero_idx))
        error("skew_canonical_form: odd number of nonzero canonical values (check tolerance).")
    end

    # Initialize with zeros to safely allow projections
    S = zeros(eltype(P), size(P))
    pos = 1

    # build paired columns using Gram-Schmidt to safely handle degeneracies
    for i in nonzero_idx
        v = copy(Φ[:, i])

        # Project out all previously established basis vectors in S
        for prev in 1:(pos-1)
            v -= S[:, prev] * (S[:, prev]' * v)
        end

        # If the vector is fully spanned by previous pairs, skip it
        if norm(v) < basis_tol
            continue
        end

        v1 = v / norm(v)
        v2 = (P' * conj(v1)) / alphas[i]

        S[:, pos]   = v1
        S[:, pos+1] = v2
        pos += 2
    end

    # append nullspace vectors safely
    for idx in zero_idx
        v = copy(Φ[:, idx])
        for prev in 1:(pos-1)
            v -= S[:, prev] * (S[:, prev]' * v)
        end
        if norm(v) < basis_tol
            continue
        end
        S[:, pos] = v / norm(v)
        pos += 1
    end

    # enforce orthonormality (more stable with qr)
    Q = qr(S).Q
    S = Matrix(Q)

    # create canonical transformation X and zero small entries
    X = S' * P * conj(S)

    # permutation to have positive elements in the upper-right of each 2x2 block
    perm_mat = canonical_skew_permutation(X)
    X = perm_mat' * X * perm_mat
    S = S * perm_mat

    X[abs.(X) .< alpha_tol] .= 0.0

    return S, X
end

"""
    absorb_phases(S::AbstractMatrix, X::AbstractMatrix)

Adjust phases of the paired columns in `S` so that the corresponding canonical matrix `X` becomes real with
positive entries in its upper-right elements. Returns the modified `(S2, X2)` pair.
"""
function absorb_phases(S::AbstractMatrix, X::AbstractMatrix)
    S2 = copy(S)
    X2 = copy(X)
    tol_absorb = 1e-10

    n = size(X2,1)
    i = 1
    while i <= n-1
        x = X2[i, i+1]
        y = X2[i+1, i]
        # If already real with nonnegative value, skip
        if !(abs(imag(x)) ≈ 0 && real(x) >= 0)
            φ = angle(x)
            d = exp(1im * φ/2)          # uniform phase for the pair
            @views S2[:, i  ] .*= d
            @views S2[:, i+1] .*= d
            # Block transforms by conj(d)^2
            # After this, value becomes real ≈ |x|
            X2[i, i+1] = abs(x)
            X2[i+1, i] = -abs(x)
        end
        i += 2
    end
    max_imag = maximum(abs, imag(X2))
    if max_imag > tol_absorb
        @warn "absorb_phases: residual imaginary part in X2 exceeds tolerance" max_imag=max_imag tol=tol_absorb
    end
    # @assert isapprox(imag(X2), zeros(ComplexF64, n,n), atol=1e-10) "X2 should be real after phase absorption"

    return S2, real(X2)
end

"""
    canonical_skew_permutation(P::AbstractMatrix)

Return a permutation matrix that reorders 2×2 skew blocks so their upper-right elements have a nonnegative real part.
"""
function canonical_skew_permutation(P::AbstractMatrix)
    n = size(P,1)
    perm = collect(1:n)
    i = 1
    while i < n
        a = P[perm[i], perm[i+1]]
        b = P[perm[i+1], perm[i]]
        # Detect a 2×2 skew block (nonzero pair with b ≈ -a)
        if abs(a) > 0 && isapprox(b, -a; atol=1e-14, rtol=1e-10)
            # If real part of upper-right entry is < 0, swap the two indices
            if real(a) < 0
                perm[i], perm[i+1] = perm[i+1], perm[i]
            end
            i += 2
        else
            i += 1
        end
    end
    S = Matrix{eltype(P)}(I, n, n)
    return S[:, perm]
end

"""bloch_messiah_decomposition(M::AbstractMatrix)

Compute the Bloch–Messiah decomposition of the Bogoliubov transformation `M` and return the
left (`Dmat`), middle (`UV_mat`), and right (`Cmat`) blocks such that
`M ≈ Dmat * UV_mat * Cmat`.
"""
function bloch_messiah_decomposition(M::AbstractMatrix)
    N = div(size(M, 1), 2)

    U,V = get_bogoliubov_blocks(M)

    Q = conj.(V) * transpose(V)
    @assert norm(Q' - Q, Inf) < residual_tol(Q) "Q should be Hermitian"
    Q = Hermitian(Q) # enforce exact Hermiticity
    P = conj.(V) * transpose(U)

    @assert norm(transpose(P) + P, Inf) < residual_tol(P) "P should be skew-symmetric"
    P = (P - transpose(P)) / 2 # enforce exact skew-symmetry
    @assert norm(Q*P - P*conj.(Q), Inf) < residual_tol(Q, P) "Q*P != P*conj.(Q)"

    # Julia's default Hermitian eigensolver uses LAPACK's MRRR driver. For
    # highly degenerate Slater blocks it can return eigenvectors that span the
    # correct eigenspace but lose orthogonality by much more than machine
    # precision on some OpenBLAS builds. Bloch-Messiah requires a unitary B, so
    # use the divide-and-conquer driver, which is robust for these clusters.
    E_Q, B = LinearAlgebra.LAPACK.syevd!('V', 'U', Matrix(Q))
    permutation = sortperm(E_Q; rev=true)
    E_Q = E_Q[permutation]
    B = B[:, permutation]
    @assert norm(B' * B - I, Inf) < residual_tol(B)
    @assert norm(B * B' - I, Inf) < residual_tol(B)
    # Q_bar = real(B'*Q*B)
    P_bar = B'*P*conj.(B)
    @assert norm(P_bar + transpose(P_bar), Inf) < residual_tol(P_bar) "P_bar should be skew-symmetric"
    P_bar = (P_bar - transpose(P_bar)) / 2 # enforce exact skew-symmetry

    # Bring P_bar to canonical form by block-diagonalizing within degenerate subspaces of Q to avoid mixing
    # As P_bar is block diagonal
    #
    # `degeneracy_atol` groups the eigenvalues of Q into degenerate subspaces. Different LAPACK/BLAS
    # builds (OpenBLAS on Linux vs. Windows) resolve degenerate eigenvalues only to ~1e-10, so a tight
    # 1e-10 tolerance splits a structured degenerate block into 1×1 pieces on some platforms; those then
    # take the `S_sub = I` fallback and leave the real O(1) pairing un-canonicalized, giving a complex
    # Ubar/Vbar and a broken reconstruction (CI passed on Windows but failed on Ubuntu). The eigenvalues
    # of Q ∈ [0, 1] are either degenerate to ≲1e-10 or separated by ≳1e-5, so 1e-8 sits safely in between.
    degeneracy_atol = 1e-8

    # Partition the already-sorted Q spectrum into disjoint contiguous blocks.
    # Using `findall(isapprox(...), E_Q)` can produce overlapping blocks because
    # approximate equality is not transitive.
    q_blocks = UnitRange{Int}[]
    i = firstindex(E_Q)
    while i <= lastindex(E_Q)
        j = i
        while j < lastindex(E_Q) && isapprox(E_Q[j + 1], E_Q[j]; atol=degeneracy_atol, rtol=0)
            j += 1
        end
        push!(q_blocks, i:j)
        i = j + 1
    end

    S = zeros(ComplexF64, size(P_bar))
    for idx in q_blocks
        P_sub = P_bar[idx, idx] # Extract the sub-block corresponding to the eigenvalue
        if norm(P_sub, Inf) < residual_tol(P_bar)
            # P carries no useful pairing information in this degenerate block
            # (empty or fully occupied Slater block). The gauge is then completely
            # underdetermined, so we bypass the skew-canonical form routine and choose
            # a stable, default gauge S_sub = I to avoid numerical instability.
            S_sub = Matrix{ComplexF64}(I, length(idx), length(idx))
        else
            # P has structure, use it to fix the gauge.
            S_sub, X_sub = skew_canonical_form(P_sub) # Canonical form for this block
            S_sub, _ = absorb_phases(S_sub, X_sub)  # makes canonical blocks real
            @assert (norm(S_sub' * S_sub - I(length(idx)), Inf) < residual_tol(S_sub)) "Gauge fixing failed in a degenerate block."
        end
        S[idx, idx] = S_sub # Place the canonical transformation in the correct block of S
    end

    @assert norm(S' * S - I, Inf) < residual_tol(S)
    @assert norm(S * S' - I, Inf) < residual_tol(S)

    P_canonical = S' * P_bar * conj.(S)

    A = permute_zero_cols_to_end(P_canonical)
    @assert norm(A' * A - I, Inf) < residual_tol(A)
    @assert norm(A * A' - I, Inf) < residual_tol(A)

    D = B * S * A
    @assert norm(D' * D - I, Inf) < residual_tol(D) "D should be unitary"

    @assert norm(D'*P*conj(D) - D'*conj(V)*transpose(U)*conj(D), Inf) < residual_tol(D, P)

    F = MatrixFactorizations.rq(D' * U)
    R = Matrix(F.R)
    Q = Matrix(F.Q)
    # Ubar = R
    # C = Q

    # Fix phases so diagonal of R becomes positive real.
    d = diag(R)
    ph = similar(d)
    for i in eachindex(d)
        ph[i] = (abs(d[i]) > 0) ? d[i]/abs(d[i]) : one(d[i])   # unit-modulus (or 1 if zero)
    end
    Φ  = Diagonal(conj.(ph))            # multiply R on right by Φ to remove phases
    Rpos = R * Φ                        # now diagonal(Rpos) = abs.(d) ≥ 0 (real)
    Qnew = Φ' * Q                       # keep A invariant: (R Φ)(Φ' Q) = R Q
    Ubar = Rpos                         # Ū with positive diagonal
    C    = Qnew

    Vbar = transpose(D) * V * C'
    # @assert D'*conj(V)*transpose(U)*conj(D) ≈ D'*conj(V)*transpose(C)*conj(C)*transpose(U)*conj(D)
    # @assert D'*conj(V)*transpose(Q)*conj(Q)*transpose(U)*conj(D) ≈ D'*conj(V)*transpose(Q)*R

    # Canonicalize fully occupied Slater blocks (|v| = 1, hence u = 0). The RQ factorization
    # above is driven by U, which vanishes on these columns, so it leaves their gauge
    # undetermined and Vbar generically complex there. We identify the occupied columns (zero
    # Ubar column) and bring their Vbar sub-block to a real form via an SVD, absorbing the left
    # and right unitaries into D and C so that M = Dmat * UV_mat * Cmat stays invariant.
    # Only needed when the occupied block is still complex. The zero-mode fermions are now built so that
    # the whole decomposition is real for a real Hamiltonian (see `_zero_mode_fermions`), in which case
    # this block is already real and the SVD re-gauge below — which also assumes a clean square block —
    # must be skipped.
    occ = findall(j -> norm(@view Ubar[:, j]) < 1e-9, axes(Ubar, 2))
    if !isempty(occ) && maximum(abs, imag(@view Vbar[:, occ])) > 1e-9
        row_support = findall(i -> norm(@view Vbar[i, occ]) > 1e-9, axes(Vbar, 1))
        @assert length(row_support) == length(occ) "Occupied Slater block is not square; cannot canonicalize."
        Vblk = Vbar[row_support, occ]
        @assert norm(Vblk' * Vblk - I, Inf) < residual_tol(Vblk) "Occupied Slater block is not unitary."

        Fo = _svd_robust(Vblk) # Vblk = Fo.U * Diagonal(Fo.S) * Fo.V'
        D[:, row_support] = D[:, row_support] * conj(Fo.U) # rotate Vbar rows by Fo.U'
        C[occ, :] = Fo.V' * C[occ, :]                      # rotate Vbar columns by Fo.V
        Ubar = D' * U * C'
        Vbar = transpose(D) * V * C'
    end

    # Fix phases on identity block of Vbar
    diagV = diag(Vbar)
    id_cols = findall(x -> isapprox(abs(x), 1.0; atol=1e-10), diagV)
    if !isempty(id_cols)
        phase = ones(eltype(Vbar), size(Vbar, 2))
        for j in id_cols
            phase[j] = exp(-1im * angle(diagV[j]))
        end
        Phi = Diagonal(phase)

        #=
            Absorb these phases into Ubar and C to keep the overall transformation invariant:
                Ubar*C = (Ubar*Phi)*(Phi'*C)
                Vbar*C = (Vbar*Phi)*(Phi'*C)
        =#
        Ubar = Ubar * Phi
        Vbar = Vbar * Phi
        C = Phi' * C
    end

    @assert norm(C'C - I, Inf) < residual_tol(C)
    @assert norm(Q'Q - I, Inf) < residual_tol(Q)

    @assert norm(U - D*Ubar*C, Inf) < residual_tol(U) "Something went wrong with Bloch-Messiah decomposition for U"
    @assert norm(V - conj.(D)*Vbar*C, Inf) < residual_tol(V) "Something went wrong with Bloch-Messiah decomposition for V"

    # remove numerical noise. Ubar and Vbar are real by construction; the residual imaginary parts are
    # pure floating-point noise from the (complex) intermediate gauge rotations, bounded entrywise by the
    # ε-and-n-scaled residual tolerance.
    @assert maximum(abs, imag(Ubar)) < residual_tol(Ubar) "Ubar should be real (max imaginary entry $(maximum(abs, imag(Ubar))))"
    Ubar = real(Ubar)
    Ubar[abs.(Ubar) .< 1e-12] .= 0.0
    @assert maximum(abs, imag(Vbar)) < residual_tol(Vbar) "Vbar should be real (max imaginary entry $(maximum(abs, imag(Vbar))))"
    Vbar = real(Vbar)
    Vbar[abs.(Vbar) .< 1e-12] .= 0.0

    Dmat = [D zeros(N,N); zeros(N,N) conj.(D)]
    UV_mat = [Ubar Vbar; Vbar Ubar]
    Cmat = [C zeros(N,N); zeros(N,N) conj.(C)]

    @assert norm(M - Dmat * UV_mat * Cmat, Inf) < residual_tol(M) "Bloch-Messiah decomposition failed to reconstruct Bogoliubov transformation M"
    
    return Dmat, UV_mat, Cmat
end

"""permute_zero_cols_to_end(P::AbstractMatrix)

Return a permutation matrix that shifts zero-valued columns of `P` to the end while preserving the order of the others.
"""
function permute_zero_cols_to_end(P::AbstractMatrix)
    n = size(P,1)
    perm = collect(1:n)
    i = 1
    j = n
    while i < j
        if all(iszero, P[:, perm[i]])
            perm[i], perm[j] = perm[j], perm[i]
            j -= 1
        else
            i += 1
        end
    end
    A = Matrix{eltype(P)}(I, n, n)
    return A[:, perm]
end

"""get_mats_from_bloch_messiah(Dmat, UVmat, Cmat)

Extract the `D`, `Ubar`, `Vbar`, and `C` matrices from the doubled Bloch–Messiah blocks.
"""
function get_mats_from_bloch_messiah(Dmat, UVmat, Cmat)
    N = div(size(UVmat, 1), 2)

    Ubar = UVmat[1:div(size(UVmat, 1), 2), 1:div(size(UVmat, 2), 2)]
    Vbar = UVmat[div(size(UVmat, 1), 2)+1:end, 1:div(size(UVmat, 2), 2)]
    C = Cmat[1:div(size(Cmat, 1), 2), 1:div(size(Cmat, 2), 2)]
    D = Dmat[1:div(size(Dmat, 1), 2), 1:div(size(Dmat, 2), 2)]

    return D,Ubar,Vbar,C
end

"""truncated_bloch_messiah(Dmat,UVmat,Cmat)

Return a truncated decomposition that removes zero columns from the `Vbar` block, keeping compatible block structure.
"""
function truncated_bloch_messiah(Dmat,UVmat,Cmat)
    D,Ubar,Vbar,C = get_mats_from_bloch_messiah(Dmat, UVmat, Cmat)

    # Scale the cutoff to the active canonical columns. Near a Slater state,
    # leaked pairing can sit just above a fixed absolute threshold and make
    # every Pfaffian amplitude vanish after truncation.
    colmax = [maximum(abs, col) for col in eachcol(Vbar)]
    tol = max(1e-10, 1e-6 * maximum(colmax; init=0.0))
    zero_ind = findfirst(<(tol), colmax)

    if zero_ind === nothing
        return Dmat, UVmat, Cmat
    end

    D_prime = D[:, 1:zero_ind-1]
    Vbar_prime = Vbar[1:zero_ind-1, 1:zero_ind-1]
    Ubar_prime = Ubar[1:zero_ind-1, 1:zero_ind-1]
    C_prime = C[1:zero_ind-1, :]

    Dmat_prime = [D_prime zeros(size(D_prime)); zeros(size(D_prime)) conj.(D_prime)]
    UVmat_prime = [Ubar_prime Vbar_prime; Vbar_prime Ubar_prime]
    Cmat_prime = [C_prime zeros(size(C_prime)); zeros(size(C_prime)) conj.(C_prime)]

    return Dmat_prime, UVmat_prime, Cmat_prime
end

# ------------------------------------------------------------------------------------------------ #
#                               Optimization of only fermionic Gaussian states                     #
# ------------------------------------------------------------------------------------------------ #

"""
    get_optimal_gaussian_state(H::Union{ITensors.OpSum, Hermitian}, Lx, Ly; kwargs...) -> (GaussianState, E)

Returns the fermionic Gaussian state of lowest energy for the Hamiltonian `H` on an `Lx × Ly` lattice,
or the one of lowest energy in a given parity sector.

The energy of a Gaussian state is known in closed form (Wick's theorem), so nothing is sampled.
`H` can be quadratic or contain an interaction. For a quadratic `H` the result is its ground state.
For an interacting `H` the result is the best Gaussian approximation to its ground state, which is the
mean-field ground state of a family of quadratic Hamiltonians whose parameters are determined by the optimal covariance matrix.

# Arguments
- `H`: the Hamiltonian, as an `ITensors.OpSum` with the sites `(i, j)`, or as the qp-ordered BdG matrix
  `H_BdG = [T D; D† -Tᵀ]` of a quadratic Hamiltonian.
- `Lx`, `Ly`: the lattice size.

# Keyword arguments
- `parity_sector=nothing`: the parity sector of the returned state, 0 (even) or 1 (odd). With `nothing` it is the
  sector of lower energy. If both sectors have the same optimal energy (to `gradtol`), it is the even one. This
  happens with zero modes, and when a symmetry makes the two sectors equal (particle-hole symmetry on a lattice
  with an odd number of sites).
- `nstarts=5`: the number of random starting states per parity sector. The optimization can end in a local minimum, so the best result of several starts is kept.
  A warning is shown if the start that gave the best state of a sector stopped at `maxiter` before it converged.
  It is shown once per sector, not for every start. With a given `parity_sector` only this sector is checked,
  with `nothing` both are, because both energies decide which sector is returned.
- `gradtol=1e-8`: the tolerance of the optimization, passed to `optimize_gaussian_state`. It also sets the tolerances
  of the final check and of the detection of symmetry-broken states (see below).
- `return_all_symmetry_broken_states=false`: if `true`, all symmetry-broken states (see below) are returned, not only one.
- All other keyword arguments are passed to `optimize_gaussian_state`.

# Returns
- `GaussianState`: the optimal state. Its field `Γ` is the optimal covariance matrix. Its mean-field family has one
  on-site term per site and one hopping and one pairing per bond on which `H` acts (`build_H_BdG_from_bonds`).
  Its parameters `η` are those of the optimal state.
- `E::Float64`: the energy of the returned state for `H`, from Wick's theorem.

With `return_all_symmetry_broken_states=true` both are vectors, `(Vector{GaussianState}, Vector{Float64})`, with one
entry per symmetry-broken state. The first entry is the state returned without this keyword. For a unique optimum or a
continuous family of optimal states the vectors have length 1.

# Symmetry-broken states
The mean field can break a symmetry of `H`. Then there are several different optimal states, related by the symmetry,
and the ground state of `H` is closer to a superposition of them (see `GaussianSuperposition`). The starts of the
returned sector that reach its lowest energy (to `gradtol`) are compared. Two of them are the same state if their
covariance matrices agree to `sqrt(gradtol)`. There are three cases:
- All starts end in the same state: the optimum is unique.
- A few different states, each found by several starts: a broken discrete symmetry. These are the symmetry-broken
  states. Without `return_all_symmetry_broken_states` a warning is given and only the first of them is returned.
- Every start ends in a different state: the optimal states form a continuous family (zero modes, or a broken
  continuous symmetry). As for a unique optimum, one state is returned and there is no warning.
With too few starts a second state can be missed, or a discrete symmetry can look like a continuous family.

# Final check
The returned state is the lowest state of the mean-field Hamiltonian in the returned parity sector. In the sector of
lower energy this is its ground state, in the other sector it has one quasi-particle more. Its energy is compared
with the optimal energy of the sector. They have to agree to `gradtol` (relative to the energy if it is larger than 1).

The covariance matrices are not compared, because the optimal state need not be unique: with zero modes, filling one
costs nothing, and in the sector of higher energy the quasi-particle can often be an added or a removed particle.

If the energies do not agree:
- In the sector of lower energy an `ArgumentError` is thrown. Something went wrong during the optimization.
- In the sector of higher energy a warning is given and the state is returned. For an interacting `H` this is
  expected: the best state of this sector is usually not the lowest state of its own mean-field Hamiltonian there,
  so `GaussianState` cannot build it. The returned state has the asked parity and lies slightly above the optimum.
"""
function get_optimal_gaussian_state(
    H::Union{ITensors.OpSum, Hermitian},
    Lx::Int,
    Ly::Int;
    parity_sector::Union{Nothing,Int}=nothing,
    nstarts::Int=5,
    gradtol::Real=1e-8,
    return_all_symmetry_broken_states::Bool=false,
    optimizer_kwargs...,
)
    parity_sector in (nothing, 0, 1) || throw(ArgumentError(
        "parity_sector must be nothing, 0 (even) or 1 (odd), got $parity_sector",
    ))
    nstarts >= 1 || throw(ArgumentError("nstarts must be at least 1, got $nstarts"))
    N = Lx * Ly

    # 1. the quadratic part of H and the mean-field channels of its interaction
    H_mf, channels = decouple_Hamiltonian_into_mf_channels(H, Lx, Ly)

    # 2. the energy of a Gaussian state and its mean-field Hamiltonian as functions of its covariance matrix
    cost_function = build_cost_function(H_mf, channels)
    mean_field_hamiltonian = build_mean_field_hamiltonian(H_mf, channels)

    # 3. the best state of every parity sector over several random starts (index 1 = even, 2 = odd sector)
    # All starts are kept as well, to find the different states with the lowest energy below.
    Γ_sector = Vector{Matrix{Float64}}(undef, 2)
    E_sector = [Inf, Inf]
    convergence_sector = Vector{Any}(undef, 2)
    starts_sector = [Tuple{Float64,Matrix{Float64}}[] for _ in 1:2] # (energy, covariance matrix) of every start
    for parity in [0,1], _ in 1:nstarts # 0 = even, 1 = odd sector
        Γ0 = random_gaussian_covariance_matrix(N; parity)
        Γ, convergence = optimize_gaussian_state(cost_function, mean_field_hamiltonian, Γ0; gradtol, optimizer_kwargs...)
        E = cost_function(Γ)
        push!(starts_sector[parity+1], (E, Γ))
        if E < E_sector[parity+1]
            Γ_sector[parity+1], E_sector[parity+1], convergence_sector[parity+1] = Γ, E, convergence
        end
    end

    # The asked sector is kept, or the one of lowest energy. If both sectors have the same energy, this is the even one.
    # Equal energies happen with zero modes (filling one costs nothing but changes the parity) and by particle-hole symmetry.
    degenerate = abs(E_sector[1] - E_sector[2]) <= gradtol * max(1, abs(E_sector[1]))
    parity_lowest = degenerate ? 0 : argmin(E_sector) - 1
    parity_opt = parity_sector === nothing ? parity_lowest : parity_sector
    is_lowest_sector = degenerate || parity_opt == parity_lowest
    Γ_opt, E_opt = Γ_sector[parity_opt+1], E_sector[parity_opt+1]

    # A warning if the best state of a sector did not converge. Starts with a worse result do not matter, so there is
    # at most one warning per sector. With a given parity_sector only this sector is used. With `nothing` the energies
    # of both sectors decide which one is returned, so both are checked.
    for parity in (parity_sector === nothing ? (0, 1) : (parity_sector,))
        convergence = convergence_sector[parity+1]
        convergence.converged && continue
        @warn "The optimization of the best state of the $(parity == 0 ? "even" : "odd") parity sector did not converge. It stopped after $(convergence.iterations) iterations with the largest derivative $(convergence.largest_derivative) (gradtol = $gradtol). A larger maxiter may help."
    end

    # The different states among the starts of the returned sector that reached its lowest energy. The list starts with
    # Γ_opt, the state that is returned without return_all_symmetry_broken_states. Two starts are the same state if their
    # covariance matrices agree to sqrt(gradtol): an error of sqrt(gradtol) in the covariance matrix is an error of
    # gradtol in the energy, so the optimization fixes the covariance matrix only to this accuracy.
    Γ_lowest = [Γ for (E, Γ) in starts_sector[parity_opt+1] if E - E_opt <= gradtol * max(1, abs(E_opt))]
    Γ_different = [Γ_opt]
    for Γ in Γ_lowest
        if all(maximum(abs, Γ - Γ_known) > sqrt(gradtol) for Γ_known in Γ_different)
            push!(Γ_different, Γ)
        end
    end
    # A few states that several starts share: the mean field breaks a discrete symmetry of H. If every start ended in a
    # different state, the optimal states form a continuous family (zero modes, or a broken continuous symmetry). Then,
    # as for a unique optimum, only Γ_opt is used.
    symmetry_broken = 1 < length(Γ_different) < length(Γ_lowest)
    if symmetry_broken && !return_all_symmetry_broken_states
        @warn "The optimization found $(length(Γ_different)) different states with the lowest energy $E_opt. The mean field breaks a symmetry of the Hamiltonian, so the returned state is only one of them. Use return_all_symmetry_broken_states=true to get all of them."
    end
    Γ_returned = symmetry_broken && return_all_symmetry_broken_states ? Γ_different : [Γ_opt]

    # 4. the mean-field family on the sites and bonds of H, and its parameters at the optimum
    bonds = mean_field_bonds(H_mf, channels)
    H_BdG_func = (η, N) -> build_H_BdG_from_bonds(η, N, bonds)
    states = GaussianState[]
    energies = Float64[]
    for Γ in Γ_returned
        η = map_Γ_to_mean_field_params(Γ, H_mf, channels, bonds)

        # test if the lowest state of the mean field Hamiltonian in this sector has the optimal energy. This is its ground
        # state in the sector of lower energy, and the state with one quasi-particle more in the other sector.
        # The energies are compared and not the covariance matrices, because the optimal state need not be unique.
        # An error of sqrt(gradtol) in the covariance matrix is an error of gradtol in the energy.
        Γ_lowest_state = first(get_Γ_from_H_BdG(H_BdG_func(η, N), parity_opt))
        E_lowest_state = cost_function(Γ_lowest_state)
        ΔE = E_lowest_state - E_opt
        if abs(ΔE) > gradtol * max(1, abs(E_opt))
            if is_lowest_sector
                throw(ArgumentError(
                    "The ground state of the mean-field Hamiltonian does not have the optimal energy (difference $ΔE). Something went wrong during the optimization.",
                ))
            else
                # expected for an interacting H: the best state of the higher sector is usually not the lowest state
                # of its own mean-field Hamiltonian in that sector, so it cannot be built
                @warn "The best state of the $(parity_opt == 0 ? "even" : "odd") parity sector is not the lowest state of its mean-field Hamiltonian in this sector. The returned state is this lowest state. Its energy is $ΔE above the optimum $E_opt of the sector."
            end
        end

        # 5. Build the Gaussian state. It is the state checked above, so its energy is E_lowest_state.
        push!(states, GaussianState(H_BdG_func, N; η, parity_sector=parity_opt))
        push!(energies, E_lowest_state)
    end
    return return_all_symmetry_broken_states ? (states, energies) : (only(states), only(energies))
end

"""
    MeanFieldChannel

One way of pairing the four operators of the interaction term `V n_k n_l` (`k < l`) with Wick's theorem.
Its contribution to the energy of a Gaussian state is

- `channel = :hartree`:  `V ⟨n_k⟩ ⟨n_l⟩`
- `channel = :fock`:     `-V |⟨c†_k c_l⟩|²`
- `channel = :pairing`:  `V |⟨c_k c_l⟩|²`

# Fields
- `channel::Symbol`: `:hartree`, `:fock` or `:pairing`.
- `k::Int`, `l::Int`: the two modes of the interaction term.
- `V::Float64`: the strength of the interaction term.
"""
struct MeanFieldChannel
    channel::Symbol
    k::Int
    l::Int
    V::Float64
end

"""
    decouple_Hamiltonian_into_mf_channels(H, Lx, Ly) -> (H_mf, channels)

Mean-field decoupling of the Hamiltonian `H` with Wick's theorem.

`H` is an `ITensors.OpSum` or a qp-ordered BdG matrix. The site `(i, j)` of an `OpSum` is the mode `i + (j - 1) * Lx`
(column-major order, as in ITensors, see `col_major_site`). A BdG matrix is quadratic already and has no channels.

An `OpSum` can contain these terms, with a coefficient `α`:

| operators                            | meaning          | effect                                                      |
|--------------------------------------|------------------|-------------------------------------------------------------|
| `"N"` on site `k`                    | `α n_k`          | `T[k, k] += α`                                              |
| `"Cdag"` on `k`, `"C"` on `l`        | `α c†_k c_l`     | `T[k, l] += α`                                              |
| `"Cdag"` on `k`, `"Cdag"` on `l`     | `α c†_k c†_l`    | `D[k, l] += α` and `D[l, k] -= α`                           |
| `"C"` on `k`, `"C"` on `l`           | `α c_k c_l`      | checked against `D`: it must hold `D[l, k] = conj(α)`       |
| `"N"` on `k`, `"N"` on `l`           | `α n_k n_l`      | the three channels of the bond `(k, l)` with `V = α`        |

Every other term throws an `ArgumentError`. `H` has to be Hermitian: the hoppings and the pairings need their
Hermitian conjugate terms, and the on-site terms and the interactions need real coefficients.

# Returns
- `H_mf::Hermitian`: the quadratic part of `H` as the qp-ordered BdG matrix `[T D; D† -Tᵀ]`, which stands for
  `∑_kl T_kl c†_k c_l + ½ ∑_kl (D_kl c†_k c†_l + h.c.)`.
- `channels::Vector{MeanFieldChannel}`: the Hartree, the Fock and the pairing channel of every interaction term,
  ordered by the bond `(k, l)`. Empty for a quadratic `H`.
"""
function decouple_Hamiltonian_into_mf_channels(H::ITensors.OpSum, Lx::Int, Ly::Int)
    
    # mode of the lattice site `(i, j)` in column-major order (`col_major_site`), after checking that it is on the lattice
    function _mode_index(site, Lx::Int, Ly::Int)
        (site isa Tuple{Integer,Integer} && 1 <= site[1] <= Lx && 1 <= site[2] <= Ly) || throw(ArgumentError(
            "the site $site is not a site (i, j) of the $Lx × $Ly lattice",
        ))
        return col_major_site(Int(site[1]), Int(site[2]), Lx)
    end
    
    N = Lx * Ly

    T = zeros(ComplexF64, N, N)              # on-site terms and hoppings: ∑ T_kl c†_k c_l
    D = zeros(ComplexF64, N, N)              # pair creation:              ½ ∑ D_kl c†_k c†_l
    D_annihilation = zeros(ComplexF64, N, N) # the same matrix, read off the pair annihilation terms
    interactions = Dict{Tuple{Int,Int},Float64}() # V_kl n_k n_l with k < l

    for term in ITensors.terms(H)
        α = ITensors.coefficient(term)
        operators = ITensors.terms(ITensors.argument(term))
        names = Tuple(ITensors.which_op(operator) for operator in operators)
        modes = [_mode_index(ITensors.site(operator), Lx, Ly) for operator in operators]

        if names == ("N",)
            T[modes[1], modes[1]] += α
        elseif names == ("Cdag", "C")
            T[modes[1], modes[2]] += α
        elseif names == ("Cdag", "Cdag")
            # α c†_k c†_l = ½ (D_kl c†_k c†_l + D_lk c†_l c†_k) with D_kl = α = -D_lk
            k, l = modes
            D[k, l] += α
            D[l, k] -= α
        elseif names == ("C", "C")
            # α c_k c_l is the Hermitian conjugate of conj(α) c†_l c†_k, so it stands for D_lk = conj(α) = -D_kl.
            # D† in the BdG matrix contains this term already. It is only collected to check it against D below.
            k, l = modes
            D_annihilation[l, k] += conj(α)
            D_annihilation[k, l] -= conj(α)
        elseif names == ("N", "N")
            k, l = minmax(modes[1], modes[2])
            if k == l # n_k n_k = n_k
                T[k, k] += α
            else
                isreal(α) || throw(ArgumentError(
                    "interactions must be real, got $α for the term $(join(names, " ")) on the sites $(Tuple(ITensors.site.(operators)))",
                ))
                interactions[(k, l)] = get(interactions, (k, l), 0.0) + real(α)
            end
        else
            throw(ArgumentError(
                "the term $α × $(join(names, " ")) on the sites $(Tuple(ITensors.site.(operators))) cannot be decoupled: " *
                "only \"N\", \"Cdag\" \"C\", \"Cdag\" \"Cdag\", \"C\" \"C\" and \"N\" \"N\" are supported",
            ))
        end
    end
    
    isapprox(D, D_annihilation; atol=1e-10) || throw(ArgumentError(
        "the pairing terms are not Hermitian: every \"Cdag\" \"Cdag\" term needs its Hermitian conjugate \"C\" \"C\" term",
    ))
    isapprox(T, T'; atol=1e-10) || throw(ArgumentError(
        "T should be Hermitian: every hopping needs its Hermitian conjugate term and every on-site term a real coefficient",
    ))

    H_mf = Hermitian([T D; D' -transpose(T)])

    channels = MeanFieldChannel[]
    for (k, l) in sort!(collect(keys(interactions)))
        V = interactions[(k, l)]
        iszero(V) && continue
        for channel in (:hartree, :fock, :pairing)
            push!(channels, MeanFieldChannel(channel, k, l, V))
        end
    end

    return H_mf, channels
end

function decouple_Hamiltonian_into_mf_channels(H_BdG::Hermitian, Lx::Int, Ly::Int)
    N = Lx * Ly
    size(H_BdG) == (2N, 2N) || throw(DimensionMismatch(
        "H_BdG must be a 2N × 2N matrix with N = Lx * Ly = $N, got $(size(H_BdG))",
    ))

    # the BdG structure [T D; D† -Tᵀ] with an antisymmetric D
    T = H_BdG[1:N, 1:N]
    D = H_BdG[1:N, N+1:2N]
    tolerance = 1e-10 * max(1.0, maximum(abs, H_BdG))
    maximum(abs, H_BdG[N+1:2N, N+1:2N] + transpose(T)) <= tolerance || throw(ArgumentError(
        "H_BdG is not a BdG matrix [T D; D† -Tᵀ]: its lower right block is not -Tᵀ",
    ))
    maximum(abs, D + transpose(D)) <= tolerance || throw(ArgumentError(
        "H_BdG is not a BdG matrix [T D; D† -Tᵀ]: D is not antisymmetric",
    ))

    return H_BdG, MeanFieldChannel[]
end

"""
    mean_field_bonds(H_mf, channels) -> bonds

Returns the bonds `(k, l)` with `k < l` on which the Hamiltonian acts: the pairs of modes that are coupled by a
hopping or a pairing of `H_mf` or by an interaction term of `channels`. The mean-field Hamiltonian of every Gaussian
state has its hoppings and pairings on these bonds only.

# Arguments
- `H_mf::Hermitian`: the quadratic part of the Hamiltonian as a qp-ordered BdG matrix `[T D; D† -Tᵀ]`.
- `channels`: the channels of its interaction, as returned by `decouple_Hamiltonian_into_mf_channels`.

# Returns
- `bonds::Vector{Tuple{Int,Int}}`: the bonds, sorted by their distance `l - k` and then by `k`. A bond counts as
  coupled if `T[k, l]` or `D[k, l]` is not exactly zero, or if `channels` has an entry for it.

For the nearest-neighbour bonds of an `Lx × Ly` lattice this is the order of `build_general_H_BdG_2D_NN`: first all
bonds in x-direction (distance `1`), then all bonds in y-direction (distance `Lx`).
"""
function mean_field_bonds(H_mf::Hermitian, channels::AbstractVector{MeanFieldChannel})
    N = size(H_mf, 1) ÷ 2

    bonds = Set{Tuple{Int,Int}}()
    for k in 1:N, l in k+1:N
        hopping = H_mf[k, l]     # T[k, l]
        pairing = H_mf[k, N+l]   # D[k, l]
        if !iszero(hopping) || !iszero(pairing)
            push!(bonds, (k, l))
        end
    end
    for c in channels
        push!(bonds, minmax(c.k, c.l))
    end

    # use column-major order of the lattice (our convention): sort by distance l - k, then by k
    return sort!(collect(bonds); by=bond -> (bond[2] - bond[1], bond[1]))
end

"""
    build_H_BdG_from_bonds(η, N, bonds) -> H_BdG

Builds the qp-ordered BdG matrix `H_BdG = [T D; D† -Tᵀ]` of `N` modes with one on-site term per mode and one
hopping and one pairing per bond.

The parameters are ordered as `η = (on-site terms, hoppings, pairings)`, the hoppings and the pairings in the order
of `bonds`. With the on-site term `μ_k` of the mode `k` and the hopping `t` and the pairing `Δ` of the bond `(k, l)`,
the entries are

    T[k, k] = μ_k,    T[k, l] = t,    T[l, k] = conj(t),    D[k, l] = -Δ,    D[l, k] = Δ

These are the conventions of `build_general_H_BdG_2D_NN`. For the nearest-neighbour bonds of an `Lx × Ly` lattice in
the order of `mean_field_bonds`, both functions return the same matrix for the same `η`.

# Arguments
- `η::AbstractVector{<:Number}`: the `N + 2 * length(bonds)` mean-field parameters. Complex hoppings and pairings need
  a complex `η`.
- `N::Int`: the number of modes.
- `bonds`: the bonds `(k, l)` with `1 <= k < l <= N`, each of them once.

# Returns
- `H_BdG::Hermitian`: the BdG matrix of size `2N × 2N`.
"""
function build_H_BdG_from_bonds(η::AbstractVector{<:Number}, N::Int, bonds::AbstractVector{Tuple{Int,Int}})
    n_bonds = length(bonds)
    length(η) == N + 2 * n_bonds || throw(DimensionMismatch(
        "expected $(N + 2 * n_bonds) mean-field parameters for $N modes and $n_bonds bonds, got $(length(η))",
    ))
    allunique(bonds) || throw(ArgumentError("every bond must appear only once"))

    on_site = η[1:N]
    hoppings = η[N+1:N+n_bonds]
    pairings = η[N+n_bonds+1:end]

    T = zeros(eltype(η), N, N)
    D = zeros(eltype(η), N, N)
    for k in 1:N
        T[k, k] = on_site[k]
    end
    for (b, (k, l)) in enumerate(bonds)
        1 <= k < l <= N || throw(ArgumentError("the bond ($k, $l) is not a bond (k, l) with 1 <= k < l <= $N"))
        T[k, l] = hoppings[b]
        T[l, k] = conj(hoppings[b])
        D[k, l] = -pairings[b]
        D[l, k] = pairings[b]
    end

    return Hermitian([T D; D' -transpose(T)])
end

"""
    build_cost_function(H_mf, channels) -> cost_function

Returns the function `cost_function(Γ) -> E`, the energy of the Gaussian state with the covariance matrix `Γ`.
The quadratic part `H_mf` is linear in `Γ`. Each channel adds a product of two correlations, which are linear in `Γ` as well.

With the correlations `C[k, l] = ⟨c†_k c_l⟩` and `F[k, l] = ⟨c_k c_l⟩` of the state, the energy is

    E = ∑_kl T_kl C_kl + Re ∑_kl D_kl conj(F_lk) + ∑_channels E_channel

where `T` and `D` are the blocks of `H_mf = [T D; D† -Tᵀ]` and `E_channel` is given in `MeanFieldChannel`.

# Arguments
- `H_mf::Hermitian`: the quadratic part of the Hamiltonian as a qp-ordered BdG matrix.
- `channels`: the channels of its interaction, as returned by `decouple_Hamiltonian_into_mf_channels`.

# Returns
- `cost_function`: a function of the `2N × 2N` covariance matrix `Γ` (with `Γ² = -1/4`) that returns the real energy.
"""
function build_cost_function(H_mf::Hermitian, channels::AbstractVector{MeanFieldChannel})
    N = size(H_mf, 1) ÷ 2
    T = H_mf[1:N, 1:N]
    D = H_mf[1:N, N+1:2N]

    function cost_function(Γ::AbstractMatrix{<:Real})
        size(Γ) == (2N, 2N) || throw(DimensionMismatch(
            "Γ must be a $(2N) × $(2N) matrix, got $(size(Γ))",
        ))

        C, F = get_correlators(Γ)

        # quadratic part: ∑ T_kl ⟨c†_k c_l⟩ + ½ ∑ (D_kl ⟨c†_k c†_l⟩ + h.c.) with ⟨c†_k c†_l⟩ = conj(F[l, k]) = F'[k, l]
        E = real(sum(T .* C)) + real(sum(D .* F'))

        # interaction: the three Wick pairings of every term V n_k n_l
        for c in channels
            if c.channel == :hartree
                E += c.V * real(C[c.k, c.k]) * real(C[c.l, c.l])
            elseif c.channel == :fock
                E -= c.V * abs2(C[c.k, c.l])
            elseif c.channel == :pairing
                E += c.V * abs2(F[c.k, c.l])
            else
                throw(ArgumentError("unknown mean-field channel :$(c.channel), expected :hartree, :fock or :pairing"))
            end
        end

        return E
    end

    return cost_function
end

"""
    get_correlators(Γ) -> (C, F)

Returns the two-point correlations `C[k, l] = ⟨c†_k c_l⟩` and `F[k, l] = ⟨c_k c_l⟩` of the Gaussian state with the
covariance matrix `Γ`.

The Majorana operators are `γ_{2k-1} = c_k + c†_k` and `γ_{2k} = i (c_k - c†_k)`, so `c_k = (γ_{2k-1} - i γ_{2k}) / 2`,
and their correlations are `⟨γ_a γ_b⟩ = δ_ab - 2i Γ_ab`. Both `C` and `F` are linear in `Γ`.
"""
function get_correlators(Γ::AbstractMatrix{<:Real})
    N = size(Γ, 1) ÷ 2

    # the blocks of ⟨γ_a γ_b⟩ - δ_ab = -2i Γ_ab between the odd (γ_{2k-1}) and the even (γ_{2k}) Majorana operators
    odd, even = 1:2:2N, 2:2:2N
    Γ_oo = Γ[odd, odd]
    Γ_oe = Γ[odd, even]
    Γ_eo = Γ[even, odd]
    Γ_ee = Γ[even, even]

    C = (I - im * Γ_oo - Γ_oe + Γ_eo - im * Γ_ee) / 2
    F = (-im * Γ_oo - Γ_oe - Γ_eo + im * Γ_ee) / 2
    return C, F
end

"""
    build_mean_field_hamiltonian(H_mf, channels) -> mean_field_hamiltonian

Returns the function `mean_field_hamiltonian(Γ) -> H_MF`, the mean-field Hamiltonian of the Gaussian state with the
covariance matrix `Γ` as a qp-ordered BdG matrix `[T_MF D_MF; D_MF† -T_MFᵀ]`.

It is the Hamiltonian with two of the four operators of every interaction term replaced by their expectation value in
`Γ`, in all ways that Wick's theorem allows. To the quadratic part `H_mf`, every channel of a term `V n_k n_l` adds

- `channel = :hartree`:  the on-site terms `V ⟨n_l⟩ n_k + V ⟨n_k⟩ n_l`
- `channel = :fock`:     the hopping `-V ⟨c†_l c_k⟩ c†_k c_l + h.c.`
- `channel = :pairing`:  the pairing `V ⟨c_l c_k⟩ c†_k c†_l + h.c.`

To first order, the energy of the Hamiltonian changes with the state like the energy of its mean-field Hamiltonian,
`E(Γ + δΓ) - E(Γ) = ⟨H_MF⟩_{Γ + δΓ} - ⟨H_MF⟩_Γ`. This gives the derivative of `cost_function`.

# Arguments
- `H_mf::Hermitian`: the quadratic part of the Hamiltonian as a qp-ordered BdG matrix.
- `channels`: the channels of its interaction, as returned by `decouple_Hamiltonian_into_mf_channels`.
"""
function build_mean_field_hamiltonian(H_mf::Hermitian, channels::AbstractVector{MeanFieldChannel})
    N = size(H_mf, 1) ÷ 2
    T = H_mf[1:N, 1:N]
    D = H_mf[1:N, N+1:2N]

    function mean_field_hamiltonian(Γ::AbstractMatrix{<:Real})
        size(Γ) == (2N, 2N) || throw(DimensionMismatch(
            "Γ must be a $(2N) × $(2N) matrix, got $(size(Γ))",
        ))
        C, F = get_correlators(Γ)

        T_MF = Matrix{ComplexF64}(T)
        D_MF = Matrix{ComplexF64}(D)
        for c in channels
            k, l, V = c.k, c.l, c.V
            if c.channel == :hartree
                T_MF[k, k] += V * real(C[l, l])
                T_MF[l, l] += V * real(C[k, k])
            elseif c.channel == :fock
                T_MF[k, l] -= V * C[l, k]
                T_MF[l, k] -= V * C[k, l]
            elseif c.channel == :pairing
                D_MF[k, l] += V * F[l, k]
                D_MF[l, k] += V * F[k, l]
            else
                throw(ArgumentError("unknown mean-field channel :$(c.channel), expected :hartree, :fock or :pairing"))
            end
        end

        return Hermitian([T_MF D_MF; D_MF' -transpose(T_MF)])
    end

    return mean_field_hamiltonian
end

"""
    optimize_gaussian_state(cost_function, mean_field_hamiltonian, Γ0; method=:LBFGS, maxiter=1000, gradtol=1e-8) -> (Γ_opt, convergence)

Minimizes `cost_function` over the pure Gaussian states of the parity sector of `Γ0`.
All of them are rotations `rotate_Γ(Γ0, R)` of the start `Γ0` with an orthogonal matrix `R`, so the rotation `R` is
optimized, starting from the identity.

The slope of the energy along a rotation `Γ → e^{sX} Γ e^{-sX}` with a real antisymmetric matrix `X` is

    dE/ds = ¼ Tr(X [h, Γ])

where `h` is the mean-field Hamiltonian of `Γ` in Majorana form (`transform_H_to_majorana_qq`). The derivative of the
energy with respect to `R` follows as `¼ [Γ, h] R`. The state is stationary if `h` and `Γ` commute.

# Arguments
- `cost_function`: the energy `cost_function(Γ) -> E`, as returned by `build_cost_function`.
- `mean_field_hamiltonian`: the mean-field Hamiltonian `mean_field_hamiltonian(Γ) -> H_MF`, as returned by
  `build_mean_field_hamiltonian`.
- `Γ0`: the covariance matrix of the initial state.

# Keyword arguments
- `method=:LBFGS`: the optimization method. Only `:LBFGS` (from Optim.jl) is implemented.
- `maxiter=1000`: the maximal number of iterations.
- `gradtol=1e-8`: the optimization stops when the largest entry of the derivative with respect to `R` is below `gradtol`.

# Returns
- `Γ_opt`: the covariance matrix of the best state that was reached.
- `convergence`: a named tuple `(; converged, iterations, largest_derivative)`. `converged` is `false` if the
  optimization stopped at `maxiter`. `largest_derivative` is the largest entry of the derivative with respect to `R`
  at the end. No warning is shown, the caller decides what to do with it.
"""
function optimize_gaussian_state(
    cost_function::Function,
    mean_field_hamiltonian::Function,
    Γ0::AbstractMatrix{<:Real};
    method::Symbol=:LBFGS,
    maxiter::Int=1000,
    gradtol::Real=1e-8,
)
    # the rotation R stays orthogonal during the optimization (Stiefel manifold of orthogonal matrices).
    # After each step R is made orthogonal again with a Cholesky decomposition (:CholQR). Optim's default uses an SVD
    # (gesdd), which is unreliable for matrices whose singular values are all equal. :CholQR is also faster so the choice is clear.
    if method == :LBFGS
        optimizer = Optim.LBFGS(; manifold=Optim.Stiefel(:CholQR))
    else
        throw(ArgumentError("unknown optimization method :$method, only :LBFGS is implemented"))
    end

    # the energy and its derivative as functions of the rotation R
    energy(R) = cost_function(rotate_Γ(Γ0, R))
    function energy_derivative!(dE_dR, R)
        Γ = rotate_Γ(Γ0, R)
        h = transform_H_to_majorana_qq(Matrix(mean_field_hamiltonian(Γ)))
        dE_dR .= (Γ * h - h * Γ) * R ./ 4
        return dE_dR
    end

    R_start = Matrix{Float64}(I, size(Γ0)...)
    options = Optim.Options(; iterations=maxiter, g_abstol=gradtol)
    result = Optim.optimize(energy, energy_derivative!, R_start, optimizer, options)

    convergence = (; converged=Optim.converged(result), iterations=Optim.iterations(result), largest_derivative=Optim.g_residual(result))

    Γ_opt = rotate_Γ(Γ0, Optim.minimizer(result))

    # parity cannot change during optimization, but check anyway
    getParity(Γ_opt) == getParity(Γ0) || error("the optimization changed the fermion parity of the state")
    return Γ_opt, convergence
end

"""
    rotate_Γ(Γ, R) -> R Γ Rᵀ

Rotates the Majorana operators of the Gaussian state with the covariance matrix `Γ` by the real orthogonal matrix `R`.
The result is the covariance matrix of a Gaussian state again. A rotation with `det(R) = 1` keeps the parity.
"""
function rotate_Γ(Γ::AbstractMatrix{<:Real}, R::AbstractMatrix)
    isreal(R) || throw(ArgumentError("R must be real"))
    transpose(R) * R ≈ I || throw(ArgumentError("R must be orthogonal"))

    Γ_rotated = R * Γ * transpose(R)
    return (Γ_rotated - transpose(Γ_rotated)) / 2 # the rotation keeps Γ antisymmetric only up to rounding errors
end

"""
    random_gaussian_covariance_matrix(N; parity=0) -> Γ

Returns the covariance matrix `Γ` of a random pure Gaussian state of `N` modes in the parity sector `parity`
(`0` = even, `1` = odd).

The state is a random rotation `rotate_Γ(Γ_ref, R)` of a reference state `Γ_ref`: the vacuum in the even sector,
and the vacuum with the last mode occupied in the odd sector. `R` is uniformly distributed over the rotations with
`det(R) = 1`.
"""
function random_gaussian_covariance_matrix(N::Int; parity::Int=0)
    parity in (0, 1) || throw(ArgumentError("parity must be 0 (even) or 1 (odd), got $parity"))

    # reference state: Γ[2k-1, 2k] = 1/2 for an empty mode and -1/2 for an occupied mode
    Γ_ref = zeros(2N, 2N)
    for k in 1:N
        occupied = parity == 1 && k == N
        Γ_ref[2k-1, 2k] = occupied ? -0.5 : 0.5
        Γ_ref[2k, 2k-1] = -Γ_ref[2k-1, 2k]
    end

    # random orthogonal matrix from the QR decomposition of a Gaussian random matrix
    Q, upper = qr(randn(2N, 2N))
    R = Matrix(Q) * Diagonal(sign.(diag(upper)))
    if det(R) < 0 # a reflection would change the parity
        R[:, 1] .*= -1
    end

    return rotate_Γ(Γ_ref, R)
end

"""
    map_Γ_to_mean_field_params(Γ, H_mf, channels, bonds) -> η

Returns the parameters `η` of the mean-field family `build_H_BdG_from_bonds(η, N, bonds)` for which
`build_H_BdG_from_bonds(η, N, bonds)` is the mean-field Hamiltonian of the Gaussian state with the covariance matrix
`Γ`, for the Hamiltonian with the quadratic part `H_mf` and the interaction channels `channels`.

The optimal state is an eigenstate of its own mean-field Hamiltonian, i.e. of the Hamiltonian with two of the four
operators of each interaction term replaced by their expectation value in `Γ`. `η` are the entries of this
Hamiltonian: its on-site terms, and its hoppings and pairings on `bonds`.

A `GaussianState` built from `η` is the lowest state of this Hamiltonian in its parity sector: the ground state, or
the ground state with one quasi-particle in the lowest level if the ground state has the other parity. For a
quadratic Hamiltonian this is the optimal state. For an interacting Hamiltonian the optimal state can have its
quasi-particle in a higher level, because the mean-field Hamiltonian depends on the state and the energy is not the
sum of the level energies. Then the `GaussianState` built from `η` is not the optimal state.

# Arguments
- `Γ`: the covariance matrix of the optimal Gaussian state.
- `H_mf::Hermitian`: the quadratic part of the Hamiltonian as a qp-ordered BdG matrix.
- `channels`: the channels of its interaction, as returned by `decouple_Hamiltonian_into_mf_channels`.
- `bonds`: the bonds of the mean-field family, as returned by `mean_field_bonds`.

# Returns
- `η`: the `N + 2 * length(bonds)` parameters in the order `(on-site terms, hoppings, pairings)`. It is a real vector
  if the imaginary parts of all hoppings and pairings are below `1e-6` times the largest parameter, and a complex
  vector otherwise.
"""
function map_Γ_to_mean_field_params(
    Γ::AbstractMatrix{<:Real},
    H_mf::Hermitian,
    channels::AbstractVector{MeanFieldChannel},
    bonds::AbstractVector{Tuple{Int,Int}},
)
    N = size(H_mf, 1) ÷ 2
    H_MF = build_mean_field_hamiltonian(H_mf, channels)(Γ)

    # the entries of H_MF = [T D; D† -Tᵀ] in the conventions of build_H_BdG_from_bonds
    on_site = [H_MF[k, k] for k in 1:N]          # T[k, k]
    hoppings = [H_MF[k, l] for (k, l) in bonds]    # T[k, l]
    pairings = [-H_MF[k, N+l] for (k, l) in bonds] # -D[k, l]
    η = ComplexF64[on_site; hoppings; pairings]

    # a real mean-field Hamiltonian gets real parameters; its imaginary parts are only the error of the optimization
    if maximum(abs, imag(η)) <= 1e-6 * maximum(abs, η)
        return real(η)
    end
    return η
end