#=
    Gutzwiller projected Gaussian states (GWGS) of spins 1/2: amplitudes, log-derivatives and direct sampling.

    Names. Every spin is written with two fermions (partons) on its site. The Gaussian state of the partons is called
    GS in all comments of this file and `parent` in the names of the code (`state.parent`, `SlaterParent`,
    `build_parent`). The GWGS is the GS without every configuration that does not have exactly one parton on every
    site. An up parton is the spin 0, a down parton the spin 1.

    Numbering of the modes. The partons have 2N modes in the interleaved basis (1↑, 1↓, 2↑, 2↓, ...): the mode 2l-1 is
    the up and the mode 2l the down parton of the site l. A configuration given as a matrix is read in column-major
    order, as everywhere in the package. Inside a sweep a site is named by its position: the site at the position k is
    the k-th that is drawn.

    The two pictures. The kind of the GS chooses one of them (`_picture`).
    - Particle-hole picture, for a GS that conserves Sz (`ParticleHoleParent`). The map d_l = f†_{l↓} of the down
      partons turns the GS into a Slater determinant in the 2N modes (l, ↑) and (l, d): the mode 2l-1 is the up parton
      and the mode 2l the hole of the down parton of the site l. Spin up on the site l means that both modes of the
      site are full, spin down that both are empty. A site with exactly one parton has both modes full or both empty.
      A site with no parton or with two has one mode full and one empty. The state is given by its correlation matrix
      C (2N × 2N, a projector: C = Φ Φ† with the occupied orbitals Φ; real and symmetric for a real GS, Hermitian for
      a complex one). All amplitudes and weights are determinants.
    - Majorana picture, for every other GS (`SlaterParent`, `PairedParent`). The state is given by the matrix G = 2Γ
      with the covariance matrix Γ of its 4N Majorana modes (see `_covariance_matrix`). G is real and antisymmetric
      for every GS, also for one with complex parameters, and G² = -1. The site at the position k has the modes 4k-3
      to 4k: two of its up parton and two of its down parton. The weights are Pfaffians, and the probability of a pair
      of sites is a Pfaffian of an 8 × 8 block, so this picture is about 5 times slower. (The Γ of the project report
      has no factor 1/2: it is this G, up to the convention for the signs of its entries.)
    Both pictures take the same steps with the same code. They differ in the block of one site (2 × 2 or 4 × 4): the
    section "Proposal: the block of one site" holds the few functions of such blocks that every picture supplies.

    The proposal of the direct sampling. The spins are drawn site by site. At the position k the proposal gives a
    weight to spin up and to spin down:

        weight(spin) = norm of the GS with the spins drawn so far and with one parton on each of these sites
                       × factor F_k from the sites not drawn yet.

    The exact conditional probability of the GWGS would need the probability that all sites not drawn yet hold exactly
    one parton, which has no closed form. Three steps replace it, and two more are for a PEPS that is sampled with the GWGS:
    1. The tilt (`tilt_gaussian_state`, setting `tilt`). Before the sweep the GS is multiplied by an operator on every
       site that does not change the projected state, such that every site holds one parton on average.
    2. The factor F_k (`_strongest_pairs`, `_log_pair_factor!`, setting `partners_per_site`). It estimates the
       probability above from single sites and from pairs of sites: every site with the partners it is correlated with
       most strongly.
    3. The tilt update (`_update_tilt!`, setting `tilt_update_sites`). After a spin is fixed, the tilt of the few
       undrawn sites that are furthest from one parton on average is corrected by one Newton step.
    4. The field (`_with_field`, setting `peps_field`). A PEPS that is sampled together with the GWGS prefers one of
       the two spins on every site. This is put into the GS before the sweep as a field per site. The weight of a spin
       divides the field of its own site out again, because the PEPS already contains this site itself.
    5. The message (`column_links`, setting `peps_message`). The PEPS weighs a spin with its |amplitude|², summed over all
       spins that are not drawn yet. Without the message they all have the same weight in this sum. With it the spins of
       the row that is drawn and of the next row have the weights that the GS gives them, as a chain: the spins of a
       column depend on those of the columns next to it. The field of step 4 is taken out of these weights, because the
       PEPS contains it already. The sum is divided by the sum of the weights alone, with the field in them. On average one
       spin of a sample is drawn with the steps 1 to 4 alone, because the truncated sum of the PEPS can be wrong for a spin
       (see `get_sample`).
    All five change only how the samples are drawn. The amplitudes of the state and the importance weights stay exact.

    The tilt operator. The isospin of a site is τ = ψ† σ ψ with ψ = (f_↑, f†_↓) and the Pauli matrices σ:
    τ_z = n_↑ + n_↓ - 1 counts the partons, τ_x and τ_y create and remove a pair of partons on the site. The isospin is
    zero on a site with exactly one parton. So the operator

        ∏_l exp(-λ_l · τ_l / 2)

    with any real vectors λ_l does not change the projected state: this is the tilt. The code uses this sign
    everywhere. The project report writes exp(+λ·τ/2), so its λ has the opposite sign. For a real GS only τ_z and τ_x
    have a mean, and τ_y decouples from them: the real code of the particle-hole picture uses two components, its
    complex code and the Majorana picture all three.

    The data of a sweep. `build_sweep_start` builds the GS as it enters a sweep (field, tilt, order of the sites, pairs
    of F_k) as a `GutzwillerSweepStart`. It is never changed afterwards, all threads read it, and the state keeps it
    until the next `write!`, or until a sample asks for another order of the sites or for other settings. Every sample
    makes its own `GutzwillerSamplingCache` from it, with its own work space (`SweepWork`).
=#

###########################################################################################################
# Constants
#
# Every number of this file that is not part of a formula stands here, with what it does and why it has this value.
# "Not tuned" is short for: the value was chosen when the method was developed and was not tuned again.

# ---- defaults of the settings of the state: only the two public constructors use them ----

# Partners of every site in the factor F_k (step 2). Measured on the flux state of the triangular lattice: more than
# 3 partners give less, because pairs that overlap correct the same correlation several times.
const DEFAULT_PARTNERS_PER_SITE = 3

# Sites of the tilt update after every drawn spin (step 3). Measured at 12x12 before the sweep was made faster and
# without the message (step 5): with a PEPS the share of effective samples rises from 30.7 % to 40.1 %, for 8 ms more per
# sample of 80 to 85 ms. For the state alone the sweep is the whole cost, and fewer sites give more effective samples per
# second: 84 with 0 sites and 74 with 1 site against 49 with 3 sites.
const DEFAULT_TILT_UPDATE_SITES = 3

# Smallest gap of the partons in units of the width of their spectrum, and largest pairing that counts as none, in
# units of the largest entry of the Hamiltonian. Not tuned.
const DEFAULT_GAP_TOLERANCE = 1e-8

# ---- the GS of the partons ----

# Largest entry of the parton Hamiltonian that changes Sz, in units of its largest entry (at least 1), up to which the
# Hamiltonian counts as conserving Sz. It decides between the particle-hole and the Majorana picture. The amplitudes
# do not jump at the threshold: measured, a field of 1e-13 that breaks Sz (particle-hole picture) and one of 1e-11
# (Majorana picture) give the same amplitudes to 5e-15.
const SZ_CONSERVATION_TOLERANCE = 1e-12

# A Fermi level below this share of the width of the spectrum counts as zero. A Hamiltonian with particle-hole
# symmetry has its Fermi level at zero, and rounding must not shift it. Without this constant (measured at 4x4 and 6x6,
# hopping only) the orbitals of the degenerate levels come out in another basis, and every amplitude changes by one
# common phase.
const _ZERO_FERMI_LEVEL = 1e-12

# `target_Sz` of a Gaussian state must give a whole number of up spins. It is a multiple of 1/2 up to rounding: this
# is the largest distance from a whole number that counts as rounding.
const SECTOR_ROUNDING_TOLERANCE = 1e-8

# ---- parameters and log-derivatives ----

# Largest imaginary part of a log-derivative that counts as rounding when the log-derivatives go into a real vector,
# in units of the largest log-derivative (at least 1). Measured for a real GS that does not conserve Sz: 7e-16.
const REAL_GRADIENT_TOLERANCE = 1e-10

# ---- the tilt before the sweep (step 1, tilt_gaussian_state) ----

# The Newton iteration of the tilt stops when the largest mean isospin of a site is below TILT_TOLERANCE, or after
# TILT_MAX_STEPS steps. Directions in which the covariance of the isospins is below TILT_EIGENVALUE_CUT are left out
# of a step: they do not fluctuate (a GS without pairing has a fixed number of partons). The three values are not
# sensitive: a tilt changes only the proposal and never the projected state, whether it has converged or not.
const TILT_TOLERANCE = 1e-10
const TILT_MAX_STEPS = 60
const TILT_EIGENVALUE_CUT = 1e-9

# A Newton step of the tilt is shortened so that none of its components exceeds TILT_LARGEST_STEP. Then it is halved
# until the largest mean isospin decreases. Once less than the share TILT_SMALLEST_STEP_SIZE of the step is left, it
# is taken as it is. Not tuned.
const TILT_LARGEST_STEP = 2.0
const TILT_SMALLEST_STEP_SIZE = 1e-4

# Largest mean isospin of a site that the tilt may leave without a warning. Not tuned.
const TILT_WARNING_THRESHOLD = 1e-5

# ---- the sweep ----

# A spin whose probability in the GS (with tilt and field) is below this floor gets no weight and cannot be drawn,
# although its amplitude need not be zero. Measured: nothing is lost for an ordinary GS, 3e-10 to 4e-9 of the weight
# if one site is almost empty, and a GS with fewer than 1e-13 partons on a site cannot be sampled at all. Not tuned.
# The probabilities of the message (step 5) are raised to this floor instead, because the message divides by them. And
# `sample_ρr` counts a spin as excluded by the PEPS if its weight there is below this share of the weight of the other spin
# (with 32-bit numbers below 100 eps of it, which is more).
const PROBABILITY_FLOOR = 1e-13

# Smallest probability of one parton on a site, and on both sites of a pair, that the factor F_k uses. It keeps the
# logarithm finite for a site that cannot hold one parton. It is the smallest normal number.
const WEIGHT_FLOOR = floatmin(Float64)

# Two partners of a site count as equally strong if their strengths differ by less than this share of the largest
# strength of the site (see _strongest_pairs). Rounding errors of the strengths are of the order 1e-15.
const PAIR_STRENGTH_TIE = 1e-8

# Two undrawn sites count as equally far from one parton if their squared mean isospins differ by less than this share
# of the largest one (see _select_largest!). The tilt update then takes the site that is drawn earlier. Sites that
# are equal by the symmetry of the lattice differ by rounding only, of the order 1e-15. Without the rule rounding
# chose among them, and one unit of rounding in the start matrix moved the log of the proposal by percent.
const SQUARED_ISOSPIN_TIE = 1e-8

# Added to the fluctuation of every isospin in the tilt update (step 3). It keeps the covariance of the isospins
# positive definite for a site with a fixed isospin, so that the Cholesky factorization of the Newton step exists.
# The tilt before the sweep diagonalises its covariance and leaves such directions out instead (TILT_EIGENVALUE_CUT).
# Not tuned.
const ISOSPIN_COVARIANCE_SHIFT = 1e-6

# The Newton step of the tilt update is shortened so that none of its components exceeds this. The tilt before the
# sweep allows more (TILT_LARGEST_STEP) because it tests every step and halves it; the tilt update takes its one
# step untested. Not tuned.
const TILT_UPDATE_LARGEST_STEP = 1.0

# Half of the range of the exponents of a Float64. A product of positive factors is kept as mantissa × 2^exponent
# (see _times): while the mantissa and the next factor are in this range, their product cannot overflow or underflow.
const PRODUCT_RANGE = 2.0^512

# Stands for "the number of up spins is not fixed" in the start data of a sweep. A plain number, so that the sweep
# reads an Int and no Union.
const UP_SPINS_NOT_FIXED = -1

# ---- speed only: every value gives the same samples up to rounding ----

# Rank of the changes that are collected before they are applied to the matrix of the sweep in one step. Every read of a
# column pays for all collected changes, and the flush costs the same per unit of rank at every rank. Measured per
# sweep at 12x12 for the ranks 16 / 32 / 48: 6.49 / 6.52 / 6.73 ms in the particle-hole picture and 32.7 / 31.0 / 33.2 ms
# in the Majorana picture, where one site alone has the rank 16.
const PENDING_RANK = 16

# Number of column blocks of the flush. With more blocks less of the upper triangle is computed for nothing, and every
# block is one more product. Measured in the particle-hole picture: 4 and 8 blocks are equally fast at 8x8 and at 12x12.
const FLUSH_COLUMN_BLOCKS = 4

###########################################################################################################
# The state

"""
    AbstractGutzwillerParent

The GS of the partons of a [`GutzwillerProjectedState`](@ref): a [`SlaterParent`](@ref), a [`PairedParent`](@ref) or a
[`ParticleHoleParent`](@ref). The three types are defined in the next section. The state names them by this type.
"""
abstract type AbstractGutzwillerParent end

"""
    AbstractGutzwillerSweepStart

The GS at the beginning of a sweep of the direct sampling: a [`GutzwillerSweepStart`](@ref). That type is defined with
the proposal, further down. The state names it by this type.
"""
abstract type AbstractGutzwillerSweepStart end

"""
    GutzwillerProjectedState

A struct representing a Gutzwiller projected Gaussian state (GWGS) of spins 1/2.

Every spin is written with two fermions (partons) on its site, in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`: the
mode `2l-1` is the up and the mode `2l` the down parton of the site `l`. The partons are in a Gaussian state (GS).
The projection keeps the configurations with exactly one parton on every site: an up parton is the spin `0`, a down
parton the spin `1`. The state is not normalized.

The GS is the ground state of a parton Hamiltonian `H_BdG_func(η, 2N)`, or it is given by occupied orbitals alone.
The field `parent` holds it, in one of three forms:
- [`ParticleHoleParent`](@ref) if the Hamiltonian conserves Sz. The amplitudes are determinants, and the samples are
  drawn in the particle-hole picture (a `ParticleHoleSamplingCache`). This is the fast route.
- [`SlaterParent`](@ref) if the Hamiltonian does not conserve Sz and has no pairing, and for bare orbitals.
- [`PairedParent`](@ref) if the Hamiltonian does not conserve Sz and has pairing. The amplitudes are Pfaffians.
The samples of the last two are drawn in the Majorana picture (a `MajoranaSamplingCache`), which takes the same steps
and is slower. A state from bare orbitals has no parameters: `H_BdG_func` is `nothing` and `η` is empty. Use
`FrozenTrialState` to keep the parameters of a state fixed in an optimization.

The samples are drawn from a proposal with five steps, which are explained at the top of this file. Five settings
switch the steps. They change how the samples are drawn and never the state:
- `tilt::Bool`: Step 1, the tilt before the sweep.
- `partners_per_site::Int`: Step 2, the number of partners of every site in the factor `F_k`. `0` leaves the factor
  out. The default is $(DEFAULT_PARTNERS_PER_SITE).
- `tilt_update_sites::Int`: Step 3, the number of undrawn sites whose tilt is corrected after every drawn spin. `0` for
  none. The default is $(DEFAULT_TILT_UPDATE_SITES), which pays off next to a PEPS. For the state alone `0` or `1` gives
  more effective samples per second.
- `peps_field::Bool`: Step 4, the field of a PEPS that is sampled with the state (see [`prepare_sampling!`](@ref) and
  [`peps_field`](@ref)).
- `peps_message::Bool`: Step 5, the message of the state to this PEPS (see [`prepare_sampling!`](@ref)).
A changed `tilt`, `partners_per_site` or `tilt_update_sites` counts from the next sample on: its sweep is built anew,
without the field of a PEPS until [`prepare_sampling!`](@ref) is called again. The same holds for a sample that is drawn
in another order of the sites. A changed `peps_field` or `peps_message` counts from the next call of `prepare_sampling!`.

# Fields
- `H_BdG_func::Union{Nothing,Function}`: The function to construct the Hamiltonian of the partons as BdG matrix in the Dirac basis (qp-ordered), as for a `GaussianState`. `nothing` for bare orbitals.
- `η::AbstractVector{<:Number}`: The vector of variational parameters used to construct the Hamiltonian of the partons.
- `N::Int`: The number of sites. The partons have `2N` modes.
- `Nup::Union{Nothing,Int}`: The number of up spins. The amplitude of every other configuration is zero. `nothing` for no restriction.
- `fixed_sz::Bool`: Whether the GS is the lowest state with `Nup` up partons (from a Gaussian state with `target_Sz`) and not the ground state of all sectors.
- `gap_tolerance::Float64`: The smallest gap of the partons, in units of the width of their spectrum. A pairing below this size, in units of the largest entry of the Hamiltonian, counts as no pairing.
- `hamiltonian_derivatives::HamiltonianDerivatives`: For every parameter `ηᵢ` the nonzero entries `(row, column, value)` of `∂H_BdG/∂ηᵢ`, for the log-derivatives. For complex parameters those of `∂H_BdG/∂Re ηᵢ` for all `i`, then those of `∂H_BdG/∂Im ηᵢ`.
- `parent::AbstractGutzwillerParent`: The GS of the partons, not tilted. It can be set by hand before the first sample; the picture of the sampling follows its kind. A `parent` that is set after a sample or after `prepare_sampling!` is not noticed by the sampling until the next `write!`.
- `tilt::Bool`, `partners_per_site::Int`, `tilt_update_sites::Int`, `peps_field::Bool`, `peps_message::Bool`: The five settings of the proposal, see above.
- `sweep_start::Union{Nothing,AbstractGutzwillerSweepStart}`: The GS at the beginning of a sweep, for one order of the sites (a [`GutzwillerSweepStart`](@ref)). It is built when it is first needed and discarded by every `write!` (see [`prepare_sampling!`](@ref)). Several threads read it while they draw samples, so it is an atomic field.

"""
mutable struct GutzwillerProjectedState <: AbstractTrialState
    H_BdG_func::Union{Nothing,Function} # Hamiltonian of the partons as BdG matrix (qp-ordered), nothing for bare orbitals
    η::AbstractVector{<:Number} # its parameters
    N::Int # number of sites
    Nup::Union{Nothing,Int} # fixed number of up spins, or nothing
    fixed_sz::Bool # the GS is the lowest state with Nup up partons, not the ground state of all sectors
    gap_tolerance::Float64 # smallest relative gap of the partons, and largest relative pairing that counts as none
    hamiltonian_derivatives::HamiltonianDerivatives # nonzero entries of ∂H_BdG/∂ηᵢ (complex η: ∂/∂Re ηᵢ, then ∂/∂Im ηᵢ)
    parent::AbstractGutzwillerParent # the GS of the partons, not tilted
    tilt::Bool # steps of the proposal: tilt before the sweep,
    partners_per_site::Int # partners of every site in the factor F_k,
    tilt_update_sites::Int # sites of the tilt update,
    peps_field::Bool # the field of a PEPS that is sampled with the state,
    peps_message::Bool # and the message to this PEPS
    @atomic sweep_start::Union{Nothing,AbstractGutzwillerSweepStart} # the GS at the beginning of a sweep, for one order of the sites
end

# The state from its parts. Both public constructors end here, after their own checks: this is the one place that
# checks the settings of the proposal and that calls the constructor of the struct. A new state has no start data of
# a sweep yet.
function _gutzwiller_state(
    H_BdG_func, η, N, parent;
    Nup, fixed_sz, gap_tolerance, hamiltonian_derivatives, tilt, partners_per_site, tilt_update_sites, peps_field, peps_message,
)
    partners_per_site >= 0 || throw(ArgumentError("partners_per_site must not be negative, got $partners_per_site"))
    tilt_update_sites >= 0 || throw(ArgumentError("tilt_update_sites must not be negative, got $tilt_update_sites"))
    return GutzwillerProjectedState(
        H_BdG_func, η, N, Nup, fixed_sz, gap_tolerance, hamiltonian_derivatives, parent,
        tilt, partners_per_site, tilt_update_sites, peps_field, peps_message, nothing,
    )
end

"""
    GutzwillerProjectedState(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=$(DEFAULT_GAP_TOLERANCE),
                             tilt=true, partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                             tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true, peps_message=true)

Gutzwiller projection of a Gaussian state of `2N` parton modes in the interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`.
The state takes over the Hamiltonian of the Gaussian state and a copy of its parameters, which stay variational.
A complex parameter counts as two real parameters in the log-derivatives and in the optimization, because the amplitudes
depend on it and on its complex conjugate. It stays one complex number in `η`, `Parameters` and `write!`. Next to complex
parameters the PEPS must be complex.

The last five keywords are the settings of the proposal from which the samples are drawn (see
[`GutzwillerProjectedState`](@ref)). They do not change the state.

A Gaussian state without `target_Sz` must have no quasiparticle (`occ_ref == 0`). With pairing the GS of the projected
state is the ground state of the parton Hamiltonian: the smallest energy of a quasiparticle must exceed
`gap_tolerance`, in units of the largest one, and the ground state must have the parity of `N` partons. Without
pairing the GS is the lowest state with `N` partons: the lowest `N` levels of the partons are filled, wherever the
Fermi level of the Hamiltonian lies, and they must be separated from the others by more than `gap_tolerance`, in units
of the width of the spectrum.

A Gaussian state with `target_Sz` hands its Sz sector on: the state has `Nup = N/2 + target_Sz` up spins, and a given
`Nup` must agree with that. Its GS is the lowest state of the parton Hamiltonian with `Nup` up partons. Without
pairing the up partons fill their lowest `Nup` levels and the down partons their lowest `N - Nup` levels, each with a
gap above `gap_tolerance`. So a level at the Fermi energy that an up or a down parton could fill, as on a lattice with
an odd number of sites, is filled as the sector says, also after every `write!`. For this the Hamiltonian must
conserve Sz, and the Gaussian state must have the parity of `N` partons (`parity_sector = N % 2`) and
`target_state = 0`.
"""
function GutzwillerProjectedState(
    gaussian_state::GaussianState;
    Nup::Union{Nothing,Integer}=nothing,
    gap_tolerance::Real=DEFAULT_GAP_TOLERANCE,
    tilt::Bool=true,
    partners_per_site::Integer=DEFAULT_PARTNERS_PER_SITE,
    tilt_update_sites::Integer=DEFAULT_TILT_UPDATE_SITES,
    peps_field::Bool=true,
    peps_message::Bool=true,
)
    gap_tolerance >= 0 || throw(ArgumentError("gap_tolerance must not be negative, got $gap_tolerance"))
    iseven(gaussian_state.N) || throw(DimensionMismatch(
        "the Gaussian state needs an up and a down mode per site, got $(gaussian_state.N) modes",
    ))
    N = gaussian_state.N ÷ 2
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))
    fixed_sz = !isnothing(gaussian_state.target_Sz)
    if fixed_sz
        Nup = _sector_up_spins(gaussian_state, N, Nup)
    else
        all(iszero, gaussian_state.occ_ref) || throw(ArgumentError(
            "the Gaussian state must be the ground state of its Hamiltonian (occ_ref == 0)",
        ))
    end

    η = copy(Parameters(gaussian_state))
    hamiltonian_derivatives = _hamiltonian_derivatives(gaussian_state.H_BdG_func, η, 2N)
    parent = build_parent(gaussian_state.H_BdG_func, η, N, gap_tolerance, hamiltonian_derivatives, Nup, fixed_sz)
    return _gutzwiller_state(
        gaussian_state.H_BdG_func, η, N, parent;
        Nup, fixed_sz, gap_tolerance, hamiltonian_derivatives, tilt, partners_per_site, tilt_update_sites, peps_field, peps_message,
    )
end

"""
    GutzwillerProjectedState(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing, tilt=true,
                             partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                             tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true, peps_message=true)

Gutzwiller projection of the Slater determinant of the columns of `occupied_orbitals`, a `2N × N` matrix in the
interleaved basis `(1↑, 1↓, 2↑, 2↓, ...)`. The orbitals are kept as they are, so the state has no parameters.
A given `Nup` must be a number of up partons that the orbitals can hold: otherwise the state would be zero.
The last five keywords choose the steps of the proposal, as for a state from a Gaussian state.
"""
function GutzwillerProjectedState(
    occupied_orbitals::AbstractMatrix{<:Number};
    Nup::Union{Nothing,Integer}=nothing,
    tilt::Bool=true,
    partners_per_site::Integer=DEFAULT_PARTNERS_PER_SITE,
    tilt_update_sites::Integer=DEFAULT_TILT_UPDATE_SITES,
    peps_field::Bool=true,
    peps_message::Bool=true,
)
    N = size(occupied_orbitals, 2)
    N > 0 && size(occupied_orbitals, 1) == 2N || throw(DimensionMismatch(
        "one parton per site needs a 2N × N matrix of occupied orbitals, got size $(size(occupied_orbitals))",
    ))
    isnothing(Nup) || 0 <= Nup <= N || throw(ArgumentError("Nup must lie between 0 and N=$N, got $Nup"))
    singular_values = svdvals(occupied_orbitals)
    rank_tolerance = 2N * eps(Float64) * maximum(singular_values) # a singular value below it is rounding
    minimum(singular_values) > rank_tolerance || throw(ArgumentError(
        "occupied_orbitals must have full column rank",
    ))
    if !isnothing(Nup)
        # The Slater determinant holds at most as many up partons as the rows of the up partons have rank, and at
        # most as many down partons as the rows of the down partons have rank. Outside of this range every amplitude
        # with Nup up spins is zero, and no sample could be drawn.
        most_up = count(>(rank_tolerance), svdvals(occupied_orbitals[1:2:end, :]))
        fewest_up = N - count(>(rank_tolerance), svdvals(occupied_orbitals[2:2:end, :]))
        fewest_up <= Nup <= most_up || throw(ArgumentError(
            "the occupied orbitals hold " * (fewest_up == most_up ? "$most_up" : "between $fewest_up and $most_up") *
            " up partons, but Nup=$Nup: the projected state is zero in this sector",
        ))
    end

    parent = SlaterParent(Matrix{ComplexF64}(occupied_orbitals), zeros(ComplexF64, 2N, 0), Float64[], Float64[])
    return _gutzwiller_state(
        nothing, Float64[], N, parent;
        Nup, fixed_sz=false, gap_tolerance=0.0, hamiltonian_derivatives=Vector{Tuple{Int,Int,ComplexF64}}[],
        tilt, partners_per_site, tilt_update_sites, peps_field, peps_message,
    )
end

"""
    gutzwiller_project(gaussian_state::GaussianState; Nup=nothing, gap_tolerance=$(DEFAULT_GAP_TOLERANCE),
                       tilt=true, partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                       tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true, peps_message=true)
    gutzwiller_project(occupied_orbitals::AbstractMatrix{<:Number}; Nup=nothing, tilt=true,
                       partners_per_site=$(DEFAULT_PARTNERS_PER_SITE),
                       tilt_update_sites=$(DEFAULT_TILT_UPDATE_SITES), peps_field=true, peps_message=true)

Returns the [`GutzwillerProjectedState`](@ref) of a Gaussian state or of occupied orbitals.
"""
gutzwiller_project(parent; kwargs...) = GutzwillerProjectedState(parent; kwargs...)

Parameters(state::GutzwillerProjectedState) = state.η

# a determinant or a Pfaffian of complex matrices is complex in general
Base.eltype(::GutzwillerProjectedState) = ComplexF64

"""
    write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})

Updates the variational parameters `η` of the state and recomputes its GS. The kind of the GS is chosen anew for the
new parameters (see [`GutzwillerProjectedState`](@ref)). The start data of the sweeps are discarded: the next sample
builds new ones, or [`prepare_sampling!`](@ref) does. A state from bare orbitals has no parameters and stays as it is.

If the new parameters give no valid GS, an error is thrown and the state is left exactly as it was.
"""
function write!(state::GutzwillerProjectedState, η::AbstractVector{<:Number})
    isempty(η) && isempty(state.η) && return state
    # Everything new is computed first. If a line throws (a closed gap, a wrong parity), the state is still the old one.
    new_η = parameters_like(state.η, η)
    new_parent = build_parent(state, new_η)
    # nothing below can throw: the new values are assigned together
    state.η = new_η
    state.parent = new_parent
    @atomic state.sweep_start = nothing # it belonged to the old parameters
    return state
end

###########################################################################################################
# The GS of the partons (`parent`)

"""
    SlaterParent

The GS of a [`GutzwillerProjectedState`](@ref) without pairing whose Hamiltonian does not conserve Sz: the Slater
determinant of `N` partons in the filled orbitals of a hopping matrix. A GS from bare orbitals has only the occupied
orbitals; its other fields are empty.

# Fields
- `occupied_orbitals::Matrix{ComplexF64}`: The filled orbitals as columns (`2N × N`).
- `unoccupied_orbitals::Matrix{ComplexF64}`: The empty orbitals as columns.
- `occupied_energies::Vector{Float64}`, `unoccupied_energies::Vector{Float64}`: The energies of these orbitals.

"""
struct SlaterParent <: AbstractGutzwillerParent
    occupied_orbitals::Matrix{ComplexF64}
    unoccupied_orbitals::Matrix{ComplexF64}
    occupied_energies::Vector{Float64}
    unoccupied_energies::Vector{Float64}
end

"""
    PairedParent

The GS of a [`GutzwillerProjectedState`](@ref) with pairing whose Hamiltonian does not conserve Sz: the ground state of
a BdG Hamiltonian `H = 1/2 Ψ† H_BdG Ψ` with `Ψ = (f_1, ..., f_2N, f†_1, ..., f†_2N)`. An eigenvector `(u, v)` of `H_BdG`
with the energy `E > 0` gives the operator `Σ_m (u[m] f†_m + v[m] f_m)`, which creates a quasiparticle with this energy.
The GS has no quasiparticle and no fixed number of partons.

# Fields
- `quasiparticles::Matrix{ComplexF64}`: The eigenvectors `(u, v)` with `E > 0` as columns (`4N × 2N`).
- `energies::Vector{Float64}`: Their energies.
- `amplitude_cache::GaussianAmplitudeCache`: The matrices for the amplitudes of the GS, as for a `GaussianState`.

"""
struct PairedParent <: AbstractGutzwillerParent
    quasiparticles::Matrix{ComplexF64}
    energies::Vector{Float64}
    amplitude_cache::GaussianAmplitudeCache
end

"""
    ParticleHoleParent{T}

The GS of a [`GutzwillerProjectedState`](@ref) whose Hamiltonian conserves Sz, with or without pairing between up and
down partons, real (`T = Float64`) or complex (`T = ComplexF64`). It is kept in the particle-hole picture: the map
`d_l = f†_{l↓}` of the down partons turns it into a Slater determinant of `M` particles in the `2N` modes
`2l-1 = (l, ↑)` and `2l = (l, d)`. Spin up on the site `l` means that both modes of the site are full, spin down that
both are empty, so every configuration with a nonzero amplitude has `M / 2` up spins. Its amplitude is the determinant
of the rows of the up sites of the occupied orbitals. Two rows are moved together when a spin flips, so no sign of the
partons appears.

The mapped Hamiltonian is `[T↑↑ D↑↓; D↑↓† -T↓↓ᵀ]` with the hopping `T` and the pairing `D` of the parton Hamiltonian.
Without pairing the lowest `N` levels of the partons are filled, as for a [`SlaterParent`](@ref): the Fermi level `μ`
is then subtracted before the map.

# Fields
- `M::Int`: The number of particles after the map.
- `occupied_orbitals::Matrix{T}`, `unoccupied_orbitals::Matrix{T}`: The orbitals of the mapped Hamiltonian as columns.
- `occupied_energies::Vector{Float64}`, `unoccupied_energies::Vector{Float64}`: Their energies.
- `unoccupied_adjoint::Matrix{T}`: The adjoint of `unoccupied_orbitals`, for the log-derivatives.
- `derivatives::HamiltonianDerivatives`: The derivatives of the mapped Hamiltonian, see `_particle_hole_derivatives`.

"""
struct ParticleHoleParent{T} <: AbstractGutzwillerParent
    M::Int
    occupied_orbitals::Matrix{T}
    unoccupied_orbitals::Matrix{T}
    occupied_energies::Vector{Float64}
    unoccupied_energies::Vector{Float64}
    unoccupied_adjoint::Matrix{T}
    derivatives::HamiltonianDerivatives
end

# The number of up spins of the Sz sector of a Gaussian state with `target_Sz`, after the checks that its sector can
# be handed on to the projected state. `Nup` is the number the caller asked for, or nothing.
function _sector_up_spins(gaussian_state::GaussianState, N::Int, Nup::Union{Nothing,Integer})
    target_Sz = gaussian_state.target_Sz
    gaussian_state.n_flavours == 2 || throw(ArgumentError(
        "a Gaussian state with target_Sz needs an up and a down parton per site, got n_flavours=$(gaussian_state.n_flavours)",
    ))
    gaussian_state.target_state == 0 || throw(ArgumentError(
        "only the lowest state of an Sz sector can be projected, got target_state=$(gaussian_state.target_state)",
    ))
    gaussian_state.parity_sector == mod(N, 2) || throw(ArgumentError(
        "the Gaussian state has the parity $(gaussian_state.parity_sector), but $N partons have the parity $(mod(N, 2)): " *
        "its Gutzwiller projection is zero. Build it with parity_sector=$(mod(N, 2))",
    ))
    up_spins = N / 2 + target_Sz
    isapprox(up_spins, round(up_spins); atol=SECTOR_ROUNDING_TOLERANCE) && 0 < round(Int, up_spins) < N || throw(ArgumentError(
        "target_Sz=$target_Sz gives $up_spins up spins on $N sites: it must be a whole number between 1 and $(N - 1)",
    ))
    up_spins = round(Int, up_spins)
    isnothing(Nup) || Nup == up_spins || throw(ArgumentError(
        "Nup=$Nup does not agree with target_Sz=$target_Sz of the Gaussian state, which means $up_spins up spins",
    ))
    return up_spins
end

# The GS of the parton Hamiltonian with the parameters `η`. If the Hamiltonian conserves Sz, the GS is taken in the
# particle-hole picture. Otherwise it is a Slater determinant if the pairing block is zero, and a state with pairing if
# not. With `fixed_sz` it is the lowest state with `Nup` up partons, which needs a Hamiltonian that conserves Sz.
function build_parent(
    H_BdG_func::Function,
    η::AbstractVector{<:Number},
    N::Int,
    gap_tolerance::Real,
    hamiltonian_derivatives::HamiltonianDerivatives,
    Nup::Union{Nothing,Integer},
    fixed_sz::Bool,
)
    n_modes = 2N
    H_BdG = Matrix(H_BdG_func(η, n_modes))
    size(H_BdG) == (2n_modes, 2n_modes) || throw(DimensionMismatch(
        "the BdG Hamiltonian of $n_modes parton modes must have size $(2n_modes) × $(2n_modes), got $(size(H_BdG))",
    ))
    mapped_hamiltonian, sz_defect, has_pairing = _particle_hole_hamiltonian(H_BdG, N, gap_tolerance)
    if sz_defect <= SZ_CONSERVATION_TOLERANCE * max(_largest_entry(H_BdG), 1.0)
        return _particle_hole_parent(H_BdG, mapped_hamiltonian, has_pairing, N, gap_tolerance, hamiltonian_derivatives, Nup, fixed_sz)
    end
    fixed_sz && throw(ArgumentError(
        "the parton Hamiltonian does not conserve Sz, so the Sz sector of the Gaussian state (target_Sz) cannot be kept",
    ))
    return has_pairing ? _paired_parent(H_BdG, N, gap_tolerance) : _slater_parent(H_BdG[1:n_modes, 1:n_modes], N, gap_tolerance)
end

# the GS of the state with other parameters `η`; the state is not changed
build_parent(state::GutzwillerProjectedState, η::AbstractVector{<:Number}) = build_parent(
    state.H_BdG_func, η, state.N, state.gap_tolerance, state.hamiltonian_derivatives, state.Nup, state.fixed_sz,
)

# The GS as Slater determinant of the hopping matrix of the partons: its lowest N levels are filled.
function _slater_parent(hopping_matrix::AbstractMatrix{<:Number}, N::Int, gap_tolerance::Real)
    spectrum = eigen(Hermitian(hopping_matrix))
    energies = spectrum.values
    _fermi_level(energies, N, last(energies) - first(energies), gap_tolerance, "partons")
    return SlaterParent(
        Matrix{ComplexF64}(spectrum.vectors[:, 1:N]),
        Matrix{ComplexF64}(spectrum.vectors[:, N+1:end]),
        Float64.(energies[1:N]),
        Float64.(energies[N+1:end]),
    )
end

# The GS as ground state of the BdG Hamiltonian of the partons: no quasiparticle is there.
function _paired_parent(H_BdG::AbstractMatrix{<:Number}, N::Int, gap_tolerance::Real)
    n_modes = 2N
    spectrum = _eigen_robust(Hermitian(H_BdG))
    energies = spectrum.values[n_modes+1:end] # the levels come in pairs ±E
    quasiparticles = Matrix{ComplexF64}(spectrum.vectors[:, n_modes+1:end])
    _check_quasiparticle_gap(energies, gap_tolerance)
    annihilators = conj(quasiparticles)
    amplitude_cache = build_amplitude_cache(annihilators, _covariance_matrix(annihilators))
    # Only configurations with N partons survive the projection, so the GS needs their parity.
    parity = mod(sum(amplitude_cache.reference), 2)
    parity == mod(N, 2) || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has the parity $parity, but $N partons have the parity $(mod(N, 2)): " *
        "its Gutzwiller projection is zero",
    ))
    return PairedParent(quasiparticles, Float64.(energies), amplitude_cache)
end

_largest_entry(A) = isempty(A) ? 0.0 : maximum(abs, A)

# The Hamiltonian after the particle-hole map of the down partons, from the BdG matrix `H = [T D; D† -Tᵀ]` of the
# partons with the hopping block T and the pairing block D. Returns it with the largest entry of the BdG matrix that
# changes Sz and with whether there is pairing: a pairing below `gap_tolerance`, in units of the largest entry of the
# BdG matrix, counts as none. The mapped matrix is real only if no entry of `H` has an imaginary part at all.
function _particle_hole_hamiltonian(H::AbstractMatrix, N::Int, gap_tolerance::Real)
    eltype(H) <: Complex && _largest_entry(imag(H)) == 0 && (H = real(H))
    up, down = 1:2:2N, 2:2:2N
    hopping, pairing = H[1:2N, 1:2N], H[1:2N, 2N+1:4N]
    sz_defect = maximum(_largest_entry, (hopping[up, down], hopping[down, up], pairing[up, up], pairing[down, down]))
    has_pairing = _largest_entry(pairing) > gap_tolerance * max(_largest_entry(H), 1.0)
    mapped_hamiltonian = zeros(eltype(H) <: Real ? Float64 : ComplexF64, 2N, 2N) # also for a matrix of integers
    mapped_hamiltonian[up, up] = hopping[up, up]
    mapped_hamiltonian[down, down] = -transpose(hopping[down, down])
    mapped_hamiltonian[up, down] = pairing[up, down] # the pairs of an up parton (row) and a down parton (column)
    mapped_hamiltonian[down, up] = pairing[up, down]'
    return mapped_hamiltonian, sz_defect, has_pairing
end

# The Fermi level in the middle of the gap above the lowest `filled` of the sorted `levels`. The gap must exceed
# `gap_tolerance` in units of `spectral_width`. `name` says in the message whose levels they are.
function _fermi_level(levels::AbstractVector{<:Real}, filled::Int, spectral_width::Real, gap_tolerance::Real, name::String)
    spectral_width > 0 || throw(ArgumentError("all levels of the parton Hamiltonian have the same energy"))
    relative_gap = (levels[filled+1] - levels[filled]) / spectral_width
    relative_gap > gap_tolerance || throw(ArgumentError(
        "the relative gap $relative_gap between the filled and the empty levels of the $name does not " *
        "exceed gap_tolerance=$gap_tolerance",
    ))
    return (levels[filled] + levels[filled+1]) / 2
end

# The energy of the lowest quasiparticle must exceed `gap_tolerance` in units of the largest one.
function _check_quasiparticle_gap(energies::AbstractVector{<:Real}, gap_tolerance::Real)
    relative_gap = minimum(abs, energies) / maximum(abs, energies)
    relative_gap > gap_tolerance || throw(ArgumentError(
        "the relative energy $relative_gap of the lowest quasiparticle of the partons does not exceed " *
        "gap_tolerance=$gap_tolerance",
    ))
end

# The GS in the particle-hole picture, for a parton Hamiltonian that conserves Sz. `H_BdG` is its BdG matrix.
# `mapped_hamiltonian` is the Hamiltonian after the particle-hole map and `has_pairing` says whether it has pairing,
# both from `_particle_hole_hamiltonian`. `mapped_hamiltonian` is overwritten.
function _particle_hole_parent(
    H_BdG::AbstractMatrix,
    mapped_hamiltonian::Matrix,
    has_pairing::Bool,
    N::Int,
    gap_tolerance::Real,
    hamiltonian_derivatives::HamiltonianDerivatives,
    Nup::Union{Nothing,Integer},
    fixed_sz::Bool,
)
    if !has_pairing
        if fixed_sz # the up partons fill their lowest Nup levels, the down partons their lowest N - Nup
            up_levels, down_levels = (eigvals(Hermitian(H_BdG[flavour:2:2N, flavour:2:2N])) for flavour in 1:2)
            spectral_width = max(last(up_levels), last(down_levels)) - min(first(up_levels), first(down_levels))
            μ_up = _fermi_level(up_levels, Nup, spectral_width, gap_tolerance, "up partons")
            μ_down = _fermi_level(down_levels, N - Nup, spectral_width, gap_tolerance, "down partons")
        else        # as a SlaterParent: the lowest N levels of all partons are filled
            levels = eigvals(Hermitian(H_BdG[1:2N, 1:2N]))
            spectral_width = last(levels) - first(levels)
            μ_up = _fermi_level(levels, N, spectral_width, gap_tolerance, "partons")
            abs(μ_up) <= _ZERO_FERMI_LEVEL * spectral_width && (μ_up = 0.0)
            μ_down = μ_up
        end
        for site in 1:N
            mapped_hamiltonian[2site-1, 2site-1] -= μ_up
            mapped_hamiltonian[2site, 2site] += μ_down
        end
        # a pairing below the tolerance counts as none
        mapped_hamiltonian[2:2:end, 1:2:end] .= 0
        mapped_hamiltonian[1:2:end, 2:2:end] .= 0
    end
    energies, orbitals = eigen(Hermitian(mapped_hamiltonian))
    # after the particle-hole map a state with Nup up spins has 2 Nup particles
    M = fixed_sz ? 2Nup : count(<(0), energies)
    if has_pairing && fixed_sz   # the lowest state of the sector: the lowest M levels, whatever their sign
        _fermi_level(energies, M, last(energies) - first(energies), gap_tolerance, "partons with $Nup up spins")
    elseif has_pairing
        _check_quasiparticle_gap(energies, gap_tolerance)
    end
    iseven(M) || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has $M particles after the particle-hole map, an odd number: " *
        "its Gutzwiller projection is zero",
    ))
    isnothing(Nup) || 2Nup == M || throw(ArgumentError(
        "the ground state of the parton Hamiltonian has $(M ÷ 2) up spins after the projection, but Nup=$Nup: " *
        "the projected state is zero in this sector",
    ))
    return ParticleHoleParent(M, orbitals[:, 1:M], orbitals[:, M+1:end], energies[1:M], energies[M+1:end],
        Matrix(adjoint(orbitals[:, M+1:end])), _particle_hole_derivatives(hamiltonian_derivatives, N))
end

# The distance between the filled and the empty levels of the partons. In the last case all levels below zero are filled,
# so a level that passes zero counts as well.
_level_gap(parent::PairedParent, _) = 2 * first(parent.energies)
_level_gap(parent::SlaterParent, _) = first(parent.unoccupied_energies) - last(parent.occupied_energies)
_level_gap(parent::ParticleHoleParent, fixed_sz::Bool) = fixed_sz ?
    first(parent.unoccupied_energies) - last(parent.occupied_energies) :
    2 * min(first(parent.unoccupied_energies), -last(parent.occupied_energies))

# If a filled and an empty level of the partons cross, the state jumps to an orthogonal one, however small the step is.
# A level moves by at most the largest absolute eigenvalue of the change δH of the parton Hamiltonian (Weyl), so no
# levels cross as long as 2 |δH| is smaller than the gap. The gap can still shrink step by step, so the new parameters
# must also be ones that `write!` accepts: it throws an ArgumentError if the gap is closed. The state itself is not
# changed. Not covered: a step that switches the pairing on from exactly zero, which changes the rule for the filled levels.
# Parameters that `write!` refuses for another reason, such as an imaginary part next to real parameters, throw here as
# well: no smaller step would help, and the parameters would stand still without a message.
function step_is_allowed(state::GutzwillerProjectedState, δη)
    isempty(state.η) && return true
    new_η = parameters_like(state.η, state.η .+ δη)
    δH = Matrix(state.H_BdG_func(new_η, 2 * state.N)) - Matrix(state.H_BdG_func(state.η, 2 * state.N))
    2 * maximum(abs, eigvals(Hermitian(δH))) <= _level_gap(state.parent, state.fixed_sz) || return false
    try
        build_parent(state, new_η)
        return true
    catch err
        err isa ArgumentError || rethrow()
        return false
    end
end

# The entries (row, column, value) of ∂H_BdG/∂ηᵢ as entries of the derivative of the mapped Hamiltonian, see
# `_particle_hole_hamiltonian`. Entries that change Sz have no counterpart after the map. They are left out: they do not
# change an amplitude at a fixed number of up spins. The block -Tᵀ and the pairs (down, up) of D repeat other entries.
function _particle_hole_derivatives(hamiltonian_derivatives::HamiltonianDerivatives, N::Int)
    n_modes = 2N
    return map(hamiltonian_derivatives) do entries
        mapped = empty(entries)
        for (row, column, value) in entries
            up_row, up_column = isodd(row), isodd(column) # n_modes is even, so this holds in all four blocks
            if row <= n_modes && column <= n_modes        # hopping block T
                up_row && up_column && push!(mapped, (row, column, value))
                up_row || up_column || push!(mapped, (column, row, -value)) # -transpose(T↓↓)
            elseif row <= n_modes                         # pairing block D
                up_row && !up_column && push!(mapped, (row, column - n_modes, value))
            elseif column <= n_modes                      # block D†
                !up_row && up_column && push!(mapped, (row - n_modes, column, value))
            end
        end
        return mapped
    end
end

###########################################################################################################
# Amplitudes

# The modes that hold a parton in a spin configuration: the up parton of a site for the spin 0 and its down parton for
# the spin 1. A configuration given as matrix is read in column-major order.
function _parton_modes(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})
    length(configuration) == state.N || throw(DimensionMismatch(
        "the configuration has $(length(configuration)) sites, the state $(state.N)",
    ))
    all(spin -> spin == 0 || spin == 1, configuration) || throw(DomainError(
        configuration,
        "the spins must be 0 (up) or 1 (down)",
    ))
    return [2site - 1 + spin for (site, spin) in enumerate(vec(configuration))]
end

# does the configuration have the number of up spins that the state fixes?
_has_up_spins(state::GutzwillerProjectedState, configuration) =
    isnothing(state.Nup) || count(iszero, configuration) == state.Nup

"""
    get_amplitude(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})

Returns the amplitude of the spin configuration `configuration` (one entry per site, `0` for up and `1` for down).
It is not normalized.

With the ordering `|σ_1 ... σ_N⟩ = f†_{1σ_1} f†_{2σ_2} ... f†_{Nσ_N} |0⟩` of the partons, the amplitude of a
[`SlaterParent`](@ref) is the determinant of the rows of its occupied orbitals that belong to the partons of the
configuration. For a [`PairedParent`](@ref) it is the Pfaffian amplitude of the GS, as for a `GaussianState`. For a
[`ParticleHoleParent`](@ref) it is the determinant of the particle-hole picture, which differs from these by one phase
that is common to all configurations.
"""
function get_amplitude(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})
    modes = _parton_modes(state, configuration)
    _has_up_spins(state, configuration) || return zero(ComplexF64)
    state.parent isa ParticleHoleParent && return ComplexF64(_amplitude(state.parent, configuration))
    return _amplitude(state.parent, modes)
end

# amplitude of the GS on the configuration of its 2N modes in which exactly `modes` hold a parton
_amplitude(parent::SlaterParent, modes::Vector{Int}) = ComplexF64(det(view(parent.occupied_orbitals, modes, :)))
_amplitude(parent::PairedParent, modes::Vector{Int}) = _amplitude(parent.amplitude_cache, modes)
# the same from an amplitude cache of the GS, whatever its reference configuration is
function _amplitude(cache::GaussianAmplitudeCache, modes::Vector{Int})
    occupations = zeros(Int, length(cache.reference))
    occupations[modes] .= 1
    return ComplexF64(get_amplitude(cache, occupations))
end

# the rows of the sites with the spin `spin` in the occupied orbitals: both modes of every such site, in rising order
_particle_hole_rows(configuration, spin) =
    [row for (site, other) in enumerate(configuration) if other == spin for row in (2site - 1, 2site)]

function _amplitude(parent::ParticleHoleParent, configuration::AbstractVector{<:Integer})
    up_rows = _particle_hole_rows(configuration, 0)
    return length(up_rows) == parent.M ? det(parent.occupied_orbitals[up_rows, :]) : zero(eltype(parent.occupied_orbitals))
end

"""
    get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer})

Returns the weight `|amplitude|^2` of the spin configuration `configuration` of all sites. It is not normalized.

There is no method for a part of the sites (the `occ_dict` of other trial states): the probability of the spins of a
part of the sites has no closed form. The direct sampling uses an estimate of it, see
[`GutzwillerSamplingCache`](@ref).
"""
get_prob(state::GutzwillerProjectedState, configuration::AbstractVector{<:Integer}) =
    abs2(get_amplitude(state, configuration))

"""
    ParticleHoleAmplitudeCache(parent::ParticleHoleParent, configuration)

The amplitude of the spin configuration `configuration` (one entry per site, `0` for up and `1` for down) of a
[`ParticleHoleParent`](@ref), with what is needed for the amplitudes of the configurations close to it: one LU
factorization of the `M × M` matrix `A` of the rows of the up sites, and `ratios = Φ[down rows, :] A⁻¹`.

`get_amplitude(amplitudes, other_configuration)` returns the amplitude of another configuration. If it differs from
`configuration` by `k` exchanges of an up and a down spin, the ratio of the two amplitudes is a determinant of size
`2k` of entries of `ratios`.

# Fields
- `configuration::Vector{Int}`: The spin configuration of the sample.
- `position::Vector{Int}`: For every site the position `p` of its two rows among those of the sites with the same spin (columns `2p-1`, `2p` of `ratios` for an up site, rows `2p-1`, `2p` for a down site).
- `ratios::Matrix{T}`: The matrix `Φ[down rows, :] A⁻¹` (`(2N - M) × M`).
- `amplitude::T`: The amplitude of the sample, `det(A)`.

"""
struct ParticleHoleAmplitudeCache{T}
    configuration::Vector{Int}
    position::Vector{Int}
    ratios::Matrix{T}
    amplitude::T
end

function ParticleHoleAmplitudeCache(parent::ParticleHoleParent, configuration::AbstractVector{<:Integer})
    position = zeros(Int, length(configuration))
    n_sites = [0, 0] # number of up and of down sites so far
    for (site, spin) in enumerate(configuration)
        position[site] = n_sites[spin+1] += 1
    end
    _, factorization = _up_rows_factorization(parent, configuration)
    ratios = rdiv!(parent.occupied_orbitals[_particle_hole_rows(configuration, 1), :], factorization)
    return ParticleHoleAmplitudeCache(collect(Int, configuration), position, ratios, det(factorization))
end

# The rows of the up sites of a spin configuration in the occupied orbitals, and the LU factorization of the matrix
# `A` of these rows. The amplitude is its determinant. The amplitude cache and the log-derivatives both start from it;
# the log-derivatives need nothing else of the cache.
function _up_rows_factorization(parent::ParticleHoleParent, configuration::AbstractVector{<:Integer})
    up_rows = _particle_hole_rows(configuration, 0)
    length(up_rows) == parent.M || throw(ArgumentError(
        "the configuration has $(length(up_rows) ÷ 2) up spins, the state $(parent.M ÷ 2)",
    ))
    return up_rows, lu!(parent.occupied_orbitals[up_rows, :]; check=false)
end

# The ratio amplitude(other_configuration) / amplitude(sample): one pass over the sites, then a determinant of size
# 2k for k exchanges of an up and a down spin.
function _amplitude_ratio(amplitudes::ParticleHoleAmplitudeCache{T}, other_configuration) where {T}
    now_down = Int[] # the sites that are up in the sample and down in the other configuration
    now_up = Int[]   # the sites that are down in the sample and up in the other configuration
    @inbounds for site in eachindex(amplitudes.configuration)
        spin, other_spin = amplitudes.configuration[site], other_configuration[site]
        spin == other_spin && continue
        spin == 0 ? push!(now_down, site) : push!(now_up, site)
    end
    length(now_down) == length(now_up) || return zero(T)
    n_exchanges = length(now_down)
    n_exchanges == 0 && return one(T)
    ratios = amplitudes.ratios
    if n_exchanges == 1
        row = 2amplitudes.position[now_up[1]]
        column = 2amplitudes.position[now_down[1]]
        return ratios[row-1, column-1] * ratios[row, column] - ratios[row-1, column] * ratios[row, column-1]
    end
    rows = [2amplitudes.position[site] - 1 + i for site in now_up for i in 0:1]
    columns = [2amplitudes.position[site] - 1 + i for site in now_down for i in 0:1]
    return det(ratios[rows, columns])
end

get_amplitude(amplitudes::ParticleHoleAmplitudeCache, configuration::AbstractVector{<:Integer}) =
    ComplexF64(amplitudes.amplitude * _amplitude_ratio(amplitudes, configuration))

"""
    PairedParentAmplitudes

The amplitudes of a state with a [`PairedParent`](@ref) for the spin configurations close to a sample: the amplitude
cache of the GS with the sample as its reference configuration (see `change_reference`). A configuration that differs
from the sample on `k` sites then needs a Pfaffian of `2k` modes, and not one of all the modes on which it differs
from the fixed reference of the GS (about `N` of them). `get_amplitude(amplitudes, configuration)` returns what
`get_amplitude(state, configuration)` returns.

# Fields
- `state::GutzwillerProjectedState`: The state. Only its number of sites and of up spins are read.
- `cache::GaussianAmplitudeCache`: The amplitudes of the GS relative to the sample.

"""
struct PairedParentAmplitudes
    state::GutzwillerProjectedState
    cache::GaussianAmplitudeCache
end

function get_amplitude(amplitudes::PairedParentAmplitudes, configuration::AbstractVector{<:Integer})
    state = amplitudes.state
    modes = _parton_modes(state, configuration)
    _has_up_spins(state, configuration) || return zero(ComplexF64)
    return _amplitude(amplitudes.cache, modes)
end

"""
    trial_amplitude_cache(state::GutzwillerProjectedState, sample)

Returns an object `amplitudes` for which `get_amplitude(amplitudes, configuration)` gives the amplitudes of the
configurations close to `sample` from one factorization: a [`ParticleHoleAmplitudeCache`](@ref) (the rows of the up
sites) for a [`ParticleHoleParent`](@ref), a [`PairedParentAmplitudes`](@ref) (the modes on which the sample differs
from the reference of the GS) for a [`PairedParent`](@ref).

A [`SlaterParent`](@ref) has no such cache, and with a [`PairedParent`](@ref) a sample that is no spin configuration of
the state gets none: the state itself is returned, and `get_amplitude(state, configuration)` computes every amplitude
anew or says what is wrong. With a [`ParticleHoleParent`](@ref) such a sample throws an error here.
"""
function trial_amplitude_cache(state::GutzwillerProjectedState, sample)
    parent = state.parent
    parent isa ParticleHoleParent && return ParticleHoleAmplitudeCache(parent, collect(Int, vec(sample)))
    if parent isa PairedParent && length(sample) == state.N && all(spin -> spin == 0 || spin == 1, sample)
        occupations = zeros(Int, 2state.N)
        occupations[_parton_modes(state, sample)] .= 1
        return PairedParentAmplitudes(state, change_reference(parent.amplitude_cache, occupations))
    end
    return state
end

###########################################################################################################
# Log-derivatives

"""
    log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})

Returns the log-derivatives `∂ log(amplitude) / ∂ηᵢ` of the amplitude of the spin configuration `configuration` with
respect to the parameters of the state. For complex parameters these are the derivatives with respect to the real parts
of all `ηᵢ`, then those with respect to their imaginary parts.

A change `dH_BdG` of the parton Hamiltonian changes the log of the amplitude by `tr(Y dH_BdG)` in first order, with
a matrix `Y` that depends on the GS and on the configuration (see `_gradient_weights`, and with pairing
[`quasiparticle_log_gradient`](@ref)). The trace is taken over the
nonzero entries of `∂H_BdG/∂ηᵢ`. The common phase and the norm of the GS are arbitrary and fixed such that the change
of the GS has no overlap with the GS; differences of log-amplitudes do not depend on this.
"""
function log_gradient(state::GutzwillerProjectedState, configuration::AbstractArray{<:Integer})
    isempty(state.η) && return ComplexF64[]
    modes = _parton_modes(state, configuration)
    _has_up_spins(state, configuration) || throw(ArgumentError(
        "the configuration has $(count(iszero, configuration)) up spins, the state $(state.Nup)",
    ))
    return _log_gradient(state.parent, vec(configuration), modes, state.hamiltonian_derivatives)
end

# One method per kind of GS, so that everything below is compiled for it.
_log_gradient(parent::ParticleHoleParent, configuration, modes, _) =
    _contract_derivatives(_gradient_weights(parent, _up_rows_factorization(parent, configuration)...)..., parent.derivatives)
_log_gradient(parent::SlaterParent, configuration, modes, hamiltonian_derivatives) =
    _contract_derivatives(_gradient_weights(parent, modes, lu!(parent.occupied_orbitals[modes, :]))..., hamiltonian_derivatives)
_log_gradient(parent::PairedParent, configuration, modes, hamiltonian_derivatives) =
    quasiparticle_log_gradient(parent.quasiparticles, parent.energies, modes, hamiltonian_derivatives)

# The factors of Y for a Slater determinant: the partons without pairing, or the GS in the particle-hole picture. `rows`
# are the rows of the occupied orbitals V that the amplitude is the determinant of, and `factorization` is that of
# V[rows, :]. A change dh of the Hamiltonian mixes the empty orbitals U into V in first order,
# dV = U ((U† dh V) ./ (ε_filled' .- ε_empty)), so d log(det(V[rows, :])) = tr(Y dh) with Y = V S U† and
# S[f, e] = (V[rows, :]⁻¹ U[rows, :])[f, e] / (ε_f - ε_e).
function _gradient_weights(parent::Union{SlaterParent,ParticleHoleParent}, rows::Vector{Int}, factorization::LU)
    S = ldiv!(factorization, parent.unoccupied_orbitals[rows, :])
    S ./= parent.occupied_energies .- transpose(parent.unoccupied_energies)
    return transpose(S) * transpose(parent.occupied_orbitals), _unoccupied_adjoint(parent)
end
_unoccupied_adjoint(parent::ParticleHoleParent) = parent.unoccupied_adjoint
_unoccupied_adjoint(parent::SlaterParent) = Matrix(adjoint(parent.unoccupied_orbitals))

###########################################################################################################
# Proposal: shared steps

"""
    GutzwillerPicture

The picture in which the proposal of the direct sampling is computed: [`ParticleHolePicture`](@ref) or
[`MajoranaPicture`](@ref), see the top of this file.
"""
abstract type GutzwillerPicture end

"""
    ParticleHolePicture

The picture of a GS that conserves Sz ([`ParticleHoleParent`](@ref)): 2 modes per site, determinants. It has no fields.
"""
struct ParticleHolePicture <: GutzwillerPicture end

"""
    MajoranaPicture

The picture of every other GS ([`SlaterParent`](@ref), [`PairedParent`](@ref)): 4 Majorana modes per site, Pfaffians.
It has no fields.
"""
struct MajoranaPicture <: GutzwillerPicture end

_picture(::ParticleHoleParent) = ParticleHolePicture()
_picture(::Union{SlaterParent,PairedParent}) = MajoranaPicture()

"""
    GutzwillerSweepStart

The start data of a sweep of the direct sampling: the GS as it enters the sweep, with the pairs of the factor `F_k`
and the settings of the proposal it was built with. [`build_sweep_start`](@ref) builds it. It is never changed
afterwards, and all threads read it.
"""
struct GutzwillerSweepStart{P<:GutzwillerPicture,T<:Union{Float64,ComplexF64}} <: AbstractGutzwillerSweepStart
    matrix::Matrix{T}                 # particle-hole picture: the correlation matrix C (2N × 2N). Majorana picture: G = 2Γ
                                      # (4N × 4N, real). Tilted, with the field in it, sites in the order of the sweep
    pairs::Vector{Tuple{Int,Int}}     # the pairs (l, m) of the factor F_k, l < m, sorted, positions in the sweep
    first_pair::Vector{Int}           # first_pair[k+1] = index of the first pair with l > k
    field::Vector{Float64}            # the field h that is contained in `matrix`, in the order of the sweep
    sites::Vector{Int}                # sites[k] = number of the site that is drawn as the k-th
    up_spins::Int                     # number of up spins of every configuration, UP_SPINS_NOT_FIXED if it is free
    tilt::Bool                        # the three settings it was built with: the tilt before the sweep,
    partners_per_site::Int            # the partners of every site in the factor F_k (0: no factor),
    tilt_update_sites::Int            # and the sites of the tilt update (0: no tilt update)
end

"""
    GutzwillerSamplingCache(start::GutzwillerSweepStart)

One sweep of the direct sampling of a [`GutzwillerProjectedState`](@ref), at its first site. Every sample needs its own
cache: `start` is shared by all sweeps and only read, the work space belongs to this sweep.

The spins are drawn site by site. `projected_conditional_probabilities(cache)` returns the weights of spin up and spin
down for the next site, and `condition_projected_gaussian!(cache, spin)` fixes its spin. How the weights come about is
explained at the top of this file (the steps of the proposal). With a fixed number of up spins, a spin with which
this number cannot be reached any more gets no weight.
"""
mutable struct GutzwillerSamplingCache{P<:GutzwillerPicture,T,W}
    start::GutzwillerSweepStart{P,T}  # the GS at the beginning of the sweep: shared, only read
    work::W                           # the work space of the sweep: a SweepWork
    position::Int                     # the place in the sweep of the site that is drawn next (1 to N)
    up_spins_drawn::Int               # number of up spins drawn so far
    up_proposed::Bool                 # did the candidate up / down of this site get a weight? Only then it can be drawn.
    down_proposed::Bool
end
function GutzwillerSamplingCache(start::GutzwillerSweepStart{P,T}) where {P,T}
    work = SweepWork(start)
    return GutzwillerSamplingCache{P,T,typeof(work)}(start, work, 1, 0, false, false)
end

# The pairs of sites for the factor F_k (step 2), from the strength of the correlation between every two sites
# (`strength[l, m]`, sites in the order of the sweep): every site with its `partners_per_site` strongest partners.
# Returned as (l, m), l < m.
# Among equally strong partners the one that is drawn earlier comes first. Otherwise rounding would decide on a symmetric
# lattice, and the two pictures, or two machines, would use different pairs.
function _strongest_pairs(strength::AbstractMatrix{<:Real}, partners_per_site)
    N = size(strength, 1)
    list = Tuple{Int,Int}[]
    for l in 1:N
        others = filter(!=(l), 1:N)
        largest = maximum(strength[l, m] for m in others; init=0.0)
        # the strength in units of the tie width: equally strong partners get the same number
        rounded = [largest > 0 ? round(strength[l, m] / (largest * PAIR_STRENGTH_TIE)) : 0.0 for m in others]
        strongest_first = sortperm(collect(zip(-rounded, others)))
        append!(list, minmax.(l, others[strongest_first[1:min(partners_per_site, end)]]))
    end
    return unique!(list)
end

# The sites of the tilt update (step 3): the entries of `range` with the largest `values` (the squared mean isospins),
# as many as `selected` has places, written into it in rising order.
# Among equal sites (SQUARED_ISOSPIN_TIE) the one that is drawn earlier wins: the sites are visited in the order in which
# they are drawn, and a later one takes the first place whose value it exceeds by more than the width of a tie.
function _select_largest!(selected, values, range)
    n = length(selected)
    largest = 0.0
    @inbounds @simd for l in range
        largest = ifelse(values[l] > largest, values[l], largest)
    end
    tie_width = SQUARED_ISOSPIN_TIE * largest
    fill!(selected, 0)
    @inbounds for l in range
        value = values[l]
        smallest = selected[n]
        smallest == 0 || value > values[smallest] + tie_width || continue   # the usual case: one comparison per site
        for i in 1:n
            if selected[i] == 0 || value > values[selected[i]] + tie_width
                for j in n:-1:i+1
                    selected[j] = selected[j-1]
                end
                selected[i] = l
                break
            end
        end
    end
    return sort!(selected)
end

"""
    tilt_gaussian_state(picture, gs) -> gs, isospin_left

The tilt of a GS (step 1 of the proposal), in both pictures. `gs` is the GS as the build of the start data hands it on
(see `_gaussian_state_data`): its orbitals and its correlation matrix in the particle-hole picture, the matrix `G = 2Γ`
in the Majorana picture. Returns the tilted GS in the same form and the largest mean isospin of a site that is left.

The tilted GS is `∏_l exp(-λ_l·τ_l/2) |GS⟩` with the isospin `τ_l` of the site `l` (see the top of this file). The `λ_l`
are chosen such that the mean isospin vanishes on every site: the site then holds one parton on average, and no pair of
partons is created or removed on it on average. Newton's method finds them: the gradient is the mean `u` of the
isospins, the Hessian their covariance `K`. The constants `TILT_...` say when a step is shortened and when the loop ends.

The loop is the same for both pictures. Each picture supplies the mean and the covariance of the isospins
(`_isospin_statistics`), the largest mean isospin (`_largest_isospin`) and the GS after a step (`_with_tilt`).
"""
function tilt_gaussian_state(picture::GutzwillerPicture, gs)
    for _ in 1:TILT_MAX_STEPS
        u, K = _isospin_statistics(picture, gs)
        maximum(abs, u) < TILT_TOLERANCE && return gs, maximum(abs, u)
        spectrum = eigen(K)
        step = spectrum.vectors * ([eigenvalue > TILT_EIGENVALUE_CUT ? 1 / eigenvalue : 0.0 for eigenvalue in spectrum.values] .* (spectrum.vectors' * u))
        step_size = min(1.0, TILT_LARGEST_STEP / maximum(abs, step))
        while true # halve the step until the largest mean isospin decreases
            new = _with_tilt(picture, gs, step_size .* step)
            if _largest_isospin(picture, new) < maximum(abs, u) || step_size < TILT_SMALLEST_STEP_SIZE
                gs = new
                break
            end
            step_size /= 2
        end
    end
    return gs, _largest_isospin(picture, gs)
end

# The tilted GS (see tilt_gaussian_state), with a warning if the tilt did not converge. The warning does not say that
# the sampling stays exact: a GS without weight at one parton per site has no projected state to sample.
function _tilted(picture::GutzwillerPicture, gs)
    tilted, isospin_left = tilt_gaussian_state(picture, gs)
    isospin_left > TILT_WARNING_THRESHOLD && @warn "The tilt of the parton state did not converge: the largest mean isospin of a site is $isospin_left. The tilt cannot bring every site to one parton on average, so the proposal is weaker. If the GS has no weight at one parton per site, the projected state is zero and cannot be sampled."
    return tilted
end

"""
    build_sweep_start(state::GutzwillerProjectedState, order, field) -> GutzwillerSweepStart

Builds the start data of the sweeps of the state for the order `order` of the sites. `field` is the field of step 4,
one value per site in this order, or `nothing`. The picture is that of the kind of GS that the state holds now.
"""
function build_sweep_start(state::GutzwillerProjectedState, order::AbstractVector{<:Integer}, field::Union{Nothing,AbstractVector{<:Real}})
    sort(collect(order)) == 1:state.N || throw(ArgumentError("the sampling order must be a permutation of 1:$(state.N)"))
    isnothing(field) || length(field) == state.N || throw(DimensionMismatch(
        "the field has $(length(field)) entries, the state $(state.N) sites",
    ))
    (; tilt, partners_per_site, tilt_update_sites) = state
    parent = state.parent
    picture = _picture(parent)
    sweep_field = isnothing(field) ? zeros(state.N) : collect(Float64, field)
    gs = _gaussian_state_data(parent)
    if any(!iszero, sweep_field)
        field_by_site = zeros(state.N) # the field is given in the order of the sweep
        field_by_site[order] = sweep_field
        gs = _with_field(picture, gs, field_by_site)
    end
    tilt && (gs = _tilted(picture, gs))
    matrix = _sweep_matrix(picture, gs, order)
    pairs = sort!(_strongest_pairs(_pair_strengths(picture, matrix), partners_per_site))
    first_pair = [searchsortedfirst(pairs, (position + 1, 0)) for position in 0:state.N]
    return GutzwillerSweepStart{typeof(picture),eltype(matrix)}(
        matrix, pairs, first_pair, sweep_field, collect(Int, order), _up_spins(parent, state.Nup), tilt, partners_per_site, tilt_update_sites,
    )
end

"""
    get_sweep_start(state::GutzwillerProjectedState, order) -> GutzwillerSweepStart

Returns the start data of the state for the order `order`: those that the state holds, if they were built for this
order and with the settings that the state has now, or new ones without a field. Several threads may ask at once.
Each then builds its own, which costs time but does no harm.
"""
function get_sweep_start(state::GutzwillerProjectedState, order::AbstractVector{<:Integer})
    start = @atomic state.sweep_start
    if isnothing(start) || start.sites != order || start.tilt != state.tilt ||
       start.partners_per_site != state.partners_per_site || start.tilt_update_sites != state.tilt_update_sites
        start = set_sweep_start!(state, order, nothing)
    end
    return start
end

"""
    set_sweep_start!(state::GutzwillerProjectedState, order, field) -> GutzwillerSweepStart

Builds the start data of the state for the order `order` and the field `field` (see [`build_sweep_start`](@ref)) and
stores them in the state.
"""
function set_sweep_start!(state::GutzwillerProjectedState, order::AbstractVector{<:Integer}, field::Union{Nothing,AbstractVector{<:Real}})
    start = build_sweep_start(state, order, field)
    @atomic state.sweep_start = start
    return start
end

# the number of the site that the sweep draws next
next_site(cache::GutzwillerSamplingCache) = cache.start.sites[cache.position]

# The logs of the weights of spin up and spin down for the next site, -Inf for a spin that is not proposed.
function _candidate_log_weights!(cache::GutzwillerSamplingCache)
    cache.position <= length(cache.start.sites) || throw(ArgumentError("all sites have already been drawn"))
    empty!(cache.work.column_sites)      # the columns kept for the tilt update belong to the site before
    up, down = _candidate_log_weight!(cache, 0), _candidate_log_weight!(cache, 1)
    cache.up_proposed, cache.down_proposed = up > -Inf, down > -Inf
    return up, down
end
function _candidate_log_weight!(cache::GutzwillerSamplingCache, spin::Int)
    start, position = cache.start, cache.position
    if start.up_spins != UP_SPINS_NOT_FIXED      # can this number of up spins still be reached?
        up_after = cache.up_spins_drawn + (spin == 0)
        sites_left = length(start.sites) - position
        (up_after > start.up_spins || up_after + sites_left < start.up_spins) && return -Inf
    end
    own_field = spin == 0 ? start.field[position] : -start.field[position]   # the PEPS already contains this site itself
    return _evaluate_candidate!(cache.work, start, position, spin) - own_field
end

"""
    projected_conditional_probabilities(cache::GutzwillerSamplingCache)

The weights `[up, down]` of the two spins of the next site of `cache`, with the larger one equal to 1. A spin that is
not proposed has the weight 0.
"""
function projected_conditional_probabilities(cache::GutzwillerSamplingCache)
    up, down = _candidate_log_weights!(cache)
    largest = max(up, down)
    largest == -Inf && return [0.0, 0.0]
    return [exp(up - largest), exp(down - largest)]
end

"""
    condition_projected_gaussian!(cache::GutzwillerSamplingCache, spin)

Fixes the spin of the next site of `cache`: `0` for up, `1` for down. Only a spin that got a weight in the last call of
`projected_conditional_probabilities` can be fixed.
"""
function condition_projected_gaussian!(cache::GutzwillerSamplingCache, spin::Integer)
    spin in (0, 1) || throw(ArgumentError("spin must be 0 or 1, got $spin"))
    cache.position <= length(cache.start.sites) || throw(ArgumentError("all sites have already been drawn"))
    (spin == 0 ? cache.up_proposed : cache.down_proposed) || throw(ArgumentError(
        "the spin $spin of the site $(next_site(cache)) has no weight in the proposal"))
    _draw_candidate!(cache.work, cache.start, cache.position, Int(spin))
    cache.position += 1
    cache.up_spins_drawn += spin == 0
    cache.up_proposed = cache.down_proposed = false
    return cache
end

###########################################################################################################
# Proposal: the block of one site, the only part that differs between the two pictures

# ---- b × b matrices as tuples, row by row, without allocations (b = 2 or 4 modes per site) ----

const SiteBlock{L,T} = NTuple{L,T}
const Block2{T} = NTuple{4,T}      # particle-hole picture: a 2 × 2 block of the correlation matrix C
const Block4 = NTuple{16,Float64}  # Majorana picture: a 4 × 4 block of G
@inline _width(::Type{<:NTuple{4,Any}}) = 2
@inline _width(::Type{<:NTuple{16,Any}}) = 4
@inline _width(A::SiteBlock) = _width(typeof(A))
# the block with the entries f(i, j)
@inline _block(f, ::Type{<:NTuple{4,Any}}) = (f(1, 1), f(1, 2), f(2, 1), f(2, 2))
@inline _block(f, ::Type{<:NTuple{16,Any}}) = (f(1, 1), f(1, 2), f(1, 3), f(1, 4), f(2, 1), f(2, 2), f(2, 3), f(2, 4),
                                               f(3, 1), f(3, 2), f(3, 3), f(3, 4), f(4, 1), f(4, 2), f(4, 3), f(4, 4))
@inline _at(A::SiteBlock, i, j) = @inbounds A[(i-1)*_width(A)+j]
@inline _identity(::Type{B}) where {T,B<:NTuple{<:Any,T}} = _block((i, j) -> T(i == j), B)
@inline _dagger(A::Block2) = (conj(A[1]), conj(A[3]), conj(A[2]), conj(A[4]))
@inline _dagger(A::Block4) = _block((i, j) -> _at(A, j, i), Block4)
@inline _mul(A::Block2, C::Block2) = (A[1] * C[1] + A[2] * C[3], A[1] * C[2] + A[2] * C[4], A[3] * C[1] + A[4] * C[3], A[3] * C[2] + A[4] * C[4])
@inline _mul(A::Block4, C::Block4) = _block((i, j) -> _at(A, i, 1) * _at(C, 1, j) + _at(A, i, 2) * _at(C, 2, j) + _at(A, i, 3) * _at(C, 3, j) + _at(A, i, 4) * _at(C, 4, j), Block4)
@inline _sandwich(A::SiteBlock, X::SiteBlock, B::SiteBlock) = _mul(_mul(A, X), _dagger(B))                 # A X B†
@inline _det(A::Block2) = A[1] * A[4] - A[2] * A[3]
@inline _inverse(A::Block2) = (d = _det(A); (A[4] / d, -A[2] / d, -A[3] / d, A[1] / d))
# an antisymmetric 4 × 4 block has six entries: its Pfaffian, and its inverse with this Pfaffian
@inline _pfaffian(K::Block4) = K[2] * K[12] - K[3] * K[8] + K[4] * K[7]
@inline _inverse(K::Block4, pfaffian) = (0.0, -K[12], K[8], -K[7], K[12], 0.0, -K[4], K[3], -K[8], K[4], 0.0, -K[2], K[7], -K[3], K[2], 0.0) ./ pfaffian
# the part of a block of a site that is left without rounding: Hermitian for C, antisymmetric for G
@inline _symmetrized(A::Block2) = (A .+ _dagger(A)) ./ 2
@inline _symmetrized(A::Block4) = (A .- _dagger(A)) ./ 2

_block_type(::ParticleHolePicture, ::Type{T}) where {T} = Block2{T}
_block_type(::MajoranaPicture, ::Type{Float64}) = Block4
# the entry above the diagonal that belongs to the entry x below it: C is Hermitian, G is antisymmetric
@inline _mirrored(::Type{<:Block2}, x) = conj(x)
@inline _mirrored(::Type{Block4}, x) = -x
# rows of the site l, columns of the site m
@inline _site_block(picture, X, l, m) = _site_block(_block_type(picture, eltype(X)), X, l, m)
@inline _site_block(::Type{B}, X, l, m) where {B<:SiteBlock} = _block((i, j) -> @inbounds(X[_width(B)*(l-1)+i, _width(B)*(m-1)+j]), B)

# ---- particle-hole picture ----

# probability that a site holds one parton: both modes full or both empty
@inline _single_parton_probability(C::Block2) = real(1 - C[1] - C[4] + 2_det(C))

# Probability that two sites both hold one parton. Cll, Cmm are the blocks of the two sites, Clm the block between
# them (rows of l, columns of m). It is the sum over (full, empty) on both sites of det(C - I_empty), four 4 × 4
# determinants. By the Laplace expansion along the rows of l, each of them is a sum over pairs of columns of a minor of
# the rows of l times the complementary minor of the rows of m. The minors of l depend only on the choice for l and
# those of m only on the choice for m, so the four determinants are one dot product of summed minors.
@inline function _pair_probability(Cll::Block2, Cmm::Block2, Clm::Block2)
    # rows of l: (Cll - x I, Clm), rows of m: (Cml, Cmm - y I), summed over x, y in {0, 1}
    a11, a12, a21, a22 = Cll
    b11, b12, b21, b22 = Clm
    d11, d12, d21, d22 = Cmm
    # minors of the rows of l, columns (1,2) (1,3) (1,4) (2,3) (2,4) (3,4), summed over x
    t12 = (a11 * a22 - a12 * a21) + ((a11 - 1) * (a22 - 1) - a12 * a21)
    t13 = (2a11 - 1) * b21 - 2a21 * b11
    t14 = (2a11 - 1) * b22 - 2a21 * b12
    t23 = 2a12 * b21 - (2a22 - 1) * b11
    t24 = 2a12 * b22 - (2a22 - 1) * b12
    t34 = 2(b11 * b22 - b12 * b21)
    # rows of m: (c11, c12, d11 - y, d12) and (c21, c22, d21, d22 - y), with Cml = Clm†
    c11, c12, c21, c22 = conj(b11), conj(b21), conj(b12), conj(b22)
    s12 = 2(c11 * c22 - c12 * c21)
    s13 = 2c11 * d21 - c21 * (2d11 - 1)
    s14 = c11 * (2d22 - 1) - 2c21 * d12
    s23 = 2c12 * d21 - c22 * (2d11 - 1)
    s24 = c12 * (2d22 - 1) - 2c22 * d12
    s34 = (d11 * d22 - d12 * d21) + ((d11 - 1) * (d22 - 1) - d12 * d21)
    return real(t12 * s34 - t13 * s24 + t14 * s23 + t23 * s14 - t24 * s13 + t34 * s12)
end

# The spin of a site is fixed: its probability, and the matrix Z with which the matrix of the other sites changes by
# X Z X†, where X are its columns of this site. Up: both modes are full. Down: both are empty.
@inline function _fixed_spin(C::Block2, spin)
    X = spin == 0 ? C : _identity(typeof(C)) .- C
    return real(_det(X)), spin == 0 ? .-_inverse(X) : _inverse(X)
end

# the mean isospin of a site: (τ_z, τ_x) for a real GS, (τ_z, τ_x, τ_y) for a complex one
@inline _isospin(C::Block2{<:Real}) = (C[1] - C[4], C[2] + C[3])
@inline _isospin(C::Block2{<:Complex}) = (real(C[1] - C[4]), real(C[2] + C[3]), real(im * (C[2] - C[3])))

# Covariance of the isospins τ_a of the site l and τ_b of another site m, row by row: -Re tr(C_lm† σ_a C_lm σ_b), with
# σ_1 = σ_z, σ_2 = σ_x and σ_3 = σ_y. B is the block C_lm of the correlation matrix.
@inline function _isospin_covariance(B::Block2{<:Real})
    B11, B12, B21, B22 = B
    return (-(B11^2 - B12^2 - B21^2 + B22^2), -2(B11 * B12 - B21 * B22), -2(B11 * B21 - B12 * B22), -2(B11 * B22 + B12 * B21))
end
const PAULI_ZXY = ((1.0 + 0.0im, 0.0im, 0.0im, -1.0 + 0.0im), (0.0im, 1.0 + 0.0im, 1.0 + 0.0im, 0.0im), (0.0im, -1.0im, 1.0im, 0.0im))
@inline function _isospin_covariance(B::Block2{<:Complex})
    return ntuple(Val(9)) do n
        X = _mul(_mul(_dagger(B), PAULI_ZXY[(n-1)÷3+1]), _mul(B, PAULI_ZXY[(n-1)%3+1]))
        -real(X[1] + X[4])
    end
end

# the tilt exp(-λ·σ/2) of the two modes of one site, to the given power
@inline function _tilt_block(λ::NTuple{2,Float64}, power)
    r = hypot(λ...)
    c, s = cosh(power * r / 2), sinh(power * r / 2) / r
    return (c - s * λ[1], -s * λ[2], -s * λ[2], c + s * λ[1])
end
@inline function _tilt_block(λ::NTuple{3,Float64}, power)
    r = hypot(λ...)
    c, s = cosh(power * r / 2), sinh(power * r / 2) / r
    return (complex(c - s * λ[1]), -s * complex(λ[2], -λ[3]), -s * complex(λ[2], λ[3]), complex(c + s * λ[1]))
end

# The tilt exp(-λ·τ/2) of a site with the block C (λ is not zero: the caller leaves such a site out). Returns the matrix Z
# of the change X Z X† of the correlation matrix before the factors of the tilt (see _fixed_spin and SweepWork), the log
# of the change of the norm, and the tilt of the site after it. With E = exp(-λ·σ/2) and D = E² - 1 the change is Z = -D (1 + C D)⁻¹, the norm changes by det(1 + C D).
@inline function _tilt_site(C::Block2, (A, shift), λ)
    D = _tilt_block(λ, 2) .- _identity(typeof(C))
    M = _identity(typeof(C)) .+ _mul(C, D)
    return .-_mul(D, _inverse(M)), log(abs(_det(M))), (_mul(_tilt_block(λ, 1), A), shift)
end

# ---- Majorana picture ----

#=
    The matrix G = 2Γ of the Majorana modes is real for every GS, also for one that does not conserve Sz and for one
    with complex parameters. The operator exp(-λ·τ/2) of the isospin of a site has the matrix
    (λ_1 J_1 + λ_2 J_2 + λ_3 J_3) / 2 in the four modes of the site, with J_a² = -1 (`_isospin_block` gives the sum).
=#
@inline _isospin_block((z, x, y)) = (0.0, z, x, y, -z, 0.0, y, -x, -x, -y, 0.0, z, -y, x, -z, 0.0)
# the matrix of -σ^z of the spin of a site, in the same convention
const MINUS_SPIN_Z = (0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0)

@inline _isospin(G::Block4) = (-(G[2] + G[12]) / 2, -(G[3] - G[8]) / 2, -(G[4] + G[7]) / 2)
# the Pfaffian of the block is the mean of the parity (-1)^n of the site
@inline _single_parton_probability(G::Block4) = (1 - _pfaffian(G)) / 2

# The 2 × 2 minors of a 4 × 4 block with the rows and the columns of each of the six pairs of modes below.
const MODE_PAIRS = ((1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3))
@inline function _minors(B::Block4)
    return ntuple(Val(36)) do n
        i, j = MODE_PAIRS[(n-1)÷6+1]
        k, l = MODE_PAIRS[(n-1)%6+1]
        _at(B, i, k) * _at(B, j, l) - _at(B, i, l) * _at(B, j, k)
    end
end
# the six entries of an antisymmetric block with which its entries MODE_PAIRS give twice its Pfaffian
@inline _complement(K::Block4) = (K[12], K[2], -K[8], -K[3], K[7], K[4])

# Probability that two sites both hold one parton: (1 - Pf Gll - Pf Gmm + Pf [Gll Glm; -Glmᵀ Gmm]) / 4. The Pfaffian of
# the 8 × 8 block is expanded in the number of modes of l that are paired with modes of m: 0, 2 or 4.
@inline function _pair_probability(Gll::Block4, Gmm::Block4, Glm::Block4)
    minors = _minors(Glm)
    a, d = _complement(Gll), _complement(Gmm)
    row(p) = ntuple(q -> minors[6(p-1)+q], Val(6))
    det_Glm = minors[1] * minors[8] + minors[2] * minors[7] - minors[3] * minors[10] - minors[4] * minors[9] + minors[5] * minors[12] + minors[6] * minors[11]
    two_modes = sum(ntuple(p -> a[p] * sum(row(p) .* d), Val(6)))
    pfaffian_l, pfaffian_m = _pfaffian(Gll), _pfaffian(Gmm)
    return (1 - pfaffian_l - pfaffian_m + pfaffian_l * pfaffian_m - two_modes + det_Glm) / 4
end

# the spin of a site is fixed (see the method of the particle-hole picture)
@inline function _fixed_spin(G::Block4, spin)
    K = spin == 0 ? G .- MINUS_SPIN_Z : G .+ MINUS_SPIN_Z
    pfaffian = _pfaffian(K)
    return -pfaffian / 4, _inverse(K, pfaffian)
end

# Covariance of the isospins of two different sites, row by row: -tr(J_aᵀ B J_b Bᵀ) / 8 with the block B of G between them.
@inline function _isospin_covariance(B::Block4)
    m = _minors(B)
    signs = (1, 1, 1, -1, 1, 1)    # the entries of J_z, J_x, J_y at MODE_PAIRS, two for each (see _isospin_block)
    return ntuple(Val(9)) do n
        p, q = 2((n - 1) ÷ 3), 2((n - 1) % 3)
        -(m[6p+q+1] + signs[q+2] * m[6p+q+2] + signs[p+2] * (m[6p+q+7] + signs[q+2] * m[6p+q+8])) / 4
    end
end

# The tilt exp(-λ·τ/2) of a site (see the method of the particle-hole picture). With r = |λ| and J = λ·J/r its matrix
# t = tanh(r/2) J changes G to t + (G⁻¹ - t)⁻¹ / cosh(r/2)² on the site. The norm changes by sinh(r/2)² |Pf(G - t⁻¹)|.
@inline function _tilt_site(G::Block4, (A, shift), λ)
    r = hypot(λ...)
    J = _isospin_block(λ ./ r)
    t, t_inverse = tanh(r / 2) .* J, -coth(r / 2) .* J
    K = G .- t_inverse
    pfaffian = _pfaffian(K)
    difference = t_inverse .- shift
    W = _mul(t_inverse, _inverse(difference, _pfaffian(difference)))
    tilt = (_mul(W, A) ./ cosh(r / 2), _symmetrized(t .+ _mul(W, shift) ./ cosh(r / 2)^2))
    return _inverse(K, pfaffian), log(sinh(r / 2)^2 * abs(pfaffian)), tilt
end

###########################################################################################################
# Proposal: the GS before the sweep (tilt, field and pairs)

# Mean u and covariance K of the isospins of one site with the block `block`, written at the entries after `o`.
# `shift` is added to the fluctuation of every isospin.
@inline function _write_isospin!(u, K, o, block, shift)
    mean = _isospin(block)
    fluctuation = 1 - _single_parton_probability(block)    # the probability of no parton or of two
    @inbounds for a in eachindex(mean)
        u[o+a] = mean[a]
        for b in eachindex(mean)
            K[o+a, o+b] = (a == b) * (fluctuation + shift) - mean[a] * mean[b]
        end
    end
end
# the covariance of the isospins of two sites with the block `block` between them, at the rows after `row` and the columns after `col`
@inline function _write_isospin_covariance!(K, row, col, block)
    covariance = _isospin_covariance(block)
    n = length(covariance) == 4 ? 2 : 3
    @inbounds for a in 1:n, b in 1:n
        K[row+a, col+b] = covariance[n*(a-1)+b]
    end
end

# The matrix of a GS as the build of the start data hands it from step to step (see _gaussian_state_data), and the
# number of its modes per site
_state_matrix(::ParticleHolePicture, gs) = gs.correlations
_state_matrix(::MajoranaPicture, G) = G
_modes_per_site(::ParticleHolePicture) = 2
_modes_per_site(::MajoranaPicture) = 4

# mean u and covariance K of the isospins of all sites of the GS: two or three entries per site (see _isospin)
function _isospin_statistics(picture::GutzwillerPicture, gs)
    X = _state_matrix(picture, gs)
    N = size(X, 1) ÷ _modes_per_site(picture)
    n = length(_isospin(_site_block(picture, X, 1, 1)))
    u, K = zeros(n * N), zeros(n * N, n * N)
    for l in 1:N
        _write_isospin!(u, K, n * (l - 1), _site_block(picture, X, l, l), 0.0)
        for m in 1:l-1
            _write_isospin_covariance!(K, n * (m - 1), n * (l - 1), _site_block(picture, X, m, l))
        end
    end
    return u, Symmetric(K, :U)      # only this triangle is filled; its diagonalisation is 8 % faster than with the other
end

# the largest mean isospin of a site of the GS
function _largest_isospin(picture::GutzwillerPicture, gs)
    X = _state_matrix(picture, gs)
    return maximum(maximum(abs, _isospin(_site_block(picture, X, l, l))) for l in 1:size(X, 1)÷_modes_per_site(picture))
end

# the matrix of the GS with the sites in the order `sites` in which they are drawn
function _sweep_matrix(picture::GutzwillerPicture, gs, sites)
    b = _modes_per_site(picture)
    modes = [b * (site - 1) + i for site in sites for i in 1:b]
    return _state_matrix(picture, gs)[modes, modes]
end

# The strength of the correlation between every two sites, for the choice of the pairs of the factor F_k (see
# _strongest_pairs): the sum of the squares of the block between the two sites. For a GS that conserves Sz it is 8 times
# larger in the Majorana picture, so both pictures pick the same pairs.
function _pair_strengths(picture::GutzwillerPicture, X)
    N = size(X, 1) ÷ _modes_per_site(picture)
    return [sum(abs2, _site_block(picture, X, l, m)) for l in 1:N, m in 1:N]
end

# ---- particle-hole picture ----

# The correlation matrix C = Q Q† of the Slater determinant of the columns of `orbitals`, which need not be orthonormal.
# It is the product of one matrix with its own adjoint, so it is exactly Hermitian.
_correlations(orbitals) = (Q = Matrix(qr(orbitals).Q); Q * Q')

# The GS in the particle-hole picture, as the build of the start data hands it from step to step: its occupied
# orbitals (as columns; after a field or a tilt they are not orthonormal) and its correlation matrix. The sites are in
# their natural order. The orbitals of the GS itself are those that `parent` holds; they are never written.
_gaussian_state_data(parent::ParticleHoleParent) =
    (orbitals=parent.occupied_orbitals, correlations=_correlations(parent.occupied_orbitals))

# The GS with a field (step 4): |GS⟩ -> ∏_l exp(h_l σ^z_l / 2) |GS⟩ with the Pauli matrix σ^z_l of the spin of the
# site l and h_l = field_by_site[l]. In the particle-hole picture both modes of the site are multiplied by exp(h_l / 2).
function _with_field(::ParticleHolePicture, gs, field_by_site)
    orbitals = repeat(exp.(field_by_site ./ 2), inner=2) .* gs.orbitals
    return (orbitals=orbitals, correlations=_correlations(orbitals))
end

# The GS after the tilt ∏_l exp(-λ_l·τ_l/2) (see tilt_gaussian_state): the two rows of every site of the orbitals are
# multiplied by the 2 × 2 matrix of the tilt of the site. λ holds the components of all sites one after the other, in
# the order of `_isospin`.
function _with_tilt(::ParticleHolePicture, gs, λ)
    Φ = gs.orbitals
    tilted = copy(Φ)
    for (l, λ_l) in enumerate(Iterators.partition(λ, 2length(λ) ÷ size(Φ, 1)))
        all(iszero, λ_l) && continue
        block = _tilt_block(Tuple(λ_l), 1)
        r1, r2 = Φ[2l-1, :], Φ[2l, :]
        tilted[2l-1, :] .= block[1] .* r1 .+ block[2] .* r2
        tilted[2l, :] .= block[3] .* r1 .+ block[4] .* r2
    end
    return (orbitals=tilted, correlations=_correlations(tilted))
end

# the number of up spins of every configuration with a nonzero amplitude (see ParticleHoleParent)
_up_spins(parent::ParticleHoleParent, Nup) = parent.M ÷ 2

# ---- Majorana picture ----

#=
    The operators that give zero on the GS, as columns of a 4N × 2N matrix with orthonormal columns: the column
    (a, b) stands for the operator Σ_m (a[m] f_m + b[m] f†_m). They fix the GS, and the direct sampling starts
    from them.
=#

# A Slater determinant has no parton in an empty orbital χ and no room for another one in a filled orbital φ:
# Σ_m conj(χ[m]) f_m and Σ_m φ[m] f†_m give zero. The orbitals need not be orthonormal.
# Any orthonormal basis of the filled orbitals gives the same GS. So QR is enough, and it always works: the SVD of LAPACK
# (gesdd) now and then does not converge on orthonormal orbitals, whose singular values are all equal (see `_svd_robust`).
function _annihilators(parent::SlaterParent)
    n_modes, N = size(parent.occupied_orbitals)
    basis = qr(parent.occupied_orbitals).Q * Matrix{ComplexF64}(I, n_modes, n_modes) # its first N columns span the filled orbitals
    filled, empty = basis[:, 1:N], basis[:, N+1:end]
    return [conj(empty) zero(filled); zero(empty) filled]
end

# The GS with pairing has no quasiparticle: the adjoint Σ_m (conj(u[m]) f_m + conj(v[m]) f†_m) of every operator
# that creates one gives zero.
_annihilators(parent::PairedParent) = conj(parent.quasiparticles)

# The GS in the Majorana picture, as the build of the start data hands it from step to step: the matrix G = 2Γ with
# the covariance matrix Γ of the GS. The sites are in their natural order.
_gaussian_state_data(parent::Union{SlaterParent,PairedParent}) = 2 .* _covariance_matrix(_annihilators(parent))

# The GS after the operator exp(X_l / 2) on every site, where X_l has the 4 × 4 matrix r_l J_l with J_l² = -1.
# `site_operator(l)` gives cosh(r_l / 2) and the block sinh(r_l / 2) J_l of the site l.
function _with_site_operators(G, site_operator)
    numerator, denominator = similar(G), similar(G)
    for l in 1:size(G, 1)÷4
        modes = 4l-3:4l
        cosine, block = site_operator(l)
        sine = [_at(block, i, j) for i in 1:4, j in 1:4]
        numerator[modes, :] = cosine .* view(G, modes, :)
        numerator[modes, modes] += sine
        denominator[modes, :] = -sine * view(G, modes, :)
        denominator[modes, modes] += cosine * I
    end
    new = numerator / lu!(denominator)
    return (new .- new') ./ 2
end

# the GS with a field and the GS after a tilt (see the methods of the particle-hole picture)
_with_field(::MajoranaPicture, G, h) = _with_site_operators(G, l -> (cosh(h[l] / 2), -sinh(h[l] / 2) .* MINUS_SPIN_Z))
function _with_tilt(::MajoranaPicture, G, λ)
    return _with_site_operators(G, function (l)
        λ_l = (λ[3l-2], λ[3l-1], λ[3l])
        r = hypot(λ_l...)
        return cosh(r / 2), (r == 0 ? 0.5 : sinh(r / 2) / r) .* _isospin_block(λ_l)
    end)
end

# the number of up spins of every configuration: `Nup` of the state, or UP_SPINS_NOT_FIXED if the state fixes none
_up_spins(::Union{SlaterParent,PairedParent}, Nup) = something(Nup, UP_SPINS_NOT_FIXED)

# The covariance matrix Γ in the Majorana basis from which the samples are drawn without a field: that of the GS after
# the tilt of step 1 (or without it), with the sites in their natural order. Only the Majorana picture has one.
function _tilted_covariance_matrix(parent::Union{SlaterParent,PairedParent}, tilt::Bool)
    G = _gaussian_state_data(parent)
    tilt && (G = _tilted(MajoranaPicture(), G))
    return G ./ 2
end

###########################################################################################################
# Proposal: one sweep, the same for both pictures

"""
    SweepBlocks

What a sweep knows about the sites not drawn yet, besides the matrix itself. The sweep has one of them, and each of the
two candidates (spin up and spin down on the next site) has its own.

# Fields
- `site::Vector{B}`, `pair::Vector{B}`: The block of `X̂` of every site, and that between the two sites of every pair.
- `tilt::Vector{Tuple{B,B}}`: The factor `A_l` and the shift `S_l` of every site (see [`SweepWork`](@ref)).
"""
struct SweepBlocks{B<:SiteBlock}
    site::Vector{B}
    pair::Vector{B}
    tilt::Vector{Tuple{B,B}}
end
SweepBlocks{B}(n_sites::Int, n_pairs::Int) where {B} =
    SweepBlocks{B}(fill(_identity(B), n_sites), fill(_identity(B), n_pairs), fill((_identity(B), zero.(_identity(B))), n_sites))

"""
    SweepCandidate

One candidate: spin up or down on the next site. Its change of `X̂` is a sum of terms: a few from the drawn site, and a
few from every site whose tilt it updates.

# Fields
- `blocks::SweepBlocks{B}`: The blocks with the change of the candidate.
- `x::Matrix{T}`, `y::Matrix{T}`, `n_rows::Int`: The change `Σ_a x[a, :] y[a, :]†` of `X̂`, and the number of its terms.
- `true_site::Vector{B}`: The block of `X` (with the tilt) of every site not drawn yet.
- `squared_isospin::Vector{Float64}`: The squared mean isospin of these sites, for the choice of the sites of the tilt update.
- `single_probability::Vector{Float64}`: The probability of one parton on these sites, at least `WEIGHT_FLOOR`. `_log_pair_factor!` fills it.
"""
mutable struct SweepCandidate{B<:SiteBlock,T}
    const blocks::SweepBlocks{B}
    const x::Matrix{T}
    const y::Matrix{T}
    n_rows::Int
    const true_site::Vector{B}
    const single_probability::Vector{Float64}
    const squared_isospin::Vector{Float64}
end

"""
    SweepWork(start::GutzwillerSweepStart)

The work space of one sweep: everything that the sweep writes.

The matrix of the sites not drawn yet, `X = C` or `X = G`, is `X = S + A X̂ A†`. `A` and `S` are block diagonal: they hold
the tilt updates of every site so far (`A = 1` and `S = 0` at the beginning; `S` stays zero in the particle-hole
picture). In this form fixing a spin and tilting a site are changes of `X̂` of low rank: with the columns `V` of `X̂` of
this site, `X̂` changes by `V Z V†`. Only `Z` depends on the picture (`_fixed_spin`, `_tilt_site`).

The change of the drawn candidate is not applied at once: `X̂` is the stored lower triangle plus `pending_x pending_y†`.
The collected changes are added to the stored triangle before their rank exceeds `_pending_rank` (`_apply_pending!`). A
step only reads the true columns of its own site and those of the sites whose tilt it updates, and for the message
(step 5) single blocks between two undrawn sites (`_true_block`). The blocks of the sites and of the pairs are kept up
to date in every step.

# Fields
- `stored::Matrix{T}`: The lower triangle of `X̂` without the collected changes.
- `pending_x::Matrix{T}`, `pending_y::Matrix{T}`, `n_pending::Int`: The collected changes as columns, and their rank.
- `blocks::SweepBlocks{B}`: The blocks of the true `X̂` (stored plus collected).
- `candidates::NTuple{2,SweepCandidate{B,T}}`: Spin up and spin down on the next site.
- `columns::Matrix{T}`, `column_sites::Vector{Int}`: True columns of `X̂`, kept for one step and shared by the two candidates, and the sites they belong to: first the site that is drawn, then sites with a tilt update.
- `tilt_sites::Vector{Int}`: The sites of the tilt update.
- `isospin_covariance::Matrix{Float64}`, `isospin_mean::Vector{Float64}`: The covariance and the mean of the isospins of these sites. The mean is overwritten by the Newton step.
"""
mutable struct SweepWork{B<:SiteBlock,T}
    const stored::Matrix{T}
    const pending_x::Matrix{T}
    const pending_y::Matrix{T}
    n_pending::Int
    const blocks::SweepBlocks{B}
    const candidates::NTuple{2,SweepCandidate{B,T}}
    const columns::Matrix{T}
    const column_sites::Vector{Int}
    const tilt_sites::Vector{Int}
    const isospin_covariance::Matrix{Float64}
    const isospin_mean::Vector{Float64}
end
function SweepWork(start::GutzwillerSweepStart{P,T}) where {P,T}
    B = _block_type(P(), T)
    b = _width(B)
    n_sites, n_pairs, n_tilt_sites = length(start.sites), length(start.pairs), start.tilt_update_sites
    n_modes = b * n_sites
    n_isospins = length(_isospin(_identity(B))) * n_tilt_sites
    rank = _candidate_rank(start)
    candidate() = SweepCandidate{B,T}(SweepBlocks{B}(n_sites, n_pairs), zeros(T, rank, n_modes), zeros(T, rank, n_modes), 0,
        fill(_identity(B), n_sites), zeros(n_sites), zeros(n_sites))
    work = SweepWork{B,T}(
        copy(start.matrix), zeros(T, n_modes, _pending_rank(start)), zeros(T, n_modes, _pending_rank(start)), 0,
        SweepBlocks{B}(n_sites, n_pairs), (candidate(), candidate()),
        zeros(T, n_modes, b * (1 + 2n_tilt_sites)), Int[],
        zeros(Int, n_tilt_sites), zeros(n_isospins, n_isospins), zeros(n_isospins),
    )
    for l in 1:n_sites
        work.blocks.site[l] = _site_block(B, start.matrix, l, l)
    end
    for (q, (l, m)) in enumerate(start.pairs)
        work.blocks.pair[q] = _site_block(B, start.matrix, l, m)
    end
    return work
end
# the rank of the change of a candidate: the modes of the drawn site and those of the sites whose tilt it updates
_candidate_rank(start::GutzwillerSweepStart{P}) where {P} = _modes_per_site(P()) * (1 + start.tilt_update_sites)
# the rank of the collected changes up to which they wait
_pending_rank(start::GutzwillerSweepStart) = max(PENDING_RANK, _candidate_rank(start))

# the sweep of a GS that conserves Sz, and that of every other GS
const ParticleHoleSamplingCache = GutzwillerSamplingCache{ParticleHolePicture}
const MajoranaSamplingCache = GutzwillerSamplingCache{MajoranaPicture}

# The first of the columns of `work.columns` that hold the true columns of X̂ (stored plus collected changes) of the site
# `site`, on the rows of the sites after the position. They are read once per step.
function _true_columns!(work::SweepWork{B}, site, position) where {B}
    b = _width(B)
    known = findfirst(==(site), work.column_sites)
    isnothing(known) || return b * (known - 1) + 1
    push!(work.column_sites, site)
    c0 = b * (length(work.column_sites) - 1) + 1
    columns = b*(site-1)+1:b*site
    rows = b*position+1:size(work.stored, 1)
    @inbounds for (c, j) in enumerate(columns), i in rows
        work.columns[i, c0+c-1] = i >= j ? work.stored[i, j] : _mirrored(B, work.stored[j, i])   # only the lower triangle is stored
    end
    pending = 1:work.n_pending
    isempty(pending) || mul!(view(work.columns, rows, c0:c0+b-1), view(work.pending_x, rows, pending), view(work.pending_y, columns, pending)', 1.0, 1.0)
    return c0
end

# Σ_{a in terms} x[a, l]  y[a, m]†: the block (rows of the site l, columns of the site m) of the change of the candidate
@inline function _change(candidate::SweepCandidate{B,T}, l, m, terms) where {B,T}
    b = _width(B)
    change = zero.(_identity(B))
    @inbounds for a in terms
        change = change .+ _block((i, j) -> @inbounds(candidate.x[a, b*(l-1)+i] * conj(candidate.y[a, b*(m-1)+j])), B)
    end
    return change
end

# The site `site` is changed: X̂ changes by V Ẑ V† with the columns V of X̂ of this site, Ẑ = A† Z A and the factor A of its
# tilt. This gives b more rows of x and y, and new blocks of all sites after the position.
function _change_candidate!(work::SweepWork{B}, candidate::SweepCandidate{B}, site, Z, A, position) where {B}
    b = _width(B)
    Ẑ_dagger = _dagger(_symmetrized(_sandwich(_dagger(A), Z, _dagger(A))))
    c0 = _true_columns!(work, site, position)
    n = candidate.n_rows
    @inbounds for l in position+1:length(candidate.true_site)
        V = _block((i, a) -> @inbounds(work.columns[b*(l-1)+i, c0+a-1]), B) .+ _change(candidate, l, site, 1:n)
        Y = _mul(V, Ẑ_dagger)
        for i in 1:b, a in 1:b
            candidate.x[n+a, b*(l-1)+i] = _at(V, i, a)
            candidate.y[n+a, b*(l-1)+i] = _at(Y, i, a)
        end
        candidate.blocks.site[l] = candidate.blocks.site[l] .+ _symmetrized(_mul(V, _dagger(Y)))
    end
    candidate.n_rows = n + b
end

# the block of X of the site l from that of X̂, with the tilt of the site
@inline _true_site_block(blocks::SweepBlocks, l) = @inbounds ((A, S) = blocks.tilt[l]; S .+ _sandwich(A, blocks.site[l], A))

# the true block and the squared mean isospin of every site not drawn yet
function _refresh_sites!(candidate::SweepCandidate, position)
    @inbounds for l in position+1:length(candidate.true_site)
        block = candidate.true_site[l] = _true_site_block(candidate.blocks, l)
        candidate.squared_isospin[l] = sum(abs2, _isospin(block))
    end
end

# One candidate: the site at the position `position` gets the spin `spin` (0 = up, 1 = down). Returns the log of
# (probability of this spin in the GS) × (change of the norm by the tilt update) × F_k, or -Inf if the spin is not proposed.
function _evaluate_candidate!(work::SweepWork, start::GutzwillerSweepStart, position, spin)
    N = length(start.sites)
    probability, Z = _fixed_spin(_true_site_block(work.blocks, position), spin)
    probability > PROBABILITY_FLOOR || return -Inf
    position == N && return log(probability)
    candidate = work.candidates[spin+1]
    candidate.n_rows = 0
    copyto!(candidate.blocks.site, position + 1, work.blocks.site, position + 1, N - position)
    copyto!(candidate.blocks.tilt, position + 1, work.blocks.tilt, position + 1, N - position)
    _change_candidate!(work, candidate, position, Z, work.blocks.tilt[position][1], position)
    _refresh_sites!(candidate, position)
    log_norm_change = start.tilt_update_sites > 0 ? _update_tilt!(work, candidate, start, position) : 0.0
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        candidate.blocks.pair[q] = work.blocks.pair[q] .+ _change(candidate, start.pairs[q]..., 1:candidate.n_rows)
    end
    return log(probability) + log_norm_change + (start.partners_per_site > 0 ? _log_pair_factor!(candidate, start, position) : 0.0)
end

# a product of positive factors as mantissa × 2^exponent: no logarithm per factor, no underflow or overflow
@inline function _times(mantissa, exponent, x)
    if !(1 / PRODUCT_RANGE < x < PRODUCT_RANGE)
        f, e = frexp(x)
        x = f
        exponent += e
    end
    mantissa *= x
    if !(1 / PRODUCT_RANGE < mantissa < PRODUCT_RANGE)
        f, e = frexp(mantissa)
        mantissa = f
        exponent += e
    end
    return mantissa, exponent
end

# log F_k = log( ∏_l W_l ∏_pairs P_lm / (W_l W_m) ) for the candidate, over the sites and pairs after the position.
# W_l is the probability that the site l holds one parton, P_lm that both l and m do.
function _log_pair_factor!(candidate::SweepCandidate, start::GutzwillerSweepStart, position)
    (; blocks, true_site, single_probability) = candidate
    mantissa, exponent = 1.0, 0
    @inbounds for l in position+1:length(start.sites)
        single_probability[l] = max(_single_parton_probability(true_site[l]), WEIGHT_FLOOR)
        mantissa, exponent = _times(mantissa, exponent, single_probability[l])
    end
    @inbounds for q in start.first_pair[position+1]:length(start.pairs)
        l, m = start.pairs[q]
        pair_probability = _pair_probability(true_site[l], true_site[m], _sandwich(blocks.tilt[l][1], blocks.pair[q], blocks.tilt[m][1]))
        mantissa, exponent = _times(mantissa, exponent, max(pair_probability, WEIGHT_FLOOR) / (single_probability[l] * single_probability[m]))
    end
    return log(mantissa) + exponent * log(2.0)
end

# Cholesky solve of the symmetric positive n × n system K x = b in place (K is overwritten by its factor, b by x).
# Returns false if K is not positive definite. Written out because the systems are small (9 × 9 with 3 sites) and the
# library call takes about twice as long for them.
function _cholesky_solve!(K, b, n)
    @inbounds for j in 1:n
        s = K[j, j]
        for k in 1:j-1
            s -= K[j, k]^2
        end
        s > 0 || return false
        s = sqrt(s)
        K[j, j] = s
        for i in j+1:n
            t = K[i, j]
            for k in 1:j-1
                t -= K[i, k] * K[j, k]
            end
            K[i, j] = t / s
        end
    end
    @inbounds for i in 1:n               # L y = b
        t = b[i]
        for k in 1:i-1
            t -= K[i, k] * b[k]
        end
        b[i] = t / K[i, i]
    end
    @inbounds for i in n:-1:1            # L' x = y
        t = b[i]
        for k in i+1:n
            t -= K[k, i] * b[k]
        end
        b[i] = t / K[i, i]
    end
    return true
end

# One Newton step of the tilt (step 3) for the candidate, on the sites not drawn yet with the largest mean isospin.
# Returns the log of the change of the norm.
function _update_tilt!(work::SweepWork{B}, candidate::SweepCandidate{B}, start::GutzwillerSweepStart, position) where {B}
    b = _width(B)
    N = length(start.sites)
    n = min(start.tilt_update_sites, N - position)
    sites = view(work.tilt_sites, 1:n)
    _select_largest!(sites, candidate.squared_isospin, position+1:N)
    # mean u and covariance K of the isospins of these sites; the Newton step is λ = K⁻¹ u
    K, step = work.isospin_covariance, work.isospin_mean
    n_components = length(_isospin(_identity(B)))
    tilt = candidate.blocks.tilt
    @inbounds for i in 1:n
        _write_isospin!(step, K, n_components * (i - 1), candidate.true_site[sites[i]], ISOSPIN_COVARIANCE_SHIFT)
        for j in 1:i-1
            c0 = _true_columns!(work, sites[j], position)
            block = _block((r, c) -> @inbounds(work.columns[b*(sites[i]-1)+r, c0+c-1]), B) .+ _change(candidate, sites[i], sites[j], 1:b)
            _write_isospin_covariance!(K, n_components * (i - 1), n_components * (j - 1), _sandwich(tilt[sites[i]][1], block, tilt[sites[j]][1]))
        end
    end
    _cholesky_solve!(K, step, n_components * n) || return 0.0
    largest = maximum(abs, view(step, 1:n_components*n))
    scale = largest > TILT_UPDATE_LARGEST_STEP ? TILT_UPDATE_LARGEST_STEP / largest : 1.0
    # the tilts are applied one after the other: each sees the matrix with the ones before it
    log_norm_change = 0.0
    @inbounds for (i, site) in enumerate(sites)
        λ = ntuple(a -> scale * step[n_components*(i-1)+a], Val(n_components))
        all(x -> abs(x) < eps(), λ) && continue      # this tilt is 1 up to rounding
        Z, log_norm_factor, new_tilt = _tilt_site(_true_site_block(candidate.blocks, site), tilt[site], λ)
        _change_candidate!(work, candidate, site, Z, tilt[site][1], position)
        tilt[site] = new_tilt
        log_norm_change += log_norm_factor
    end
    _refresh_sites!(candidate, position)
    return log_norm_change
end

# Apply the collected changes to the stored matrix: its lower triangle gets pending_x pending_y†, the same numbers that
# _true_columns! adds before. Every block of columns is one product on the rows from its first column on. This is
# about 60 % of the work of a rank-2k update (syr2k), which forms both this product and its adjoint. The entries above
# the diagonal inside a block are written too and never read (_true_columns! reads row >= column only).
function _apply_pending!(work::SweepWork, rows)
    pending = 1:work.n_pending
    last_row = last(rows)
    width = cld(length(rows), FLUSH_COLUMN_BLOCKS)
    for c0 in first(rows):width:last_row
        columns = c0:min(c0 + width - 1, last_row)
        mul!(view(work.stored, c0:last_row, columns), view(work.pending_x, c0:last_row, pending), view(work.pending_y, columns, pending)', 1.0, 1.0)
    end
    work.n_pending = 0
end

# the candidate `spin` (0 = up, 1 = down) of the site at the position `position` is drawn: its changes become those of
# the sweep
function _draw_candidate!(work::SweepWork{B}, start::GutzwillerSweepStart, position, spin) where {B}
    N = length(start.sites)
    position == N && return
    candidate = work.candidates[spin+1]
    copyto!(work.blocks.site, position + 1, candidate.blocks.site, position + 1, N - position)
    copyto!(work.blocks.tilt, position + 1, candidate.blocks.tilt, position + 1, N - position)
    first_pair = start.first_pair[position+1]
    copyto!(work.blocks.pair, first_pair, candidate.blocks.pair, first_pair, length(start.pairs) - first_pair + 1)
    rows = _width(B)*position+1:size(work.stored, 1)
    @inbounds for a in 1:candidate.n_rows, r in rows
        work.pending_x[r, work.n_pending+a] = candidate.x[a, r]
        work.pending_y[r, work.n_pending+a] = candidate.y[a, r]
    end
    work.n_pending += candidate.n_rows
    work.n_pending + _candidate_rank(start) > _pending_rank(start) && _apply_pending!(work, rows)
    return
end

###########################################################################################################
# Proposal: the message to the PEPS (step 5)

"""
    GutzwillerMessage(cache::GutzwillerSamplingCache, sites)

The spins that are not drawn yet as the GS sees them, in the row that is drawn and in the next one: a chain in which the
spins of a column of the lattice depend only on those of the columns next to it (see [`column_links`](@ref)). `sites[j]`
are the positions in the sweep of the one or two sites of the column `j`. The values of a column are numbered from 1, with
the first site as the fast one: (0), (1) or (0, 0), (1, 0), (0, 1), (1, 1). In the last row, with one site per column, the
number of up spins is known if the state has a fixed one. The value `1 + s + 2m` then also counts the up spins `m` of the
columns up to this one.
"""
struct GutzwillerMessage{C<:GutzwillerSamplingCache,B<:SiteBlock}
    cache::C                               # the sweep
    sites::Vector{Vector{Int}}
    counts::Union{Nothing,UnitRange{Int}}  # last row with a fixed number of up spins: the values of m, 0 to the up spins of this row
    blocks::Vector{Matrix{B}}              # work space of `_spin_probabilities!`
    probabilities::Vector{Vector{Float64}}
end
function GutzwillerMessage(cache::GutzwillerSamplingCache, sites)
    n = length(first(sites))
    counts = n == 1 && cache.start.up_spins != UP_SPINS_NOT_FIXED ? (0:cache.start.up_spins-cache.up_spins_drawn) : nothing
    blocks = [similar(cache.work.blocks.site, 2n, 2n) for _ in 1:2n]
    return GutzwillerMessage(cache, sites, counts, blocks, [zeros(2^a) for a in 0:2n])
end

"""
    column_links(message::GutzwillerMessage, j)

`links[a, b]` is the probability that the sites of the columns `j` and `j+1` hold one parton each with the spins of the
values `a` and `b`, in the GS with the spins drawn so far, and `alone[a]` the same for the column `j` alone. Before the first
and after the last column there is one value. The GS contains the field of step 4, which the PEPS has already:
`peps_links` are the links without the field of the first site of the column `j+1`. That of the second one is taken out in
the layer below the row (see `get_column`).
"""
function column_links(message::GutzwillerMessage, j)
    (; cache, sites, counts, probabilities) = message
    this, next = j > 0 ? sites[j] : Int[], j < length(sites) ? sites[j+1] : Int[]
    _spin_probabilities!(message, [this; next])
    # The floor keeps links ./ alone finite: a value can have the probability 0, for example if all up spins are drawn already.
    # `max.` also makes new arrays: the next call writes into `probabilities` again
    alone = max.(probabilities[length(this)+1], PROBABILITY_FLOOR)
    links = both = max.(reshape(probabilities[length(this)+length(next)+1], length(alone), :), PROBABILITY_FLOOR)
    if !isnothing(counts)
        # from a to b the count m grows by one if the spin of b is up. It starts with 0 and ends with the up spins of this row
        from, to = j > 0 ? counts : 0:0, isempty(next) ? (last(counts):last(counts)) : counts
        links = [both[a, b] * (m_b - m_a == (!isempty(next) && b == 1)) for a in axes(both, 1), m_a in from, b in axes(both, 2), m_b in to]
        links, alone = reshape(links, length(alone) * length(from), :), repeat(alone, length(from))
    end
    isempty(next) && return (; links, peps_links=links, alone)
    # the first site is the fast one: for b = 1, 2, 3, ... its spin is up, down, up, ...
    factors = repeat([without_field(cache.start.field[first(next)])...]', 1, size(links, 2) ÷ 2)
    return (; links, peps_links=links .* factors, alone)
end
# exp(-h σ) for spin up and down: it takes the field h of a site out of the weights of its spins
without_field(h) = (exp(-h), exp(h))

# the block of the matrix X of the sweep, with the tilts, between two undrawn sites: rows of the site l, columns of the site m
function _true_block(work::SweepWork{B}, l, m) where {B}
    l == m && return _true_site_block(work.blocks, l)
    b = _width(B)
    block = _block(B) do i, j
        row, column = b * (l - 1) + i, b * (m - 1) + j
        x = @inbounds row > column ? work.stored[row, column] : _mirrored(B, work.stored[column, row]) # only the lower triangle is stored
        @inbounds for a in 1:work.n_pending
            x += work.pending_x[row, a] * conj(work.pending_y[column, a])
        end
        return x
    end
    return _sandwich(work.blocks.tilt[l][1], block, work.blocks.tilt[m][1])
end

# The probabilities of the spins of a few undrawn sites, one site after the other. probabilities[a+1][value]: the first a sites hold one
# parton each with the spins of `value` (the first site is the fast one). blocks[a]: the blocks between the sites a, a+1, ..., with the
# spins of the sites before fixed.
function _spin_probabilities!(message::GutzwillerMessage, sites)
    (; cache, blocks, probabilities) = message
    foreach(p -> fill!(p, 0.0), probabilities)
    for a in eachindex(sites), b in 1:a
        blocks[1][a, b] = _true_block(cache.work, sites[a], sites[b])
    end
    _fix_spins!(message, length(sites), 1, 1, 1.0)
end
# Fixes the spins of the sites a, ..., n in all ways. `value`: the spins of the sites before, `probability`: their probability
function _fix_spins!(message::GutzwillerMessage, n, a, value, probability)
    (; blocks, probabilities) = message
    probabilities[a][value] = probability
    a > n && return
    for spin in 0:1
        conditional, Z = _fixed_spin(blocks[a][a, a], spin)
        conditional > PROBABILITY_FLOOR || continue
        for l in a+1:n, m in a+1:l
            blocks[a+1][l, m] = blocks[a][l, m] .+ _sandwich(blocks[a][l, a], Z, blocks[a][m, a])
        end
        _fix_spins!(message, n, a + 1, value + spin * 2^(a - 1), probability * conditional)
    end
end

###########################################################################################################
# Glue to sampling

# the sweep of one sample: the start data of the state and a work space of its own (see sample_ρr in sampling.jl)
_direct_sampling_cache(state::GutzwillerProjectedState, order) = GutzwillerSamplingCache(get_sweep_start(state, order))
