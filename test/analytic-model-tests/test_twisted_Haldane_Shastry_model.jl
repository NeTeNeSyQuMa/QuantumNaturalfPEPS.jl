using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using LinearAlgebra
using Random
using Test

#=
    Twisted Haldane-Shastry model: a model with an analytic ground state that needs complex parameters. It tests the
    joint optimization of a PEPS and a Gutzwiller-projected parton state with complex parameters in both parts.

    The Haldane-Shastry model is a ring of N spins 1/2 (N even) on the unit circle, η_α = exp(2πi α / N),

        H = (2π/N)^2 Σ_{α<β} S_α·S_β / |η_α - η_β|^2,                                             (2.2.1)

    with the conventions and the equation numbers (2.2.x) of
        M. Greiter, "Mapping of Parent Hamiltonians", Section 2.2, https://arxiv.org/abs/1109.6104
    Its ground state |ψ_0> is the Gutzwiller projection of a filled band in which each spin species fills N/2
    adjacent momenta (2.2.18), (2.2.19). It is a singlet, S_tot |ψ_0> = 0 (2.2.30), with the energy

        E_0 = -(π^2 / 24) (N + 5 / N).                                                            (2.2.5)

    Its amplitudes are real up to one common phase: with the positions z_i of the up spins they are
    Π_{i<j} (z_i - z_j)^2 Π_i z_i (2.2.3), and on the unit circle (z_i - z_j)^2 = -z_i z_j |z_i - z_j|^2 (2.2.14)
    and z_i^(N/2) = ±1 (Greiter, Section 2.2.3, "Parity and time reversal invariance").

    The twist. Every spin is rotated about the z axis by its own angle φ_α,

        U = exp(i Σ_α φ_α Sz_α),        U S+_α U† = e^{iφ_α} S+_α,        U Sz_α U† = Sz_α.

    With S_α·S_β = Sz_α Sz_β + 1/2 (S+_α S-_β + S-_α S+_β) the twisted Hamiltonian is

        H' = U H U† = (2π/N)^2 Σ_{α<β} [Sz_α Sz_β + 1/2 (e^{i(φ_α - φ_β)} S+_α S-_β + h.c.)] / |η_α - η_β|^2.

    U is unitary, so H' has the levels of H: its ground energy is E_0 (2.2.5). Its ground state is U |ψ_0>. U
    commutes with the total Sz, so it maps the sector Sz = 0 onto itself. In the basis of Sz the amplitude of a
    configuration is the one of |ψ_0> times the phase exp(i Σ_α φ_α s_α), s_α = ±1/2. The amplitudes of |ψ_0> are
    real, so the ground state of H' needs complex numbers, unless all angles are equal: equal angles give one common
    phase, because Σ_α s_α = 0 in the sector Sz = 0.

    Where the twist can sit in the joint state (PEPS times projected parton state):
    - In the parton state. A spin is written with two partons, S+_α = c†_{α↑} c_{α↓}, so U multiplies c†_{α↑} by
      e^{iφ_α/2} and c†_{α↓} by e^{-iφ_α/2}. The hopping -(c†_{α↑} c_{α+1↑} + h.c.) of the untwisted ring becomes

          hopping of the up partons from α+1 to α:      -e^{ i(φ_α - φ_{α+1})/2},
          hopping of the down partons from α+1 to α:    -e^{-i(φ_α - φ_{α+1})/2},

      the complex conjugate of each other. U does not change the number of partons on a site, so it commutes with
      the Gutzwiller projection: the projected Fermi sea of these complex hoppings is U |ψ_0>.
    - In the PEPS. U is a product of one factor per site, so a PEPS of bond dimension 1 with the entries e^{iφ_α/2}
      for an up spin and e^{-iφ_α/2} for a down spin on the site α multiplies the amplitudes with the same phase.
    - In both, each with a part of the angles.

    Away from the ground state. The state U(φ') |ψ_0> in the model twisted by φ has, with δ = φ' - φ, the energy

        E(δ) = <ψ_0| U(δ)† H U(δ) |ψ_0> = Σ_{α<β} (2π/N)^2 / |η_α - η_β|^2 C(α - β) (1 + 2 cos(δ_α - δ_β)),

    because U(δ)† S+_α S-_β U(δ) = e^{-i(δ_α - δ_β)} S+_α S-_β and, the state being a singlet (2.2.30),
    <S+_α S-_β> = 2 <Sz_α Sz_β> = 2 C(α - β). C(x) = <Sz_α Sz_{α+x}> is known for finite N:
        J.-M. Stéphan and F. Pollmann, "Full counting statistics in the Haldane-Shastry chain",
        https://arxiv.org/abs/1608.06856, Eqs. (5) to (7) (the number of sites is called L there):

        C(x) = a(x) d(x),                                                         Eq. (5) for two spins
        a(x) = Σ_{k=1}^{N/2} sin((2k - 1) π x / N) / (π (2k - 1)),                Eq. (6)
        d(x) = (-1)^x π / (2N sin(π x / N)).                                      Eq. (7)

    For δ = 0 the energy is 3 Σ_{α<β} (2π/N)^2 / |η_α - η_β|^2 C(α - β) = E_0 (2.2.5). Its slope is

        dE/dδ_α = -2 Σ_{β≠α} (2π/N)^2 / |η_α - η_β|^2 C(α - β) sin(δ_α - δ_β).

    Turning the angle of the site α changes log ψ(S) by i s_α(S). So the metric of the natural gradient along the
    angles is the correlation of the spins, with <Sz_α> = 0 (2.2.30):

        g_αβ = <Sz_α Sz_β> - <Sz_α> <Sz_β> = C(α - β) for α ≠ β,   1/4 for α = β.

    An angle can be turned in the PEPS or in the hoppings, so slope and metric are known for both parts and for the
    block between them.

    Choice of N. The ring is folded onto a 2 × N/2 lattice: it runs along the first row and back along the second
    row. The partons of the untwisted ring hop with the same real amplitude between the neighbours of the ring.
    Their levels are the momentum 0 (once) and the pairs of momenta ±q with equal energy. Each spin species fills
    N/2 levels. If N/2 is odd, these are the momentum 0 and complete pairs: the Fermi sea is unique and consists of
    adjacent momenta, as (2.2.18) asks for. N = 6 is used: the Sz = 0 sector has 20 configurations, and every pair of
    sites of the 2 × 3 lattice lies inside the patches of the PEPS that the package contracts directly.

    Exact values of a state. The sector Sz = 0 has only 20 configurations, so the energy of a state is also summed
    over all of them, with the local energy of the package:

        E = Σ_S |ψ(S)|^2 E_loc(S) / Σ_S |ψ(S)|^2.

    This number has no statistical error, so a check against it cannot pass because of large error bars. The force
    and the metric of the natural gradient are summed in the same way, from the log-derivatives of the package.

    Tests:
    1. The exact ground state with the twist in the parton state, in the PEPS, and half in each: every sample has
       the local energy E_0 (2.2.5), and four observables have their analytic values. This tests the amplitudes,
       the local energy and the sampling with complex parameters in each of the two parts. Nothing is optimized.
    2. Away from the ground state: a part of a twist in a PEPS of bond dimension 1, another part in the hoppings,
       and their sum does not match the twist of the model. The exact energy, the force and the metric of the
       package are compared with the analytic E(δ), dE/dδ_α and g_αβ, in the PEPS, in the hoppings and between
       them. This is the test of the log-derivatives with complex parameters. Both sides are exact, so the
       tolerance is the rounding. The same energy is also sampled: this state is not an eigenstate, so wrong
       weights of the samples would shift the mean. (Here they are nearly equal, so only a strong fault would be seen;
       the weights are tested in test_Heisenberg_model.jl.)
    3. Optimization of the parton state alone. The PEPS is constant and fixed, so the hoppings have to carry the
       whole twist: they start real (the hoppings of the untwisted ring, changed at random) and must become
       complex. Tested: the exact energy of the final state (all configurations) against E_0 (2.2.5), to 1e-10. This
       says that the optimization reaches the complex ground state. It does not say that every log-derivative is
       right: the ground state is an eigenstate, so also a wrong step can end there. The log-derivatives are tested in 2.
    4. Joint optimization of a PEPS and the parton state. The model is one-dimensional and its ground state is the
       projected parton state alone, so a test of the model needs no PEPS (see test_Haldane_Shastry_model.jl). This
       test optimizes one all the same: its subject is not the model but the joint step with complex parameters in
       both parts, and the model only supplies the exact target E_0 (2.2.5). Neither part can do the work alone.
       The PEPS has bond dimension 1 and only its first row is optimized, so it can only turn the spins of the
       first row. The two hoppings inside the first row are fixed at -1, so the parton state cannot turn these
       spins against each other. Without these two limits the parton state could carry the whole twist, and the
       natural gradient does not depend on which parameters span a direction: the run would be the one of 3., and
       the test would only say that a joint parameter vector is passed through correctly.
=#

Random.seed!(1234)

# The tolerance of every comparison of two exact values. The local energy is a sum of 45 terms for N = 6 (3 for each of the
# 15 pairs of sites) with |E_0| = 2.8, which gives a rounding error of up to 45 * eps() * 2.8 = 3e-14. Force and metric
# also sum over the 20 configurations: 20 times this number.
const ROUNDING = 20 * 45 * eps() * 2.8

# the site α of the ring on the unit circle: η_α of (2.2.1)
get_twisted_ring_unit_circle_site(α, N) = exp(2π * im * α / N)

# the site α of the ring on the 2 × N/2 lattice: along the first row and back along the second row
get_twisted_ring_coordinates(α, N) = α <= N ÷ 2 ? (1, α) : (2, N + 1 - α)

# the exchange between the sites α and β of the ring (2.2.1)
get_twisted_ring_exchange(α, β, N) = (2π / N)^2 / abs2(get_twisted_ring_unit_circle_site(α, N) - get_twisted_ring_unit_circle_site(β, N))

# the ground state energy (2.2.5)
get_energy_twisted_haldane_shastry(N) = -(π^2 / 24) * (N + 5 / N)

# C(x) = <Sz_α Sz_β> in the ground state for two sites at the distance x on the ring: Stéphan and Pollmann, Eqs. (5) to (7)
function get_twisted_ring_SzSz(N, x)
    a = sum(sin((2k - 1) * π * x / N) / (π * (2k - 1)) for k in 1:N÷2) # Eq. (6)
    d = (-1)^x * π / (2N * sin(π * x / N))                                # Eq. (7)
    return a * d                                                            # Eq. (5) for two spins
end

# the twisted Hamiltonian H' (see the comment at the top). `angles` are the φ_α.
function hamiltonian_twisted_haldane_shastry(angles)
    N = length(angles)
    hamiltonian = ITensors.OpSum()
    for α in 1:N, β in α+1:N
        exchange = get_twisted_ring_exchange(α, β, N)
        site_α, site_β = get_twisted_ring_coordinates(α, N), get_twisted_ring_coordinates(β, N)
        # all terms of one OpSum need the same type of coefficient, here complex
        hamiltonian .+= (exchange + 0im, "Sz", site_α, "Sz", site_β)
        hamiltonian .+= (exchange * cis(angles[α] - angles[β]) / 2, "S+", site_α, "S-", site_β)
        hamiltonian .+= (exchange * cis(angles[β] - angles[α]) / 2, "S-", site_α, "S+", site_β)
    end
    return hamiltonian
end

# the energy E(δ) of U(φ') |ψ_0> in the model twisted by φ, with mismatch = δ = φ' - φ (see the comment at the top)
function get_twisted_ring_mismatch_energy(mismatch)
    N = length(mismatch)
    return sum(get_twisted_ring_exchange(α, β, N) * get_twisted_ring_SzSz(N, β - α) * (1 + 2 * cos(mismatch[α] - mismatch[β])) for α in 1:N for β in α+1:N)
end

# its slope dE/dδ_α with respect to the angle of the site α
function get_twisted_ring_mismatch_energy_slope(mismatch, α)
    N = length(mismatch)
    return -2 * sum(get_twisted_ring_exchange(α, β, N) * get_twisted_ring_SzSz(N, abs(β - α)) * sin(mismatch[α] - mismatch[β]) for β in 1:N if β != α)
end

# The hopping Hamiltonian of the partons on the ring as BdG matrix [T 0; 0 -Tᵀ], without pairing. The mode 2s-1 is
# the up parton and the mode 2s the down parton of the site s of the lattice. `hoppings[α]` is the amplitude of the
# up partons from the site α+1 to the site α of the ring. The down partons hop with its complex conjugate.
function build_twisted_ring_hopping_H_BdG(hoppings, N)
    Lx = 2
    T = zeros(eltype(hoppings), 2N, 2N)
    for α in 1:N
        s1 = QuantumNaturalfPEPS.col_major_site(get_twisted_ring_coordinates(α, N)..., Lx)
        s2 = QuantumNaturalfPEPS.col_major_site(get_twisted_ring_coordinates(mod1(α + 1, N), N)..., Lx)
        T[2s1-1, 2s2-1] = hoppings[α]       # up
        T[2s2-1, 2s1-1] = conj(hoppings[α])
        T[2s1, 2s2] = conj(hoppings[α])     # down
        T[2s2, 2s1] = hoppings[α]
    end
    return Hermitian([T zero(T); zero(T) -transpose(T)])
end

# The hoppings of the ring twisted by `angles` (see the comment at the top). With all angles zero they are -1, the
# hoppings of the untwisted ring.
get_twisted_ring_hoppings(angles) = ComplexF64[-cis((angles[α] - angles[mod1(α + 1, length(angles))]) / 2) for α in eachindex(angles)]

# The Gutzwiller-projected parton state (2.2.18), (2.2.19) with complex hoppings: the partons fill the lower half of
# the levels, the projection keeps the configurations with one parton per site, and Nup fixes Sz = 0.
# The first `n_fixed` hoppings of the ring are fixed at -1 and are no parameters of the state; `hoppings` are the
# other ones.
# The hoppings of a state are not unique. A common factor of all hoppings, a common phase and some changes of their
# moduli do not change the projected state, so the tests below compare states and never single hoppings.
function get_twisted_ring_parton_state(hoppings; n_fixed=0)
    N = n_fixed + length(hoppings)
    n_flavours = 2 # up and down
    H_BdG_func = (hoppings, _) -> build_twisted_ring_hopping_H_BdG(vcat(fill(-one(eltype(hoppings)), n_fixed), hoppings), N)
    GS = QuantumNaturalfPEPS.GaussianState(H_BdG_func, n_flavours * N; η=hoppings, n_flavours)
    return QuantumNaturalfPEPS.gutzwiller_project(GS; Nup=N ÷ 2)
end

# The PEPS of bond dimension 1 that multiplies the amplitude of a configuration by exp(i Σ_α angles[α] s_α):
# the entry e^{iφ_α/2} for an up spin and e^{-iφ_α/2} for a down spin on the site α. With all angles zero it is the
# constant PEPS, which gives every configuration the amplitude 1. It is complex also then: the PEPS decides the type
# of the log-derivatives, and those of the hoppings are complex. With the real constant PEPS of
# test_Haldane_Shastry_model.jl they would not fit.
function get_twisted_ring_peps(angles)
    N = length(angles)
    hilbert = ITensors.siteinds("S=1/2", 2, N ÷ 2)
    peps = PEPS(ComplexF64, hilbert; bond_dim=1)
    for α in 1:N
        x, y = get_twisted_ring_coordinates(α, N)
        site = QuantumNaturalfPEPS.siteind(peps, x, y)
        links = Tuple(QuantumNaturalfPEPS.linkinds(peps, x, y))
        phases = reshape([cis(angles[α] / 2), cis(-angles[α] / 2)], 2, ones(Int, length(links))...) # up, down
        peps[x, y] = ITensor(phases, site, links...)
    end
    return peps
end

# All configurations of the ring of N sites with as many up as down spins, on the 2 × N/2 lattice. An up spin is 0
# and a down spin is 1.
function get_twisted_ring_configurations(N)
    all_configurations = Iterators.product(fill(0:1, N)...)
    return [reshape(collect(spins), 2, N ÷ 2) for spins in all_configurations if count(iszero, spins) == N ÷ 2]
end

# The log-derivatives, the local energy and the logarithm of the amplitude of the joint state for a given
# configuration S. These are the steps of QuantumNaturalfPEPS.Ok_and_Ek, which draws its configuration itself.
function get_twisted_ring_Ok_and_Ek_of_configuration(peps, ham_op, trial_state, S)
    logψ, env_top, env_down, _ = QuantumNaturalfPEPS.get_logψ_and_envs(peps, S)
    h_envs_r, h_envs_l = QuantumNaturalfPEPS.get_all_horizontal_envs(peps, env_top, env_down, S)
    Ok = QuantumNaturalfPEPS.get_Ok(peps, env_top, env_down, S, logψ; trial_state, h_envs_r, h_envs_l)
    # up to here logψ belongs to the PEPS alone, now the amplitude of the parton state is added
    trial_amplitudes = QuantumNaturalfPEPS.trial_amplitude_cache(trial_state, S)
    logψ += log(complex(QuantumNaturalfPEPS.get_amplitude(trial_amplitudes, collect(vec(S)))))
    Ek = QuantumNaturalfPEPS.get_Ek(peps, ham_op, env_top, env_down, S, logψ; trial_state, h_envs_r, h_envs_l, trial_amplitudes)
    return Ok, Ek, logψ
end

# The exact energy E, the force F_k = <conj(O_k - <O_k>) (E_loc - E)> and the metric
# S_kl = <conj(O_k - <O_k>) (O_l - <O_l>)> of the joint state: all configurations, each with the weight |ψ(S)|^2
# (see the comment at the top). The optimizer builds the same force and metric from its samples. For a change dθ of
# the parameters the energy changes by 2 Re(dθ' F), and the square of the length of the change is Re(dθ' S dθ).
# The parton Hamiltonian contains a hopping and its complex conjugate, so a complex hopping counts as two real
# parameters: the entries k are first the complex parameters of the PEPS, then the real parts of all hoppings, then
# their imaginary parts.
function get_twisted_ring_exact_energy_force_and_metric(peps, hamiltonian, trial_state)
    hilbert = QuantumNaturalfPEPS.siteinds(peps)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(hamiltonian, hilbert)
    configurations = get_twisted_ring_configurations(length(hilbert))
    n_params = length(peps) + QuantumNaturalfPEPS.nr_log_derivatives(trial_state)
    Oks = Matrix{ComplexF64}(undef, length(configurations), n_params)
    Eks = Vector{ComplexF64}(undef, length(configurations))
    logψs = Vector{ComplexF64}(undef, length(configurations))
    Threads.@threads for i in eachindex(configurations)
        Ok, Eks[i], logψs[i] = get_twisted_ring_Ok_and_Ek_of_configuration(peps, ham_op, trial_state, configurations[i])
        Oks[i, :] .= Ok
    end
    # |ψ(S)|², divided by the largest one so that the exponential cannot overflow
    weights = exp.(2 .* (real.(logψs) .- maximum(real, logψs)))
    weights ./= sum(weights)
    energy = real(sum(weights .* Eks))
    Oks_centred = Oks .- sum(weights .* Oks; dims=1)
    force = Oks_centred' * (weights .* (Eks .- energy))
    metric = Oks_centred' * (weights .* Oks_centred)
    return energy, force, metric
end

# the exact energy alone
get_twisted_ring_exact_energy(peps, hamiltonian, trial_state) = first(get_twisted_ring_exact_energy_force_and_metric(peps, hamiltonian, trial_state))

# The angles φ_α of a twist: uniform between -π/4 and π/4. With larger angles an optimization from the untwisted
# start can end in a state that is twisted by a multiple of 2π along the ring, which is a local minimum of the energy.
function get_twisted_ring_angles(N)
    largest_angle = π / 4
    return largest_angle .* (2 .* rand(N) .- 1)
end

# The start of an optimization of the parton state: `n_hoppings` hoppings -1 of the untwisted ring, each changed by
# up to half of its size, as in test_Haldane_Shastry_model.jl. The hoppings keep their sign, so the Fermi sea stays
# a closed shell. They are real, in a complex vector: the start knows nothing of the twist.
function get_twisted_ring_start_hoppings(n_hoppings)
    largest_relative_change = 0.5
    return ComplexF64.(-(1 .+ largest_relative_change .* (2 .* rand(n_hoppings) .- 1)))
end

# total Sz
function build_twisted_ring_Sz_tot_op(N)
    Sz_tot_op = ITensors.OpSum()
    for α in 1:N
        Sz_tot_op .+= (1.0 + 0im, "Sz", get_twisted_ring_coordinates(α, N))
    end
    return Sz_tot_op
end

# sum of Sz_α Sz_β over the N pairs of sites at the distance `distance` on the ring
function build_twisted_ring_SzSz_op(N; distance)
    SzSz_op = ITensors.OpSum()
    for α in 1:N
        SzSz_op .+= (1.0 + 0im, "Sz", get_twisted_ring_coordinates(α, N), "Sz", get_twisted_ring_coordinates(mod1(α + distance, N), N))
    end
    return SzSz_op
end

# sum over the N pairs of sites at the distance `distance` on the ring of the twisted S_α·S_β,
#   U S_α·S_β U† = Sz_α Sz_β + 1/2 (e^{i(φ_α - φ_β)} S+_α S-_β + h.c.)
function build_twisted_ring_SS_op(angles; distance)
    N = length(angles)
    SS_op = ITensors.OpSum()
    for α in 1:N
        β = mod1(α + distance, N)
        site_α, site_β = get_twisted_ring_coordinates(α, N), get_twisted_ring_coordinates(β, N)
        SS_op .+= (1.0 + 0im, "Sz", site_α, "Sz", site_β)
        SS_op .+= (cis(angles[α] - angles[β]) / 2, "S+", site_α, "S-", site_β)
        SS_op .+= (cis(angles[β] - angles[α]) / 2, "S-", site_α, "S+", site_β)
    end
    return SS_op
end

# Structure factor of Sz at the wave vector π, without its constant part 1/4:
#   (1/N) Σ_{α ≠ β} (-1)^(α - β) Sz_α Sz_β
function build_twisted_ring_structure_factor_pi_op(N)
    structure_factor_op = ITensors.OpSum()
    for α in 1:N, β in α+1:N
        structure_factor_op .+= (2 * (-1.0)^(β - α) / N + 0im, "Sz", get_twisted_ring_coordinates(α, N), "Sz", get_twisted_ring_coordinates(β, N))
    end
    return structure_factor_op
end

# Observables of the ground state U |ψ_0>: sampled, and compared with their analytic values within 3 standard errors
# of the sampled value. Sz commutes with U, so the three observables of Sz have the values
# of the untwisted ground state. The twisted S·S sees the phases of the state: its value is the one of S·S in |ψ_0>,
# which is 3 C(x) because |ψ_0> is a singlet (2.2.30).
function test_twisted_ring_observables(peps, trial_state, angles; nsamples_measure)
    N = length(angles)
    observables_and_exact_values = (
        (build_twisted_ring_Sz_tot_op(N), 0.0),                                                              # total Sz, 0 for every sample (2.2.30)
        (build_twisted_ring_SzSz_op(N; distance=1), N * get_twisted_ring_SzSz(N, 1)),                        # Sz Sz of all neighbours of the ring
        (build_twisted_ring_SS_op(angles; distance=2), 3N * get_twisted_ring_SzSz(N, 2)),                    # twisted S·S of all second neighbours of the ring
        (build_twisted_ring_structure_factor_pi_op(N), sum((-1)^x * get_twisted_ring_SzSz(N, x) for x in 1:N-1)), # structure factor at the wave vector π
    )
    for (observable, O_exact) in observables_and_exact_values
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state, it=nsamples_measure)...)
        # 3 standard errors of the sampled value. If every sample gives the same value (the total Sz), the standard
        # error is zero. Then only the rounding of the sampled value remains.
        atol = max(ROUNDING, 3 * O_err)
        @test isapprox(O, O_exact; atol=atol)
    end
end

# 1. The exact ground state, with the share `share_in_parton_state` of the twist in the parton state and the rest in
# the PEPS.
function run_twisted_haldane_shastry_test(N, share_in_parton_state; nsamples_measure=200, nsamples_measure_observables=2000)
    angles = get_twisted_ring_angles(N)
    peps = get_twisted_ring_peps((1 - share_in_parton_state) .* angles)
    trial_state = get_twisted_ring_parton_state(get_twisted_ring_hoppings(share_in_parton_state .* angles))
    E_exact = get_energy_twisted_haldane_shastry(N)

    E_loc, importance_weights = QuantumNaturalfPEPS.get_ExpectationValue(peps, hamiltonian_twisted_haldane_shastry(angles); trial_state, it=nsamples_measure)
    energy, _, _, n_effective = QuantumNaturalfPEPS.weighted_mean_error(E_loc, importance_weights)

    # an exact eigenstate has the same local energy for every sample
    @test maximum(abs, E_loc[:, 1] .- E_exact) < ROUNDING
    @test isapprox(energy, E_exact; atol=ROUNDING)
    # the direct sampling of the projected state draws almost exactly from the state (a statement on its efficiency)
    @test n_effective / nsamples_measure > 0.98

    test_twisted_ring_observables(peps, trial_state, angles; nsamples_measure=nsamples_measure_observables)
end

# 2. Energy, force and metric away from the ground state: one twist in the PEPS, another one in the hoppings, and
# the model twisted by a third one.
function run_twisted_haldane_shastry_test_slope_and_metric(N; nsamples_measure=2000)
    angles = get_twisted_ring_angles(N)          # of the model
    angles_peps = get_twisted_ring_angles(N)     # of the twist in the PEPS
    angles_hoppings = get_twisted_ring_angles(N) # of the twist in the hoppings
    mismatch = angles_peps .+ angles_hoppings .- angles
    peps = get_twisted_ring_peps(angles_peps)
    hoppings = get_twisted_ring_hoppings(angles_hoppings)
    trial_state = get_twisted_ring_parton_state(hoppings)
    twisted_ham = hamiltonian_twisted_haldane_shastry(angles)
    E_analytic = get_twisted_ring_mismatch_energy(mismatch)

    energy, force, metric = get_twisted_ring_exact_energy_force_and_metric(peps, twisted_ham, trial_state)
    @test isapprox(energy, E_analytic; atol=ROUNDING) # both are exact: rounding only

    # the same energy sampled; this state is not an eigenstate, so the local energies differ from sample to sample
    E_loc, importance_weights = QuantumNaturalfPEPS.get_ExpectationValue(peps, twisted_ham; trial_state, it=nsamples_measure)
    energy_sampled, energy_error, _ = QuantumNaturalfPEPS.weighted_mean_error(E_loc, importance_weights)
    @test isapprox(energy_sampled, E_analytic; atol=3 * energy_error) # 3 standard errors of the sampled energy

    # The change of all parameters when the angle of the site α is turned, once in the PEPS and once in the hoppings.
    # The parameters are first the ones of the PEPS, then the real parts of the hoppings, then their imaginary parts
    # (see get_twisted_ring_exact_energy_force_and_metric). The PEPS has two parameters
    # per site s of the lattice: the entry of the up spin (2s-1) and of the down spin (2s). The angle turns them by
    # e^{iφ/2} and e^{-iφ/2}. In the hoppings it turns the hopping α by e^{iφ/2} and the hopping α-1 by e^{-iφ/2}
    # (get_twisted_ring_hoppings).
    peps_parameters = vec(QuantumNaturalGradient.Parameters(peps).obj)
    n_peps_params = length(peps_parameters)
    turn_in_peps = map(1:N) do α
        s = QuantumNaturalfPEPS.col_major_site(get_twisted_ring_coordinates(α, N)..., 2)
        change = zeros(ComplexF64, n_peps_params + 2N)
        change[2s-1] = im / 2 * peps_parameters[2s-1]
        change[2s] = -im / 2 * peps_parameters[2s]
        return change
    end
    turn_in_hoppings = map(1:N) do α
        change_of_hoppings = zeros(ComplexF64, N)
        change_of_hoppings[α] = im / 2 * hoppings[α]
        change_of_hoppings[mod1(α - 1, N)] = -im / 2 * hoppings[mod1(α - 1, N)]
        return vcat(zeros(ComplexF64, n_peps_params), real.(change_of_hoppings), imag.(change_of_hoppings))
    end

    # both sides of every comparison are exact: rounding only
    for α in 1:N
        slope = get_twisted_ring_mismatch_energy_slope(mismatch, α)
        @test isapprox(2 * real(dot(turn_in_peps[α], force)), slope; atol=ROUNDING)
        @test isapprox(2 * real(dot(turn_in_hoppings[α], force)), slope; atol=ROUNDING)
        for β in 1:N
            spin_correlation = α == β ? 1 / 4 : get_twisted_ring_SzSz(N, abs(α - β)) # g_αβ of the comment at the top
            @test isapprox(real(dot(turn_in_peps[α], metric * turn_in_peps[β])), spin_correlation; atol=ROUNDING)
            @test isapprox(real(dot(turn_in_hoppings[α], metric * turn_in_hoppings[β])), spin_correlation; atol=ROUNDING)
            @test isapprox(real(dot(turn_in_peps[α], metric * turn_in_hoppings[β])), spin_correlation; atol=ROUNDING)
        end
    end
end

# 3. Optimization of the hoppings of the parton state alone. The PEPS is constant and fixed.
function run_twisted_haldane_shastry_test_parton_optimization(N; nsamples=500, maxiter=100, verbosity=0)
    angles = get_twisted_ring_angles(N)
    peps = get_twisted_ring_peps(zeros(N)) # the constant PEPS
    twisted_ham = hamiltonian_twisted_haldane_shastry(angles)
    E_exact = get_energy_twisted_haldane_shastry(N)

    # Without complex hoppings the twist costs energy: the untwisted projected Fermi sea (all hoppings -1) lies
    # E(-φ) - E_0 above the ground state (see the comment at the top).
    untwisted_state = get_twisted_ring_parton_state(get_twisted_ring_hoppings(zeros(N)))
    @test isapprox(get_twisted_ring_exact_energy(peps, twisted_ham, untwisted_state), get_twisted_ring_mismatch_energy(-angles); atol=ROUNDING)

    trial_state = get_twisted_ring_parton_state(get_twisted_ring_start_hoppings(N))

    # the PEPS is fixed, only the hoppings are optimized
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, twisted_ham; trial_state, threaded=true, fix_peps=true)
    # Some changes of the hoppings do not change the projected state (a common factor of all hoppings, for example).
    # The solver leaves out these directions: the eigenvalues of the metric below 1e-3 of the largest one, as in
    # test_Haldane_Shastry_model.jl. With the default of the solver (1e-6) the first steps from the real start jump.
    # The step is the one of test_Haldane_Shastry_model.jl.
    solver = QuantumNaturalGradient.EigenSolver(1e-3)
    _, trained_hoppings, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, copy(QuantumNaturalfPEPS.Parameters(trial_state));
            integrator=QuantumNaturalGradient.Euler(lr=0.2),
            solver,
            verbosity=verbosity,
            sample_nr=nsamples,
            maxiter=maxiter,
    )

    # The exact energy of the final state: the optimization reaches the complex ground state.
    # Near the ground state a step of size lr leaves at most the share 1 - lr Δ of every excitation, with the gap Δ, and
    # the square of it of the energy error. The gap of the ring is Δ = π^2 / (2N) (checked by exact diagonalization for
    # N = 6 and N = 14). The start is at most W = (π^2 / 24) (2N + 4 / N) above E_0, the energy of the ferromagnet, the
    # highest level. So with lr = 0.2 less than the rounding is left after 100 steps: (1 - 0.2 Δ)^200 W = 1e-15.
    QuantumNaturalfPEPS.write!(trial_state, trained_hoppings)
    @test isapprox(get_twisted_ring_exact_energy(peps, twisted_ham, trial_state), E_exact; atol=1e-10)
end

# 4. Joint optimization of a PEPS of bond dimension 1, of which only the first row is optimized, and the parton state,
# of which the hoppings inside the first row are fixed.
function run_twisted_haldane_shastry_test_joint_optimization(N; nsamples=500, maxiter=100, verbosity=0)
    angles = get_twisted_ring_angles(N)
    twisted_ham = hamiltonian_twisted_haldane_shastry(angles)
    E_exact = get_energy_twisted_haldane_shastry(N)

    # The PEPS has bond dimension 1 and only the tensors of its first row are optimized (mask): it can turn the
    # spins of the ring sites 1 to N/2 and nothing else.
    peps = get_twisted_ring_peps(zeros(N)) # the constant PEPS as start
    peps.mask = Float64[x == 1 for x in 1:2, y in 1:N÷2]
    # The hoppings between the ring sites 1 to N/2 (the first N/2 - 1 hoppings of the ring) are fixed at -1: the
    # parton state cannot turn these spins against each other. It has to carry the twist of the second row and all
    # correlations. The ground state is still inside: the PEPS turns the first row by φ_α - c, and the hoppings are
    # the ones of the twist (c, ..., c, φ_{N/2+1}, ..., φ_N), for any c.
    n_fixed = N ÷ 2 - 1
    trial_state = get_twisted_ring_parton_state(get_twisted_ring_start_hoppings(N - n_fixed); n_fixed)
    start_hoppings = copy(QuantumNaturalfPEPS.Parameters(trial_state))

    # all parameters in one vector: first the ones of the PEPS, then the parameters of the parton state
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, twisted_ham; trial_state, threaded=true)
    θ = vcat(vec(QuantumNaturalGradient.Parameters(peps).obj), QuantumNaturalfPEPS.Parameters(trial_state))
    n_peps_params = length(θ) - length(QuantumNaturalfPEPS.Parameters(trial_state))

    # solver, step, number of steps and number of samples as in the optimization of the parton state alone
    solver = QuantumNaturalGradient.EigenSolver(1e-3)
    _, trained_θ, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, θ;
            integrator=QuantumNaturalGradient.Euler(lr=0.2),
            solver,
            verbosity=verbosity,
            sample_nr=nsamples,
            maxiter=maxiter,
    )

    # write the optimized parameters into the PEPS and the parton state
    QuantumNaturalfPEPS.write!(peps, trained_θ[1:n_peps_params])
    QuantumNaturalfPEPS.write!(trial_state, trained_θ[n_peps_params+1:end])

    # the exact energy of the final state, as in the optimization of the parton state alone
    @test isapprox(get_twisted_ring_exact_energy(peps, twisted_ham, trial_state), E_exact; atol=1e-10)

    # Both parts were needed: without the optimized PEPS, and without the optimized hoppings, the state is not the
    # ground state.
    # Measured for the seeds 1 to 10: with the constant PEPS between 1.6e-2 and 3.6e-1 above E_0, with the hoppings of
    # the start between 6e-2 and 5.3e-1 above E_0. The margin is ten times below the smallest value, rounded down.
    constant_peps = get_twisted_ring_peps(zeros(N))
    @test get_twisted_ring_exact_energy(constant_peps, twisted_ham, trial_state) - E_exact > 1e-3
    QuantumNaturalfPEPS.write!(trial_state, start_hoppings)
    @test get_twisted_ring_exact_energy(peps, twisted_ham, trial_state) - E_exact > 1e-3
end

@testset "Twisted Haldane-Shastry model" begin
    N = 6

    @testset "Twisted Haldane-Shastry model: the twisted projected Fermi sea is the exact ground state" begin
        @testset "share $share of the twist in the parton state" for share in (1.0, 0.0, 0.5)
            run_twisted_haldane_shastry_test(N, share)
        end
    end

    @testset "Twisted Haldane-Shastry model: energy, slope and metric away from the ground state" begin
        run_twisted_haldane_shastry_test_slope_and_metric(N)
    end

    @testset "Twisted Haldane-Shastry model: optimization of the projected parton state" begin
        run_twisted_haldane_shastry_test_parton_optimization(N)
    end

    @testset "Twisted Haldane-Shastry model: joint optimization of a PEPS and the projected parton state" begin
        run_twisted_haldane_shastry_test_joint_optimization(N)
    end
end;
