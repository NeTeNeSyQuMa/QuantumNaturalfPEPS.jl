using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using ITensorMPS
using LinearAlgebra
using Random
using Test

#= 
    In this file we test the two limits of the spinless Hubbard model:
        1. t=0 (U/t → ∞): the checkerboard CDW is the exact ground state (a product state)
        2. U=0 (t/U → ∞): the system is non-interacting and the ground state is a Slater determinant
    Both limits are Gaussian states, so the mean-field optimization should find the exact ground state in both cases.

    How the observables are tested:
        - Energy: the energy that get_optimal_gaussian_state returns with the state (from Wick's theorem).
        - Total particle number, CDW order parameter and nearest-neighbor density correlator: computed from the
          covariance matrix Γ of the returned state with Wick's theorem (get_particle_number_wick,
          get_cdw_order_param_wick, get_nn_density_corr_wick), which is exact for a Gaussian state, and compared
          with the exact values of the two limits.
        - The local energy is sampled: the state is an eigenstate in both limits, so every sample must give the exact energy.
        - The same three observables are also sampled once per limit (with a constant D=1 PEPS, so the joint state is
          the Gaussian state alone) and compared with their values from Γ. At U=0 the state is not an eigenstate of
          M^2 or of the density correlator, so these sampled values have a statistical error.

    The two limits do not test the Fock channel of the interaction: at U=0 there is no interaction, and at t=0 the
    ground state is a product state, for which the Fock term vanishes. It is tested on two sites with t ≠ 0 and U ≠ 0,
    where the ground state is still a Gaussian state (see the end of the theory part).

    Theory:

    The spinless Hubbard model is defined as:
        H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.) + U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
    where ⟨i,j⟩ denotes nearest neighbors, c†_i and c_i are fermionic creation and annihilation operators, and n_i = c†_i c_i is the number operator.

        In the limit t=0, the Hamiltonian reduces to:
            H = U ∑⟨i,j⟩ (n_i-1/2)(n_j-1/2)
            = U/4 ∑⟨i,j⟩ - U/2 ∑⟨i,j⟩ (n_i + n_j) + U ∑⟨i,j⟩ n_i n_j

            (we dropped the constant term U/4 ∑⟨i,j⟩ in Hamiltonian.jl)

            The ground state is a checkerboard charge density wave (CDW) state, which is a product state and can be represented as a Gaussian state.
            It is double degenerate, with one state having all even sites occupied and the other having all odd sites occupied.
            The ground state energy is:
                 E = -U * N_bonds / 2, where N_bonds is the number of nearest neighbor bonds in the lattice.

            The CDW order parameter is defined as:
                M   = sum_a s_a n_a,    where s_a = (-1)^(x_a+y_a) is the sublattice sign of site a = (x_a, y_a)
                M^2 = sum_{a,b} s_a s_b n_a n_b
                    = sum_a n_a + 2 sum_{a<b} s_a s_b n_a n_b
                because n_a^2 = n_a for fermions and s_a^2 = 1.
                M counts the particles on the even sublattice (s_a = +1) minus those on the odd sublattice (s_a = -1).

            When only one sublattice is occupied, with N_occ sites, then M = ± N_occ and
                ⟨M^2⟩ = N_occ^2
            In the double sum every pair (a, b) of occupied sites contributes s_a s_b n_a n_b = +1 (also a ≠ b, as both
            sites have the same sign), and there are N_occ^2 such pairs.
                - N even: both sublattices have N/2 sites, so ⟨M^2⟩ = N^2 / 4 for both ground states.
                - N odd (Lx and Ly odd): the sublattices have (N+1)/2 and (N-1)/2 sites, so the two ground states
                  have different values, (N+1)^2 / 4 and (N-1)^2 / 4.
            The hopping does not enter, so the value is the same for uniform and π-flux hopping.

            The checkerboard state has a fixed occupation on every site, so it is an eigenstate of M^2.

            Particle number and nearest-neighbor density correlator (N even):
                ⟨N_tot⟩ = N / 2                                  (one sublattice is filled)
                ⟨nn⟩ = (1 / N_bonds) sum_⟨a,b⟩ ⟨n_a n_b⟩ = 0      (every bond has one filled and one empty site)


        In the limit U=0, the Hamiltonian reduces to:
            H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.)
            which is a free fermion Hamiltonian and can be diagonalized in momentum space. The ground state is a Slater determinant of the lowest energy single-particle states, which is a Gaussian state.
            
            The ground state energy is:
                E = sum_{k in occupied} ε_k, where ε_k are the single-particle energies and the sum is over the occupied states in the ground state.
            The ground state fills all negative levels. A level at zero energy costs nothing, so filling it does not change E.

            Building block: an open chain with L sites and hopping -t.
                Its eigenvectors are standing waves φ_k(x) = sin(π k x / (L+1)), k = 1, ..., L.
                They vanish on the two sites x = 0 and x = L+1 just outside the chain. Their energies are
                    e_k = -2t cos(π k / (L+1))

            a) Uniform hopping
                The hopping matrix h is a part that hops along x plus a part that hops along y:
                    h = h_x ⊗ 1 + 1 ⊗ h_y
                The two parts commute, so the energies of the two chains add:
                    ε_{k,l} = -2t [cos(π k / (Lx+1)) + cos(π l / (Ly+1))],    k = 1, ..., Lx,   l = 1, ..., Ly
                    E = sum of all ε_{k,l} < 0
                Zero levels: ε_{k,l} = 0 when k/(Lx+1) + l/(Ly+1) = 1. On the 4x4 lattice these are the 4 levels with
                k + l = 5, so the ground state is degenerate there ("gapless").

            b) π-flux hopping
                The hopping along y has the sign (-1)^x, where x is the position along the x direction.
                Then every plaquette encloses the flux π:
                    h = h_x ⊗ 1 + S ⊗ h_y,    S = diag((-1)^x)
                h_x moves a particle from x to x ± 1, which flips the sign in S. So S and h_x anticommute: S h_x = -h_x S.
                With S^2 = 1 the mixed terms cancel in the square:
                    h^2 = h_x^2 ⊗ 1 + 1 ⊗ h_y^2
                so here the squares of the energies add, not the energies:
                    ε_{k,l}^2 = 4t^2 [cos^2(π k / (Lx+1)) + cos^2(π l / (Ly+1))]
                The lattice is bipartite, so the levels come in pairs +ε and -ε: flipping the sign of a wave function
                on one sublattice turns a level ε into -ε. Half of the nonzero levels are therefore negative, and these are filled:
                    E = -1/2 sum_{k,l} |ε_{k,l}| = -t sum_{k,l} sqrt(cos^2(π k / (Lx+1)) + cos^2(π l / (Ly+1)))
                A zero level needs both cosines to vanish, which is only possible if Lx and Ly are both odd.
                So for even Lx or Ly there is a gap ("gapped").
            
            The CDW order parameter is:
                ⟨M^2⟩ = sum_{a,b} s_a s_b ⟨n_a n_b⟩
            The ground state is a Slater determinant, so Wick's theorem gives ⟨n_a n_b⟩ from C_ab = ⟨c†_a c_b⟩:
                ⟨n_a n_b⟩ = n_a n_b - |C_ab|^2   for a ≠ b,        ⟨n_a n_a⟩ = n_a,        n_a = C_aa
            Summed over all a and b (the term a = b of the last sum is n_a^2, which turns n_a^2 into ⟨n_a n_a⟩ = n_a):
                ⟨M^2⟩ = (sum_a s_a n_a)^2 + sum_a n_a - sum_{a,b} s_a s_b |C_ab|^2
                      =       ⟨M⟩^2       +  N_filled  -        Tr(S C S C)
            with S = diag(s_a) and N_filled = number of filled levels = number of particles.

            Now use that the hopping only connects the two sublattices (true for uniform and for π-flux hopping):
                S h S = -h
            So if φ is a level with energy ε, then S φ is a level with energy -ε. S maps every filled (negative) level
            onto an empty positive level, which is orthogonal to all filled levels. C projects onto the filled levels, so
                - ⟨M⟩ = sum over the filled levels of ⟨φ|S|φ⟩ = 0      (φ and S φ are orthogonal)
                - Tr(S C S C) = 0                                       (S C S projects onto the positive levels)
            and therefore
                ⟨M^2⟩ = N_filled
            Both sublattices are equally occupied on average. What remains are the fluctuations of M.

            Without zero levels (π-flux with Lx or Ly even, uniform 3x4) all negative levels are filled, N_filled = N/2:
                ⟨M^2⟩ = N/2
            The value is the same for uniform and π-flux hopping.

            With zero levels (uniform 4x4 has N_zero = 4) the ground state is degenerate: every filling of the zero
            levels has the same energy. The number of negative levels is N_negative = (N - N_zero) / 2.
            S maps the zero levels onto themselves, so the two terms above do not vanish for them.
            With k filled zero levels and P_Z the projector onto them:
                ⟨M⟩ = Tr(S P_Z),        Tr(S C S C) = Tr(S P_Z S P_Z)
                ⟨M^2⟩ = N_negative + k + Tr(S P_Z)^2 - Tr(S P_Z S P_Z)
                      = N_negative + k + 2 sum_{i<j} μ_i μ_j
            where μ_i in [-1, 1] are the eigenvalues of S within the filled zero levels (μ_i = ±1: level i sits on one
            sublattice). So
                - k = 0:  ⟨M^2⟩ = N_negative
                - k = 1:  ⟨M^2⟩ = N_negative + 1        (the sum has no terms)
                - k ≥ 2:  the value depends on which zero levels are filled, there is no single exact value
            k can be read off the covariance matrix: k = N_particles - N_negative, N_particles = N/2 - sum_a Γ[2a-1, 2a].

            On the 4x4 lattice get_optimal_gaussian_state returns 8 particles in the even sector (k = 2) and
            7 particles in the odd sector (k = 1). The test uses the odd sector there
            (parity_sector = 1), where ⟨M^2⟩ = 6 + 1 = 7 is exact.

            Particle number and nearest-neighbor density correlator:
                ⟨N_tot⟩ = N_filled = N_negative + k
                ⟨nn⟩ = (1 / N_bonds) sum_⟨a,b⟩ (n_a n_b - |C_ab|^2)        (Wick's theorem, as above)
            Without zero levels C projects onto the negative levels of h. There is no closed formula for the sum, so
            the test builds h by hand and diagonalizes it (get_nn_density_corr_free_fermions).
            With a filled zero level ⟨nn⟩ depends on which zero level is filled (unlike ⟨M^2⟩ for k = 1), so it has
            no single exact value and is not compared on the 4x4 lattice.

        Two sites with t ≠ 0 and U ≠ 0 (one bond):
            H = -t (c†_1 c_2 + h.c.) + U n_1 n_2 - U/2 (n_1 + n_2)
            H conserves the particle number:
                - 0 particles:  E = 0
                - 2 particles:  E = U - U = 0
                - 1 particle:   E = -t - U/2 in the orbital (c†_1 + c†_2)/√2, and +t - U/2 in the other one
            For t > 0 and U > 0 the ground state has one particle and
                E = -t - U/2
            A state with one particle is a Slater determinant, so it is a Gaussian state and the optimization must
            find this energy exactly.

            In this state ⟨n_1 n_2⟩ = 0, as there is only one particle. Wick's theorem gives the same from two terms
            that cancel, with n_1 = n_2 = 1/2 and C_12 = ⟨c†_1 c_2⟩ = 1/2:
                ⟨n_1 n_2⟩ = n_1 n_2 - |C_12|^2 = 1/4 - 1/4        (Hartree term - Fock term)
            So the exact energy is only reached if the Fock term has the right size and sign.
            Without the Fock term the lowest energy would be -t - U/2 + U/4.

    We also test the case t=U=1 where the ground state is not a Gaussian state, with the joint optimization of a PEPS and
    the optimal mean-field solution. The reference is DMRG on the 3x4 lattice. The exact energy of the final state is the sum
    over all configurations of its parity, with H as a matrix that is built here (get_H_matrix).
=#

Random.seed!(1234)

function get_number_of_bonds(Lx, Ly)
    return Lx * (Ly - 1) + Ly * (Lx - 1)
end

# The exact ⟨M^2⟩ of a Gaussian state from its covariance matrix Γ, with Wick's theorem (see the comment at the top):
#   ⟨M^2⟩ = (sum_a s_a n_a)^2 + sum_a n_a - sum_{a,b} s_a s_b (|C_ab|^2 - |F_ab|^2)
# with C_ab = ⟨c†_a c_b⟩, F_ab = ⟨c_a c_b⟩ and n_a = C_aa. F is zero for a state without pairing.
function get_cdw_order_param_wick(Γ, Lx, Ly)
    C, F = QuantumNaturalfPEPS.get_correlators(Γ)
    s = [(-1)^(i + j) for j in 1:Ly for i in 1:Lx] # sublattice signs in column-major order, like the modes of Γ
    n = [real(C[a, a]) for a in eachindex(s)]
    return sum(s .* n)^2 + sum(n) - sum(s[a] * s[b] * (abs2(C[a, b]) - abs2(F[a, b])) for a in eachindex(s), b in eachindex(s))
end

# The exact particle number of a Gaussian state from its covariance matrix Γ: ⟨N⟩ = sum_a n_a with n_a = ⟨c†_a c_a⟩
function get_particle_number_wick(Γ)
    C, _ = QuantumNaturalfPEPS.get_correlators(Γ)
    return sum(real(C[a, a]) for a in axes(C, 1))
end

# The two modes (a, b) of every nearest-neighbor bond, in column-major order like the modes of Γ
function get_nn_bond_modes(Lx, Ly)
    site(i, j) = QuantumNaturalfPEPS.col_major_site(i, j, Lx)
    bonds_x = [(site(i, j), site(i + 1, j)) for j in 1:Ly for i in 1:Lx-1]
    bonds_y = [(site(i, j), site(i, j + 1)) for j in 1:Ly-1 for i in 1:Lx]
    return vcat(bonds_x, bonds_y)
end

# The exact nearest-neighbor density correlator of a Gaussian state from its covariance matrix Γ, with Wick's theorem:
#   ⟨nn⟩ = (1 / N_bonds) sum_⟨a,b⟩ ⟨n_a n_b⟩,    ⟨n_a n_b⟩ = n_a n_b - |C_ab|^2 + |F_ab|^2
# with C, F and n_a as in get_cdw_order_param_wick.
function get_nn_density_corr_wick(Γ, Lx, Ly)
    C, F = QuantumNaturalfPEPS.get_correlators(Γ)
    bonds = get_nn_bond_modes(Lx, Ly)
    return sum(real(C[a, a]) * real(C[b, b]) - abs2(C[a, b]) + abs2(F[a, b]) for (a, b) in bonds) / length(bonds)
end

# The hopping matrix h, built by hand: -t on every bond, with the sign (-1)^x on the bonds along y for π-flux hopping.
function get_hopping_matrix(Lx, Ly, t, hopping)
    site(i, j) = QuantumNaturalfPEPS.col_major_site(i, j, Lx)
    h = zeros(Lx * Ly, Lx * Ly)
    for j in 1:Ly, i in 1:Lx
        if i < Lx
            h[site(i, j), site(i + 1, j)] = h[site(i + 1, j), site(i, j)] = -t
        end
        if j < Ly
            h[site(i, j), site(i, j + 1)] = h[site(i, j + 1), site(i, j)] = hopping == :pi_flux ? -t * (-1)^i : -t
        end
    end
    return h
end

# The exact nearest-neighbor density correlator at U=0 without zero levels (see the comment at the top):
# all negative levels of the hopping matrix h are filled, and C projects onto them.
function get_nn_density_corr_free_fermions(Lx, Ly, t, hopping)
    levels, orbitals = eigen(Symmetric(get_hopping_matrix(Lx, Ly, t, hopping)))
    filled_orbitals = orbitals[:, levels .< 0]
    C = filled_orbitals * filled_orbitals'
    bonds = get_nn_bond_modes(Lx, Ly)
    return sum(C[a, a] * C[b, b] - C[a, b]^2 for (a, b) in bonds) / length(bonds)
end

# All configurations n (occupations 0 or 1, in column-major order) with an even (0) or odd (1) number of particles
get_parity_configurations(N, parity) = [collect(n) for n in Iterators.product(fill(0:1, N)...) if sum(n) % 2 == parity]

# H as a matrix between these configurations. The state of n is the product of the c†_a of the occupied modes in
# ascending order, so a hop between the modes a < b gives a factor -1 for every occupied mode between them.
function get_H_matrix(Lx, Ly, t, U, hopping, configurations)
    h = get_hopping_matrix(Lx, Ly, t, hopping)
    index = Dict(n => i for (i, n) in enumerate(configurations))
    H = zeros(length(configurations), length(configurations))
    for (i, n) in enumerate(configurations), (a, b) in get_nn_bond_modes(Lx, Ly) # a < b
        H[i, i] += U * (n[a] * n[b] - (n[a] + n[b]) / 2)
        if n[a] != n[b]
            hopped = copy(n)
            hopped[a], hopped[b] = n[b], n[a]
            H[index[hopped], i] += h[a, b] * (-1)^sum(n[a+1:b-1])
        end
    end
    return Symmetric(H)
end

# the exact energy of the joint state, from all configurations
function get_exact_energy(peps, trial_state, configurations, H)
    logψs = Vector{ComplexF64}(undef, length(configurations))
    Threads.@threads for i in eachindex(configurations)
        n = configurations[i]
        logψs[i] = first(QuantumNaturalfPEPS.get_logψ_and_envs(peps, reshape(n, size(peps)))) + log(complex(QuantumNaturalfPEPS.get_amplitude(trial_state, n)))
    end
    ψ = normalize(exp.(logψs .- maximum(real, logψs)))
    return real(dot(ψ, H * ψ))
end

# A PEPS tensor with all entries 1. With bond dimension 1 the PEPS then has the same amplitude for every configuration,
# so the joint state is the Gaussian state alone.
function constant_peps_tensor(::Type{S}, incoming, outgoing) where {S<:Number}
    inds = (incoming..., outgoing...)
    return ITensor(ones(S, map(dim, inds)...), inds...)
end

function run_hubbard_test(Lx, Ly, t, U; nruns=10, nsamples_measure=1000, gradtol=1e-8, maxiter=500, hopping=:uniform, parity_sector=nothing)
    N = Lx * Ly
    N_bonds = get_number_of_bonds(Lx, Ly)

    hilbert = ITensors.siteinds("Fermion", Lx, Ly)

    Hubbard_ham = begin
        if hopping == :uniform
            QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
        elseif hopping == :pi_flux
            QuantumNaturalfPEPS.hamiltonian_hubbard_pi_flux_hopping(t, U, Lx, Ly)
        else
            throw(ArgumentError("Unknown hopping type: $hopping"))
        end
        
    end

    E_exact = begin
        if t == 0.0
            -U * N_bonds / 2
        elseif U == 0.0
            if hopping == :uniform
                ε = [-2t * (cos(π * k / (Lx + 1)) + cos(π * l / (Ly + 1))) for k in 1:Lx for l in 1:Ly]
                sum(ε[ε .< 0])
            elseif hopping == :pi_flux
                ε = [-2t * sqrt(cos(π * k / (Lx + 1))^2 + cos(π * l / (Ly + 1))^2) for k in 1:Lx for l in 1:Ly]
                sum(ε[ε .< 0])/2
            else
                throw(ArgumentError("Unknown hopping type: $hopping"))
            end
        else
            throw(ArgumentError("This function only supports the limits t=0 or U=0"))
        end
    end

    local GS # save for last measurement
    # run with different random initializations
    for _ in 1:nruns
        GS, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(Hubbard_ham, Lx, Ly; gradtol=gradtol, maxiter=maxiter, parity_sector=parity_sector)

        @test isapprox(E_GS, E_exact; atol=1e-13) # the energy that is returned with the state

        # particle number, CDW order parameter and nearest-neighbor density correlator of the final state:
        # exact from its covariance matrix with Wick's theorem, not sampled
        N_particles = get_particle_number_wick(GS.Γ)
        CDW_order_param = get_cdw_order_param_wick(GS.Γ, Lx, Ly)
        nn_density_corr = get_nn_density_corr_wick(GS.Γ, Lx, Ly)

        N_particles_exact, CDW_order_param_exact, nn_density_corr_exact = if t == 0.0
            # one sublattice is filled (holds for even N), so no bond has a particle on both of its sites
            N / 2, N^2 / 4, 0.0
        else
            # U=0: N_negative + k particles and ⟨M^2⟩ = N_negative + k for k = 0 or 1 filled zero levels. Without zero
            # levels k = 0. With zero levels the test is run in the odd sector, where k = 1 (see the comment at the top).
            # ε are the levels from the energy above. For both hoppings a level is zero exactly when its entry in ε is zero.
            N_zero = count(e -> abs(e) < 1e-12, ε)
            N_negative = (N - N_zero) ÷ 2 # the levels come in pairs ±ε, so half of the nonzero ones are negative
            N_filled_zero = N_zero == 0 ? 0 : 1
            # The density correlator has an exact value only without zero levels. With a filled zero level it depends
            # on which one is filled, so it is not tested then.
            nn_density_corr_free = N_zero == 0 ? get_nn_density_corr_free_fermions(Lx, Ly, t, hopping) : nothing
            N_negative + N_filled_zero, N_negative + N_filled_zero, nn_density_corr_free
        end
        @test isapprox(N_particles, N_particles_exact; atol=1e-13)
        # the value is a sum of N^2 terms: rounding error of up to N^2 * eps() relative to its size
        @test isapprox(CDW_order_param, CDW_order_param_exact; rtol=N^2 * eps())
        if nn_density_corr_exact !== nothing
            @test isapprox(nn_density_corr, nn_density_corr_exact; atol=1e-13)
        end
    end

    # Sampled check of the three observables on the last state, with a constant D=1 PEPS (the joint state is then the
    # Gaussian state alone): the sampled value has to agree with the exact value from Γ within 3 standard errors.
    # This also holds with filled zero levels, as both values belong to the same state.
    peps = PEPS(hilbert; bond_dim=1, tensor_init=constant_peps_tensor)
    # The local energy: the state is an eigenstate, so every sample gives the exact energy, up to the rounding error of a
    # sum over all terms of H.
    E_loc, _ = QuantumNaturalfPEPS.get_ExpectationValue(peps, Hubbard_ham; trial_state=GS, it=nsamples_measure)
    @test maximum(abs, E_loc[:, 1] .- E_exact) <= length(ITensors.terms(Hubbard_ham)) * eps() * abs(E_exact)
    observables = (
        (QuantumNaturalfPEPS.build_Ntot_op(Lx, Ly), get_particle_number_wick(GS.Γ)),             # total particle number
        (QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly), get_cdw_order_param_wick(GS.Γ, Lx, Ly)),   # CDW order parameter M^2
        (QuantumNaturalfPEPS.build_nn_dd_corr_op(Lx, Ly), get_nn_density_corr_wick(GS.Γ, Lx, Ly)), # density-density correlation of nearest neighbors
    )
    for (observable, O_exact) in observables
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state=GS, it=nsamples_measure)...)
        # 3 standard errors of the sampled value. If every sample gives the same value (all three at t=0, the particle
        # number at U=0) the standard error is zero, and only the rounding remains.
        atol = max(1e-13, 3 * O_err)
        @test isapprox(O, O_exact; atol=atol)
    end
end

# An operator (OpSum on the sites (x, y)) as an MPO for DMRG. DMRG needs the sites in one line, so the site (x, y)
# becomes the site col_major_site(x, y, Lx) of the chain vec(hilbert).
function get_mpo(operator, hilbert)
    operator_chain = ITensors.OpSum()
    for term in ITensors.terms(operator)
        factors = ITensors.terms(ITensors.argument(term))
        names_and_sites = Tuple(Iterators.flatten((ITensors.which_op(factor), QuantumNaturalfPEPS.col_major_site(ITensors.site(factor)..., size(hilbert, 1))) for factor in factors))
        operator_chain .+= (ITensors.coefficient(term), names_and_sites...)
    end
    return MPO(operator_chain, vec(hilbert))
end

# The exact ground state energy and the ground state from DMRG. The bond dimension is not limited: 2^(N/2) is the largest
# one that a chain of N sites needs. On the 3×4 lattice the energy agrees with exact diagonalization to 1e-13.
function get_ground_state(hamiltonian, hilbert)
    maxdim = 2^(length(hilbert) ÷ 2)
    return dmrg(get_mpo(hamiltonian, hilbert), random_mps(vec(hilbert); linkdims=10); nsweeps=20, maxdim, cutoff=1e-10, outputlevel=0)
end

# The mean-field Hamiltonian without pairing for a fixed number of particles, as BdG matrix. η: one on-site term per site, then one
# hopping per bond. The Gaussian state fills the levels below zero, so the zero of energy is put in the middle between the highest
# filled and the lowest empty level. The amplitudes do not depend on it, so nothing in the optimization would keep a level away
# from zero, and a level that passes through zero changes the number of particles.
function build_fixed_particle_number_H_BdG(η, N, bonds, n_particles)
    build(on_site) = QuantumNaturalfPEPS.build_H_BdG_from_bonds([on_site; η[N+1:end]; zeros(length(bonds))], N, bonds)
    levels = eigvals(Hermitian(build(η[1:N])[1:N, 1:N]))
    return build(η[1:N] .- (levels[n_particles] + levels[n_particles+1]) / 2)
end

# The optimal Gaussian state as starting point for the joint optimization, and its parity. The optimization changes it in place.
# If the mean field breaks a symmetry of the Hamiltonian (uniform hopping: two charge density waves that are mirror images), all
# symmetry-broken states are returned and the trial state is their superposition.
# The mean field has no pairing, so the pairing parameters (the last ones, one per bond) are left out. The sampling noise of the
# optimization would switch them on, and the state would get a weight on other particle numbers than the ground state.
# The check that they are zero makes sure that nothing is lost by leaving them out.
# nstarts: random starts of the mean-field optimization per parity sector. With few starts a second symmetry-broken
#   state can be missed (with 5 starts in about 1 of 13 calls on the 3x4 lattice).
function get_joint_trial_state(hamiltonian, Lx, Ly; gradtol, maxiter, nstarts)
    GSs, _ = QuantumNaturalfPEPS.get_optimal_gaussian_state(hamiltonian, Lx, Ly; gradtol, maxiter, nstarts, return_all_symmetry_broken_states=true)
    bonds = QuantumNaturalfPEPS.mean_field_bonds(QuantumNaturalfPEPS.decouple_Hamiltonian_into_mf_channels(hamiltonian, Lx, Ly)...)
    states = map(GSs) do GS
        η, pairings = GS.η[1:end-length(bonds)], GS.η[end-length(bonds)+1:end]
        @test all(pairing -> abs(pairing) < 1e-6, pairings)
        n_particles = round(Int, get_particle_number_wick(GS.Γ))
        H_BdG_func = (η, N) -> build_fixed_particle_number_H_BdG(η, N, bonds, n_particles)
        return QuantumNaturalfPEPS.GaussianState(H_BdG_func, Lx * Ly; η, parity_sector=GS.parity_sector)
    end
    trial_state = length(states) == 1 ? states[1] : QuantumNaturalfPEPS.GaussianSuperposition(states, hamiltonian, Lx, Ly)
    return trial_state, states[1].parity_sector
end

# The settings of the joint optimization for each hopping, one call of evolve per line. shift is the regularization of the metric.
# Its noise falls with the number of samples, hence shift = 0.05 / nsamples. The uniform case needs a smaller one to come close
# enough to the ground state, but a larger one in the first steps.
# The small steps at the end remove the noise of the samples and repair a jump.
const JOINT_STEPS = (
    uniform=(
        (nsamples=5000, maxiter=20, lr=0.1, shift=3e-5),
        (nsamples=5000, maxiter=110, lr=0.15, shift=5e-6),
        (nsamples=5000, maxiter=20, lr=0.03, shift=5e-6),
    ),
    pi_flux=(
        (nsamples=5000, maxiter=80, lr=0.1, shift=1e-5),
        (nsamples=5000, maxiter=20, lr=0.03, shift=1e-5),
    ),
)

function run_hubbard_test_joint_optimization(t, U;
    hopping=:uniform,
    lattice=(3, 4),
    joint_steps=JOINT_STEPS[hopping],
    bdim=4,
    nsamples_measure=1000,
    gradtol=1e-8,
    maxiter=500,
    nstarts=20,
    verbosity=0,
)
    Lx, Ly = lattice
    hilbert = ITensors.siteinds("Fermion", Lx, Ly)
    # A PEPS close to the uniform product state, so that the joint state starts close to the trial state.
    # contract_dim: bdim^2 contracts the PEPS exactly on the 3x4 lattice. With the default 3 bdim the energy would be wrong by
    # 8e-8 for bdim = 4, and single local energies near the ground state by 1e-3.
    peps = QuantumNaturalfPEPS.near_uniform_peps(hilbert; bond_dim=bdim, contract_dim=bdim^2)

    Hubbard_ham = begin
        if hopping == :uniform
            QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)
        elseif hopping == :pi_flux
            QuantumNaturalfPEPS.hamiltonian_hubbard_pi_flux_hopping(t, U, Lx, Ly)
        else
            throw(ArgumentError("Unknown hopping type: $hopping"))
        end
        
    end

    E_exact, ψ_exact = get_ground_state(Hubbard_ham, hilbert)

    trial_state, parity = get_joint_trial_state(Hubbard_ham, Lx, Ly; gradtol, maxiter, nstarts)

    # Run the joint optimization starting from the optimal Gaussian state. AdaptiveEuler: Euler steps in which the
    # log-derivatives of the PEPS and of the Gaussian state (GS) are each measured in their own unit.
    # All parameters are in one vector: first the ones of the PEPS, then the mean-field parameters of the Gaussian states.
    # resample=true moves every sample by one term of H and gives it the exact weight. Configurations with a small amplitude
    # and a large local energy, which dominate the force near the ground state, are then drawn more often.
    Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(peps, Hubbard_ham; trial_state=trial_state, threaded=true, resample=true)
    n_peps_params = length(QuantumNaturalGradient.Parameters(peps).obj)
    θ = vcat(vec(QuantumNaturalGradient.Parameters(peps).obj), QuantumNaturalfPEPS.Parameters(trial_state))

    for (; nsamples, maxiter, lr, shift) in joint_steps
        _, θ, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, θ; integrator=QuantumNaturalGradient.AdaptiveEuler(; lr, shift), verbosity, sample_nr=nsamples, maxiter)
    end

    # write the optimized parameters into the PEPS and the trial state
    QuantumNaturalfPEPS.write!(peps, θ[1:n_peps_params])
    QuantumNaturalfPEPS.write!(trial_state, θ[n_peps_params+1:end])

    # the exact energy of the final state against the ground state
    configurations = get_parity_configurations(Lx * Ly, parity)
    energy = get_exact_energy(peps, trial_state, configurations, get_H_matrix(Lx, Ly, t, U, hopping, configurations))
    @info "Hubbard $(Lx)x$(Ly), $hopping hopping: exact energy above the ground state: $(energy - E_exact)"
    @test isapprox(energy, E_exact; atol=5e-5)

    # other observables of the final state: sampled, and compared with their exact values in the ground state
    observables = (
        QuantumNaturalfPEPS.build_Ntot_op(Lx, Ly),       # total particle number
        QuantumNaturalfPEPS.build_M_cdw2_op(Lx, Ly),     # CDW order parameter M^2
        QuantumNaturalfPEPS.build_nn_dd_corr_op(Lx, Ly), # density-density correlation of nearest neighbors
    )
    for observable in observables
        O_exact = real(inner(ψ_exact', get_mpo(observable, hilbert), ψ_exact))
        O, O_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, observable; trial_state=trial_state, it=nsamples_measure)...)
        # 3 standard errors of the sampled value. If every sample gives the same value (the particle number), the
        # standard error is zero. Then the accuracy of the exact value from DMRG remains.
        @test isapprox(O, O_exact; atol=max(1e-10, 3 * O_err))
    end
end

@testset "spinless Hubbard model (uniform hopping) - gappless" begin
    @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
        t, U = 0.0, 1.0
        run_hubbard_test(4, 4, t, U)
    end
    
    @testset "U=0" begin
        t, U = 1.0, 0.0
        # 4 zero levels: both parity sectors have the same energy. The odd sector fills one zero level,
        # where ⟨M^2⟩ has an exact value (the even sector fills two, where it has none).
        run_hubbard_test(4, 4, t, U; parity_sector=1)
    end

    @testset "t=1.0, U=1.0" begin
        t, U = 1.0, 1.0

        run_hubbard_test_joint_optimization(t, U; verbosity=0)
    end
end

@testset "spinless Hubbard model (π-flux hopping) - gapped" begin
    Lx, Ly = 3, 4

    @testset "t=0" begin # the checkerboard CDW is the exact ground state (a product state)
        t, U = 0.0, 1.0
        run_hubbard_test(3, 4, t, U; hopping=:pi_flux)
    end
    
    @testset "U=0" begin 
        t, U = 1.0, 0.0
        run_hubbard_test(Lx, Ly, t, U; hopping=:pi_flux)
    end

    @testset "t=1.0, U=1.0" begin
        t, U = 1.0, 1.0
        run_hubbard_test_joint_optimization(t, U; hopping=:pi_flux, verbosity=0)
    end
end

@testset "spinless Hubbard model - two sites with t and U (Hartree and Fock channel)" begin
    t, U = 1.0, 1.0

    # one bond in x-direction and one bond in y-direction
    @testset "$(Lx)x$(Ly)" for (Lx, Ly) in ((2, 1), (1, 2))
        Hubbard_ham = QuantumNaturalfPEPS.hamiltonian_hubbard(t, U, Lx, Ly)

        # run with different random initializations
        for _ in 1:10
            GS, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(Hubbard_ham, Lx, Ly)

            # the ground state has one particle and the energy -t - U/2 (without the Fock term: -t - U/2 + U/4)
            @test isapprox(E_GS, -t - U / 2; atol=1e-13)
            @test GS.parity_sector == 1
        end
    end
end;