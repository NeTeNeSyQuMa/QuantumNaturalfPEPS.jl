using QuantumNaturalfPEPS
using QuantumNaturalGradient
using ITensors
using LinearAlgebra
using Logging
using Random
using Test

#=
    In this file we test a quadratic model that needs complex mean-field parameters: spinless fermions with p+ip pairing
    on an open Lx × Ly lattice. Its ground state is a Gaussian state, so the mean-field optimization should find it exactly.

    How the quantities are tested:
        - Energy: sampled with a D=1 identity PEPS. The state is an eigenstate of H, so every sample gives E exactly.
        - Correlations: C_ij = ⟨c†_i c_j⟩ and F_ij = ⟨c_i c_j⟩ are read off the covariance matrix Γ of the returned state
          and compared with the exact ones. From them follow the pair structure factors S_+ and S_- (the order parameter),
          and on a square lattice the behaviour of F under a rotation by 90°.
        - Mean-field parameters: the parameters η of the returned state are compared with their exact values.
          They are complex.
        - Quadratic Hamiltonian: the BdG matrix that the returned state builds from η is compared with the one of H.
        - Both parity sectors: `get_optimal_gaussian_state` is asked for the even and for the odd sector, and the two
          energies it returns are compared with the exact ones. Neither call may warn.

    Which of these test the optimizer:
        H is quadratic. The mean-field Hamiltonian of every state is then H itself, so η and the state built from η
        do not depend on what the optimizer found. The points above therefore test the decoupling of H, the layout
        and the sign convention of η, the construction of the state and the energy of a Gaussian state.
        The optimizer is tested by the check inside `get_optimal_gaussian_state`. It compares the energy the optimizer
        reached in the returned sector with the energy of the returned state, which is exact here. If they differ by
        more than gradtol it throws in the sector of lower energy and warns in the other one. The test of both
        parity sectors fails on this warning, so the optimizer is tested in both sectors.

    Theory:

    The model is defined as:
        H = -t ∑⟨i,j⟩ (c†_i c_j + h.c.) - μ ∑_i n_i + ∑⟨i,j⟩ (Δ_ij c†_i c†_j + h.c.)
    where ⟨i,j⟩ denotes nearest neighbors with i < j, and
        Δ_ij = Δ   on the bonds in x-direction
        Δ_ij = iΔ  on the bonds in y-direction

        BdG form:
            H = ∑_ij T_ij c†_i c_j + 1/2 ∑_ij (D_ij c†_i c†_j + h.c.)
            with T_ii = -μ, T_ij = T_ji = -t on the bonds, and D_ij = Δ_ij, D_ji = -Δ_ij (D is antisymmetric).
            With Ψ = (c; c†) this is
                H = 1/2 Ψ† H_BdG Ψ + 1/2 Tr T,        H_BdG = [T D; D† -Tᵀ]
            The eigenvalues of the 2N × 2N matrix H_BdG come in pairs +ε and -ε.

        Exact reference:
            On an open lattice there is no closed formula for the levels ε (the pairing couples the standing waves
            of the hopping). The reference is therefore the diagonalization of H_BdG, done in this file without the package:
                - energy:            E = -1/2 ∑_{ε>0} ε + 1/2 Tr T
                - correlations:      ⟨Ψ Ψ†⟩ = projector onto the eigenvectors with ε > 0. Its upper right block is F,
                                     and C = 1 - (upper left block)ᵀ.
                - other parity:      the lowest state of the other parity sector has one quasi-particle more,
                                     so its energy is E + min_{ε>0} ε.

        Mean-field parameters:
            The returned state has the parameters η = (on-site terms, hoppings, pairings), with one hopping and one
            pairing per bond, x-bonds first (`build_H_BdG_from_bonds`). They enter as
                T_kk = on-site,    T_kl = hopping,    D_kl = -pairing        (k < l)
            H is quadratic, so the parameters of its ground state are the ones of H itself:
                on-site = -μ,    hopping = -t,    pairing = -Δ on the x-bonds and -iΔ on the y-bonds
            The quadratic Hamiltonian built from them is H_BdG.

        Order parameter:
            The pair operator of the bond b = (i, j) is A_b = c_i c_j, and its correlation is, with Wick's theorem,
                P_bb' = ⟨A†_b A_b'⟩ = conj(F_ij) F_kl - C_jk C_il + C_jl C_ik        for b = (i, j), b' = (k, l)
            The two structure factors are
                S_± = 1/N_b² ∑_bb' g_b P_bb' conj(g_b'),    g_b = 1 on the x-bonds and g_b = ±i on the y-bonds
            S_+ adds up the pairs with the phase of p+ip, S_- with the phase of p-ip. The p+ip state has S_+ > S_-.

        Rotation by 90° (square lattice):
            The rotation R: (x, y) → (y, Lx+1-x) turns x-bonds into y-bonds and y-bonds into x-bonds, and
                D_{R(i)R(j)} = -i D_ij        on every bond
            (pairing with angular momentum one). The pair amplitude follows the pairing, so
                F_{R(i)R(j)} = -i F_ij

        Strong pairing limit, μ < 0 and |μ| ≫ t, Δ:
            Without hopping and pairing H = |μ| ∑_i n_i, so the ground state is the empty lattice with E = 0.
            The pairing term creates a pair on a bond, which costs the energy 2|μ|. Perturbation theory gives
                - second order in Δ:  E = -∑_b |Δ_b|² / (2|μ|) = -N_b Δ² / (2|μ|)
                - first order in Δ:   F_ij = Δ_ij / (2|μ|)        on every bond
            The hopping only enters in higher orders. The corrections are of the relative size (t/μ)² and (Δ/μ)².
=#

Random.seed!(1234)

function constant_peps_tensor(::Type{S}, incoming, outgoing) where {S<:Number}
    inds = (incoming..., outgoing...)
    data = ones(S, map(dim, inds)...)
    return ITensor(data, inds...)
end

# The bonds (k, l), k < l, of the open Lx × Ly lattice in x- and in y-direction, as mode indices.
# Column-major numbering of the sites, like ITensors: site (i, j) is the mode col_major_site(i, j, Lx).
function get_p_ip_bonds(Lx, Ly)
    site(i, j) = QuantumNaturalfPEPS.col_major_site(i, j, Lx)
    x_bonds = [(site(i, j), site(i + 1, j)) for j in 1:Ly for i in 1:Lx-1]
    y_bonds = [(site(i, j), site(i, j + 1)) for j in 1:Ly-1 for i in 1:Lx]
    return x_bonds, y_bonds
end

# The p+ip Hamiltonian as an OpSum (see the comment at the top)
function hamiltonian_p_ip(t, Δ, μ, Lx, Ly)
    ham = ITensors.OpSum()
    for i in 1:Lx, j in 1:Ly
        ham .+= (-μ, "N", (i, j))
        if i < Lx # bond in x-direction, pairing Δ
            ham .+= (-t, "Cdag", (i, j),   "C", (i+1, j))
            ham .+= (-t, "Cdag", (i+1, j), "C", (i, j))
            ham .+= (Δ + 0im, "Cdag", (i, j), "Cdag", (i+1, j))
            ham .+= (Δ + 0im, "C", (i+1, j), "C", (i, j))
        end
        if j < Ly # bond in y-direction, pairing iΔ
            ham .+= (-t, "Cdag", (i, j),   "C", (i, j+1))
            ham .+= (-t, "Cdag", (i, j+1), "C", (i, j))
            ham .+= (im * Δ, "Cdag", (i, j), "Cdag", (i, j+1))
            ham .+= (-im * Δ, "C", (i, j+1), "C", (i, j))
        end
    end
    return ham
end

# The BdG matrix H_BdG = [T D; D† -Tᵀ] of the p+ip Hamiltonian, built by hand and not with the package
function get_p_ip_BdG_matrix(t, Δ, μ, Lx, Ly)
    N = Lx * Ly
    x_bonds, y_bonds = get_p_ip_bonds(Lx, Ly)
    T = zeros(ComplexF64, N, N)
    D = zeros(ComplexF64, N, N)
    for k in 1:N
        T[k, k] = -μ
    end
    for (k, l) in vcat(x_bonds, y_bonds)
        T[k, l] = T[l, k] = -t
    end
    for (k, l) in x_bonds
        D[k, l] = Δ
        D[l, k] = -Δ
    end
    for (k, l) in y_bonds
        D[k, l] = im * Δ
        D[l, k] = -im * Δ
    end
    return Hermitian([T D; D' -transpose(T)])
end

# Exact ground state of a BdG matrix by diagonalization (see the comment at the top):
# its energy E, its correlations C and F, and the smallest quasi-particle energy ε_min.
function get_BdG_reference(H_BdG)
    N = size(H_BdG, 1) ÷ 2
    ε, vectors = eigen(H_BdG)
    positive = ε .> 0
    ΨΨdag = vectors[:, positive] * vectors[:, positive]'
    C = I - transpose(ΨΨdag[1:N, 1:N]) # ⟨c†_i c_j⟩ = δ_ij - ⟨c_j c†_i⟩
    F = ΨΨdag[1:N, N+1:2N]             # ⟨c_i c_j⟩
    E = -sum(ε[positive]) / 2 + real(tr(H_BdG[1:N, 1:N])) / 2
    return (; E, C, F, ε_min=minimum(ε[positive]))
end

# The pair structure factor S_± from the correlations C and F with Wick's theorem (see the comment at the top).
# `sign` is +1 for S_+ and -1 for S_-.
function get_pair_structure_factor(C, F, x_bonds, y_bonds, sign)
    bonds = vcat(x_bonds, y_bonds)
    P = [conj(F[i, j]) * F[k, l] - C[j, k] * C[i, l] + C[j, l] * C[i, k] for (i, j) in bonds, (k, l) in bonds]
    g = vcat(ones(length(x_bonds)), fill(sign * im, length(y_bonds)))
    return real(transpose(g) * P * conj(g)) / length(bonds)^2
end

function run_p_ip_test(Lx, Ly, t, Δ, μ; nruns=10, nsamples_measure=25, gradtol=1e-8, maxiter=500, strong_pairing_limit=false)
    N = Lx * Ly
    x_bonds, y_bonds = get_p_ip_bonds(Lx, Ly)
    bonds = vcat(x_bonds, y_bonds)
    N_bonds = length(bonds)

    hilbert = ITensors.siteinds("Fermion", Lx, Ly)
    peps = PEPS(hilbert; bond_dim=1, tensor_init=constant_peps_tensor)

    p_ip_ham = hamiltonian_p_ip(t, Δ, μ, Lx, Ly)
    ham_op = QuantumNaturalfPEPS.TensorOperatorSum(p_ip_ham, hilbert)

    # exact reference, independent of the package
    H_BdG_exact = get_p_ip_BdG_matrix(t, Δ, μ, Lx, Ly)
    exact = get_BdG_reference(H_BdG_exact)
    S_plus_exact = get_pair_structure_factor(exact.C, exact.F, x_bonds, y_bonds, +1)
    S_minus_exact = get_pair_structure_factor(exact.C, exact.F, x_bonds, y_bonds, -1)

    # exact mean-field parameters η = (on-site terms, hoppings, pairings), x-bonds before y-bonds. D_kl = -pairing.
    η_exact = ComplexF64[fill(-μ, N); fill(-t, N_bonds); fill(-Δ, length(x_bonds)); fill(-im * Δ, length(y_bonds))]

    # run with different random initializations
    for _ in 1:nruns
        GS, E_GS = QuantumNaturalfPEPS.get_optimal_gaussian_state(p_ip_ham, Lx, Ly; gradtol=gradtol, maxiter=maxiter)

        # measure the energy on the final state. The state is an eigenstate of H, so every sample gives E exactly.
        E, E_err, _ = QuantumNaturalfPEPS.weighted_mean_error(QuantumNaturalfPEPS.get_ExpectationValue(peps, ham_op; trial_state=GS, it=nsamples_measure)...)
        @test isapprox(E, exact.E; atol=1e-10)
        @test isapprox(E_GS, exact.E; atol=1e-10) # the energy that is returned with the state

        # correlations of the final state, exact from its covariance matrix
        C, F = QuantumNaturalfPEPS.get_correlators(GS.Γ)
        @test maximum(abs, C - exact.C) <= 1e-10
        @test maximum(abs, F - exact.F) <= 1e-10

        # order parameter: the pair structure factors. The p+ip state has S_+ > S_-.
        S_plus = get_pair_structure_factor(C, F, x_bonds, y_bonds, +1)
        S_minus = get_pair_structure_factor(C, F, x_bonds, y_bonds, -1)
        @test isapprox(S_plus, S_plus_exact; atol=1e-10)
        @test isapprox(S_minus, S_minus_exact; atol=1e-10)
        @test S_plus > S_minus

        # square lattice: a rotation by 90° multiplies the pair amplitude of every bond by -i
        if Lx == Ly
            # the mode s is the site (i, j) = (mod1(s, Lx), (s - 1) ÷ Lx + 1), which is rotated to the site (j, Lx + 1 - i)
            rotate(s) = QuantumNaturalfPEPS.col_major_site((s - 1) ÷ Lx + 1, Lx + 1 - mod1(s, Lx), Lx)
            @test maximum(abs(F[rotate(k), rotate(l)] + im * F[k, l]) for (k, l) in bonds) <= 1e-10
        end

        # mean-field parameters: they are complex and have the exact values
        @test eltype(GS.η) <: Complex
        @test length(GS.η) == length(η_exact)
        @test maximum(abs, GS.η - η_exact) <= 1e-10

        # the quadratic Hamiltonian built from the mean-field parameters is the one of H
        @test maximum(abs, GS.H_BdG_func(GS.η, N) - H_BdG_exact) <= 1e-10

        # Strong pairing limit: perturbation theory in Δ/|μ| and t/|μ|. The corrections have the relative size (t/μ)²: the
        # exact values deviate by 1.8 (t/μ)² at most, and the factor 4 leaves twice that.
        if strong_pairing_limit
            @test isapprox(E, -N_bonds * Δ^2 / (2abs(μ)); rtol=4(t / μ)^2)
            @test all(isapprox(F[k, l], Δ / (2abs(μ)); rtol=4(t / μ)^2) for (k, l) in x_bonds)
            @test all(isapprox(F[k, l], im * Δ / (2abs(μ)); rtol=4(t / μ)^2) for (k, l) in y_bonds)
        end

        # Both parity sectors. The lower sector has the energy E, the other one has one quasi-particle more.
        # @test_logs fails if the call warns. It warns when the optimizer did not reach the energy of the returned
        # state in the sector of higher energy (in the lower one it throws). This tests the optimizer in both sectors.
        E_sector = map((0, 1)) do parity
            _, E_parity = @test_logs min_level=Logging.Warn QuantumNaturalfPEPS.get_optimal_gaussian_state(p_ip_ham, Lx, Ly; parity_sector=parity, gradtol=gradtol, maxiter=maxiter)
            E_parity
        end
        @test isapprox(minimum(E_sector), exact.E; atol=1e-10)
        @test isapprox(maximum(E_sector), exact.E + exact.ε_min; atol=1e-10)
    end
end

@testset "p+ip pairing - weak pairing (|μ| < 4t)" begin
    t, Δ, μ = 1.0, 0.7, -1.3

    @testset "4x4" begin
        run_p_ip_test(4, 4, t, Δ, μ)
    end

    @testset "3x4" begin # not square: the rotation by 90° is not tested
        run_p_ip_test(3, 4, t, Δ, μ)
    end
end

@testset "p+ip pairing - strong pairing limit (|μ| ≫ t, Δ)" begin
    t, Δ, μ = 1.0, 0.7, -40.0

    @testset "4x4" begin
        run_p_ip_test(4, 4, t, Δ, μ; strong_pairing_limit=true)
    end

    @testset "3x4" begin # not square: the rotation by 90° is not tested
        run_p_ip_test(3, 4, t, Δ, μ; strong_pairing_limit=true)
    end
end;
