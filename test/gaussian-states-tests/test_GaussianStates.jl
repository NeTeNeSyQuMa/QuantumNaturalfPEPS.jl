using Test
using LinearAlgebra
using QuantumNaturalfPEPS
using QuantumNaturalGradient
using Random

isdefined(@__MODULE__, :ExactReference) || include(joinpath(@__DIR__, "..", "peps-tests", "helpers", "exact_reference.jl"))

#= 
    This test file tests if the Gaussian state obeys all mahematical identities used during the construction.
=#

Random.seed!(1234)

# The matrices of the annihilation operators. The basis states are the configurations digits(i, base=2, pad=N).
# An operator gets the sign -1 from every occupied mode before its own.
function get_annihilation_operators(N)
    empty_mode, sign, annihilate = [1.0 0.0; 0.0 1.0], [1.0 0.0; 0.0 -1.0], [0.0 1.0; 0.0 0.0]
    return [reduce(kron, [k > m ? empty_mode : k == m ? annihilate : sign for k in N:-1:1]) for m in 1:N]
end

# the many-body Hamiltonian 1/2 Ψ† H_BdG Ψ with Ψ = (f_1, ..., f_N, f†_1, ..., f†_N)
function get_many_body_hamiltonian(H_BdG)
    f = get_annihilation_operators(size(H_BdG, 1) ÷ 2)
    Ψ = vcat(f, transpose.(f))
    return Hermitian(sum(H_BdG[a, b] / 2 * transpose(Ψ[a]) * Ψ[b] for a in eachindex(Ψ), b in eachindex(Ψ)))
end

# H(η) = η_1 K_1 + η_2 K_2 + (its Hermitian conjugate) with random matrices: no symmetry can hide an error. η can be complex.
function get_random_BdG_function(N; complex_entries)
    matrices = map(1:2) do _
        T, D, E = (complex_entries ? randn(ComplexF64, N, N) : randn(N, N) for _ in 1:3)
        [T D-transpose(D); E-transpose(E) -transpose(T)]
    end
    return (η, _) -> (K = η[1] * matrices[1] + η[2] * matrices[2]; Hermitian(K + K'))
end

@testset "Gaussian States" begin

    @testset "Gaussian states (real MF parameters)" begin

        function build_H_BdG_mat(η, N)
            t = η[1]
            Δ = η[2]
            μ = η[3]

            T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-conj(t), N-1))
            D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))

            H = [T D; D' -transpose(T)]
            return Hermitian(H)
        end

        @testset "Bogoliubov transformation" begin
            N = 4
            η_vec = [[1.0, 2.0, 3.0], [1.0, 1.0, 0.0]]

            for η in η_vec
                H_BdG = build_H_BdG_mat(η, N)

                E, M = QuantumNaturalfPEPS.bogoliubov(H_BdG)

                @test maximum(abs, M' * M - I) < 1e-12
                @test maximum(abs, (M' * H_BdG * M)[1:N, 1:N] - Diagonal(E)[1:N, 1:N]) < 1e-12
            end
        end

        @testset "Covariance matrix construction" begin
            N = 3

            # simple Tight-binding Hamiltonian as test
            t = 1.0
            Δ = 0.0
            μ = 0.0

            H_BdG = build_H_BdG_mat([t, Δ, μ], N)

            @testset "Even parity GS" begin 
                Γ, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, 0; target_state=0)

                @test size(Γ) == (2N, 2N)
                @test maximum(abs, Γ * Γ' - I / 4) < 1e-12
                @test QuantumNaturalfPEPS.getParity(Γ) == 0
            end
            @testset "Odd parity GS" begin 
                Γ, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, 1; target_state=0)

                @test size(Γ) == (2N, 2N)
                @test maximum(abs, Γ * Γ' - I / 4) < 1e-12
                @test QuantumNaturalfPEPS.getParity(Γ) == 1
            end
        end

        @testset "Covariance matrix sampling" begin
            @testset "Even parity GS" begin 
                # create tight binding Hamiltonian and corresponding Gaussian state
                L = 2
                N = L*L
                # simple Tight-binding Hamiltonian as test
                t1 = 1.0
                Δ1 = 2.0
                μ = 0.0
                GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t1, Δ1, μ], parity_sector=0, target_state=0)

                p_1 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 0))
                p_2 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 1))

                @test isapprox(p_1 + p_2, 1; atol=1e-12)

                p_vec = zeros(Float64, 2^N)
                for idx in 0:(2^N - 1)
                    occ_dict = Dict(j => ((idx >> (j-1)) & 1) for j in 1:N)
                    p_vec[idx+1] = QuantumNaturalfPEPS.get_prob(GS, occ_dict)
                end
                @test isapprox(sum(p_vec), 1; atol=1e-12)
                @test QuantumNaturalfPEPS.getParity(GS) == 0
            end

            @testset "Odd parity GS" begin 
                # create tight binding Hamiltonian and corresponding Gaussian state
                L = 2
                N = L*L
                # simple Tight-binding Hamiltonian as test
                t1 = 1.0
                Δ1 = 2.0
                μ = 0.0
                GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t1, Δ1, μ], parity_sector=1, target_state=0)

                p_1 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 0))
                p_2 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 1))

                @test isapprox(p_1 + p_2, 1; atol=1e-12)

                p_vec = zeros(Float64, 2^N)
                for idx in 0:(2^N - 1)
                    occ_dict = Dict(j => ((idx >> (j-1)) & 1) for j in 1:N)
                    p_vec[idx+1] = QuantumNaturalfPEPS.get_prob(GS, occ_dict)
                end
                @test isapprox(sum(p_vec), 1; atol=1e-12)
                @test QuantumNaturalfPEPS.getParity(GS) == 1
            end
        end

        @testset "Prob amplitude" begin
            # Also test decompositions for spectrum with zero modes e.g. (1.0, 1.0, 0.0)
            param_set = [(1.0, 2.0, 3.0), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.7109298471140131, 0.7035138780787269, 0.12769593636363138)]
            # param_set = [(1.0, 2.0, 3.0), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0)]

            @testset "Even parity GS" begin 
                for (t, Δ, μ) in param_set
                    # create tight binding Hamiltonian and corresponding Gaussian state
                    L = 2
                    N = L*L
                    GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t, Δ, μ], parity_sector=0, target_state=0)
                    @test QuantumNaturalfPEPS.getParity(GS) == 0

                    for idx in 0:(2^N - 1)
                        occ_string = digits(idx, base=2, pad=N)

                        S_j_square = QuantumNaturalfPEPS.get_prob(GS, occ_string)
                        S_j = QuantumNaturalfPEPS.get_amplitude(GS, occ_string)

                        if !isapprox(S_j_square, abs2(S_j), atol=1e-12)
                            @show occ_string
                        end

                        @test isapprox(S_j_square, abs2(S_j), atol=1e-12)
                    end
                end
            end
            @testset "Odd parity GS" begin 
                for (t, Δ, μ) in param_set
                    # create tight binding Hamiltonian and corresponding Gaussian state
                    L = 2
                    N = L*L
                    GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t, Δ, μ], parity_sector=1, target_state=0)
                    @test QuantumNaturalfPEPS.getParity(GS) == 1

                    for idx in 0:(2^N - 1)
                        occ_string = digits(idx, base=2, pad=N)

                        S_j_square = QuantumNaturalfPEPS.get_prob(GS, occ_string)
                        S_j = QuantumNaturalfPEPS.get_amplitude(GS, occ_string)

                        if !isapprox(S_j_square, abs2(S_j), atol=1e-12)
                            @show occ_string
                        end

                        @test isapprox(S_j_square, abs2(S_j), atol=1e-12)
                    end
                end
            end
        end

        @testset "Marginal probabilities at zero modes (sampling)" begin
            # The joint sampler draws site-by-site from the Gaussian marginal `get_prob(GS, occ_dict)`, so
            # its robustness rests on that marginal being (i) normalized and (ii) consistent with summing
            # the full distribution over the unmeasured sites. We check both at parameter points with zero
            # modes / degenerate spectra (t=Δ, μ=0) AND at a particle-number-conserving Slater point (Δ=0,
            # all Bloch-Messiah blocks fully occupied/empty). Where `get_amplitude` is itself normalized
            # (Δ≠0) we additionally cross-check it as an independent ground truth.
            param_set = [(1.0, 1.0, 0.0), (1.0, 1.0, 1.0), (1.0, 0.0, 0.5), (2.0, 2.0, 0.0)]
            N = 4
            for ps in (0, 1), (t, Δ, μ) in param_set
                GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t, Δ, μ], parity_sector=ps, target_state=0)
                # (i) the full Gaussian distribution normalizes to 1
                p_full(occ) = QuantumNaturalfPEPS.get_prob(GS, occ)
                @test isapprox(sum(p_full(digits(idx, base=2, pad=N)) for idx in 0:(2^N - 1)), 1.0; atol=1e-12)
                for k in 1:(N - 1), pidx in 0:(2^k - 1)
                    prefix = digits(pidx, base=2, pad=k)
                    # (ii) the marginal of the first k sites equals summing the full distribution over the rest
                    summed = sum(p_full(vcat(prefix, digits(s, base=2, pad=N - k))) for s in 0:(2^(N - k) - 1))
                    marginal = QuantumNaturalfPEPS.get_prob(GS, Dict(i => prefix[i] for i in 1:k))
                    @test isapprox(marginal, summed; atol=1e-12)
                end
                # independent ground truth where the amplitude is normalized (no fully occupied/empty blocks)
                if Δ != 0
                    for idx in 0:(2^N - 1)
                        occ = digits(idx, base=2, pad=N)
                        @test isapprox(p_full(occ), abs2(QuantumNaturalfPEPS.get_amplitude(GS, occ)); atol=1e-12)
                    end
                end
            end
        end
    end

    @testset "Gaussian states (complex MF parameters)" begin

        function build_H_BdG_mat(η, N)
            t_real = η[1]
            t_imag = η[2]
            Δ_real = η[3]
            Δ_imag = η[4]
            μ = η[5]

            t = t_real + 1im * t_imag
            Δ = Δ_real + 1im * Δ_imag

            T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-conj(t), N-1))
            D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))

            H = [T D; D' -transpose(T)]
            return Hermitian(H)
        end

        @testset "Bogoliubov transformation" begin
            N = 4
            η_vec = [[1.0, 0.3, 2.0, 0.2, 3.0], [1.0, 0.1, 1.0, 0.1, 0.0]]

            for η in η_vec
                H_BdG = build_H_BdG_mat(η, N)

                E, M = QuantumNaturalfPEPS.bogoliubov(H_BdG)

                @test maximum(abs, M' * M - I) < 1e-12
                @test maximum(abs, (M' * H_BdG * M)[1:N, 1:N] - Diagonal(E)[1:N, 1:N]) < 1e-12
            end
        end

        @testset "Covariance matrix construction" begin
            N = 3

            # simple Tight-binding Hamiltonian as test
            t = 1.0
            Δ = 0.0
            μ = 0.0

            H_BdG = build_H_BdG_mat([t, 0.1, Δ, 0.2, μ], N)

            @testset "Even parity GS" begin 
                Γ, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, 0; target_state=0)

                @test size(Γ) == (2N, 2N)
                @test maximum(abs, Γ * Γ' - I / 4) < 1e-12
                @test QuantumNaturalfPEPS.getParity(Γ) == 0
            end
            @testset "Odd parity GS" begin 
                Γ, _ = QuantumNaturalfPEPS.get_Γ_from_H_BdG(H_BdG, 1; target_state=0)

                @test size(Γ) == (2N, 2N)
                @test maximum(abs, Γ * Γ' - I / 4) < 1e-12
                @test QuantumNaturalfPEPS.getParity(Γ) == 1
            end
        end

        @testset "Covariance matrix sampling" begin
            @testset "Even parity GS" begin 
                # create tight binding Hamiltonian and corresponding Gaussian state
                L = 2
                N = L*L
                # simple Tight-binding Hamiltonian as test
                t1 = 1.0
                Δ1 = 2.0
                μ = 0.0
                GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t1, 0.3, Δ1, 0.4, μ], parity_sector=0, target_state=0)

                p_1 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 0))
                p_2 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 1))

                @test isapprox(p_1 + p_2, 1; atol=1e-12)

                p_vec = zeros(Float64, 2^N)
                for idx in 0:(2^N - 1)
                    occ_dict = Dict(j => ((idx >> (j-1)) & 1) for j in 1:N)
                    p_vec[idx+1] = QuantumNaturalfPEPS.get_prob(GS, occ_dict)
                end
                @test isapprox(sum(p_vec), 1; atol=1e-12)
                @test QuantumNaturalfPEPS.getParity(GS) == 0
            end

            @testset "Odd parity GS" begin 
                # create tight binding Hamiltonian and corresponding Gaussian state
                L = 2
                N = L*L
                # simple Tight-binding Hamiltonian as test
                t1 = 1.0
                Δ1 = 2.0
                μ = 0.0
                GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t1, 0.7, Δ1, 0.6, μ], parity_sector=1, target_state=0)

                p_1 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 0))
                p_2 = QuantumNaturalfPEPS.get_prob(GS, Dict(1 => 1))

                @test isapprox(p_1 + p_2, 1; atol=1e-12)

                p_vec = zeros(Float64, 2^N)
                for idx in 0:(2^N - 1)
                    occ_dict = Dict(j => ((idx >> (j-1)) & 1) for j in 1:N)
                    p_vec[idx+1] = QuantumNaturalfPEPS.get_prob(GS, occ_dict)
                end
                @test isapprox(sum(p_vec), 1; atol=1e-12)
                @test QuantumNaturalfPEPS.getParity(GS) == 1
            end
        end

        @testset "Prob amplitude" begin
            # Also test decompositions for spectrum with zero modes e.g. (1.0, 1.0, 0.0)
            param_set = [(1.0, 2.0, 3.0), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.7109298471140131, 0.7035138780787269, 0.12769593636363138)]
            # param_set = [(1.0, 2.0, 3.0), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0)]

            @testset "Even parity GS" begin 
                for (t, Δ, μ) in param_set
                    # create tight binding Hamiltonian and corresponding Gaussian state
                    L = 2
                    N = L*L
                    GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t, rand(), Δ, rand(), μ], parity_sector=0, target_state=0)
                    @test QuantumNaturalfPEPS.getParity(GS) == 0

                    for idx in 0:(2^N - 1)
                        occ_string = digits(idx, base=2, pad=N)

                        S_j_square = QuantumNaturalfPEPS.get_prob(GS, occ_string)
                        S_j = QuantumNaturalfPEPS.get_amplitude(GS, occ_string)

                        if !isapprox(S_j_square, abs2(S_j), atol=1e-12)
                            @show occ_string
                        end

                        @test isapprox(S_j_square, abs2(S_j), atol=1e-12)
                    end
                end
            end
            @testset "Odd parity GS" begin 
                for (t, Δ, μ) in param_set
                    # create tight binding Hamiltonian and corresponding Gaussian state
                    L = 2
                    N = L*L
                    GS = QuantumNaturalfPEPS.GaussianState(build_H_BdG_mat, N; η=[t, rand(), Δ, rand(), μ], parity_sector=1, target_state=0)
                    @test QuantumNaturalfPEPS.getParity(GS) == 1

                    for idx in 0:(2^N - 1)
                        occ_string = digits(idx, base=2, pad=N)

                        S_j_square = QuantumNaturalfPEPS.get_prob(GS, occ_string)
                        S_j = QuantumNaturalfPEPS.get_amplitude(GS, occ_string)

                        if !isapprox(S_j_square, abs2(S_j), atol=1e-12)
                            @show occ_string
                        end

                        @test isapprox(S_j_square, abs2(S_j), atol=1e-12)
                    end
                end
            end
        end
    end

    @testset "Bloch-Messiah decomposition robustness" begin
        # When the pairing matrix P carries no useful information within a degenerate
        # subspace of Q (‖P_sub‖_∞ < 1e-10, i.e. an empty / fully occupied Slater block),
        # the gauge is underdetermined. The decomposition must fall back to a stable
        # default gauge (S_sub = I) instead of failing. We scan distinct phase-diagram
        # points on a deterministic meshgrid of the mean-field parameters
        # (μ, t, Δ ∈ [-2, 2]) for both 1D and 2D systems.

        # Build a general 1D nearest-neighbour BdG Hamiltonian from the combined mean-field
        # vector η = [μ_1..μ_L, t_1..t_{L-1}, Δ_1..Δ_{L-1}] on an open chain of L sites.
        function build_H_BdG_1D(η::AbstractVector{<:Number}, L::Int)
            @assert length(η) == 3L - 2 "η must have length 3L-2 = $(3L-2) for a 1D chain of L=$L sites"
            μs = η[1:L]
            ts = η[L+1 : 2L-1]
            Δs = η[2L : 3L-2]
            T = diagm(0 => -μs, 1 => -ts, -1 => -conj.(ts))
            D = diagm(1 => Δs, -1 => -Δs)
            H = [T D; D' -transpose(T)]
            return Hermitian(Matrix(H))
        end

        # Build the combined mean-field vectors (scalar μ, t, Δ on every site / bond)
        combined_η_1D(μ, t, Δ, L) = vcat(fill(float(μ), L), fill(float(t), L - 1), fill(float(Δ), L - 1))
        function combined_η_2D(μ, t, Δ, Lx, Ly)
            N = Lx * Ly
            nhx = QuantumNaturalfPEPS.get_max_num_hopping_x_NN(Lx, Ly)
            nhy = QuantumNaturalfPEPS.get_max_num_hopping_y_NN(Lx, Ly)
            return vcat(fill(float(μ), N), fill(float(t), nhx), fill(float(t), nhy),
                        fill(float(Δ), nhx), fill(float(Δ), nhy))
        end

        # Diagonalize H with the Bogoliubov transformation and feed the resulting M straight
        # into the Bloch-Messiah decomposition, then verify M is faithfully reconstructed
        # (the decomposition additionally asserts unitarity of its factors internally).
        function check_bloch_messiah(H_BdG)
            _, M = QuantumNaturalfPEPS.bogoliubov(H_BdG)
            Dmat, UVmat, Cmat = QuantumNaturalfPEPS.bloch_messiah_decomposition(M)
            return isapprox(M, Dmat * UVmat * Cmat; atol=1e-8)
        end

        # Sweep the (μ, t, Δ) meshgrid and report the number of failing points together
        # with the first failing point for diagnostics.
        function sweep_grid(build_H, μ_vals, t_vals, Δ_vals)
            n_fail = 0
            first_fail = nothing
            for μ in μ_vals, t in t_vals, Δ in Δ_vals
                ok = true
                try
                    ok = check_bloch_messiah(build_H(μ, t, Δ))
                catch err
                    ok = false
                end
                if !ok
                    n_fail += 1
                    first_fail === nothing && (first_fail = (μ = μ, t = t, Δ = Δ))
                end
            end
            return n_fail, first_fail
        end

        #= 
            TODO: Is the grid fine enough?
        =#
        μ_vals = range(-2.0, 2.0; length=9) # Coarse μ grid
        t_vals = range(-2.0, 2.0; length=100)
        Δ_vals = range(-2.0, 2.0; length=100)

        @testset "1D systems ($(length(μ_vals)) × $(length(t_vals)) × $(length(Δ_vals)) meshgrid)" begin
            L = 6
            n_fail, first_fail = sweep_grid((μ, t, Δ) -> build_H_BdG_1D(combined_η_1D(μ, t, Δ, L), L), μ_vals, t_vals, Δ_vals)
            if n_fail > 0
                @show first_fail
            end
            @test n_fail == 0
        end

        @testset "2D systems ($(length(μ_vals)) × $(length(t_vals)) × $(length(Δ_vals)) meshgrid)" begin
            Lx, Ly = 3, 2
            n_fail, first_fail = sweep_grid((μ, t, Δ) -> QuantumNaturalfPEPS.build_general_H_BdG_2D_NN(combined_η_2D(μ, t, Δ, Lx, Ly), Lx, Ly), μ_vals, t_vals, Δ_vals)
            if n_fail > 0
                @show first_fail
            end
            @test n_fail == 0
        end

        #= NOTE: Whenever we encouter problematic points, we can add them here to cover these errors properly =#
        @testset "manual edge cases (empty / fully occupied Slater blocks)" begin
            L = 6
            # Δ = 0 gives a pure hopping model: no pairing, so all degenerate Q blocks are
            # empty / fully occupied and exercise the S_sub = I fallback branch.
            @test check_bloch_messiah(build_H_BdG_1D(combined_η_1D(0.5, 1.0, 0.0, L), L))

            # Uniform chain at half filling with a zero mode (t = Δ = 1, μ = 0).
            @test check_bloch_messiah(build_H_BdG_1D(combined_η_1D(0.0, 1.0, 1.0, L), L))

            # 2D square lattice (t =- 1, μ = 0, Δ = 0).
            Lx, Ly = 4, 4
            N = Lx * Ly
            n_max_MF_params = QuantumNaturalfPEPS.get_max_num_MF_params_NN(Lx, Ly)
            η = zeros(Float64, n_max_MF_params)
            nx = QuantumNaturalfPEPS.get_max_num_hopping_x_NN(Lx, Ly)
            ny = QuantumNaturalfPEPS.get_max_num_hopping_y_NN(Lx, Ly)
            # hopping
            hx_range = N+1 : N+nx
            hy_range = N+nx+1 : N+nx+ny
            t_mf = 1.0 # small mean-field hopping
            η[hx_range] .= -t_mf
            η[hy_range] .= -t_mf
            @test check_bloch_messiah(QuantumNaturalfPEPS.build_general_H_BdG_2D_NN(η, Lx, Ly))
        end

        @testset "truncation of null Vbar columns at the noise floor" begin
            # Regression: for a Slater determinant (no pairing, e.g. a π-flux hopping state)
            # half the columns of Vbar vanish and their numerical noise floor sits at ~1e-10 —
            # exactly where an *absolute* 1e-10 cutoff stops recognising them as zero. A null
            # column then survives, Q_mat comes out one dimension too large, and pfaffian()
            # returns 0 for *every* configuration: logψ = -Inf everywhere, so the importance
            # weights come out NaN and the optimisation dies with
            # "ArgumentError: weights cannot contain Inf or NaN values".
            # truncated_bloch_messiah only slices blocks, so synthetic input suffices here:
            # n_pair paired modes (v_p ~ 0.5) followed by n_null columns of pure noise.
            function synthetic_bloch_messiah(n_pair, n_null, noise)
                n = n_pair + n_null
                Vbar = zeros(ComplexF64, n, n)
                for p in 1:2:n_pair
                    v = 0.3 + 0.05p # deterministic stand-in for a Bloch-Messiah singular value
                    Vbar[p, p+1] = im * v
                    Vbar[p+1, p] = -im * v
                end
                for c in n_pair+1:n, r in 1:n
                    Vbar[r, c] = noise * (1 + 0.1r) # deterministic stand-in for eigensolver noise
                end
                Ubar = Matrix{ComplexF64}(I, n, n)
                D = Matrix{ComplexF64}(I, n, n)
                C = Matrix{ComplexF64}(I, n, n)
                return ([D zeros(size(D)); zeros(size(D)) conj.(D)],
                        [Ubar Vbar; Vbar Ubar],
                        [C zeros(size(C)); zeros(size(C)) conj.(C)])
            end

            # The null columns must be truncated at every noise level, not just far below 1e-10.
            n_pair = 8
            n_null = 8
            for noise in (1e-16, 1e-13, 1e-11, 1e-10, 5e-10)
                Dmat, UVmat, Cmat = synthetic_bloch_messiah(n_pair, n_null, noise)
                _, UVmat_prime, _ = QuantumNaturalfPEPS.truncated_bloch_messiah(Dmat, UVmat, Cmat)
                @test size(UVmat_prime, 1) ÷ 2 == n_pair # the null columns are truncated away
            end

            # A Vbar that is nothing but noise carries no paired modes at all and must still be
            # truncated away completely.
            Dmat, UVmat, Cmat = synthetic_bloch_messiah(0, n_null, 1e-13)
            _, UVmat_prime, _ = QuantumNaturalfPEPS.truncated_bloch_messiah(Dmat, UVmat, Cmat)
            @test size(UVmat_prime, 1) ÷ 2 == 0 # no paired modes in this test
        end
    end

    @testset "truncate null modes of a physical pi-flux Slater state" begin
        Lx = Ly = 4
        N = Lx * Ly

        # pi-flux hopping matrix on an Lx x Ly open lattice, site (i, j) -> i + (j-1) * Lx
        function build_T_pi_flux(t, Lx, Ly)
            N = Lx * Ly
            hopping_x = [(a % Lx == 0) ? 0.0 : -t for a in 1:N-1]   # every Lx-th link crosses the boundary
            hopping_y = [-t * (-1)^mod1(a, Lx) for a in 1:N-Lx]     # staggered sign -> pi flux per plaquette

            T = diagm(1 => hopping_x, -1 => conj.(hopping_x), Lx => hopping_y, -Lx => conj.(hopping_y))
            return T
        end

        T = build_T_pi_flux(1.0, Lx, Ly)

        # This is the BdG representation of H = sum_ab T_ab c†_a c_b.
        pairing = zeros(ComplexF64, N, N)
        H_BdG = Hermitian([T pairing; pairing -transpose(T)])

        @test T ≈ T'
        @test iszero(H_BdG[1:N, N+1:2N])

        _, M = QuantumNaturalfPEPS.bogoliubov(H_BdG) # M diagonalizes H_BdG 
        Dmat, UVmat, Cmat =
            QuantumNaturalfPEPS.bloch_messiah_decomposition(M)
        _, _, Vbar, _ =
            QuantumNaturalfPEPS.get_mats_from_bloch_messiah(Dmat, UVmat, Cmat)

        # At half filling Vbar has rank N/2: eight active occupied modes followed
        # by eight inactive modes. The truncation must remove the inactive half.
        @test rank(Vbar) == N ÷ 2
        @test all(maximum.(abs, eachcol(Vbar)[1:N÷2]) .> 1e-2) # the active half is well above the noise floor
        @test all(maximum.(abs, eachcol(Vbar)[N÷2+1:end]) .≈ 0.0) # the inactive half is zero as we dont have pairing

        Dmat_trunc, UVmat_trunc, Cmat_trunc =
            QuantumNaturalfPEPS.truncated_bloch_messiah(Dmat, UVmat, Cmat)

        @test size(Dmat_trunc) == (2N, N)
        @test size(Cmat_trunc) == (N, 2N)
        @test rank(UVmat_trunc[1:(N ÷ 2), 1:(N ÷ 2)]) == 0 # the truncated Vbar is empty

        Vbar_trunc = UVmat_trunc[(N ÷ 2 + 1):end, 1:(N ÷ 2)]
        @test Vbar_trunc' * Vbar_trunc ≈ I
    end

    @testset "H_BdG derivatives" begin
        # NN hopping chain with one parameter per bond: H = [T 0; 0 -Tᵀ] with
        # T[i, i+1] = -η[i], T[i+1, i] = -conj(η[i]). Each Jacobian column is then
        # known exactly — a handful of ±1 entries on bond `a` and zeros everywhere else.
        N = 4
        function hopping_H_BdG(η, N)
            Z = zeros(eltype(η), N, N)
            T = diagm(1 => -collect(η), -1 => -conj.(collect(η)))
            return Hermitian([T Z; Z -transpose(T)])
        end

        @testset "real MF parameters" begin
            η = [0.7, -1.3, 0.2]
            dHs = QuantumNaturalfPEPS.build_H_BdG_derivatives(hopping_H_BdG, η, N)

            @test length(dHs) == length(η)
            for a in eachindex(η)
                expected = zeros(Float64, 2N, 2N)
                expected[a, a+1] = expected[a+1, a] = -1.0
                expected[N+a, N+a+1] = expected[N+a+1, N+a] = 1.0
                @test dHs[a] ≈ expected
            end
        end

        @testset "complex MF parameters" begin
            # Wirtinger ∂/∂ηₐ: the conjugated entries are antiholomorphic (f(z) = i+iv -> conj(f) = i-iv) and vanish.
            # so only T[a, a+1] and (-Tᵀ)[N+a+1, N+a] survive.
            η = ComplexF64[0.7 + 0.4im, -1.3 - 0.9im, 0.2im]
            dHs = QuantumNaturalfPEPS.build_H_BdG_derivatives(hopping_H_BdG, η, N)

            @test length(dHs) == length(η)
            for a in eachindex(η)
                expected = zeros(ComplexF64, 2N, 2N)
                expected[a, a+1] = -1.0
                expected[N+a+1, N+a] = 1.0
                @test dHs[a] ≈ expected
            end
        end
    end

    @testset "Random Gaussian states against the many-body Hamiltonian" begin
        QNF = QuantumNaturalfPEPS
        η = [1.0, 0.4]
        cases = [(; N, complex_entries, parity) for N in (5, 6) for complex_entries in (false, true) for parity in (0, 1)]

        # Amplitudes with their phases, probabilities and the sampler, against the lowest state of the parity sector.
        # Tolerance: rounding (largest deviation 5e-15).
        @testset "State against the Fock space (N=$(case.N), $(case.complex_entries ? "complex" : "real"), parity $(case.parity))" for case in cases
            (; N, complex_entries, parity) = case
            H_BdG_func = get_random_BdG_function(N; complex_entries)
            GS = QNF.GaussianState(H_BdG_func, N; η, parity_sector=parity)
            configurations = [digits(i, base=2, pad=N) for i in 0:2^N-1]
            sector = findall(c -> sum(c) % 2 == parity, configurations)
            exact = zeros(ComplexF64, 2^N)
            exact[sector] = eigen(Hermitian(get_many_body_hamiltonian(H_BdG_func(η, N))[sector, sector])).vectors[:, 1]

            amplitudes = [QNF.get_amplitude(GS, c) for c in configurations]
            phase = dot(exact, amplitudes) # the phase of the state is free
            @test isapprox(abs(phase), 1; atol=1e-12)
            @test maximum(abs, amplitudes .- phase .* exact) < 1e-12
            probabilities = [QNF.get_prob(GS, c) for c in configurations]
            @test maximum(abs, probabilities .- abs2.(exact)) < 1e-12

            # the amplitudes relative to a sample, as the local energy uses them
            for k in sortperm(abs.(exact); rev=true)[1:4]
                cache = QNF.trial_amplitude_cache(GS, reshape(configurations[k], N, 1))
                @test cache.reference == configurations[k]
                deviation = maximum(abs, [QNF.get_amplitude(cache, c) for c in configurations] .- phase .* exact)
                @test deviation < 1e-12
            end

            # the sampler: the product of the conditional probabilities is the probability of the configuration
            for order in (collect(1:N), shuffle(1:N))
                deviation = maximum(sector) do k
                    cache = QNF.GaussianSchurSamplingCache(GS; order)
                    q = 1.0
                    for n in configurations[k][order]
                        p = QNF.gaussian_conditional_probabilities(cache)
                        q *= p[n+1]
                        QNF.condition_gaussian!(cache, n)
                    end
                    abs(q - abs2(exact[k]))
                end
                @test deviation < 1e-12
            end
        end

        # After write! the state is the state that is built with the new parameters, bit for bit.
        @testset "Write! gives the state of the new parameters (N=$(case.N), $(case.complex_entries ? "complex" : "real"), parity $(case.parity))" for case in cases
            (; N, complex_entries, parity) = case
            H_BdG_func = get_random_BdG_function(N; complex_entries)
            GS = QNF.GaussianState(H_BdG_func, N; η, parity_sector=parity)
            new_η = [0.2, -0.9]
            QNF.write!(GS, new_η)
            fresh = QNF.GaussianState(H_BdG_func, N; η=new_η, parity_sector=parity)
            configurations = [digits(i, base=2, pad=N) for i in 0:2^N-1 if count_ones(i) % 2 == parity]
            log_gradient(state, c) = QNF.get_Ok(state, reshape(c, N, 1), zeros(ComplexF64, 2))
            @test GS.Γ == fresh.Γ && GS.occ_ref == fresh.occ_ref && GS.η == new_η
            @test [QNF.get_amplitude(GS, c) for c in configurations] == [QNF.get_amplitude(fresh, c) for c in configurations]
            @test [log_gradient(GS, c) for c in configurations] == [log_gradient(fresh, c) for c in configurations]
        end

        # The log-derivatives against first-order perturbation theory in the Fock space: d|ψ⟩ = -Σ_n |n⟩ ⟨n|dH|ψ⟩ / (E_n - E_0)
        # over the other states of the sector. The imaginary part is the change of the phase. A complex parameter has two
        # derivatives: with respect to its real and to its imaginary part.
        # Tolerance: rounding (largest deviation 4e-13; the log-derivatives divide by the amplitudes).
        nn_function(η, _) = QNF.build_general_H_BdG_2D_NN_fixed_Sz(η, 2, 1, 2) # two sites with two flavours, conserves Sz
        @testset "Log-derivatives against the Fock space ($name, parity $parity)" for (name, N, H_BdG_func, η, n_flavours) in (
                ("real", 5, get_random_BdG_function(5; complex_entries=false), [1.0, 0.4], 1),
                ("real parameters of a complex Hamiltonian", 5, get_random_BdG_function(5; complex_entries=true), [1.0, 0.4], 1),
                ("complex parameters", 5, get_random_BdG_function(5; complex_entries=true), [1.0 + 0.3im, 0.4 - 0.7im], 1),
                ("two flavours, real", 4, nn_function, [0.3, -0.5, 0.2, 0.7, -1.0, -0.8, 0.6, 0.9], 2),
                ("two flavours, complex", 4, nn_function, [0.3, -0.5, 0.2, 0.7, -1.0 + 0.4im, -0.8im, 0.6 - 0.3im, 0.9 + 0.5im], 2)), parity in (0, 1)
            GS = QNF.GaussianState(H_BdG_func, N; η, parity_sector=parity, n_flavours)
            sector = [c for c in (digits(i, base=2, pad=N) for i in 0:2^N-1) if sum(c) % 2 == parity]
            many_body(parameters) = Matrix(get_many_body_hamiltonian(H_BdG_func(parameters, N)))[[sum(c .* 2 .^ (0:N-1)) + 1 for c in sector], [sum(c .* 2 .^ (0:N-1)) + 1 for c in sector]]
            energies, states = eigen(Hermitian(many_body(η)))
            ψ, others = states[:, 1], states[:, 2:end]
            directions = eltype(η) <: Real ? (1.0,) : (1.0 + 0im, 1.0im)
            exact = reduce(hcat, [-(others * ((others' * (many_body(direction .* (eachindex(η) .== i)) * ψ)) ./ (energies[2:end] .- energies[1]))) ./ ψ for direction in directions for i in eachindex(η)])
            @test QNF.nr_log_derivatives(GS) == size(exact, 2)
            gradients = reduce(vcat, [transpose(QNF.get_Ok(GS, reshape(c, N, 1), zeros(ComplexF64, size(exact, 2)))) for c in sector])
            # the log-derivative divides by the amplitude: only configurations with at least 0.1 % of the largest weight
            tested = findall(abs2.(ψ) .> 1e-3 * maximum(abs2, ψ))
            @test maximum(abs, gradients[tested, :] .- exact[tested, :]) < 1e-11
            # a real vector takes real log-derivatives only
            S = reshape(sector[argmax(abs2.(ψ))], N, 1)
            if maximum(abs, imag(exact)) < 1e-12
                @test QNF.get_Ok(GS, S, zeros(length(η))) ≈ real(QNF.log_gradient(GS, S))
            else
                @test_throws ArgumentError QNF.get_Ok(GS, S, zeros(size(exact, 2)))
            end
        end

        # The superposition keeps the phase of every state when its parameters change. So the log-derivatives are those of
        # log(amplitude) as it is, with its phase. Central differences with the step 1e-5: their error is of the order 1e-10
        # times the third derivative (measured on a 2x2 lattice: 6e-10 of the norm of the log-derivatives).
        @testset "Log-derivatives of a superposition ($(eltype(θ)), parity $parity)" for θ in ([1.0, 0.4, 0.2, -0.9], [1.0 + 0.3im, 0.4 - 0.7im, 0.2im, -0.9]), parity in (0, 1)
            N, n = 5, length(θ)
            H_BdG_func = get_random_BdG_function(N; complex_entries=eltype(θ) <: Complex)
            superposition = QNF.GaussianSuperposition([QNF.GaussianState(H_BdG_func, N; η, parity_sector=parity) for η in (θ[1:2], θ[3:4])], [1.0, eltype(θ) <: Real ? -0.6 : 0.3 - 0.6im])
            configurations = [c for c in (digits(i, base=2, pad=N) for i in 0:2^N-1) if sum(c) % 2 == parity]
            weights = [abs2(QNF.get_amplitude(superposition, c)) for c in configurations]
            tested = configurations[weights .> 1e-2 * maximum(weights)]
            amplitudes_at(new_θ) = (state = deepcopy(superposition); QNF.write!(state, new_θ); [QNF.get_amplitude(state, c) for c in tested])
            @test QNF.nr_log_derivatives(superposition) == (eltype(θ) <: Real ? n : 2n)
            gradients = reduce(vcat, [transpose(QNF.log_gradient(superposition, c)) for c in tested])
            for (k, direction) in enumerate(eltype(θ) <: Real ? (1.0,) : (1.0, 1.0im)), i in 1:n
                step = 1e-5 * direction .* (1:n .== i)
                difference = log.(amplitudes_at(θ .+ step) ./ amplitudes_at(θ .- step)) ./ 2e-5
                @test isapprox(gradients[:, (k-1)*n+i], difference; atol=1e-7 * max(1, norm(difference)))
            end
        end

        # Levels that are small but not zero. The hopping on a 2x2 lattice has two zero modes, the disorder splits them. The
        # log-derivatives are of the order 1 / disorder. Tolerance: rounding / disorder, with a margin of 1e4. A pair
        # energy below 1e-7 (here 2e-7, the largest level is 2) is left out on purpose: these log-derivatives stay small.
        @testset "Small levels ($(T), disorder $disorder, parity $parity)" for T in (Float64, ComplexF64), disorder in (1e-3, 1e-5, 1e-7, 1e-9), parity in (0, 1)
            N, n = 4, 12
            H_BdG_func(η, _) = QNF.build_general_H_BdG_2D_NN(η, 2, 2)
            noise = randn(T, n)
            noise[1:4] = real(noise[1:4])
            η = T[zeros(4); -ones(4); zeros(4)] .+ disorder .* noise
            GS = QNF.GaussianState(H_BdG_func, N; η, parity_sector=parity)
            sector = [k for k in 1:2^N if count_ones(k - 1) % 2 == parity]
            many_body(p) = Matrix(get_many_body_hamiltonian(H_BdG_func(p, N)))[sector, sector]
            energies, states = eigen(Hermitian(many_body(η)))
            amplitudes = [QNF.get_amplitude(GS, digits(k - 1, base=2, pad=N)) for k in sector]
            @test isapprox(abs(dot(states[:, 1], amplitudes)), 1; atol=1e-12 / disorder)
            k = argmax(abs.(amplitudes))
            others = states[:, 2:end]
            derivatives = [-(others * ((others' * (many_body(T.(1:n .== i)) * states[:, 1])) ./ (energies[2:end] .- energies[1])))[k] / states[k, 1] for i in 1:n]
            S = reshape(digits(sector[k] - 1, base=2, pad=N), 2, 2)
            gradient = QNF.log_gradient(GS, S)[1:n]
            pair_energy = energies[2] - energies[1]
            pair_energy > 5e-7 && @test norm(gradient - derivatives) < 1e-12 / disorder * max(1, norm(derivatives))
            pair_energy < 1e-7 && @test norm(gradient) < 1e3
        end

        # The start of an optimization with hopping 1 and all other parameters of the size 1e-8. The lowest pair energies are
        # about 1e-7. With their part of the derivatives (size 1e6) the optimization would stand still.
        @testset "Tiny random parameters next to a uniform hopping (seed $seed)" for seed in (1, 2)
            Random.seed!(seed)
            η = 1e-8 .+ 8e-8 .* rand(QNF.get_max_num_MF_params_NN(4, 4))
            η[17:40] .= 1
            GS = QNF.GaussianState((η, _) -> QNF.build_general_H_BdG_2D_NN(η, 4, 4), 16; η)
            @test all(maximum(abs, QNF.get_Ok(GS, first(QNF.get_sample(GS)), zeros(length(η)))) < 1e3 for _ in 1:10)
        end

        @testset "An isolated pair of modes with the small level $δ" for δ in (1e-3, 1e-4, 7e-5, 3e-6, 2e-7, 5e-8)
            # H = δ (f†_1 f†_2 + h.c.) and two empty modes: the ground state is |0000⟩ - |1100⟩, the other state of this parity is
            # |0000⟩ + |1100⟩
            pair(η, _) = (T = Matrix(Diagonal([0, 0, 1.0, 1.0])); D = zeros(4, 4); D[1, 2] = η[1]; D[2, 1] = -η[1]; Hermitian([T D; D' -T]))
            GS = QNF.GaussianState(pair, 4; η=[δ])
            @test QNF.get_amplitude(GS, [1, 1, 0, 0]) / QNF.get_amplitude(GS, [0, 0, 0, 0]) ≈ -1
        end

        @testset "A configuration without amplitude has no log-derivatives" begin
            GS = QNF.GaussianState((η, _) -> Hermitian(Matrix(Diagonal([η; -η]))), 4; η=[-1.0, -1.0, 1.0, 1.0]) # |1100⟩
            @test QNF.get_Ok(GS, reshape([1, 1, 0, 0], 2, 2), ones(4)) == zeros(4)
            @test QNF.get_Ok(GS, reshape([0, 0, 1, 1], 2, 2), ones(4)) == zeros(4)
            @test QNF.get_Ok(GS, reshape([1, 0, 0, 0], 2, 2), ones(4)) == zeros(4)
        end

        # Two halves without a term between them: each half has a fixed parity, all other configurations have the amplitude zero.
        # It is zero only up to rounding, so many random states are needed to meet the largest rounding errors.
        @testset "An amplitude that is zero by symmetry has no log-derivatives" begin
            N = 8
            halves(matrix) = (matrix[1:4, 5:8] .= 0; matrix[5:8, 1:4] .= 0; matrix)
            nr_nonzero = map(1:20) do _
                matrices = map(1:2) do _
                    T, D = halves(randn(N, N)), halves(randn(N, N))
                    [T D-transpose(D); zeros(N, N) -transpose(T)]
                end
                GS = QNF.GaussianState((η, _) -> (K = η[1] * matrices[1] + η[2] * matrices[2]; Hermitian(K + K')), N; η=[1.0, 0.4])
                parity = sum(GS.amplitude_cache.reference[1:4]) % 2
                forbidden = [c for c in (digits(i, base=2, pad=N) for i in 0:2^N-1) if iseven(sum(c)) && sum(c[1:4]) % 2 != parity]
                count(c -> !iszero(QNF.log_gradient(GS, c)), forbidden)
            end
            @test sum(nr_nonzero) == 0
        end

        @testset "A builder for real parameters only is refused for complex ones" begin
            matrices = [Matrix(get_random_BdG_function(4; complex_entries=true)(η, 4)) for η in ([1.0, 0.0], [0.0, 1.0])] # Hermitian
            only_real(η, _) = Hermitian(η[1] * matrices[1] + η[2] * matrices[2])
            general(η, _) = (K = η[1] * matrices[1] + η[2] * matrices[2]; Hermitian((K + K') / 2))
            state = QNF.GaussianState(only_real, 4; η=[1.0, 0.4])
            @test_throws "K + K'" QNF.GaussianState(only_real, 4; η=[1.0 + 0im, 0.4])
            @test QNF.GaussianState(general, 4; η=[1.0 + 0im, 0.4]).Γ ≈ state.Γ
        end

        @testset "The kind of the parameters stays" begin
            H_BdG_func = get_random_BdG_function(4; complex_entries=false)
            real_state, complex_state = (QNF.GaussianState(H_BdG_func, 4; η=T[1.0, 0.4]) for T in (Float64, ComplexF64))
            QNF.write!(real_state, [0.2 + 0im, -0.9]) # as the optimizer hands them in next to a complex PEPS
            @test real_state.η == [0.2, -0.9] && eltype(real_state.η) == Float64
            Γ = copy(real_state.Γ)
            @test_throws "η=complex(η)" QNF.write!(real_state, [0.3 + 0.1im, -0.9])
            @test real_state.Γ == Γ # an error leaves the state as it was
            QNF.write!(complex_state, [0.2, -0.9])
            @test eltype(complex_state.η) == ComplexF64 && QNF.nr_log_derivatives(complex_state) == 4
        end
    end

    # The drivers with real and complex parameters: rows and local energies of the samples, and with them the exact force.
    @testset "Drivers with a Gaussian state ($(eltype(η)))" for η in ([1.0, 0.6, 0.3], [1.0 + 0.4im, 0.6 - 0.5im, 0.3])
        QNF, R = QuantumNaturalfPEPS, ExactReference
        n, nr_derivatives = length(η), eltype(η) <: Real ? 3 : 6
        function chain(η, N) # hopping, pairing and chemical potential
            t, Δ, μ = η
            T = diagm(0 => fill(-μ, N), 1 => fill(-t, N-1), -1 => fill(-conj(t), N-1))
            D = diagm(1 => fill(Δ, N-1), -1 => fill(-Δ, N-1))
            return Hermitian([T D; D' -transpose(T)])
        end
        # 2 Re ⟨O† (E_loc - E)⟩ over all configurations against the derivative of the energy. `state_at` builds the state from
        # its parameters, `rows` and `local_energies` belong to `configurations`. Central differences with the step 1e-5.
        function check_force(amplitudes_at, rows, local_energies_at)
            weights(p) = (w = abs2.(amplitudes_at(p)); w ./ sum(w))
            energy(p) = real(sum(weights(p) .* local_energies_at(p)))
            p = weights(η)
            force = 2 .* real.(rows' * (p .* (local_energies_at(η) .- energy(η))))
            steps = [1e-5 * direction .* (1:n .== i) for direction in (eltype(η) <: Real ? (1.0,) : (1.0, 1.0im)) for i in 1:n]
            @test isapprox(force, [(energy(η .+ step) - energy(η .- step)) / 2e-5 for step in steps]; atol=1e-7)
        end

        @testset "alone (threaded=$threaded)" for threaded in (false, true)
            N = 4
            H_exact = get_random_BdG_function(N; complex_entries=true)([1.0, 0.5], N) # complex, also with real parameters
            configurations = [c for c in (digits(i, base=2, pad=N) for i in 0:2^N-1) if iseven(sum(c))]
            state_at(p) = QNF.GaussianState(chain, N; η=p)
            H_many_body = get_many_body_hamiltonian(H_exact) + real(tr(H_exact[1:N, 1:N])) / 2 * I
            indices = [sum(c .* 2 .^ (0:N-1)) + 1 for c in configurations]
            amplitudes_at(p) = (state = state_at(p); [QNF.get_amplitude(state, c) for c in configurations])
            local_energies_at(p) = (ψ = amplitudes_at(p); (H_many_body[indices, indices] * ψ) ./ ψ)
            rows = reduce(vcat, [transpose(QNF.get_Ok(state_at(η), reshape(c, N, 1), zeros(ComplexF64, nr_derivatives))) for c in configurations])
            check_force(amplitudes_at, rows, local_energies_at)

            batch = QNF.generate_Oks_and_Eks(H_exact, chain, N; threaded)(η, 100)
            drawn = [findfirst(==(vec(S)), configurations) for S in batch[:samples]]
            @test get(batch, :nr_nonholomorphic, 0) == nr_derivatives - n
            @test batch[:Oks] ≈ rows[drawn, :]
            @test batch[:Eks] ≈ local_energies_at(η)[drawn]
            @test maximum(abs, imag(batch[:Eks])) > 0.1 # the imaginary part belongs to the force
        end

        @testset "next to a complex PEPS" begin
            peps = R.get_peps(; type=ComplexF64)
            ham_op = QNF.TensorOperatorSum(QNF.hamiltonain_J1J2(1.0, 0.5, R.Lx, R.Ly), QNF.siteinds(peps))
            configurations = [S for S in R.configurations if iseven(sum(S))]
            peps_amplitudes = Dict(S => R.get_exact_amplitude(peps, S) for S in R.configurations)
            state_at(p) = QNF.GaussianState(chain, R.N; η=p)
            amplitude(state, S) = peps_amplitudes[S] * QNF.get_amplitude(state, collect(vec(S)))
            amplitudes_at(p) = (state = state_at(p); [amplitude(state, S) for S in configurations])
            function local_energies_at(p)
                state = state_at(p)
                return [QuantumNaturalGradient.get_Ek(S, ham_op, C -> log(complex(amplitude(state, C)))) for S in configurations]
            end
            rows = reduce(vcat, [transpose(QNF.get_Ok(state_at(η), S, zeros(ComplexF64, nr_derivatives))) for S in configurations])
            check_force(amplitudes_at, rows, local_energies_at)

            batch = QNF.generate_Oks_and_Eks(peps, ham_op; trial_state=state_at(η))([vec(peps); η], 50)
            drawn = [findfirst(==(S), configurations) for S in batch[:samples]]
            @test get(batch, :nr_nonholomorphic, 0) == nr_derivatives - n
            @test R.relative_deviation(batch[:Oks][:, end-nr_derivatives+1:end], rows[drawn, :]) < R.ROUNDING
            @test R.relative_deviation(batch[:Eks], local_energies_at(η)[drawn]) < R.ROUNDING
        end
    end

    # The sampler draws from Σₖ |cₖ|² Pₖ, so it also draws configurations on which the states cancel. They have the weight zero.
    # Bonding plus antibonding orbital of two sites: they cancel on one site, up to rounding. In the second case a state is
    # added and subtracted again, so the sum is exactly zero on one site.
    @testset "Superposition with configurations of weight zero ($name, $T)" for name in ("bonding and antibonding", "exactly zero"), T in (Float64, ComplexF64)
        QNF, R = QuantumNaturalfPEPS, ExactReference
        function two_sites(η, N) # one particle on the first two sites, the others are empty
            hopping = Matrix(Diagonal([-η[2]; η[2]; ones(N - 2)]))
            hopping[1, 2] = hopping[2, 1] = η[1]
            return Hermitian([hopping zeros(N, N); zeros(N, N) -hopping])
        end
        parameters, coefficients = name == "exactly zero" ? ([[-0.5, 0.0], [-0.5, 0.0], [0.0, 0.5]], [1, -1, 1]) : ([[-0.5, 0.0], [0.5, 0.0]], [1, 1])
        superposition = QNF.GaussianSuperposition([QNF.GaussianState(two_sites, R.N; η, parity_sector=1) for η in parameters], coefficients)
        peps = R.get_peps(; type=T)
        ham_op = QNF.TensorOperatorSum(QNF.hamiltonain_J1J2(1.0, 0.5, R.Lx, R.Ly), QNF.siteinds(peps))
        Θ = [vec(peps); QNF.Parameters(superposition)]
        for correct_sampling_error in (true, false)
            batch = QNF.generate_Oks_and_Eks(peps, ham_op; trial_state=superposition, correct_sampling_error)(Θ, 50)
            @test all(isfinite, batch[:Oks]) && all(isfinite, batch[:Eks]) && all(isfinite, batch[:weights])
            name == "exactly zero" && @test 0 < count(iszero, batch[:weights]) < 50
        end
        batch = QNF.generate_Eks(peps, ham_op; trial_state=superposition)(Θ, 50)
        @test all(isfinite, batch[:Eks]) && all(isfinite, batch[:weights])
        name == "exactly zero" && @test 0 < count(iszero, batch[:weights]) < 50
    end

    # A Gaussian state alone finds the ground state of a Hamiltonian that belongs to its family. Its parameters are complex.
    # A step of Euler multiplies the part of the state with the pair energy ΔE by 1 - lr ΔE. So lr must be smaller than
    # 2 / ΔE for the largest one, about 20 here: with lr = 0.2 some runs circle around the ground state for ever.
    @testset "Optimization with complex parameters" begin
        N = 4
        H_BdG_func = get_random_BdG_function(N; complex_entries=true)
        target = [1.0 + 0.3im, 0.4 - 0.7im]
        H_exact = H_BdG_func(target, N)
        ground_state = QuantumNaturalfPEPS.GaussianState(H_BdG_func, N; η=target)
        Oks_and_Eks = QuantumNaturalfPEPS.generate_Oks_and_Eks(H_exact, H_BdG_func, N)
        _, η, _ = QuantumNaturalGradient.evolve(Oks_and_Eks, target .+ [0.2, 0.3im];
            integrator=QuantumNaturalGradient.Euler(lr=0.05), sample_nr=200, maxiter=300)
        state = QuantumNaturalfPEPS.GaussianState(H_BdG_func, N; η)
        overlap = abs(QuantumNaturalfPEPS.gaussian_overlap(ground_state.amplitude_cache, state.amplitude_cache))
        @test isapprox(overlap, 1; atol=1e-10)
    end

    # Real parameters in front of matrices with complex entries: the wave function and its log-derivatives are complex, but the
    # parameters can only change by real amounts. With fewer than three parameters both formulas for the step agree.
    @testset "Real parameters of a Hamiltonian with complex entries" begin
        QNF, QNG = QuantumNaturalfPEPS, QuantumNaturalGradient
        N, target, start = 4, [1.0, 0.4, -0.3, 0.6], [1.2, 0.2, -0.2, 0.7]
        matrices = map(target) do _
            T, D = randn(ComplexF64, N, N), randn(ComplexF64, N, N)
            T, D = T + T', D - transpose(D)
            [T D; D' -transpose(T)]
        end
        H_BdG_func(η, _) = Hermitian(sum(η .* matrices))
        H_exact = H_BdG_func(target, N)

        # The step from the sums over all configurations is the best real one, -(Re S)⁻¹ Re F. One sample per configuration with
        # its probability as weight gives these sums.
        GS = QNF.GaussianState(H_BdG_func, N; η=start)
        configurations = [reshape(c, N, 1) for c in (digits(i, base=2, pad=N) for i in 0:2^N-1) if iseven(sum(c))]
        p = [abs2(QNF.get_amplitude(GS, vec(S))) for S in configurations]
        Eks = ComplexF64[QNF.get_Ek_Slater(GS, H_exact, S) for S in configurations]
        Oks = reduce(vcat, [transpose(QNF.log_gradient(GS, S)) for S in configurations])
        O, E = Oks .- transpose(p) * Oks, Eks .- sum(p .* Eks)
        S, F = O' * (p .* O), O' * (p .* E)
        batch = Dict(:Oks => copy(Oks), :Eks => Eks, :logψs => zeros(ComplexF64, length(p)), :samples => configurations, :weights => length(p) .* p, :real_parameters => true)
        ng = QNG.NaturalGradient(start, (θ, n) -> batch; solver=QNG.EigenSolver(1e-8))
        step = -pinv(Symmetric(real(S)); rtol=1e-8) * real(F)
        @test QNG.get_θdot(ng; θtype=Float64) ≈ step
        @test !isapprox(real(-pinv(Hermitian(S); rtol=1e-8) * F), step; rtol=1e-2)

        @testset "threaded=$threaded" for threaded in (false, true)
            Oks_and_Eks = QNF.generate_Oks_and_Eks(H_exact, H_BdG_func, N; threaded)
            sampled = Oks_and_Eks(start, 100)
            @test sampled[:real_parameters]
            @test sampled[:Oks] ≈ Oks[[findfirst(==(vec(S)), vec.(configurations)) for S in sampled[:samples]], :]
            for integrator in (QNG.Euler(lr=0.05), QNG.AdaptiveEuler(lr=0.05))
                _, η, _ = QNG.evolve(Oks_and_Eks, copy(start); integrator, sample_nr=200, maxiter=300)
                final = QNF.GaussianState(H_BdG_func, N; η)
                overlap = abs(QNF.gaussian_overlap(QNF.GaussianState(H_BdG_func, N; η=target).amplitude_cache, final.amplitude_cache))
                @test eltype(η) == Float64 && isapprox(overlap, 1; atol=1e-10)
            end
        end

        # A Hamiltonian that is real for all parameters has real log-derivatives. The point η = 0 of an imaginary hopping is none.
        flux(η, _) = (K = [0 1; -1 0] .* im; T = [0.3 1; 1 -0.3] .+ η[1] .* K; Hermitian([T zero(T); zero(T) -transpose(T)]))
        @test QNF.eltype_Oks(QNF.GaussianState(flux, 2; η=[0.0], parity_sector=1)) == ComplexF64
        @test QNF.eltype_Oks(QNF.GaussianState((η, _) -> QNF.build_general_H_BdG_2D_NN(η, 2, 2), 4; η=randn(12))) == Float64
    end
end;