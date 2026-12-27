using ITensorMPS: sim!, deprecate_make_inds_match!, check_hascommoninds
# From abstractmps.jl
function _log_or_not_dot(
   M1::MPST, M2::MPST, loginner::Bool; dag=true, make_inds_match::Bool=true
 )::Number where {MPST<:ITensorMPS.AbstractMPS}
   N = length(M1)
   if length(M2) != N
     throw(DimensionMismatch("inner: mismatched lengths $N and $(length(M2))"))
   end
   M1dag = M1
   if dag # modified code
       M1dag = dag(M1)
   end
   sim!(linkinds, M1dag)
    M1dag, M2 = deprecate_make_inds_match!(
      ITensorMPS._log_or_not_dot, M1dag, M2, loginner; make_inds_match
    )
    check_hascommoninds(siteinds, M1dag, M2)
    O = M1dag[1] * M2[1]
  
    if loginner
      normO = norm(O)
      log_inner_tot = log(normO)
      O ./= normO
    end
  
    for j in eachindex(M1)[2:end]
      O = (O * M1dag[j]) * M2[j]
  
      if loginner
        normO = norm(O)
        log_inner_tot += log(normO)
        O ./= normO
      end
    end
  
    if loginner
      if !isreal(O[]) || real(O[]) < 0
        log_inner_tot += log(complex(O[]))
      end
      return log_inner_tot
    end
  
    dot_M1_M2 = O[]
  
    if !isfinite(dot_M1_M2)
      @warn "The inner product (or norm²) you are computing is very large " *
        "($dot_M1_M2). You should consider using `lognorm` or `loginner` instead, " *
        "which will help avoid floating point errors. For example if you are trying " *
        "to normalize your MPS/MPO `A`, the normalized MPS/MPO `B` would be given by " *
        "`B = A ./ z` where `z = exp(lognorm(A) / length(A))`."
    end
  
    return dot_M1_M2
  end

# the entries of T as a matrix with the legs `rows` and `columns`. Array(T, legs...) does the same with much more bookkeeping.
function as_matrix(T::ITensor, rows, columns)
    order = indexin([rows; columns], collect(inds(T)))
    return reshape(permutedims(array(T), order), dim(rows), dim(columns))
end

# the entries of T with one leg for every list of indices. A list without an index is a leg of size 1.
as_array(T::ITensor, legs...) = reshape(as_matrix(T, reduce(vcat, legs), Index{Int}[]), dim.(legs)...)

# the bonds between the tensors j and j+1 of a row, none over its ends
row_bonds(M, j) = 1 <= j < length(M) ? commoninds(M[j], M[j+1]) : Index{Int}[]

# Largest B, in bytes, for which `multiply_layers` makes one product for every k. BLAS copies B once per product, and a larger B does not
# fit into the cache any more. Measured with the double layers of a PEPS. Real numbers: for D = 4 (0.5 MB) one product per k is 20 %
# faster, for D = 5 (3 MB) a single product is 2.6 times as fast. Complex numbers, D = 4 (1 MB): a single product is 1.3 times as fast.
const LARGEST_B_FOR_SLICES = 800_000

# Y[a, c, k] = Σ_b X[a, b, k] B[b, c]
function multiply_layers(X, B)
    if length(B) * sizeof(eltype(B)) > LARGEST_B_FOR_SLICES # a single product, with the legs a and k of X as rows
        a, b, k = size(X)
        Y = reshape(permutedims(X, (1, 3, 2)), a * k, b) * B
        return permutedims(reshape(Y, a, k, :), (1, 3, 2))
    end
    Y = similar(X, promote_type(eltype(X), eltype(B)), size(X, 1), size(B, 2), size(X, 3))
    for k in axes(X, 3)
        @views mul!(Y[:, :, k], X[:, :, k], B)
    end
    return Y
end

"""
    contract_row(A::MPO, ψ::MPS; maxdim, cutoff, alg="densitymatrix")

The product of a row of the PEPS and a boundary MPS, with the bonds truncated to `maxdim`. This is the algorithm of
`contract(A, ψ; alg="densitymatrix", maxdim, cutoff)` of ITensorMPS with plain arrays instead of ITensors. The order of
the legs makes every contraction a product of matrices, only the tensors of the row and `E` are permuted. For a large
tensor of the row `multiply_layers` permutes the other factor too. Any other `alg` goes to ITensorMPS.
"""
function contract_row(A::MPO, ψ::MPS; maxdim, cutoff, alg="densitymatrix")
    alg == "densitymatrix" || return contract(A, ψ; alg, maxdim, cutoff)
    n = length(ψ)
    bonds(M) = [row_bonds(M, j) for j in 0:n] # left of site 1, ..., right of site n
    A_bonds, ψ_bonds = bonds(A), bonds(ψ)
    up = [commoninds(A[j], ψ[j]) for j in 1:n]
    sites = [uniqueinds(A[j], up[j], A_bonds[j], A_bonds[j+1]) for j in 1:n]
    # legs of ψs[j]: left bond, leg to A[j], right bond
    ψs = [reshape(as_matrix(ψ[j], [ψ_bonds[j]; up[j]], ψ_bonds[j+1]), dim(ψ_bonds[j]), dim(up[j]), :) for j in 1:n]
    As = [as_matrix(A[j], [up[j]; A_bonds[j+1]], [A_bonds[j]; sites[j]]) for j in 1:n]

    # E[j]: overlap of the sites 1 to j with their conjugated copy. Legs: right bonds of ψ*, A*, A, ψ
    E = Vector{Array}(undef, n - 1)
    for j in 1:n-1
        l, r = A_bonds[j], A_bonds[j+1]
        (a, u, b), p, q = size(ψs[j]), dim(l), dim(r)
        X = (j == 1 ? ones(eltype(A[1]), 1, 1) : reshape(E[j-1], :, a)) * reshape(ψs[j], a, :)
        X = multiply_layers(reshape(X, a * p, p * u, b), as_matrix(A[j], [l; up[j]], [sites[j]; r]))
        X = multiply_layers(reshape(X, a, :, q * b), As[j]')
        E[j] = reshape(reshape(ψs[j], :, b)' * reshape(X, a * u, :), b, q, q, b)
    end

    # from the right: keep the largest eigenvectors of the density matrix of the open legs of R.
    # Legs of R: left bond of ψ, left bond of A, open legs
    out = Vector{ITensor}(undef, n)
    R, bond = ones(eltype(A[1]), 1, 1, 1), Index{Int}[]
    for j in n:-1:1
        l, r, legs = A_bonds[j], A_bonds[j+1], [sites[j]; bond]
        a, u, b = size(ψs[j])
        X = reshape(ψs[j], :, b) * reshape(R, b, :)
        X = multiply_layers(reshape(X, a, u * dim(r), :), As[j])
        R = reshape(X, a * dim(l), :)
        if j == 1
            out[1] = itensor(R, legs)
            break
        end
        # With R = L Q' the eigenvectors of ρ are Q times those of the smaller matrix L' E L. Measured: this saves time if R has at least
        # twice as many columns as rows, and at least 16
        Q = I
        if size(R, 2) >= max(2size(R, 1), 16)
            F = qr(R')
            Q, R = F.Q, F.R'
        end
        ρ = R' * reshape(permutedims(E[j-1], (1, 2, 4, 3)), size(R, 1), :) * R
        all(isfinite, ρ) || throw(ArgumentError("Trying to perform the eigendecomposition of a matrix containing NaNs or Infs"))
        p, U = LAPACK.syevd!('V', 'U', ρ) # faster than eigen(Hermitian(ρ)). The largest eigenvalues are the last ones
        # the cut-off rule of ITensors
        kept = length(NDTensors.truncate!!(reverse(p); maxdim=min(maxdim, size(R, 1)), cutoff)[1])
        U = U[:, end:-1:end-kept+1]
        bond = [Index(kept, "Link")]
        out[j] = itensor(conj(Q * U), [legs; bond])
        R = reshape(R * U, a, dim(l), kept)
    end
    return MPS(out, 0, 2) # all sites but the first are orthogonal
end
