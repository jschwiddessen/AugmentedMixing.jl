# SDP input format

# matrix types that are supported for the SDP data
const DenseOrSparse{T} = Union{Matrix{T},SparseMatrixCSC{T,Int}}

"""
    struct SdpData{
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int}},
    }

Used to specify an SDP that can be solved with [`augmented_mixing`](@ref).

An SDP with q blocks reads:

minimize `< C_1 , X_1 > + ... + < C_q , X_q >` subject to `A_1(X_1) + ... + A_q(X_q) = (or >=) b` and `X_1, ... , X_q` are symmetric, positive semidefinite matrices

# Notes
All provided matrices must be symmetric. All matrices and vectors must be either of type Matrix{T} or SparseMatrixCSC{T,Int}.

Inequality constraints are supported. All affine constraints must be ordered such that all equality constraints appear first,
followed by all inequality constraints. The argument `index_ineq_start` must be set to the index of the first inequality constraint.
If there are no inequality constraints, then `index_ineq_start` must be set to length(b) + 1.

The constraint matrices of affine constraints can be specified in two ways:

1) A vector of symmetric matrices (same length as b). For single-block SDPs, the corresponding container is `A::Vector{M}` and for multi-block SDPs, the container is `As::Vector{Vector{M}}`.

2) A single big matrix in which each row contains the respective vectorized constraint matrix. For single-block SDPs, the corresponding container is `A::M` and for multi-block SDPs, the container is `As_vec::Vector{M}`.

For containers with two dimensions, the first dimension always identifies the block.

# Constructors

General constructors for multi-block SDPs:

    sdp = SdpData(As::Vector{Vector{M}}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int)
    sdp = SdpData(As_vec::Vector{M}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int)

Constructors for single-block SDPs:

    sdp = SdpData(A::M, b::Vector{T}, C::M2, index_ineq_start::Int)
    sdp = SdpData(A::Vector{M}, b::Vector{T}, C::M2, index_ineq_start::Int)
    
Converting to a different floating-point type (e.g. `Float64` -> `BigFloat`):
WARNING: Use with care! This cannot increase the precision of the SDP data itself.

    sdp = SdpData(sdp::SdpData{T,M,M2}, T_new::Type{<:AbstractFloat})
"""
struct SdpData{T<:AbstractFloat,M<:DenseOrSparse{T},M2<:DenseOrSparse{T}}
    As_vec::Vector{M} # row j of As_vec[i] is the vectorized constraint matrix j of block i
    b::Vector{T}
    Cs::Vector{M2}
    m::Int # number of constraints
    ns::Vector{Int} # sizes of the blocks
    index_ineq_start::Int

    function SdpData(
        As_vec::Vector{M}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int
    ) where {T<:AbstractFloat,M<:DenseOrSparse{T},M2<:DenseOrSparse{T}}
        m::Int = length(b)
        ns::Vector{Int} = [size(C, 1) for C in Cs]

        length(As_vec) == length(Cs) >= 1 ||
            throw(DimensionMismatch("As and Cs must have the same length >= 1"))
        m >= 1 || throw(ArgumentError("there must be at least one constraint"))
        1 <= index_ineq_start <= m + 1 ||
            throw(ArgumentError("index_ineq_start must be between 1 and length(b) + 1"))
        for (A, C, n) in zip(As_vec, Cs, ns)
            n >= 1 || throw(ArgumentError("all blocks must have size >= 1"))
            issymmetric(C) || throw(ArgumentError("all cost matrices must be symmetric"))
            size(A) == (m, n * n) ||
                throw(DimensionMismatch("A must have size $((m, n * n)), got $(size(A))"))

            # check that all constraint matrices are symmetric
            transposed_indices::Vector{Int} = vec(transpose(reshape(1:(n * n), n, n)))
            A == A[:, transposed_indices] ||
                throw(ArgumentError("all constraint matrices must be symmetric"))
        end

        return new{T,M,M2}(As_vec, b, Cs, m, ns, index_ineq_start)
    end
end

# one vector of constraint matrices for each block
function SdpData(
    As::Vector{Vector{M}}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int
) where {T<:AbstractFloat,M<:DenseOrSparse{T},M2<:DenseOrSparse{T}}
    length(As) == length(Cs) ||
        throw(DimensionMismatch("As and Cs must have the same length >= 1"))
    for (A, C) in zip(As, Cs)
        length(A) == length(b) >= 1 ||
            throw(DimensionMismatch("A and b must have the same length >= 1"))
        all(size(Ai) == size(C) for Ai in A) ||
            throw(DimensionMismatch("all matrices of a block must have the same size"))
        allequal(issparse, A) ||
            throw(ArgumentError("A must contain either only dense or only sparse matrices"))
    end
    return SdpData(M[vectorize(A) for A in As], b, Cs, index_ineq_start)
end

# SDPs with a single block
function SdpData(
    A::Union{M,Vector{M}}, b::Vector{T}, C::M2, index_ineq_start::Int
) where {T<:AbstractFloat,M<:DenseOrSparse{T},M2<:DenseOrSparse{T}}
    return SdpData([A], b, [C], index_ineq_start)
end

# conversion to another floating-point type
function SdpData(sdp::SdpData, T_new::Type{<:AbstractFloat})
    return SdpData(
        map.(T_new, sdp.As_vec),
        map(T_new, sdp.b),
        map.(T_new, sdp.Cs),
        sdp.index_ineq_start,
    )
end

# build the matrix whose rows are the vectorized matrices A[1], A[2], ...
function vectorize(A::Vector{<:DenseOrSparse{T}}) where {T}
    if !issparse(A[1])
        return stack(vec, A; dims=1)
    end

    I::Vector{Int} = []
    J::Vector{Int} = []
    V::Vector{T} = []
    for (i, Ai) in pairs(A)
        rows::Vector{Int}, cols::Vector{Int}, values::Vector{T} = findnz(Ai)
        append!(I, fill(i, length(values)))
        append!(J, vecInd.(size(Ai, 1), rows, cols))
        append!(V, values)
    end
    return sparse(I, J, V, length(A), length(A[1]))
end

function scale_sdp(sdp::SdpData{T,M,M2}, use_scaling::Bool) where {T,M,M2}
    tstart::Float64 = time()

    As_vec::Vector{M} = copy.(sdp.As_vec)
    b::Vector{T} = copy(sdp.b)
    Cs::Vector{M2} = copy.(sdp.Cs)

    # drop zeros in sparse matrices
    for A in As_vec
        issparse(A) && dropzeros!(A)
    end

    scale_constraints::Vector{T} = ones(T, sdp.m)
    scale_A::T = one(T)
    scale_b::T = one(T)
    scale_C::T = one(T)

    if use_scaling
        # scale each constraint separately
        scale_constraints .= sqrt.(vec(sum(sum(abs2, A; dims=2) for A in As_vec)))
        replace!(scale_constraints, zero(T) => one(T))
        b ./= scale_constraints
        for A in As_vec
            ldiv!(Diagonal(scale_constraints), A)
        end

        scale_A = maximum(sqrt(maximum(sum(abs2, A; dims=2))) for A in As_vec)
        scale_b = norm(b)
        scale_C = norm(norm.(Cs))
        if iszero(scale_A)
            scale_A = one(T)
        end
        if iszero(scale_b)
            scale_b = one(T)
        end
        if iszero(scale_C)
            scale_C = one(T)
        end

        As_vec ./= scale_A
        b ./= scale_b
        Cs ./= scale_C
    end

    @assert length(scale_constraints) == sdp.m
    @assert minimum(scale_constraints) > zero(T)
    @assert scale_A > zero(T)
    @assert scale_b > zero(T)
    @assert scale_C > zero(T)

    time_scaling::Float64 = time() - tstart

    if use_scaling
        @printf "\nCreating the scaled SDP took %.2f seconds\n" time_scaling
    end

    scaled_sdp = SdpData(As_vec, b, Cs, sdp.index_ineq_start)
    return scaled_sdp, scale_constraints, scale_A, scale_b, scale_C
end

function print_coefficient_ranges(sdp::SdpData{T}) where {T}
    min_val::T, max_val::T = coefficient_range(sdp.As_vec)
    @printf "A range: [%.0e, %.0e]\n" min_val max_val
    min_val, max_val = coefficient_range(sdp.b)
    @printf "b range: [%.0e, %.0e]\n" min_val max_val
    min_val, max_val = coefficient_range(sdp.Cs)
    @printf "C range: [%.0e, %.0e]\n" min_val max_val
end

function coefficient_range(b::Vector{<:Real})
    return coefficient_range([b])
end

function coefficient_range(arrays::Vector{<:AbstractArray{T}}) where {T<:Real}
    min_val, max_val = typemax(T), zero(T)
    for A in arrays
        for x in (issparse(A) ? nonzeros(A) : A)
            ax = abs(x)
            min_val = ifelse(zero(T) < ax < min_val, ax, min_val)
            max_val = ifelse(ax > max_val, ax, max_val)
        end
    end
    return min(min_val, max_val), max_val
end
