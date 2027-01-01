# SDP input format

"""
    struct SdpData{
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }

Used to specify an SDP that can be solved with [`augmented_mixing`](@ref).

An SDP with q blocks reads:

minimize `< C_1 , X_1 > + ... + < C_q , X_q >` subject to `A_1(X_1) + ... + A_q(X_q) = (or >=) b` and `X_1, ... , X_q` are symmetric, positive semidefinite matrices

# Notes
All provided matrices must be symmetric. All matrices and vectors must be either of type Matrix{T} or SparseMatrixCSC{T,Int64}.

Inequality constraints are supported. All affine constraints must be ordered such that all equality constraints appear first,
followed by all inequality constraints. The argument `index_ineq_start` must be set to the index of the first inequality constraint.
If there are no inequality constraints, then `index_ineq_start` must be set to length(b) + 1.

The constraint matrices of affine constraints can be specified in two ways:

1) A vector of symmetric matrices (same length as b). For single-block SDPs, the corresponding container is `A::Vector{M}` and for multi-block SDPs, the container is `As::Vector{Vector{M}}`.

2) A single big matrix in which each row contains the respective vectorized constraint matrix. For single-block SDPs, the corresponding container is `A::M` and for multi-block SDPs, the container is `As_vec::Vector{M}`.

For containers with two dimensions, the first dimension always identifies the block.

# Constructors

General constructors for multi-block SDPs:

    sdp = SdpData(As::Vector{Vector{M}}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int64)
    sdp = SdpData(As_vec::Vector{M}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int64)

Constructors for single-block SDPs:

    sdp = SdpData(A::M, b::Vector{T}, C::M2, index_ineq_start::Int64)
    sdp = SdpData(A::Vector{M}, b::Vector{T}, C::M2, index_ineq_start::Int64)
    
Converting to a different floating-point type (e.g. `Float64` -> `BigFloat`):
WARNING: Use with care! This cannot increase the precision of the SDP data itself.

    sdp = SdpData(sdp::SdpData{T,M,M2}, T_new::Type{<:AbstractFloat})
"""
struct SdpData{
    T<:AbstractFloat,
    M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
}
    As_vec::Vector{M}
    b::Vector{T}
    Cs::Vector{M2}
    m::Int64
    ns::Vector{Int64}
    index_ineq_start::Int64

    function SdpData(
        As::Vector{Vector{M}}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int64
    ) where {
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }
        @assert length(As) >= 1 && length(As) == length(Cs)
        @assert all(length(A) >= 1 for A in As)
        @assert all(all(size(Ai) .>= (1, 1)) for A in As for Ai in A)
        for A in As
            @assert (all(issparse(Ai) for Ai in A) || all(!issparse(Ai) for Ai in A))
        end

        m::Int64 = size(As[1], 1)
        ns::Vector{Int64} = [size(C, 1) for C in Cs]

        @assert all(ns .>= 1)
        @assert 1 <= index_ineq_start && index_ineq_start <= m + 1
        @assert m == length(b)
        @assert all(m == length(A) for A in As)

        @assert all((ns[i], ns[i]) == size(Cs[i]) for i in eachindex(ns, Cs))
        @assert all((ns[i], ns[i]) == size(Ai) for i in eachindex(As) for Ai in As[i])

        @assert all(issymmetric(C) for C in Cs)
        @assert all(issymmetric(Ai) for A in As for Ai in A)

        # construct As_vec
        As_vec::Vector{M} = []
        sizehint!(As_vec, length(ns))
        for i in eachindex(ns, As)
            A::Vector{M} = As[i]
            if issparse(A[1]) # sparse matrices
                I::Vector{Int64} = []
                J::Vector{Int64} = []
                V::Vector{T} = []
                for j in 1:m
                    Aj_I::Vector{Int64}, Aj_J::Vector{Int64}, Aj_V::Vector{T} = findnz(A[j])
                    for k in eachindex(Aj_I, Aj_J, Aj_V)
                        push!(I, j)
                        push!(J, vecInd(ns[i], Aj_I[k], Aj_J[k]))
                        push!(V, Aj_V[k])
                    end
                end
                push!(As_vec, SparseArrays.sparse!(I, J, V, m, ns[i] * ns[i]))
            else # dense matrices
                my_A::M = zeros(T, m, ns[i] * ns[i])
                for j in 1:m
                    my_A[j, :] .= reshape(view(A[j], :, :), :)
                end
                push!(As_vec, my_A)
            end
        end
        return new{T,M,M2}(As_vec, b, Cs, m, ns, index_ineq_start)
    end

    function SdpData(
        A::Vector{M}, b::Vector{T}, C::M2, index_ineq_start::Int64
    ) where {
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }
        return SdpData([A], b, [C], index_ineq_start)
    end

    function SdpData(
        As_vec::Vector{M}, b::Vector{T}, Cs::Vector{M2}, index_ineq_start::Int64
    ) where {
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }
        m::Int64 = size(As_vec[1], 1)
        ns::Vector{Int64} = [size(C, 1) for C in Cs]

        @assert all(ns .>= 1)
        @assert all(m == size(A, 1) for A in As_vec)
        @assert 1 <= index_ineq_start && index_ineq_start <= m + 1
        @assert all((m, ns[i] * ns[i]) == size(As_vec[i]) for i in eachindex(ns, As_vec))
        @assert m == length(b)
        @assert all((ns[i], ns[i]) == size(Cs[i]) for i in eachindex(ns, Cs))
        @assert all(issymmetric(C) for C in Cs)

        # check that all constraint matrices are symmetric
        for (A, n) in zip(As_vec, ns)
            transposed_indices::Vector{Int64} = vec(transpose(reshape(1:(n * n), n, n)))
            @assert A == A[:, transposed_indices]
        end

        return new{T,M,M2}(As_vec, b, Cs, m, ns, index_ineq_start)
    end

    function SdpData(
        A::M, b::Vector{T}, C::M2, index_ineq_start::Int64
    ) where {
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }
        return SdpData([A], b, [C], index_ineq_start)
    end

    function SdpData(
        sdp::SdpData{T,M,M2}, T_new::Type{<:AbstractFloat}
    ) where {
        T<:AbstractFloat,
        M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
        M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    }
        return SdpData(
            map.(T_new, sdp.As_vec),
            map(T_new, sdp.b),
            map.(T_new, sdp.Cs),
            sdp.index_ineq_start,
        )
    end
end

function scale_sdp(
    sdp::SdpData{T,M,M2}, use_scaling::Bool
) where {
    T<:AbstractFloat,
    M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
    M2<:Union{Matrix{T},SparseMatrixCSC{T,Int64}},
}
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

function print_coefficient_ranges(
    sdp::SdpData{T,M}
) where {T<:AbstractFloat,M<:Union{Matrix{T},SparseMatrixCSC{T,Int64}}}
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
