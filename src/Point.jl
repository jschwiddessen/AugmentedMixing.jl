# Iterates and starting points

"""
    struct WarmStart{T<:AbstractFloat}
        mu::T
        Vs::Vector{Matrix{T}}
        y::Vector{T}

Struct to save a state snapshot for warm-starting [`augmented_mixing`](@ref).
- `mu`: current penalty parameter  
- `Vs`: block-wise Burer-Monteiro factorization matrices (for each SDP block `b`,
  `X_b = V_b' * V_b`)
- `y`: dual multipliers for affine constraints (nonnegative for inequalities)

These values belong to the internally scaled SDP. Therefore, the keyword `scaling` should
have the same value when the struct is used for a warm start.

Two constructors are provided:
- `WarmStart(mu, Vs, y)` - not recommended to be used
- `WarmStart(ws::WarmStart{T}, T_new::Type)` - convert a struct WarmStart to another
  floating-point type (e.g. `Float64` -> `BigFloat`)

A struct WarmStart is returned by [`augmented_mixing`](@ref) and can be fed back via the
`warm_start` keyword to continue a previous run or to refine a solution after promoting to
extended precision.
"""
struct WarmStart{T<:AbstractFloat}
    mu::T # penalty parameter
    Vs::Vector{Matrix{T}} # Burer-Monteiro factorization matrices
    y::Vector{T} # dual multipliers

    function WarmStart(mu::T, Vs::Vector{Matrix{T}}, y::Vector{T}) where {T<:AbstractFloat}
        mu > 0 || throw(ArgumentError("mu must be positive, got $mu"))
        return new{T}(mu, Vs, y)
    end
end

# conversion to another floating-point type
function WarmStart(warm_start::WarmStart, T_new::Type{<:AbstractFloat})
    return WarmStart(
        T_new(warm_start.mu), map.(T_new, warm_start.Vs), map(T_new, warm_start.y)
    )
end

# stores current iterates and evaluations of linear operators
mutable struct Point{T<:AbstractFloat}
    const Xs::Vector{Matrix{T}} # X[b] = V[b]^T * V[b]
    const y::Vector{T} # dual variables of affine constraints; length m; nonnegative for inequality constraints
    CX::T # current objective value; CX = <Cs[1], Xs[1]> + ... + <Cs[q], Xs[q]>
    const AX::Vector{T} # used to store A(X) = A_1(X_1) + ... + A_q(X_q) where q is the number of blocks
    const Vs::Vector{Matrix{T}} # our current iterates Vs[1], Vs[2], ..., Vs[q]
    mu::T # penalty parameter > 0
end

function Point(sdp::SdpData{T}, Vs::Vector{Matrix{T}}, y::Vector{T}, mu::T) where {T}
    # V' * V may be slightly unsymmetric in extended precision
    Xs::Vector{Matrix{T}} = [Symmetric(V' * V) for V in Vs]
    point::Point{T} = Point{T}(Xs, y, zero(T), zeros(T, sdp.m), Vs, mu)
    compute_CX_and_AX!(point, sdp)
    return point
end

# random starting point
function starting_point(sdp::SdpData{T}, k::Int, mu_start::T, ::Nothing) where {T}
    Vs::Vector{Matrix{T}} = [randn(T, min(n, k), n) for n in sdp.ns]
    for V in Vs
        V ./= transpose(norm.(eachcol(V)))
    end
    return Point(sdp, Vs, zeros(T, sdp.m), mu_start)
end

# warm start; mu_start is ignored
function starting_point(
    sdp::SdpData{T}, k::Int, mu_start::T, warm_start::WarmStart
) where {T}
    sizes::Vector{Tuple{Int,Int}} = [(min(n, k), n) for n in sdp.ns]
    if size.(warm_start.Vs) != sizes || length(warm_start.y) != sdp.m
        throw(DimensionMismatch("the warm start does not fit to the SDP"))
    end

    # work on copies such that the warm start object of the user is never modified
    Vs::Vector{Matrix{T}} = [Matrix{T}(V) for V in warm_start.Vs]
    return Point(sdp, Vs, Vector{T}(warm_start.y), T(warm_start.mu))
end

# compute <C, X> and A(X)
function compute_CX_and_AX!(point::Point{T}, sdp::SdpData{T}) where {T}
    point.CX = dot(sdp.Cs, point.Xs)
    point.AX .= zero(T)
    for (A, X) in zip(sdp.As_vec, point.Xs)
        mul!(point.AX, A, vec(X), one(T), one(T))
    end
    return nothing
end
