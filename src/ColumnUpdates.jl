# Updates of single columns

# data of column i of a block
struct ColumnData{T<:AbstractFloat,M<:DenseOrSparse{T}}
    my_indices::Vector{Int} # all constraints in which the column is involved
    ineq_start::Int # position of the first inequality in my_indices
    minus_Bi::M # column j contains column i of the matrix -A_l where l = my_indices[j]
    b_minus_AX::Vector{T} # entries my_indices of b - A(X) before the column is updated
    y::Vector{T} # entries my_indices of y
    tmp_m::Vector{T} # has the same length as my_indices
end

function ColumnData(sdp::SdpData{T,M}, b::Int, i::Int) where {T,M}
    n::Int = sdp.ns[b]
    Ai::M = sdp.As_vec[b][:, vecInd(n, 1, i):vecInd(n, n, i)]
    my_indices::Vector{Int} = findall(!iszero, vec(sum(abs, Ai; dims=2)))
    m::Int = length(my_indices)
    return ColumnData{T,M}(
        my_indices,
        searchsortedfirst(my_indices, sdp.index_ineq_start), # ineq_start
        copy(transpose(-Ai[my_indices, :])), # minus_Bi
        zeros(T, m), # b_minus_AX
        zeros(T, m), # y
        zeros(T, m), # tmp_m
    )
end

# data of block b
struct BlockData{T<:AbstractFloat,M<:DenseOrSparse{T}}
    columns::Vector{ColumnData{T,M}}
    vi_old::Vector{T} # to store the previous column vi before updating
    vi_diff::Vector{T} # vi_new - vi_old
    V_T_vi_diff::Vector{T} # V^T * vi_diff with a different entry i, see update_V_T_vi_diff!
    tmp_n::Vector{T} # has length n
end

function BlockData(sdp::SdpData{T,M}, b::Int, k::Int) where {T,M}
    n::Int = sdp.ns[b]
    return BlockData{T,M}(
        [ColumnData(sdp, b, i) for i in 1:n], # columns
        zeros(T, min(n, k)), # vi_old
        zeros(T, min(n, k)), # vi_diff
        zeros(T, n), # V_T_vi_diff
        zeros(T, n), # tmp_n
    )
end

# compute d = V^T * (vi - vi_old) and set d_i = (|vi|^2 - |vi_old|^2) / 2
# If vi_old is replaced by vi, then <A, X> changes by 2 * <A[:, i], d> for all symmetric
# matrices A.
function update_V_T_vi_diff!(
    block::BlockData{T}, vi::Vector{T}, i::Int, V::Matrix{T}
) where {T}
    (; vi_old, vi_diff, V_T_vi_diff) = block
    vi_diff .= vi .- vi_old # O(k)
    mul!(V_T_vi_diff, transpose(V), vi_diff) # O(k*n)
    V_T_vi_diff[i] = (dot(vi, vi) - dot(vi_old, vi_old)) / 2 # O(k)
    return nothing
end

# function and gradient evaluation
# The function returns the function value and stores the gradient in "grad"
function f_and_g!(
    grad::Vector{T},
    vi::Vector{T},
    b::Int,
    i::Int,
    sdp::SdpData{T,M},
    point::Point{T},
    data::Vector{BlockData{T,M}},
) where {T,M}
    block::BlockData{T,M} = data[b]
    column::ColumnData{T,M} = block.columns[i]
    (; V_T_vi_diff, tmp_n) = block
    (; ineq_start, minus_Bi, b_minus_AX, y, tmp_m) = column
    V::Matrix{T} = point.Vs[b]
    mu::T = point.mu

    # When annotating the complexity, "m" always refers to length(my_indices)
    update_V_T_vi_diff!(block, vi, i, V) # O(k*n)

    # new value of <C, X>
    @views value::T = point.CX + 2 * dot(sdp.Cs[b][:, i], V_T_vi_diff) # O(n)

    # new value of b - A(X)
    tmp_m .= b_minus_AX # O(m)
    mul!(tmp_m, transpose(minus_Bi), V_T_vi_diff, T(2), one(T)) # O(m*n)

    # add the penalty terms and replace b - A(X) by y + mu * (b - A(X)), or by zero for
    # inactive inequalities
    @inbounds @simd for j in eachindex(tmp_m, y) # O(m)
        r = tmp_m[j]
        y_new = y[j] + mu * r
        inactive = j >= ineq_start && y_new < zero(T)
        value += ifelse(inactive, -y[j]^2 / (2 * mu), r * (y[j] + mu / 2 * r))
        tmp_m[j] = ifelse(inactive, zero(T), y_new)
    end

    mul!(tmp_n, minus_Bi, tmp_m) # O(m*n)
    @views axpy!(one(T), sdp.Cs[b][:, i], tmp_n) # O(n)
    V[:, i] .= vi # O(k)
    mul!(grad, V, tmp_n) # O(k*n)
    grad .*= T(2) # O(k)
    return value
end

# update column i of block b; returns the number of function and gradient evaluations
function update_column!(
    point::Point{T},
    sdp::SdpData{T,M},
    b::Int,
    i::Int,
    data::Vector{BlockData{T,M}},
    delta::T,
    epsilon::T,
    max_evals::Int,
) where {T,M}
    block::BlockData{T,M} = data[b]
    column::ColumnData{T,M} = block.columns[i]
    (; vi_old, V_T_vi_diff) = block
    (; my_indices, minus_Bi, b_minus_AX, y, tmp_m) = column
    X::Matrix{T} = point.Xs[b]
    V::Matrix{T} = point.Vs[b]

    # Save current column vi to perform incremental updates/computations.
    @views vi_old .= V[:, i] # O(k)

    # Save b - A(X) and y for all constraints in which this column is involved.
    @views b_minus_AX .= sdp.b[my_indices] .- point.AX[my_indices] # O(m)
    @views y .= point.y[my_indices] # O(m)

    fg!(grad::Vector{T}, vi::Vector{T}) = f_and_g!(grad, vi, b, i, sdp, point, data)
    f(vi::Vector{T}) = fg!(similar(vi), vi) # only the function value; rarely needed
    objective = OnceDifferentiable(f, fg!, fg!, vi_old, zero(T))

    # Do first (function and) gradient evaluation to specify stopping criterion.
    _, grad::Vector{T} = NLSolversBase.value_gradient!(objective, vi_old)

    # Set g_tol such that we always make some progress compared to the starting solution.
    g_tol::T = min(epsilon, delta * norm(grad, Inf))

    res = Optim.optimize(
        objective, # function and gradient
        vi_old, # starting point
        LBFGS(), # algorithm
        Optim.Options(;
            x_abstol=zero(T),
            x_reltol=zero(T),
            f_abstol=zero(T),
            f_reltol=zero(T),
            g_abstol=g_tol,
            f_calls_limit=max_evals,
            g_calls_limit=0,
            h_calls_limit=0,
            allow_f_increases=true,
            successive_f_tol=1,
            iterations=max_evals,
            time_limit=NaN,
        ),
    )
    vi::Vector{T} = Optim.minimizer(res)
    @assert all(isfinite, vi)

    # update point.Vs and point.Xs
    V[:, i] .= vi # O(k)
    @views mul!(X[:, i], transpose(V), vi) # O(k*n)
    for j in axes(X, 1)
        X[i, j] = X[j, i]
    end

    # update point.AX and point.CX
    update_V_T_vi_diff!(block, vi, i, V) # O(k*n)
    mul!(tmp_m, transpose(minus_Bi), V_T_vi_diff) # O(m*n)
    @views point.AX[my_indices] .-= 2 .* tmp_m # O(m)
    @views point.CX += 2 * dot(sdp.Cs[b][:, i], V_T_vi_diff) # O(n)

    return Optim.f_calls(res)
end
