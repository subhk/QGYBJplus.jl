"""
Stratification profile module for QG-YBJ model.

Provides various stratification profiles including:
- Constant N²
- Skewed Gaussian (from Fortran test cases)
- Tanh profiles (pycnocline-like)
- Exponential profiles
- Piecewise profiles
- Tabulated profiles from NetCDF or JLD2 files
- Analytical N(z) or N²(z) profiles
"""

using SpecialFunctions: erf
using NCDatasets

"""
    StratificationProfile{T}

Abstract type for stratification profiles. Every profile but
[`AnalyticalProfile`](@ref) is defined by depth below the surface:
`evaluate_N2(profile, z)` takes the depth as `-z`, for a lid at z = 0, and a
model whose grid has its top at `z_top` samples the profile at `z - z_top`,
so that depths are always measured below its lid. An `AnalyticalProfile`, and
a [`FileProfile`](@ref) of depths below z = 0 (`below_lid=false`), are
evaluated at the grid's own z.
"""
abstract type StratificationProfile{T} end

"""
    ConstantN{T}(N0) <: StratificationProfile{T}

Constant buoyancy frequency `N0`: N² = N0² at every depth.
"""
struct ConstantN{T<:AbstractFloat} <: StratificationProfile{T}
    N0::T
    function ConstantN{T}(N0::Real) where {T<:AbstractFloat}
        _check_profile_parameters(:ConstantN; positive=(; N0))
        return new{T}(N0)
    end
end
ConstantN(N0::Real) = ConstantN{float(typeof(N0))}(N0)

"""
Error unless the `positive` parameters of a profile are finite and positive,
the `nonnegative` ones finite and not negative, and the `finite` ones finite.
"""
function _check_profile_parameters(profile::Symbol; positive=(;), nonnegative=(;),
                                   finite=(;))
    for (name, value) in pairs(positive)
        isfinite(value) && value > 0 || throw(ArgumentError(
            "$profile: $name must be finite and positive (got $value)"))
    end
    for (name, value) in pairs(nonnegative)
        isfinite(value) && value >= 0 || throw(ArgumentError(
            "$profile: $name must be finite and not negative (got $value)"))
    end
    for (name, value) in pairs(finite)
        isfinite(value) || throw(ArgumentError(
            "$profile: $name must be finite (got $value)"))
    end
    return nothing
end

"""Floating-point type that holds all of a profile's parameters."""
_profile_precision(parameters::Real...) = float(promote_type(map(typeof, parameters)...))

"""
    SkewedGaussian{T}(N02, N12, sigma, z0, alpha) <: StratificationProfile{T}

The form of stratification used by the original Fortran test cases: a
pycnocline of peak N² `N12` above the background `N02`, centred at the depth
`z0` below the surface, with width `sigma` and skewness `alpha` (see
[`evaluate_N2`](@ref)). `z0` is a depth, positive downward from the lid, and
a positive `alpha` skews the pycnocline toward greater depth: parameters
written for a height above the bottom need `z0 → Lz - z0` and
`alpha → -alpha`. `N02` and `sigma` must be positive and `N12` not negative.
"""
struct SkewedGaussian{T<:AbstractFloat} <: StratificationProfile{T}
    N02::T    # Background N²
    N12::T    # Peak amplitude
    sigma::T  # Width parameter
    z0::T     # Center depth (positive below surface)
    alpha::T  # Skewness parameter
    function SkewedGaussian{T}(N02::Real, N12::Real, sigma::Real, z0::Real,
                               alpha::Real) where {T<:AbstractFloat}
        _check_profile_parameters(:SkewedGaussian; positive=(; N02, sigma),
                                  nonnegative=(; N12), finite=(; z0, alpha))
        return new{T}(N02, N12, sigma, z0, alpha)
    end
end
SkewedGaussian(parameters::Vararg{Real, 5}) =
    SkewedGaussian{_profile_precision(parameters...)}(parameters...)

"""
    TanhProfile{T}(N_upper, N_lower, z_pycno, width) <: StratificationProfile{T}

A pycnocline: N changes from `N_upper` near the surface to `N_lower` at depth
across the depth `z_pycno` below the surface, over `width`,
`N(d) = N_upper + (N_lower - N_upper)(1 + tanh((d - z_pycno)/width))/2`.
"""
struct TanhProfile{T<:AbstractFloat} <: StratificationProfile{T}
    N_upper::T    # Upper ocean N
    N_lower::T   # Deep ocean N
    z_pycno::T    # Pycnocline depth (positive below surface)
    width::T     # Transition width
    function TanhProfile{T}(N_upper::Real, N_lower::Real, z_pycno::Real,
                            width::Real) where {T<:AbstractFloat}
        _check_profile_parameters(:TanhProfile; positive=(; N_upper, N_lower, width),
                                  finite=(; z_pycno))
        return new{T}(N_upper, N_lower, z_pycno, width)
    end
end
TanhProfile(parameters::Vararg{Real, 4}) =
    TanhProfile{_profile_precision(parameters...)}(parameters...)

"""
    ExponentialProfile{T}(N_surface, scale_height, N_deep) <: StratificationProfile{T}

N decaying from `N_surface` at the surface toward `N_deep` over the depth
scale `scale_height`, `N(d) = N_deep + (N_surface - N_deep) exp(-d/scale_height)`.
"""
struct ExponentialProfile{T<:AbstractFloat} <: StratificationProfile{T}
    N_surface::T   # Surface N
    scale_height::T # e-folding scale
    N_deep::T      # Deep value
    function ExponentialProfile{T}(N_surface::Real, scale_height::Real,
                                   N_deep::Real) where {T<:AbstractFloat}
        _check_profile_parameters(:ExponentialProfile;
                                  positive=(; N_surface, scale_height, N_deep))
        return new{T}(N_surface, scale_height, N_deep)
    end
end
ExponentialProfile(parameters::Vararg{Real, 3}) =
    ExponentialProfile{_profile_precision(parameters...)}(parameters...)

"""
    PiecewiseProfile(z_interfaces, N_values)

Piecewise constant stratification: `N = N_values[i]` for depths from
`z_interfaces[i]` to `z_interfaces[i + 1]` (positive below the surface,
strictly increasing), so there is one value fewer than interfaces. Depths
above the first interface take the top layer's value, and depths below the
last one the bottom layer's.
"""
struct PiecewiseProfile{T} <: StratificationProfile{T}
    z_interfaces::Vector{T}  # Interface depths (positive below surface)
    N_values::Vector{T}      # N values in each layer

    function PiecewiseProfile{T}(z_interfaces::AbstractVector,
                                 N_values::AbstractVector) where T
        length(N_values) == length(z_interfaces) - 1 >= 1 || throw(ArgumentError(
            "a piecewise profile needs one N value fewer than its interfaces " *
            "and at least one layer (got $(length(z_interfaces)) interfaces " *
            "and $(length(N_values)) values)"))
        all(>(0), diff(z_interfaces)) || throw(ArgumentError(
            "the interface depths of a piecewise profile must increase strictly"))
        # N is squared, so a negative value would pass for its magnitude.
        all(value -> isfinite(value) && value >= 0, N_values) || throw(ArgumentError(
            "the N values of a piecewise profile must be finite and not negative"))
        return new{T}(z_interfaces, N_values)
    end
end

PiecewiseProfile(z_interfaces::AbstractVector, N_values::AbstractVector) =
    PiecewiseProfile{float(promote_type(eltype(z_interfaces), eltype(N_values)))}(
        z_interfaces, N_values)

"""
    FileProfile{T}(filename, z_data, N2_data; below_lid=true) <: StratificationProfile{T}

Tabulated N² values `N2_data` at depths `z_data` (positive downward, strictly
increasing, finite, and as many as the N² values), as returned by
`load_stratification_from_file`. `evaluate_N2` interpolates linearly in depth
and holds the end values beyond the data. The depths are measured below the
model's lid, or, with `below_lid=false`, below z = 0 in the grid's
coordinates: then `z_data` is minus the heights, and the profile stays at
those heights wherever the lid is.
"""
struct FileProfile{T} <: StratificationProfile{T}
    filename::String
    z_data::Vector{T}    # Depths (positive below surface)
    N2_data::Vector{T}
    below_lid::Bool      # Depths below the lid, or else below z = 0
    face_samples::Union{Nothing, Tuple{Vector{T}, Vector{T}}} # Depths below z = 0 and N²

    function FileProfile{T}(filename::AbstractString, z_data::AbstractVector,
                            N2_data::AbstractVector, face_samples=nothing;
                            below_lid::Bool=true) where T
        isempty(z_data) && throw(ArgumentError("a file profile needs at least one depth"))
        length(z_data) == length(N2_data) || throw(ArgumentError(
            "a file profile needs as many N² values as depths (got " *
            "$(length(N2_data)) and $(length(z_data)))"))
        all(isfinite, z_data) && all(isfinite, N2_data) ||
            throw(ArgumentError("the depths and N² values of a file profile must be finite"))
        all(>(0), diff(z_data)) || throw(ArgumentError(
            "the depths of a file profile must increase strictly (positive downward)"))
        return new{T}(String(filename), z_data, N2_data, below_lid, face_samples)
    end
end

"""
    AnalyticalProfile{T} <: StratificationProfile{T}

Analytical stratification profile from a user-provided function.
"""
struct AnalyticalProfile{T, F} <: StratificationProfile{T}
    N_func::F
    is_N2::Bool
end

"""
    AnalyticalProfile(func; returns=:N², precision=Float64)

Create a stratification profile from a function of vertical coordinate `z`.
Set `returns=:N²` when `func(z)` returns buoyancy frequency squared, or
`returns=:N` when it returns buoyancy frequency.
"""
function AnalyticalProfile(func::F; returns::Symbol=:N²,
                           precision::Type{T}=Float64) where {F, T<:AbstractFloat}
    returns in (:N, :N²) ||
        throw(ArgumentError("returns must be :N or :N²"))
    return AnalyticalProfile{T, F}(func, returns === :N²)
end

"""
    evaluate_N2(profile, z)

N² of `profile` at the height `z` relative to a lid at z = 0, that is at the
depth `-z`; an [`AnalyticalProfile`](@ref) is evaluated at `z` itself. A model
samples its profile at its own levels measured from its lid (see
[`StratificationProfile`](@ref)).
"""
function evaluate_N2(profile::ConstantN{T}, z::Real) where T
    return profile.N0^2
end

"""
    evaluate_N2(profile::SkewedGaussian, z::Real)

Evaluate N² for skewed Gaussian profile, the stratification of the Fortran
test cases, at the depth `d = -z`:
    N²(d) = N₁² exp(-(d-z₀)²/σ²) [1 + erf(α(d-z₀)/(σ√2))] + N₀²

This creates a realistic pycnocline with:
- Enhanced stratification near z₀
- Asymmetric shape controlled by α (via error function)
- Background N₀² in deep ocean
"""
function evaluate_N2(profile::SkewedGaussian{T}, z::Real) where T
    z0 = profile.z0
    σ = profile.sigma
    α = profile.alpha
    N02 = profile.N02
    N12 = profile.N12

    depth = -z
    N2 = N12 * exp(-((depth - z0)^2) / (σ^2)) * (1 + erf(α * (depth - z0) / (σ * sqrt(2.0)))) + N02

    return max(N2, T(0.01) * N02)  # Ensure N² remains positive
end

"""
    evaluate_N2(profile::TanhProfile, z::Real)

Evaluate N² for tanh profile.
"""
function evaluate_N2(profile::TanhProfile{T}, z::Real) where T
    # Normalized height (depth-based)
    depth = -z
    ζ = (depth - profile.z_pycno) / profile.width
    
    # Smooth transition between upper and deep ocean
    N_interp = profile.N_upper + (profile.N_lower - profile.N_upper) * 
               (1 + tanh(ζ)) / 2
    
    return N_interp^2
end

"""
    evaluate_N2(profile::ExponentialProfile, z::Real)

Evaluate N² for exponential profile.
"""  
function evaluate_N2(profile::ExponentialProfile{T}, z::Real) where T
    depth = -z
    N_val = profile.N_deep + (profile.N_surface - profile.N_deep) *
            exp(-depth / profile.scale_height)
    return N_val^2
end

"""
    evaluate_N2(profile::PiecewiseProfile, z::Real)

Evaluate N² for piecewise profile.
"""
function evaluate_N2(profile::PiecewiseProfile{T}, z::Real) where T
    depth = -z
    interfaces = profile.z_interfaces
    # Above the first interface lies the top layer.
    depth < first(interfaces) && return first(profile.N_values)^2
    for i in 1:(length(interfaces) - 1)
        if interfaces[i] <= depth < interfaces[i + 1]
            return profile.N_values[i]^2
        end
    end
    # Below the last interface lies the bottom layer.
    return last(profile.N_values)^2
end

"""
    evaluate_N2(profile::AnalyticalProfile, z::Real)

Evaluate N² for an analytical profile.
"""
function evaluate_N2(profile::AnalyticalProfile{T}, z::Real) where T
    val = T(profile.N_func(z))
    # N is squared, so a negative value would pass for its magnitude.
    profile.is_N2 || !(val < 0) || throw(ArgumentError(
        "negative analytical buoyancy frequency N=$val at z=$z"))
    N² = profile.is_N2 ? val : val^2
    isfinite(N²) || throw(ArgumentError("non-finite analytical stratification at z=$z"))
    return max(N², zero(T))
end

"""
    evaluate_N2(profile::FileProfile, z::Real)

Evaluate N² for file-based profile using interpolation.
"""
evaluate_N2(profile::FileProfile, z::Real) =
    _interpolate_N2(profile.z_data, profile.N2_data, -z)

function _interpolate_N2(depths, values, depth)
    depth <= first(depths) && return first(values)
    depth >= last(depths) && return last(values)
    isnan(depth) && throw(ArgumentError("the evaluation depth must not be NaN"))
    i = searchsortedlast(depths, depth)
    α = (depth - depths[i]) / (depths[i + 1] - depths[i])
    return (1 - α) * values[i] + α * values[i + 1]
end

"""
    compute_stratification_profile(profile::StratificationProfile, grid::RectilinearGrid)

Compute the pointwise N² profile at the model's cell centers (`grid.z`),
with depths measured below the top of the grid (see
[`StratificationProfile`](@ref)).

Flux-form vertical operators use a separately sampled upper-face profile; see
`_compute_stratification_face_profile`.
"""
function compute_stratification_profile(
    profile::StratificationProfile{T}, geometry::RectilinearGrid) where T

    return T[evaluate_N2(profile, _profile_coordinate(profile, z, geometry))
             for z in geometry.z]
end

"""
The coordinate at which a model on `grid` evaluates `profile` at its height
`z`: relative to its lid for a profile defined by depth, and `z` itself for an
`AnalyticalProfile`, a function of the grid's own coordinate, or a
`FileProfile` of depths below z = 0.
"""
_profile_coordinate(profile::StratificationProfile, z, grid::RectilinearGrid) =
    z - last(grid.z_faces)
_profile_coordinate(profile::AnalyticalProfile, z, grid::RectilinearGrid) = z
_profile_coordinate(profile::FileProfile, z, grid::RectilinearGrid) =
    profile.below_lid ? z - last(grid.z_faces) : z

"""
    _compute_stratification_face_profile(profile, grid)

Sample N² at the upper face of each cell, `grid.z_faces[2:end]`. The final
entry is the top boundary; homogeneous Neumann flux operators retain it for a
uniform indexing convention even though its boundary flux is zero.
"""
function _compute_stratification_face_profile(
    profile::StratificationProfile{T}, geometry::RectilinearGrid) where T

    return T[_evaluate_face_N2(profile, z, geometry) for z in @view geometry.z_faces[2:end]]
end

_evaluate_face_N2(profile, z, grid) = evaluate_N2(profile, _profile_coordinate(profile, z, grid))

function _evaluate_face_N2(profile::FileProfile, z, grid)
    samples = profile.face_samples
    samples === nothing && return evaluate_N2(profile, _profile_coordinate(profile, z, grid))
    return _interpolate_N2(samples..., -z)
end

"""
    load_stratification_from_file(filename::String; group=nothing)

Load a tabulated N² profile from a NetCDF file, or from a JLD2 file when
`filename` ends in `.jld2`.

The file must hold a vertical coordinate named `z` or `depth` and N² named
`N2`, `N²`, or `n2`, as real arrays of equal length. `depth` is positive
downward and `z` positive upward, both relative to the surface (the model's
lid), and a `z` without negative values is read as depth, as in earlier
versions. A CF `positive` attribute on a NetCDF coordinate states its sign
instead: `"down"` for depths below the lid, and `"up"` for heights, which
are below the surface when none is positive (as in ocean data) and otherwise
in the grid's coordinates. The `z` of a QGYBJplus state file always holds
heights in the grid's coordinates, so N² reloaded from model output keeps its
place wherever the lid is. When the state file also provides `z_face` and
`N2_face`, the model uses those data to sample N² at its upper cell faces.
`group`
names the NetCDF group, or the JLD2 group, NamedTuple, or Dict, that holds
the arrays, e.g. `group="ocean/cast12"`. JLD2 arrays may be ranges.

The data need not be sorted or lie on the model's levels: the model
interpolates the profile linearly in depth to its own cell centers and
faces, holds the end values beyond the data, and warns when that
leaves more than one grid spacing uncovered at the top or bottom of the
domain.
"""
function load_stratification_from_file(filename::String;
                                       group::Union{Nothing, AbstractString}=nothing)
    T = Float64
    source = _source_description(filename, group)
    read_profile = _is_jld2(filename) ? _read_jld2_profile : _read_netcdf_profile
    coordinate_name, coordinate_data, N2_data, direction, state_file, face_data =
        read_profile(filename, group)

    depths, below_lid = _file_depths(coordinate_name,
        _real_values(coordinate_data, coordinate_name, source), direction,
        state_file)
    depths, values = _sorted_profile_samples(depths, _real_values(N2_data, "N²", source), source)

    face_samples = if face_data !== nothing
        face_depths = -_real_values(face_data.z, "z_face", source)
        face_values = _real_values(face_data.N², "N2_face", source)
        _sorted_profile_samples(face_depths, face_values, source)
    end

    return FileProfile{T}(filename, depths, values, face_samples; below_lid)
end

function _sorted_profile_samples(depths, values, source)
    isempty(depths) &&
        throw(ArgumentError("$source contains no coordinate data"))
    length(depths) == length(values) ||
        throw(ArgumentError(
            "the coordinate and N² arrays in $source must have equal lengths"))
    all(isfinite, depths) ||
        throw(ArgumentError("the coordinates in $source must be finite"))
    all(isfinite, values) ||
        throw(ArgumentError("the N² values in $source must be finite"))

    permutation = sortperm(depths)
    depths = depths[permutation]
    values = values[permutation]
    all(>(0), diff(depths)) ||
        throw(ArgumentError("the coordinates in $source must be unique"))

    return depths, values
end

const _PROFILE_COORDINATE_NAMES = ("z", "depth")
const _PROFILE_N2_NAMES = ("N2", "N²", "n2")

# Each reader returns the coordinate's name and values, the N² values, the
# direction the file states for the coordinate (see `_stated_direction`),
# whether it is a QGYBJplus state file, and any saved upper-face data.
function _read_netcdf_profile(filename, group)
    return NCDataset(filename, "r") do dataset
        container = _netcdf_container(dataset, filename, group)
        z_name, N2_name = _profile_names(keys(container), filename, group)
        state_file = _is_state_file(dataset.attrib)
        faces = if state_file && haskey(container, "z_face") && haskey(container, "N2_face")
            (z=container["z_face"][:], N²=container["N2_face"][:])
        end
        (z_name, container[z_name][:], container[N2_name][:],
         _stated_direction(container[z_name].attrib, dataset.attrib), state_file, faces)
    end
end

function _read_jld2_profile(filename, group)
    return jldopen(filename, "r") do file
        container = _jld2_container(file, filename, group)
        z_name, N2_name = _profile_names(_entry_names(container), filename, group)
        (z_name, _entry(container, z_name), _entry(container, N2_name), nothing, false, nothing)
    end
end

function _profile_names(available, filename, group)
    first_present(names) = (index = findfirst(in(available), names);
                            index === nothing ? nothing : names[index])
    z_name = first_present(_PROFILE_COORDINATE_NAMES)
    N2_name = first_present(_PROFILE_N2_NAMES)
    if z_name === nothing || N2_name === nothing
        wanted = z_name === nothing ? "coordinate named z or depth" :
                                      "N² named N2, N², or n2"
        found = isempty(available) ? "nothing" :
                join(sort!(String[string(name) for name in available]), ", ")
        throw(ArgumentError("$(_source_description(filename, group)) has no " *
                            "$wanted; it contains $found"))
    end
    return z_name, N2_name
end

"""
Warn when the tabulated depths leave more than one grid spacing uncovered at
the top or bottom of the domain, where `evaluate_N2` holds the end values.
"""
function _warn_uncovered_depths(profile::FileProfile, grid::RectilinearGrid)
    # Depths below the lid, which need not be at z = 0.
    top, bottom = zero(eltype(grid.z_faces)), grid.z_faces[end] - grid.z_faces[1]
    offset = profile.below_lid ? zero(grid.z_faces[end]) : grid.z_faces[end]
    shallowest, deepest = first(profile.z_data) + offset, last(profile.z_data) + offset
    if shallowest - top > grid.dz || bottom - deepest > grid.dz
        @warn "The stratification data in $(profile.filename) cover depths " *
              "$shallowest to $deepest, but the domain spans depths $top to " *
              "$bottom; outside that range N² is held at the nearest data value."
    end
    return nothing
end

_warn_uncovered_depths(profile::StratificationProfile, grid) = nothing

"""
    validate_stratification(N2_profile::AbstractVector) -> (errors, warnings)

Check a sampled N² profile, returning lists of messages. Errors: an empty
profile, non-finite values, and N² ≤ 0 (unstable or neutral). Warnings:
N² above 100 or below 1e-6, which in s⁻² usually signals a units mistake
(though abyssal N² can fall below 1e-6), and jumps between neighbouring
values much larger than the profile's average change.
"""
function validate_stratification(N2_profile::AbstractVector{T}) where {T<:Real}
    warnings = String[]
    errors = String[]

    # Check for empty profile
    if length(N2_profile) == 0
        push!(errors, "Empty N² profile - no stratification data provided")
        return errors, warnings
    end

    if !all(isfinite, N2_profile)
        push!(errors, "Non-finite N² values (NaN or Inf) detected")
        return errors, warnings
    end

    # Check for negative N²
    if any(N2_profile .<= 0)
        push!(errors, "Negative or zero N² values detected - stratification unstable")
    end
    
    # Check for extreme values
    N2_max = maximum(N2_profile)
    N2_min = minimum(N2_profile)
    
    if N2_max > 100.0
        push!(warnings, "Very large N² values (max = $N2_max) - check units")
    end
    
    if N2_min < 1e-6
        push!(warnings, "Very small N² values (min = $N2_min) - may cause numerical issues")
    end
    
    # Check for sharp gradients when at least one interval exists.
    if length(N2_profile) > 1
        gradients = diff(N2_profile)
        max_gradient = maximum(abs.(gradients))
        if max_gradient > 10.0 * (N2_max - N2_min) / length(N2_profile)
            push!(warnings, "Sharp N² gradients detected - may require high vertical resolution")
        end
    end
    
    return errors, warnings
end
