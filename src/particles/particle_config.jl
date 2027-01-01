"""
Enhanced particle configuration with support for multiple z-levels and 3D distributions.

This module extends the basic ParticleConfig to support:
- Multiple z-levels (layered distributions)
- 3D rectangular grids
- Mixed positioning patterns
- Custom particle density distributions
"""

module EnhancedParticleConfig

using Random
using ..InterpolationSchemes: InterpolationMethod, TRICUBIC
# Imported, not a `const` alias, which docstring links would not follow.
using ..UnifiedParticleAdvection: ParticleConfig

# Access helpers from parent module (UnifiedParticleAdvection)
const _PARENT = parentmodule(@__MODULE__)
const _check_wave_motion = _PARENT._check_wave_motion
const _check_horizontal_advection = _PARENT._check_horizontal_advection
const _check_particle_methods = _PARENT._check_particle_methods
const _time_value = _PARENT._time_value
const _check_particle_times = _PARENT._check_particle_times

export ParticleConfig3D, ParticleDistribution,
       initialize_particles_3d!, UNIFORM_GRID, LAYERED, RANDOM_3D, CUSTOM,
       # Simplified particle initialization constructors
       particles_in_circle, particles_in_grid_3d, particles_in_layers,
       particles_random_3d, particles_custom

"""
Available particle distribution patterns.
"""
@enum ParticleDistribution begin
    UNIFORM_GRID = 1  # Regular 3D grid (nx × ny × nz)
    LAYERED = 2       # Multiple 2D layers at different z-levels
    RANDOM_3D = 3     # Random distribution in 3D volume
    CUSTOM = 4        # User-provided positions
end

"""
    ParticleConfig3D{T}(; x_min, x_max, y_min, y_max,
                        z_min, z_max, kwargs...)

Configure a volume, layered distribution, random cloud, or explicit particle
positions using explicit coordinate bounds. Prefer
[`particles_in_grid_3d`](@ref), [`particles_in_layers`](@ref),
[`particles_random_3d`](@ref), or [`particles_custom`](@ref), which populate
the bounds and distribution-specific fields. A `LAYERED` distribution without
`z_levels` has `nz_particles` levels placed as by `particles_in_grid_3d`.

`particle_advec_time`, `wave_motion`, `integration_method`,
`interpolation_method`, the periodicity, `save_interval`, and
`max_save_points` are those of [`ParticleConfig`](@ref). Invalid options
raise an `ArgumentError` when the configuration is built.
"""
Base.@kwdef struct ParticleConfig3D{T<:AbstractFloat}
    # Spatial domain for particle initialization (x_max, y_max, z_max are required)
    x_min::T = 0.0
    x_max::T
    y_min::T = 0.0
    y_max::T
    z_min::T = 0.0
    z_max::T           # REQUIRED - a z coordinate (the helper functions also take a depth)
    
    # Particle distribution specification
    distribution_type::ParticleDistribution = UNIFORM_GRID
    
    # Number of particles (interpretation depends on distribution_type)
    nx_particles::Int = 10
    ny_particles::Int = 10
    nz_particles::Int = 5   # Number of z-levels or vertical particles
    
    # Multiple z-levels support
    z_levels::Vector{T} = T[]        # Specific z-levels (for LAYERED type)
    particles_per_level::Vector{Int} = Int[]  # Particles per level (optional)
    
    # Custom positions (for CUSTOM type)
    custom_x::Vector{T} = T[]
    custom_y::Vector{T} = T[]
    custom_z::Vector{T} = T[]
    
    # Physics options: `wave_motion` is `:averaged` or `:instantaneous` (see
    # ParticleConfig); `use_ybj_w` and `use_3d_advection` were removed and
    # must stay false, since particles move horizontally.
    use_ybj_w::Bool = false
    wave_motion::Symbol = :averaged
    use_3d_advection::Bool = false

    # Release time (see ParticleConfig); a time, so Float64
    particle_advec_time::Float64 = 0.0

    # Integration and interpolation methods (see ParticleConfig)
    integration_method::Symbol = :rk2
    interpolation_method::InterpolationMethod = TRICUBIC
    
    # Horizontal boundary conditions
    periodic_x::Bool = true
    periodic_y::Bool = true
    
    # In-memory trajectory history (see ParticleConfig); a time, so Float64
    save_interval::Float64 = Inf
    max_save_points::Int = 1000

    # Random distribution seed
    seed::Int = 1234
    
    # Validation
    function ParticleConfig3D{T}(x_min, x_max, y_min, y_max, z_min, z_max,
                                distribution_type, nx_particles, ny_particles, nz_particles,
                                z_levels, particles_per_level, custom_x, custom_y, custom_z,
                                use_ybj_w, wave_motion, use_3d_advection,
                                particle_advec_time, integration_method,
                                interpolation_method, periodic_x, periodic_y,
                                save_interval, max_save_points, seed) where T
        _check_wave_motion(use_ybj_w, wave_motion)
        _check_horizontal_advection(use_3d_advection)
        _check_particle_methods(integration_method, interpolation_method)
        particle_advec_time = _time_value(particle_advec_time)
        save_interval = _time_value(save_interval)
        _check_particle_times(particle_advec_time, save_interval, max_save_points)
        check(condition, message) = condition || throw(ArgumentError(message))

        # Basic validation
        check(all(isfinite, (x_min, x_max, y_min, y_max, z_min, z_max)),
              "particle bounds must be finite")
        if distribution_type == CUSTOM
            check(x_max ≥ x_min, "x_max must be greater than or equal to x_min")
            check(y_max ≥ y_min, "y_max must be greater than or equal to y_min")
        else
            check(x_max > x_min, "x_max must be greater than x_min")
            check(y_max > y_min, "y_max must be greater than y_min")
        end
        check(z_max ≥ z_min, "z_max must be greater than or equal to z_min")
        check(nx_particles > 0, "nx_particles must be positive")
        check(ny_particles > 0, "ny_particles must be positive")
        check(nz_particles > 0, "nz_particles must be positive")

        # Distribution-specific validation
        if distribution_type == LAYERED
            if !isempty(z_levels)
                check(all(z_min ≤ z ≤ z_max for z in z_levels),
                      "all z_levels must be within [z_min, z_max]")
                check(allunique(z_levels), "z_levels must be unique")
            end
            if !isempty(particles_per_level)
                expected_levels = isempty(z_levels) ? nz_particles : length(z_levels)
                check(length(particles_per_level) == expected_levels,
                      "particles_per_level must match the number of levels")
                check(all(>=(0), particles_per_level),
                      "particles_per_level must not be negative")
            end
        elseif distribution_type == CUSTOM
            check(length(custom_x) == length(custom_y) == length(custom_z),
                  "custom position arrays must have the same length")
            if !isempty(custom_x)
                check(all(x_min ≤ x ≤ x_max for x in custom_x),
                      "all custom_x must be within [x_min, x_max]")
                check(all(y_min ≤ y ≤ y_max for y in custom_y),
                      "all custom_y must be within [y_min, y_max]")
                check(all(z_min ≤ z ≤ z_max for z in custom_z),
                      "all custom_z must be within [z_min, z_max]")
            end
        end

        new{T}(x_min, x_max, y_min, y_max, z_min, z_max,
               distribution_type, nx_particles, ny_particles, nz_particles,
               z_levels, particles_per_level, custom_x, custom_y, custom_z,
               use_ybj_w, wave_motion, use_3d_advection,
               particle_advec_time, integration_method,
               interpolation_method, periodic_x, periodic_y,
               save_interval, max_save_points, seed)
    end
end

"""
    particles_in_grid_3d(; x_max, y_max, z_max, nx, ny, nz, x_min=0, y_min=0, z_min=nothing, precision=Float64, kwargs...)

Create an `nx` by `ny` by `nz` regular particle grid. Horizontally the grid
spans `[x_min, x_max)` and `[y_min, y_max)`, as for a periodic domain;
vertically its `nz` levels run from `z_min` to `z_max`, both included (the
middle of the interval for `nz = 1`).

When `z_min` is supplied, `z_min` and `z_max` are coordinates. When it is
omitted, `z_max` is interpreted as a positive depth below a lid at z = 0 and
the vertical interval is `[-z_max, 0]`.

```julia
config = particles_in_grid_3d(
    x_min=first(model.grid.x_faces), x_max=last(model.grid.x_faces),
    y_min=first(model.grid.y_faces), y_max=last(model.grid.y_faces),
    z_min=first(model.grid.z_faces), z_max=last(model.grid.z_faces),
    nx=10, ny=10, nz=10,
)
```
"""
function particles_in_grid_3d(; x_max::Real, y_max::Real, z_max::Real,  # REQUIRED
                               x_min::Real=0.0, y_min::Real=0.0, z_min::Union{Real,Nothing}=nothing,
                               nx::Int=10, ny::Int=10, nz::Int=5,
                               precision::Type{T}=Float64,
                               kwargs...) where T<:AbstractFloat
    z_min_val = z_min === nothing ? -z_max : z_min
    z_max_val = z_min === nothing ? 0.0 : z_max
    return ParticleConfig3D{T}(
        x_min=T(x_min), x_max=T(x_max), y_min=T(y_min), y_max=T(y_max),
        z_min=T(z_min_val), z_max=T(z_max_val),
        distribution_type=UNIFORM_GRID,
        nx_particles=nx, ny_particles=ny, nz_particles=nz;
        kwargs...
    )
end

"""
    particles_in_layers(z_levels; x_max, y_max, nx, ny, x_min=0, y_min=0, kwargs...)

Create an `nx` by `ny` particle grid at every coordinate in `z_levels`.

```julia
config = particles_in_layers(
    [-500.0, -1000.0, -1500.0];
    x_min=first(model.grid.x_faces), x_max=last(model.grid.x_faces),
    y_min=first(model.grid.y_faces), y_max=last(model.grid.y_faces),
    nx=10, ny=10,
)
```
"""
function particles_in_layers(z_levels::Vector{<:Real};
                            x_max::Real, y_max::Real,  # REQUIRED
                            x_min::Real=0.0, y_min::Real=0.0,
                            nx::Int=10, ny::Int=10,
                            particles_per_level::Vector{Int}=Int[],
                            precision::Type{T}=Float64,
                            kwargs...) where T<:AbstractFloat
    isempty(z_levels) && throw(ArgumentError("give at least one z level"))
    z_levels_T = T.(z_levels)
    z_min = minimum(z_levels_T)
    z_max = maximum(z_levels_T)

    # Default: same number of particles per level
    if isempty(particles_per_level)
        particles_per_level = fill(nx * ny, length(z_levels_T))
    else
        length(particles_per_level) == length(z_levels_T) || throw(ArgumentError(
            "particles_per_level must match length(z_levels)"))
    end

    return ParticleConfig3D{T}(
        x_min=T(x_min), x_max=T(x_max), y_min=T(y_min), y_max=T(y_max),
        z_min=z_min, z_max=z_max,
        distribution_type=LAYERED,
        nx_particles=nx, ny_particles=ny, nz_particles=length(z_levels_T),
        z_levels=z_levels_T, particles_per_level=particles_per_level;
        kwargs...
    )
end

"""
    particles_random_3d(n; x_max, y_max, z_max, x_min=0, y_min=0, z_min=nothing, seed=1234, kwargs...)

Create `n` uniformly random particles in a rectangular volume. `seed` defaults
to `1234`. The `z_min`/`z_max` convention matches [`particles_in_grid_3d`](@ref).

```julia
config = particles_random_3d(
    500;
    x_min=first(model.grid.x_faces), x_max=last(model.grid.x_faces),
    y_min=first(model.grid.y_faces), y_max=last(model.grid.y_faces),
    z_min=first(model.grid.z_faces), z_max=last(model.grid.z_faces),
)
```
"""
function particles_random_3d(n::Int;
                            x_max::Real, y_max::Real, z_max::Real,  # REQUIRED
                            x_min::Real=0.0, y_min::Real=0.0, z_min::Union{Real,Nothing}=nothing,
                            seed::Int=1234,
                            precision::Type{T}=Float64,
                            kwargs...) where T<:AbstractFloat
    z_min_val = z_min === nothing ? -z_max : z_min
    z_max_val = z_min === nothing ? 0.0 : z_max
    return ParticleConfig3D{T}(
        x_min=T(x_min), x_max=T(x_max), y_min=T(y_min), y_max=T(y_max),
        z_min=T(z_min_val), z_max=T(z_max_val),
        distribution_type=RANDOM_3D,
        nx_particles=n, ny_particles=1, nz_particles=1,
        seed=seed;
        kwargs...
    )
end

"""
    particles_custom(positions; kwargs...)

Create particles at the supplied `(x, y, z)` coordinates.

```julia
config = particles_custom([
    (1.0, 1.0, -50.0),
    (2.0, 2.0, -100.0),
    (3.0, 1.5, -150.0),
])
```
"""
function particles_custom(positions::Vector{<:Tuple{Real,Real,Real}};
                         precision::Type{T}=Float64,
                         kwargs...) where T<:AbstractFloat
    isempty(positions) && throw(ArgumentError("give at least one particle position"))

    custom_x = T[pos[1] for pos in positions]
    custom_y = T[pos[2] for pos in positions]
    custom_z = T[pos[3] for pos in positions]

    x_min, x_max = extrema(custom_x)
    y_min, y_max = extrema(custom_y)
    z_min, z_max = extrema(custom_z)

    return ParticleConfig3D{T}(
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max, z_min=z_min, z_max=z_max,
        distribution_type=CUSTOM,
        nx_particles=length(positions), ny_particles=1, nz_particles=1,
        custom_x=custom_x, custom_y=custom_y, custom_z=custom_z;
        kwargs...
    )
end

"""
    particles_in_circle(z; center, radius, n=100, pattern=:sunflower, seed=1234, precision=Float64, kwargs...)

Create `n` particles in a disk of `radius` around `center = (x, y)` at the
coordinate `z`.

`pattern` places them:
- `:sunflower` (default): a Fibonacci spiral, the most uniform;
- `:rings`: concentric rings, evenly spaced up to the edge of the disk, with
  shares of the `n` particles that grow as their circumference, so that
  every ring has the same spacing along it;
- `:random`: uniformly at random, drawn from a generator seeded with `seed`,
  so the same call gives the same positions.

# Example
```julia
config = particles_in_circle(-500.0; center=(250e3, 250e3), radius=50e3, n=200)
```
"""
function particles_in_circle(z_level::Real;
                            center::Tuple{Real,Real},
                            radius::Real,
                            n::Int=100,
                            pattern::Symbol=:sunflower,
                            seed::Int=1234,
                            precision::Type{T}=Float64,
                            kwargs...) where T<:AbstractFloat
    x_center, y_center = T(center[1]), T(center[2])
    radius = T(radius)
    z_level = T(z_level)
    n_particles = n

    radius > 0 || throw(ArgumentError("radius must be positive"))
    n_particles > 0 || throw(ArgumentError("n must be positive"))

    # Generate particle positions based on pattern
    custom_x = Vector{T}(undef, n_particles)
    custom_y = Vector{T}(undef, n_particles)
    custom_z = fill(z_level, n_particles)

    if pattern == :sunflower
        # Sunflower/Fibonacci pattern - very uniform distribution
        # Golden angle in radians
        golden_angle = T(π) * (T(3) - sqrt(T(5)))

        for i in 1:n_particles
            # Radius: sqrt distribution for uniform area density
            r = radius * sqrt(T(i) / T(n_particles))
            # Angle: golden angle increment
            θ = T(i) * golden_angle

            custom_x[i] = x_center + r * cos(θ)
            custom_y[i] = y_center + r * sin(θ)
        end

    elseif pattern == :rings
        # Rings at radii radius·k/n_rings, k = 1, …, n_rings, whose shares of
        # the n particles grow as their circumference (as k), so that the
        # particles of every ring are about as far apart as the rings.
        n_rings = max(1, round(Int, sqrt(n_particles / π)))
        k_sum = n_rings * (n_rings + 1) ÷ 2
        particles_placed = 0

        for ring in 1:n_rings
            r = radius * T(ring) / T(n_rings)
            # Rounding the running total makes the shares add up to n.
            placed_after = round(Int, n_particles * (ring * (ring + 1) ÷ 2) / k_sum)
            n_on_ring = placed_after - particles_placed
            for j in 1:n_on_ring
                θ = T(2π) * T(j - 1) / T(n_on_ring)
                custom_x[particles_placed + j] = x_center + r * cos(θ)
                custom_y[particles_placed + j] = y_center + r * sin(θ)
            end
            particles_placed = placed_after
        end

    elseif pattern == :random
        # Uniform in the disk: the radius goes as the square root of a
        # uniform variable.
        rng = MersenneTwister(seed)
        for i in 1:n_particles
            r = radius * sqrt(rand(rng, T))
            θ = T(2π) * rand(rng, T)

            custom_x[i] = x_center + r * cos(θ)
            custom_y[i] = y_center + r * sin(θ)
        end

    else
        throw(ArgumentError("unknown pattern :$pattern; use :sunflower, :rings, or :random"))
    end

    # The disk's bounding box, widened to hold the rounded positions.
    slack = 4eps(T) * max(abs(x_center), abs(y_center), radius)
    x_min = min(x_center - radius - slack, minimum(custom_x))
    x_max = max(x_center + radius + slack, maximum(custom_x))
    y_min = min(y_center - radius - slack, minimum(custom_y))
    y_max = max(y_center + radius + slack, maximum(custom_y))

    return ParticleConfig3D{T}(
        x_min=x_min, x_max=x_max,
        y_min=y_min, y_max=y_max,
        z_min=z_level, z_max=z_level,
        distribution_type=CUSTOM,
        nx_particles=n_particles, ny_particles=1, nz_particles=1,
        custom_x=custom_x, custom_y=custom_y, custom_z=custom_z,
        seed=seed;
        kwargs...
    )
end

"""
    initialize_particles_3d!(tracker, config3d)

Initialize particles using 3D configuration.
"""
function initialize_particles_3d!(tracker, config::ParticleConfig3D{T}) where T
    # Positions are filled on the host and moved to the model's architecture
    # by `initialize_particles!`.
    _PARENT._host_particle_storage!(tracker.particles)

    if config.distribution_type == UNIFORM_GRID
        initialize_uniform_3d_grid!(tracker, config)
    elseif config.distribution_type == LAYERED
        initialize_layered_distribution!(tracker, config)
    elseif config.distribution_type == RANDOM_3D
        initialize_random_positions!(tracker, config)
    elseif config.distribution_type == CUSTOM
        initialize_custom_positions!(tracker, config)
    else
        throw(ArgumentError("unknown distribution type $(config.distribution_type)"))
    end
    
    # Set initial velocities to zero
    fill!(tracker.particles.u, 0.0)
    fill!(tracker.particles.v, 0.0)
    
    # Set initial time
    tracker.particles.time = 0.0
    
    return tracker
end

"""
Initialize uniform 3D grid of particles.
"""
function initialize_uniform_3d_grid!(tracker, config::ParticleConfig3D{T}) where T

    # Create 3D grid
    x_range = range(config.x_min, config.x_max, length=config.nx_particles+1)[1:end-1]
    y_range = range(config.y_min, config.y_max, length=config.ny_particles+1)[1:end-1]
    z_range = _vertical_levels(config)

    total_particles = config.nx_particles * config.ny_particles * config.nz_particles

    # Resize particle arrays
    resize!(tracker.particles.x, total_particles)
    resize!(tracker.particles.y, total_particles)
    resize!(tracker.particles.z, total_particles)
    resize!(tracker.particles.id, total_particles)
    resize!(tracker.particles.u, total_particles)
    resize!(tracker.particles.v, total_particles)

    # Fill particle positions
    idx = 1
    for z in z_range, y in y_range, x in x_range
        tracker.particles.x[idx] = x
        tracker.particles.y[idx] = y
        tracker.particles.z[idx] = z
        tracker.particles.id[idx] = idx
        idx += 1
    end

    tracker.particles.np = total_particles
    
    return tracker
end

"""
The `nz_particles` levels from `z_min` to `z_max`. The interval is bounded, so
both ends are levels; a single level lies in its middle.
"""
_vertical_levels(config::ParticleConfig3D) =
    config.nz_particles == 1 ? [(config.z_min + config.z_max) / 2] :
    collect(range(config.z_min, config.z_max, length=config.nz_particles))

"""
Initialize layered particle distribution.
"""
function initialize_layered_distribution!(tracker, config::ParticleConfig3D{T}) where T
    
    z_levels = isempty(config.z_levels) ? _vertical_levels(config) : config.z_levels
    
    # Calculate total particles
    if isempty(config.particles_per_level)
        particles_per_level = fill(config.nx_particles * config.ny_particles, length(z_levels))
    else
        particles_per_level = config.particles_per_level
    end
    length(particles_per_level) == length(z_levels) ||
        throw(ArgumentError("particles_per_level must match the number of layers"))
    
    total_particles = 0
    n_levels = length(z_levels)

    nx_levels = Vector{Int}(undef, n_levels)
    ny_levels = Vector{Int}(undef, n_levels)
    i_starts = Vector{Int}(undef, n_levels)
    i_ends = Vector{Int}(undef, n_levels)
    j_starts = Vector{Int}(undef, n_levels)
    j_ends = Vector{Int}(undef, n_levels)
    level_counts = Vector{Int}(undef, n_levels)
    level_offsets = Vector{Int}(undef, n_levels)

    offset = 0
    for level in 1:n_levels
        level_offsets[level] = offset
        n_level = particles_per_level[level]
        offset += n_level
        if n_level <= 0
            nx_levels[level] = 0
            ny_levels[level] = 0
            i_starts[level] = 1
            i_ends[level] = 0
            j_starts[level] = 1
            j_ends[level] = 0
            level_counts[level] = 0
            continue
        end

        aspect = config.nx_particles / config.ny_particles
        ny_level = max(1, round(Int, sqrt(n_level / aspect)))
        nx_level = max(1, ceil(Int, n_level / ny_level))

        i_start = 1
        i_end = nx_level
        j_start = 1
        j_end = ny_level

        count = 0
        if i_start <= i_end && j_start <= j_end
            for j in j_start:j_end
                max_i = min(i_end, n_level - (j - 1) * nx_level)
                if max_i >= i_start
                    count += max_i - i_start + 1
                end
            end
        end

        nx_levels[level] = nx_level
        ny_levels[level] = ny_level
        i_starts[level] = i_start
        i_ends[level] = i_end
        j_starts[level] = j_start
        j_ends[level] = j_end
        level_counts[level] = count
        total_particles += count
    end

    # Resize particle arrays
    resize!(tracker.particles.x, total_particles)
    resize!(tracker.particles.y, total_particles)
    resize!(tracker.particles.z, total_particles)
    resize!(tracker.particles.id, total_particles)
    resize!(tracker.particles.u, total_particles)
    resize!(tracker.particles.v, total_particles)
    
    # Fill particles layer by layer
    idx = 1
    for (level, z_level) in enumerate(z_levels)
        n_level = particles_per_level[level]
        if level_counts[level] == 0
            continue
        end

        nx_level = nx_levels[level]
        ny_level = ny_levels[level]
        i_start = i_starts[level]
        i_end = i_ends[level]
        j_start = j_starts[level]
        j_end = j_ends[level]

        dxp = (config.x_max - config.x_min) / nx_level
        dyp = (config.y_max - config.y_min) / ny_level

        for j in j_start:j_end
            max_i = min(i_end, n_level - (j - 1) * nx_level)
            if max_i < i_start
                continue
            end
            for i in i_start:max_i
                tracker.particles.x[idx] = config.x_min + (i - 1) * dxp
                tracker.particles.y[idx] = config.y_min + (j - 1) * dyp
                tracker.particles.z[idx] = z_level
                tracker.particles.id[idx] = level_offsets[level] + (j - 1) * nx_level + i
                idx += 1
            end
        end
    end
    
    tracker.particles.np = total_particles
    
    return tracker
end

"""
Initialize particles at custom positions.
"""
function initialize_custom_positions!(tracker, config::ParticleConfig3D{T}) where T
    
    n_particles = length(config.custom_x)

    # Resize particle arrays
    resize!(tracker.particles.x, n_particles)
    resize!(tracker.particles.y, n_particles)
    resize!(tracker.particles.z, n_particles)
    resize!(tracker.particles.id, n_particles)
    resize!(tracker.particles.u, n_particles)
    resize!(tracker.particles.v, n_particles)

    # Copy custom positions
    tracker.particles.x .= config.custom_x
    tracker.particles.y .= config.custom_y
    tracker.particles.z .= config.custom_z
    tracker.particles.id .= collect(1:n_particles)

    tracker.particles.np = n_particles
    
    return tracker
end

"""
Initialize particles at random positions within the 3D domain.
"""
function initialize_random_positions!(tracker, config::ParticleConfig3D{T}) where T
    n_particles = config.nx_particles * config.ny_particles * config.nz_particles
    if n_particles <= 0
        resize!(tracker.particles.x, 0)
        resize!(tracker.particles.y, 0)
        resize!(tracker.particles.z, 0)
        resize!(tracker.particles.id, 0)
        resize!(tracker.particles.u, 0)
        resize!(tracker.particles.v, 0)
        tracker.particles.np = 0
        return tracker
    end

    rng = MersenneTwister(config.seed)
    xs = T(config.x_min) .+ (T(config.x_max) - T(config.x_min)) .* rand(rng, T, n_particles)
    ys = T(config.y_min) .+ (T(config.y_max) - T(config.y_min)) .* rand(rng, T, n_particles)
    zs = T(config.z_min) .+ (T(config.z_max) - T(config.z_min)) .* rand(rng, T, n_particles)

    resize!(tracker.particles.x, n_particles)
    resize!(tracker.particles.y, n_particles)
    resize!(tracker.particles.z, n_particles)
    resize!(tracker.particles.id, n_particles)
    resize!(tracker.particles.u, n_particles)
    resize!(tracker.particles.v, n_particles)

    tracker.particles.x .= xs
    tracker.particles.y .= ys
    tracker.particles.z .= zs
    tracker.particles.id .= collect(1:n_particles)

    tracker.particles.np = n_particles
    return tracker
end

"""
    convert_to_basic_config(config3d)

Create the basic configuration used to initialize a 3D tracker.
"""
function convert_to_basic_config(config::ParticleConfig3D{T}) where T
    
    # For single z-level distributions, convert to basic config
    if config.distribution_type == LAYERED && length(config.z_levels) == 1
        z_level = config.z_levels[1]
    elseif config.distribution_type == UNIFORM_GRID && config.nz_particles == 1
        z_level = (config.z_min + config.z_max) / 2
    else
        # Multi-level distribution - use middle z-level as representative
        z_level = (config.z_min + config.z_max) / 2
    end
    
    # Import the basic ParticleConfig (assuming it's available)
    return ParticleConfig{T}(
        x_min=config.x_min, x_max=config.x_max,
        y_min=config.y_min, y_max=config.y_max,
        z_level=z_level,
        nx_particles=config.nx_particles, ny_particles=config.ny_particles,
        wave_motion=config.wave_motion, use_3d_advection=config.use_3d_advection,
        particle_advec_time=config.particle_advec_time,
        integration_method=config.integration_method,
        interpolation_method=config.interpolation_method,
        periodic_x=config.periodic_x, periodic_y=config.periodic_y,
        save_interval=config.save_interval, max_save_points=config.max_save_points
    )
end

end # module EnhancedParticleConfig

using .EnhancedParticleConfig
