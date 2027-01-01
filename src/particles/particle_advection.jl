"""
Lagrangian particle tracking for QG-YBJ⁺ simulations.

Particles move horizontally, each at its own fixed depth, with the velocity
selected by `wave_motion` (see `ParticleConfig`): the Lagrangian-mean velocity
of the balanced flow (`:averaged`, the default), or the near-inertial wave
velocity added to the Lagrangian mean less the Stokes drift that the wave
orbits make up (`:instantaneous`).

Particle positions, the velocity that advects them, and the advection itself
live on the model's architecture (CPU or GPU): a particle step copies the
model's horizontal velocity within that architecture and advances every
particle in one kernel. Positions reach the host only when they are written
or recorded.

A particle step covers `[t, t + Δt]` and is taken after the model has been
advanced over the same interval, as `run!` does. The tracker keeps the
velocity at the end of the previous step as the velocity at the start of this
one, and every integration stage interpolates linearly in time between the
two. RK2 and RK4 trajectories are therefore second-order accurate in time,
like the model's ETD-RK2 flow.

Vertically, the velocity columns are mirrored at the lid and the bottom, where
the horizontal velocity has zero vertical derivative, so the interpolation is
smooth at every depth. Horizontal boundaries are periodic, and positions are
kept wrapped into the domain, with each particle's boundary crossings counted
(`wraps_x`, `wraps_y`) for the unwrapped positions in its output; a direction with `periodic_x=false` or
`periodic_y=false` holds particles at the edge of the domain instead.

A positive `particle_advec_time` delays the release of the particles. It is
compared with the simulation time passed as `current_time`.
"""

module UnifiedParticleAdvection

using KernelAbstractions: @kernel, @index, @Const

# Bind names from parent module (QGYBJplus) without using/import
const _PARENT = Base.parentmodule(@__MODULE__)
const RuntimeGeometry = _PARENT.RuntimeGeometry
const ModelFields = _PARENT.ModelFields
const plan_transforms! = _PARENT.plan_transforms!
const compute_total_velocities! = _PARENT.compute_total_velocities!
const compute_velocities! = _PARENT.compute_velocities!
const compute_wave_velocities! = _PARENT.compute_wave_velocities!
const YBJPlus = _PARENT.YBJPlus
const AbstractArchitecture = _PARENT.AbstractArchitecture
const CPU = _PARENT.CPU
const launch! = _PARENT.launch!
const on_architecture = _PARENT.on_architecture
const zeros_on = _PARENT.zeros_on
const _next_deadline = _PARENT._next_deadline
const _deadline_reached = _PARENT._deadline_reached
const _time_value = _PARENT._time_value

"""Validate the particle wave-motion options."""
function _check_wave_motion(use_ybj_w::Bool, wave_motion::Symbol)
    use_ybj_w && throw(ArgumentError(
        "use_ybj_w was removed: use wave_motion=:instantaneous for trajectories " *
        "that include the wave velocity, or the default wave_motion=:averaged"))
    wave_motion in (:averaged, :instantaneous) || throw(ArgumentError(
        "wave_motion must be :averaged or :instantaneous (got :$wave_motion)"))
    return nothing
end

"""Particles move with the horizontal velocity: vertical advection was removed."""
function _check_horizontal_advection(use_3d_advection::Bool)
    use_3d_advection && throw(ArgumentError(
        "use_3d_advection was removed: particles move with the horizontal " *
        "velocity and keep their depth"))
    return nothing
end

export ParticleConfig, ParticleState, ParticleTracker,
       initialize_particles!,
       advect_particles!, interpolate_velocity_at_position,
       # Advanced interpolation methods
       InterpolationMethod, TRILINEAR, TRICUBIC, ADAPTIVE, QUINTIC,
       interpolate_velocity_advanced,
       # 3D particle distributions
       ParticleConfig3D, ParticleDistribution,
       initialize_particles_3d!, UNIFORM_GRID, LAYERED, RANDOM_3D, CUSTOM,
       # Simplified particle initialization
       particles_in_box, particles_in_circle, particles_in_grid_3d, particles_in_layers,
       particles_random_3d, particles_custom

include("interpolation_schemes.jl")
using .InterpolationSchemes

"""Validate the integration and interpolation methods of a particle configuration."""
function _check_particle_methods(integration_method::Symbol,
                                 interpolation_method::InterpolationMethod)
    integration_method in (:euler, :rk2, :rk4) || throw(ArgumentError(
        "integration_method must be :euler, :rk2, or :rk4 (got :$integration_method)"))
    interpolation_method == ADAPTIVE &&
        @warn "interpolation_method = ADAPTIVE is deprecated and now uses TRICUBIC" maxlog=1
    return nothing
end

# NOTE: particle_config.jl is included AFTER ParticleConfig struct definition below
# because it needs to access ParticleConfig from this module

"""
    ParticleConfig{T}(; x_min=0, x_max, y_min=0, y_max, z_level, kwargs...)

Configure a regular horizontal particle grid at `z_level`, with positions
stored in precision `T`. `nx_particles` and `ny_particles` default to 10.
Particles move with the horizontal velocity and keep their depth.

`particle_advec_time` delays the release until the simulation time reaches
it: particles released part way through a step move over the rest of that
step. Once released, particles keep moving in later runs. It and
`save_interval` are times, kept in `Float64` whatever `T` is.

`integration_method` selects the trajectory integrator: `:euler`, `:rk2`
(default), or `:rk4`. Each integration stage interpolates the velocity
linearly in time between the start and the end of the particle step, so in an
evolving flow `:rk2` and `:rk4` are second-order accurate in time and `:euler`
first-order. `:rk4` is still more accurate per step where trajectories curve
strongly.

`interpolation_method` selects the spatial interpolation: `TRILINEAR`
(O(h²)), `TRICUBIC` (default; Catmull-Rom, O(h³)), or `QUINTIC` (degree-5
Lagrange, O(h⁶)). `ADAPTIVE` is deprecated and now uses `TRICUBIC`.

A finite `save_interval` makes the tracker keep an in-memory history of the
positions, up to `max_save_points` records, for
`write_particle_trajectories`: when a run starts and then at the multiples of
`save_interval` (every step for 0). The default, `Inf`, keeps none:
simulations write trajectories with a `ParticleOutputManager`.

`wave_motion` selects how particles feel the near-inertial waves:

- `:averaged` (default): phase-averaged trajectories, advected by the
  Lagrangian-mean velocity of the balanced flow, `∇⊥ψ`. As ψ is the
  Lagrangian-mean streamfunction (Xie & Vanneste 2015; Wagner & Young 2016),
  this already contains the waves' Stokes drift.
- `:instantaneous`: trajectories that follow the inertial oscillation, advected
  by the wave velocity `e^{-ift} LA`, with the phase evaluated at each
  integration stage, plus the Lagrangian mean minus the Stokes drift of
  horizontal orbits. The orbits make up that part of the drift themselves,
  so over an inertial period the particles drift with the Lagrangian mean, as
  with `:averaged`; the part of the Stokes drift from vertical excursions,
  which particles that keep their depth do not make, stays in the mean. The
  particle time step must resolve the inertial period (`f Δt ≲ 0.2`).

`use_ybj_w` and `use_3d_advection` were removed and must stay `false`.
Invalid options raise an `ArgumentError` when the configuration is built.
"""
Base.@kwdef struct ParticleConfig{T<:AbstractFloat}
    # Spatial domain for particle initialization (x_max, y_max, z_level are required)
    x_min::T = 0.0
    x_max::T
    y_min::T = 0.0
    y_max::T
    z_level::T

    # Number of particles
    nx_particles::Int = 10
    ny_particles::Int = 10

    # Physics options
    use_ybj_w::Bool = false           # Removed (must stay false); see wave_motion
    wave_motion::Symbol = :averaged   # :averaged or :instantaneous
    use_3d_advection::Bool = false    # Removed (must stay false): particles move horizontally

    # Advection timing control (times are Float64, like the simulation clock)
    particle_advec_time::Float64 = 0.0  # Start advecting particles at this time (0.0 = from beginning)

    # Integration method
    integration_method::Symbol = :rk2  # :euler, :rk2, :rk4

    # Interpolation method
    interpolation_method::InterpolationMethod = TRICUBIC  # TRILINEAR, TRICUBIC, QUINTIC

    # Horizontal boundary conditions
    periodic_x::Bool = true
    periodic_y::Bool = true

    # In-memory trajectory history (see the docstring)
    save_interval::Float64 = Inf     # History interval: Inf = no history, 0 = every step
    max_save_points::Int = 1000      # Most history records kept (per file when splitting)
    auto_split_files::Bool = false   # Automatically create new files when max_save_points is reached

    function ParticleConfig{T}(x_min, x_max, y_min, y_max, z_level,
                               nx_particles, ny_particles,
                               use_ybj_w, wave_motion, use_3d_advection,
                               particle_advec_time, integration_method,
                               interpolation_method, periodic_x, periodic_y,
                               save_interval, max_save_points,
                               auto_split_files) where T<:AbstractFloat
        all(isfinite, (x_min, x_max, y_min, y_max, z_level)) ||
            throw(ArgumentError("particle bounds and z_level must be finite"))
        x_max >= x_min || throw(ArgumentError("x_max must not be below x_min"))
        y_max >= y_min || throw(ArgumentError("y_max must not be below y_min"))
        nx_particles > 0 && ny_particles > 0 ||
            throw(ArgumentError("nx_particles and ny_particles must be positive"))
        _check_wave_motion(use_ybj_w, wave_motion)
        _check_horizontal_advection(use_3d_advection)
        _check_particle_methods(integration_method, interpolation_method)
        particle_advec_time = _time_value(particle_advec_time)
        save_interval = _time_value(save_interval)
        _check_particle_times(particle_advec_time, save_interval, max_save_points)
        return new{T}(x_min, x_max, y_min, y_max, z_level,
                      nx_particles, ny_particles,
                      use_ybj_w, wave_motion, use_3d_advection,
                      particle_advec_time, integration_method,
                      interpolation_method, periodic_x, periodic_y,
                      save_interval, max_save_points, auto_split_files)
    end
end

"""Validate the release time and history settings of a particle configuration."""
function _check_particle_times(particle_advec_time, save_interval, max_save_points)
    isfinite(particle_advec_time) ||
        throw(ArgumentError("particle_advec_time must be finite"))
    save_interval >= 0 || throw(ArgumentError(
        "save_interval must be non-negative: 0 records every step, Inf none " *
        "(got $save_interval)"))
    max_save_points > 0 ||
        throw(ArgumentError("max_save_points must be positive (got $max_save_points)"))
    return nothing
end

"""
    particles_in_box([T=Float64], z_level;
                     x_min=0, x_max, y_min=0, y_max, nx=10, ny=10, kwargs...)

Create an `nx` by `ny` particle grid at the coordinate `z_level`, with
positions stored in precision `T`. Keep the default `Float64` for long or
slow trajectories in large domains: a `Float32` position 1000 km from the
origin is rounded to about 6 cm, so steps of a few cm are rounded away.

```julia
config = particles_in_box(
    -500.0;
    x_min=first(model.grid.x_faces), x_max=last(model.grid.x_faces),
    y_min=first(model.grid.y_faces), y_max=last(model.grid.y_faces),
    nx=20, ny=20,
)
```
"""
function particles_in_box(::Type{T}, z_level::Real;
                          x_max::Real, y_max::Real,  # REQUIRED
                          x_min::Real=0.0, y_min::Real=0.0,
                          nx::Int=10, ny::Int=10,
                          kwargs...) where T<:AbstractFloat
    return ParticleConfig{T}(;
        x_min=T(x_min), x_max=T(x_max), y_min=T(y_min), y_max=T(y_max),
        z_level=T(z_level), nx_particles=nx, ny_particles=ny,
        kwargs...)
end

function particles_in_box(z_level::Real;
                          x_max::Real, y_max::Real,  # REQUIRED
                          x_min::Real=0.0, y_min::Real=0.0,
                          nx::Int=10, ny::Int=10,
                          kwargs...)
    return particles_in_box(Float64, z_level;
        x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max,
        nx=nx, ny=ny, kwargs...)
end

# Include 3D particle configuration AFTER ParticleConfig is defined
# (particle_config.jl needs to access ParticleConfig from this module)
include("particle_config.jl")
using .EnhancedParticleConfig

"""
Particle state: positions, global IDs, and the horizontal velocity at the
particles' time, with the in-memory trajectory history. Positions and
velocities live on the model's architecture (copy them with `Array` to index
them on the host when the model runs on a GPU); the IDs and the history are
host arrays.

Positions and velocities have the particles' precision `T`, but times are
`Float64`: in single precision, times of a few months are already rounded to
seconds, which would distort the time interpolation of the velocity.
"""
mutable struct ParticleState{T<:AbstractFloat}
    # Current state
    x::AbstractVector{T}
    y::AbstractVector{T}
    z::AbstractVector{T}
    id::Vector{Int}
    u::AbstractVector{T}
    v::AbstractVector{T}
    time::Float64
    np::Int

    # Trajectory history
    x_history::Vector{Vector{T}}
    y_history::Vector{Vector{T}}
    z_history::Vector{Vector{T}}
    id_history::Vector{Vector{Int}}
    time_history::Vector{Float64}

    # Net crossings of the periodic boundaries since the particles were
    # placed: a particle's continuous trajectory is at `x + wraps_x * Lx` and
    # `y + wraps_y * Ly`, while `x` and `y` stay wrapped into the domain.
    wraps_x::AbstractVector{Int32}
    wraps_y::AbstractVector{Int32}
    wraps_x_history::Vector{Vector{Int32}}
    wraps_y_history::Vector{Vector{Int32}}

    function ParticleState{T}(np::Int) where T
        ids = collect(1:np)
        new{T}(
            Vector{T}(undef, np), Vector{T}(undef, np), Vector{T}(undef, np),
            ids,
            Vector{T}(undef, np), Vector{T}(undef, np),
            0.0, np,
            Vector{T}[], Vector{T}[], Vector{T}[], Vector{Int}[], Float64[],
            zeros(Int32, np), zeros(Int32, np), Vector{Int32}[], Vector{Int32}[]
        )
    end
end

"""
The horizontal velocity that advects particles, at one time, on the model's
architecture in the particles' precision: the mean velocity (the Lagrangian
mean for `wave_motion = :averaged`; for `:instantaneous`, the Lagrangian mean
less the Stokes drift of horizontal orbits) and, for `:instantaneous` only,
the amplitude of the wave velocity, which at
time t is u = c LA_r + s LA_i and v = c LA_i - s LA_r, with c = cos(f t) and
s = sin(f t). Unused arrays are empty. `valid` is false until the snapshot
has been filled. The time is `Float64`, like the particles' time.
"""
mutable struct VelocitySnapshot{T<:AbstractFloat, A<:AbstractArray{T, 3}}
    u::A
    v::A
    LA_r::A
    LA_i::A
    time::Float64
    valid::Bool
end

function VelocitySnapshot{T}(architecture::AbstractArchitecture,
                             dims::Dims{3}=(0, 0, 0)) where T
    return VelocitySnapshot(zeros_on(architecture, T, dims...),
                            zeros_on(architecture, T, dims...),
                            zeros_on(architecture, T, 0, 0, 0),
                            zeros_on(architecture, T, 0, 0, 0), 0.0, false)
end

"""Size the arrays of `snapshot` for `dims`, the wave amplitude only if `waves`."""
function _resize_snapshot!(snapshot::VelocitySnapshot{T}, dims, waves::Bool,
                           architecture) where T
    if size(snapshot.u) != dims
        snapshot.u = zeros_on(architecture, T, dims...)
        snapshot.v = zeros_on(architecture, T, dims...)
    end
    if waves && size(snapshot.LA_r) != dims
        snapshot.LA_r = zeros_on(architecture, T, dims...)
        snapshot.LA_i = zeros_on(architecture, T, dims...)
    end
    return snapshot
end

"""
Particle tracker: configuration, particle state, and the velocity that
advects the particles, on the model's architecture.
"""
mutable struct ParticleTracker{T<:AbstractFloat, P, A<:AbstractArchitecture,
                               S<:VelocitySnapshot{T}}
    config::ParticleConfig{T}
    particles::ParticleState{T}
    # Back-reference to the owning QGYBJModel. Deliberately untyped: the model
    # stores this tracker, so a concrete parameter here would be circular.
    # Read once per advection call, never inside a per-particle loop.
    model::Any
    architecture::A

    # RuntimeGeometry information. The vertical extent is the grid's own,
    # z_bottom to z_top, which need not end at z = 0.
    nx::Int; ny::Int; nz::Int
    Lx::T; Ly::T; Lz::T
    x0::T; y0::T
    z_bottom::T; z_top::T
    dx::T; dy::T; dz::T
    # Relative precision of those bounds: the coarser of the particles' and
    # the grid's (a Float32 grid cannot store a bound such as -1000.3).
    bounds_eps::T

    # Velocity at the end of the current particle step (`current`) and at its
    # start (`previous`, kept from the end of the preceding step). Integration
    # stages interpolate linearly in time between the two.
    current::S
    previous::S
    # `:instantaneous` only: the inertial frequency of the wave phase.
    inertial_frequency::Float64

    # Whether the particles have been released (they then keep moving, even
    # when a later run's clock starts before `particle_advec_time`), and
    # whether their time has advanced since they were initialized.
    released::Bool
    advanced::Bool

    # Transform plans (for velocity computation)
    plans::P

    # In-memory history: records saved, the last one's time, the next
    # nominal deadline, and whether max_save_points has been reached.
    save_counter::Int
    last_save_time::Float64
    next_history_time::Float64
    # Time step of the run or of the last particle step, for the tolerance
    # of the release time and of the history schedule.
    time_step::Float64
    history_full::Bool

    # File splitting for large simulations
    output_file_sequence::Int          # Current file sequence number (0, 1, 2, ...)
    base_output_filename::String       # Base filename for automatic file splitting
    auto_file_splitting::Bool          # Enable automatic file splitting when max_save_points reached

    function ParticleTracker{T}(config::ParticleConfig{T}, grid::RuntimeGeometry;
                                plans=nothing, model=nothing) where T
        np = config.nx_particles * config.ny_particles
        particles = ParticleState{T}(np)

        transform_plans = plans === nothing ? plan_transforms!(grid) : plans
        architecture = grid.architecture
        current = VelocitySnapshot{T}(architecture, (grid.nz, grid.nx, grid.ny))
        previous = VelocitySnapshot{T}(architecture)

        new{T, typeof(transform_plans), typeof(architecture), typeof(current)}(
            config, particles, model, architecture,
            grid.nx, grid.ny, grid.nz,
            grid.Lx, grid.Ly, grid.Lz,
            grid.x0, grid.y0,
            first(grid.z_faces), last(grid.z_faces),
            grid.Lx/grid.nx, grid.Ly/grid.ny, grid.dz,
            max(eps(T), eps(eltype(grid.z_faces))),
            current, previous, 0.0,
            false, false,
            transform_plans,
            0, 0.0, 0.0, 0.0, false,
            0, "", false  # output_file_sequence, base_output_filename, auto_file_splitting
        )
    end
end

ParticleTracker(config::ParticleConfig{T}, grid::RuntimeGeometry; kwargs...) where T =
    ParticleTracker{T}(config, grid; kwargs...)

@inline function _periodic_offset(value::T, origin::T, extent::T) where T
    offset = mod(value - origin, extent)
    return offset >= extent ? zero(T) : offset
end

"""Move the particle positions and velocities to `architecture`."""
function _place_on_architecture!(particles::ParticleState, architecture)
    particles.x = on_architecture(architecture, particles.x)
    particles.y = on_architecture(architecture, particles.y)
    particles.z = on_architecture(architecture, particles.z)
    particles.u = on_architecture(architecture, particles.u)
    particles.v = on_architecture(architecture, particles.v)
    # A population resized since its wrap counts were made starts from zero.
    length(particles.wraps_x) == length(particles.x) ||
        (particles.wraps_x = zeros(Int32, length(particles.x)))
    length(particles.wraps_y) == length(particles.y) ||
        (particles.wraps_y = zeros(Int32, length(particles.y)))
    particles.wraps_x = on_architecture(architecture, particles.wraps_x)
    particles.wraps_y = on_architecture(architecture, particles.wraps_y)
    return particles
end

"""Give the particle positions and velocities host storage, to fill them in place."""
function _host_particle_storage!(particles::ParticleState{T}) where T
    particles.x isa Vector{T} || (particles.x = Vector{T}(Array(particles.x)))
    particles.y isa Vector{T} || (particles.y = Vector{T}(Array(particles.y)))
    particles.z isa Vector{T} || (particles.z = Vector{T}(Array(particles.z)))
    particles.u isa Vector{T} || (particles.u = Vector{T}(Array(particles.u)))
    particles.v isa Vector{T} || (particles.v = Vector{T}(Array(particles.v)))
    return particles
end

"""
    initialize_particles!(tracker, config)

Place the particles of `config` (a `ParticleConfig` or `ParticleConfig3D`) on
`tracker`, which adopts the configuration. Particles from an earlier
initialization are replaced, with their history, release, and velocity.
Every particle must lie within the grid's vertical extent: `z` is a
coordinate, negative below a lid at z = 0, not a depth.
"""
function initialize_particles!(tracker::ParticleTracker{T},
                              config::ParticleConfig{T}) where T
    # Particles of a row or column share its position only when it has one.
    (config.nx_particles == 1 || config.x_max > config.x_min) || throw(ArgumentError(
        "nx_particles = $(config.nx_particles) particles need x_max above " *
        "x_min; they would all be at x = $(config.x_min)"))
    (config.ny_particles == 1 || config.y_max > config.y_min) || throw(ArgumentError(
        "ny_particles = $(config.ny_particles) particles need y_max above " *
        "y_min; they would all be at y = $(config.y_min)"))
    particles = ParticleState{T}(config.nx_particles * config.ny_particles)
    initialize_particles_serial!(particles, config)
    return _finish_initialization!(tracker, particles, config)
end

function initialize_particles!(tracker::ParticleTracker{T},
                              config::ParticleConfig3D{T}) where T
    basic = EnhancedParticleConfig.convert_to_basic_config(config)
    particles = ParticleState{T}(0)
    initialize_particles_3d!((; particles), config)
    return _finish_initialization!(tracker, particles, basic)
end

function _wrap_initial_positions!(positions, wraps, origin, extent)
    T = eltype(positions)
    for p in eachindex(positions)
        placed = positions[p]
        wrapped = T(origin) + _periodic_offset(placed, T(origin), T(extent))
        wraps[p] = round(Int32, (placed - wrapped) / T(extent))
        positions[p] = wrapped
    end
    return positions
end

"""Validate and prepare a new population before replacing the tracker's state."""
function _finish_initialization!(tracker::ParticleTracker{T}, particles::ParticleState{T},
                                 config::ParticleConfig{T}) where T
    _check_particle_positions(tracker, particles, config)
    # New particles have crossed no boundary. One placed outside a periodic
    # domain is stored at its wrapped position, as after any step, with the
    # periods taken off counted so that its unwrapped position is where it
    # was placed.
    particles.wraps_x = zeros(Int32, length(particles.x))
    particles.wraps_y = zeros(Int32, length(particles.y))
    config.periodic_x &&
        _wrap_initial_positions!(particles.x, particles.wraps_x, tracker.x0, tracker.Lx)
    config.periodic_y &&
        _wrap_initial_positions!(particles.y, particles.wraps_y, tracker.y0, tracker.Ly)
    empty!(particles.wraps_x_history)
    empty!(particles.wraps_y_history)
    isfinite(config.save_interval) && _push_particle_history!(particles)
    _place_on_architecture!(particles, tracker.architecture)

    state = tracker.particles
    state.x, state.y, state.z = particles.x, particles.y, particles.z
    state.u, state.v, state.id = particles.u, particles.v, particles.id
    state.time, state.np = particles.time, particles.np
    state.x_history, state.y_history, state.z_history =
        particles.x_history, particles.y_history, particles.z_history
    state.id_history, state.time_history = particles.id_history, particles.time_history
    state.wraps_x, state.wraps_y = particles.wraps_x, particles.wraps_y
    state.wraps_x_history, state.wraps_y_history =
        particles.wraps_x_history, particles.wraps_y_history

    tracker.config = config
    tracker.save_counter = length(particles.time_history)
    tracker.last_save_time = particles.time
    tracker.next_history_time = particles.time
    _advance_history_deadline!(tracker)
    tracker.history_full = false
    tracker.released = false
    tracker.advanced = false
    tracker.current.valid = false
    tracker.previous.valid = false
    # New particles start a file series of their own: splitting their
    # history takes `enable_auto_file_splitting!` again.
    tracker.auto_file_splitting = false
    tracker.base_output_filename = ""
    tracker.output_file_sequence = 0
    return tracker
end

"""
Error unless every particle lies within the grid's vertical extent, and
within its horizontal extent along directions that are not periodic.
"""
function _check_particle_positions(tracker::ParticleTracker, particles::ParticleState,
                                   config::ParticleConfig)
    z_bottom, z_top = tracker.z_bottom, tracker.z_top
    precision = 4tracker.bounds_eps
    tolerance = precision * max(abs(z_bottom), abs(z_top), tracker.Lz)
    inside(value, low, high) =
        low - precision * max(abs(low), abs(high)) <= value <=
        high + precision * max(abs(low), abs(high))
    for (x, y, z) in zip(particles.x, particles.y, particles.z)
        isfinite(x) && isfinite(y) && isfinite(z) ||
            throw(ArgumentError("particle positions must be finite"))
        z_bottom - tolerance <= z <= z_top + tolerance || throw(ArgumentError(
            "a particle at z = $z lies outside the grid's vertical extent " *
            "[$z_bottom, $z_top]; z is a coordinate, not a depth"))
        config.periodic_x || inside(x, tracker.x0, tracker.x0 + tracker.Lx) ||
            throw(ArgumentError("a particle at x = $x lies outside the grid " *
                                "[$(tracker.x0), $(tracker.x0 + tracker.Lx)]"))
        config.periodic_y || inside(y, tracker.y0, tracker.y0 + tracker.Ly) ||
            throw(ArgumentError("a particle at y = $y lies outside the grid " *
                                "[$(tracker.y0), $(tracker.y0 + tracker.Ly)]"))
    end
    return nothing
end

"""
    _align_particle_time!(tracker, time, dt)

Put the particles on the time axis of a run that starts at `time` with time
step `dt`, which the tracker keeps for the tolerance of its release time and
history schedule. Between
runs the particles keep their own time, but a simulation restored with
`restore!` starts at its restart time and a new simulation at zero.
Particles not advanced since they were initialized take the start time, their
initial history record included. Particles that have moved continue on the
new time axis: their history records the positions at the start again, under
the new time, and the inertial phase of `:instantaneous` trajectories
restarts there.
"""
function _align_particle_time!(tracker::ParticleTracker, time, dt)
    particles = tracker.particles
    time = _time_value(time)
    tracker.time_step = _time_value(dt)
    old = particles.time
    if old == time
        # The deadline set before the time step was known may lie within the
        # run's tolerance of this time, which has its record already.
        isempty(particles.time_history) || last(particles.time_history) != time ||
            _advance_history_deadline!(tracker)
        return tracker
    end
    history = particles.time_history
    if !tracker.advanced
        replace!(history, old => time)
    elseif isfinite(tracker.config.save_interval) ||
           tracker.config.wave_motion === :instantaneous
        @warn "The particles were at t = $old and continue from t = $time, the " *
              "start of this run" *
              (tracker.config.wave_motion === :instantaneous ?
               ", where the inertial phase of their wave velocity restarts" : "") *
              ". To continue the original time axis, restore the last state " *
              "file with restore!(simulation, path)." maxlog=1
    end
    particles.time = time
    tracker.current.valid = false
    tracker.previous.valid = false
    if !isempty(history) && last(history) == time
        _advance_history_deadline!(tracker)
    else
        tracker.next_history_time = time
        should_save_particles(tracker) && save_particle_state!(tracker)
    end
    return tracker
end

"""
Initialize particles for serial execution.
"""
function initialize_particles_serial!(particles::ParticleState{T},
                                     config::ParticleConfig{T}) where T
    # Create uniform grid of particles
    x_range = range(config.x_min, config.x_max, length=config.nx_particles+1)[1:end-1]
    y_range = range(config.y_min, config.y_max, length=config.ny_particles+1)[1:end-1]

    idx = 1
    for y in y_range, x in x_range
        particles.x[idx] = x
        particles.y[idx] = y
        particles.z[idx] = config.z_level
        particles.id[idx] = idx
        particles.u[idx] = 0.0
        particles.v[idx] = 0.0
        idx += 1
    end

    particles.time = 0.0
    particles.np = length(particles.x)

    return particles
end

"""
    advect_particles!(tracker, state, grid, dt, current_time=nothing; f, N2, N2_profile, N2_face_profile, formulation, workspace)

Advance the particles from `current_time` (default: the particles' own time)
to `current_time + dt`. `state` is taken as the fluid state at the end of
that interval, so call this after advancing the model over it, as `run!`
does. The velocity at the start of the interval is the one kept from the
previous call, if that call ended at `current_time`; integration stages
interpolate linearly in time between the two. Without it (on the first call,
or after a gap), the end-of-interval velocity is used for the whole step.

Particles stay in place until the simulation time reaches
`particle_advec_time`, and keep moving once released. From the release time
on, their stored velocities are those of the flow at their positions.

# Keywords
The velocity diagnostic's coefficients default to those of the model that
owns the tracker (a tracker built with `ParticleTracker(config, model)` or
`initialize_particles!(model, config)`); for a tracker without a model they
default to `f = 1`, `N2 = 1`, and `YBJPlus()`.
- `f`, `N2`: Physical coefficients used by the velocity diagnostic.
- `N2_profile`: Optional cell-center N²(z) profile for nonuniform stratification.
- `N2_face_profile`: Optional upper-face N²(z) profile, used by the Stokes
  drift of `:instantaneous` trajectories.
- `formulation`: `YBJPlus()` or `YBJ()`, which fixes how the wave velocity LA
  follows from B.
- `workspace`: Optional model workspace for the velocity diagnostic's scratch.

See `ParticleConfig` for the two trajectory models, `wave_motion = :averaged`
(default) and `:instantaneous`.
"""
function advect_particles!(tracker::ParticleTracker{T},
                          state::ModelFields, grid::RuntimeGeometry, dt::Real,
                          current_time=nothing; as_stepped::Bool=false,
                          kwargs...) where T
    velocity_options = _velocity_options(tracker; kwargs...)
    particles = tracker.particles
    _place_on_architecture!(particles, tracker.architecture)
    t0 = current_time === nothing ? particles.time : _time_value(current_time)
    step = _time_value(dt)
    t1 = t0 + step
    particles.time = t0
    tracker.advanced = true
    tracker.time_step = step

    if !_released(tracker, t0)
        # Not yet released. If the particles are released by t1, keep this
        # end-of-step velocity as the start of the next step. Particles
        # released within the step move over the rest of it, from
        # `particle_advec_time` to t1; those released at t1 only take their
        # velocity there, as a run that starts at t1 does.
        if _released(tracker, t1)
            update_velocity_fields!(tracker, state, grid; time=t1, as_stepped,
                                    velocity_options...)
            release = max(t0, Float64(tracker.config.particle_advec_time))
            if t1 - release > 1e-6 * step
                previous = tracker.previous
                previous.valid = previous.valid && _same_time(previous.time, t0, step)
                _advance_particles!(tracker, release, t1 - release)
            else
                _store_particle_velocities!(tracker, t1)
            end
            tracker.released = true
        elseif _released(tracker, t1 + step)
            # The next step releases the particles, perhaps part way through:
            # keep the velocity at its start for the interpolation in time.
            update_velocity_fields!(tracker, state, grid; time=t1, as_stepped,
                                    velocity_options...)
        end
        particles.time = t1
        should_save_particles(tracker) && save_particle_state!(tracker)
        return tracker
    end
    tracker.released = true

    update_velocity_fields!(tracker, state, grid; time=t1, as_stepped,
                            velocity_options...)
    # The previous snapshot is the start of this step only if it was taken at
    # t0; otherwise the end-of-step velocity is used for the whole step.
    previous = tracker.previous
    previous.valid = previous.valid && _same_time(previous.time, t0, step)
    f = velocity_options.f
    if tracker.config.wave_motion === :instantaneous && abs(f) * step > 0.5
        @warn "Particle time step does not resolve the inertial oscillation " *
              "(f Δt = $(abs(f) * step)); instantaneous trajectories need f Δt ≲ 0.2." maxlog=1
    end

    _advance_particles!(tracker, t0, step)
    particles.time = t1
    should_save_particles(tracker) && save_particle_state!(tracker)
    return tracker
end

"""
Whether the particles move at time `t`: once released, or from
`particle_advec_time` on (up to the tolerance of the schedules for the
tracker's time step).
"""
function _released(tracker::ParticleTracker, t)
    tracker.released && return true
    return _deadline_reached(t, tracker.config.particle_advec_time,
                             tracker.time_step)
end

"""
The velocity diagnostic's coefficients given as keywords, with those of the
tracker's model as defaults, or `f = 1`, `N2 = 1`, and `YBJPlus()` for a
tracker without a model.
"""
function _velocity_options(tracker::ParticleTracker; f=nothing, N2=nothing,
                           N2_profile=nothing, N2_face_profile=nothing,
                           formulation=nothing, workspace=nothing)
    defaults = tracker.model === nothing ?
        (; f=1, N2=1, N2_profile=nothing, N2_face_profile=nothing,
           formulation=YBJPlus(), workspace=nothing) :
        _PARENT._particle_velocity_options(tracker.model)
    given = (; f, N2, N2_profile, N2_face_profile, formulation, workspace)
    return map((value, default) -> value === nothing ? default : value,
               given, defaults)
end

"""
Move every particle from `t0` to `t0 + dt` with the tracker's velocity, apply
the horizontal boundary conditions, and store each particle's velocity at its
new position and time, in one kernel on the tracker's architecture.
"""
function _advance_particles!(tracker::ParticleTracker{T}, t0, dt) where T
    particles = tracker.particles
    integrator = Val(tracker.config.integration_method)
    launch!(_advect_particles_kernel!, particles.x, (particles.np,),
            particles.x, particles.y, particles.z, particles.u, particles.v,
            particles.wraps_x, particles.wraps_y,
            _velocity_arguments(tracker, t0, dt), integrator, T(dt))
    return tracker
end

"""Store each particle's velocity at its position and the time `t`."""
function _store_particle_velocities!(tracker::ParticleTracker{T}, t) where T
    particles = tracker.particles
    _place_on_architecture!(particles, tracker.architecture)
    launch!(_particle_velocity_kernel!, particles.u, (particles.np,),
            particles.u, particles.v, particles.x, particles.y, particles.z,
            _velocity_arguments(tracker, t))
    return tracker
end

"""
Whether the snapshot time `t` is the step start `t0`, up to the rounding of
the particle time step, which a caller may give in the particles' precision.
"""
@inline _same_time(t, t0, dt) =
    abs(t - t0) <= max(dt / 100, 4 * eps(Float64) * abs(t0))

"""
    update_velocity_fields!(tracker, state, grid; time=tracker.particles.time, f, N2, N2_profile, N2_face_profile, formulation, workspace)

Store the horizontal velocity of `state` as the tracker's velocity at `time`.
The snapshot it replaces is kept as the previous one, for interpolation in
time.

- `wave_motion = :averaged`: the Lagrangian-mean velocity of the balanced flow,
  `∇⊥ψ`.
- `wave_motion = :instantaneous`: the Lagrangian mean minus the Stokes drift
  of horizontal orbits, and the amplitude of the wave velocity, whose inertial
  phase is applied at each integration stage.

The velocity is diagnosed and kept on the model's architecture. When the
tracker belongs to a model and `state` is that model's fields, the model's
operators are used. The keywords are those of [`advect_particles!`](@ref),
with the same defaults.

The velocity is diagnosed from the state's streamfunction on every call but
one: `run!` passes `as_stepped` straight after a step of the tracker's model,
whose `u` and `v` are then that velocity already.
"""
function update_velocity_fields!(tracker::ParticleTracker{T},
                                state::ModelFields, grid::RuntimeGeometry;
                                time=tracker.particles.time,
                                as_stepped::Bool=false, kwargs...) where T
    (; f, N2, N2_profile, N2_face_profile, formulation, workspace) =
        _velocity_options(tracker; kwargs...)
    config = tracker.config
    model = tracker.model
    if model !== nothing && state === getproperty(model, :fields)
        # A step leaves this velocity in the model's fields; only a run can
        # tell that nothing has written to them since.
        # Only u and v are needed: a vertical velocity the caller diagnosed
        # is left as it is.
        as_stepped && _PARENT._fields_as_stepped(model) ||
            compute_velocities!(model; compute_w=nothing)
    else
        compute_velocities!(state, grid; plans=tracker.plans, f, N2,
                            compute_w=nothing, N2_profile, N2_face_profile,
                            workspace)
    end
    instantaneous = config.wave_motion === :instantaneous

    # The current snapshot becomes the previous one; refill the other.
    tracker.current, tracker.previous = tracker.previous, tracker.current
    snapshot = tracker.current
    snapshot.valid = false
    _resize_snapshot!(snapshot, size(state.u), instantaneous, tracker.architecture)
    snapshot.u .= state.u
    snapshot.v .= state.v
    if instantaneous
        # The Lagrangian mean minus the Stokes drift of horizontal orbits:
        # particles that keep their depth make up that part of the drift
        # themselves, but not the part from vertical excursions. The drift is
        # taken from the snapshot, so the model's velocity stays the
        # Lagrangian mean.
        _PARENT.Operators._compute_wave_velocities!(state, grid;
            plans=tracker.plans, f, N2, compute_w=false,
            include_wave_velocity=false, N2_profile, N2_face_profile,
            formulation, workspace, vertical_excursions=false,
            u=snapshot.u, v=snapshot.v)
        _PARENT.Operators.wave_velocity_amplitude!(snapshot.LA_r, snapshot.LA_i,
            state, grid; plans=tracker.plans, formulation, workspace)
        tracker.inertial_frequency = Float64(f)
    end
    snapshot.time = Float64(time)
    snapshot.valid = true
    return tracker
end

"""
    interpolate_velocity_at_position(x, y, z, tracker, t=tracker.particles.time)

The horizontal velocity `(u, v)` that advects a particle at `(x, y, z)` at
time `t`, with the configured interpolation. Within the current particle step
the velocity is interpolated linearly in time between its start and its end.
With `wave_motion = :instantaneous` the wave velocity is added at the inertial
phase of `t`. The tracker must hold a velocity, recorded by a run or by
[`advect_particles!`](@ref).
"""
function interpolate_velocity_at_position(x::T, y::T, z::T,
                                        tracker::ParticleTracker{T},
                                        t=tracker.particles.time) where T
    tracker.current.valid || throw(ArgumentError(
        "the tracker holds no velocity yet: run a simulation or advance the " *
        "particles with advect_particles! first"))
    velocity = _velocity_arguments(tracker, t)
    tracker.architecture isa CPU && return _particle_velocity(x, y, z, zero(T), velocity)
    # Interpolate on the device; only the two values come back.
    result = zeros_on(tracker.architecture, T, 2)
    launch!(_point_velocity_kernel!, result, (1,), result, x, y, z, velocity)
    u, v = Array(result)
    return u, v
end

#=
Kernel-side velocity. `_velocity_arguments` packs the tracker's two snapshots
and the interpolation parameters into a named tuple of device arrays and
isbits values, which every particle kernel receives.

Kernels work in the particles' precision with fractions of the step. The
snapshot weight and inertial phase at the start and their increments over
the whole step are formed on the host in Float64. This avoids rounding large
absolute times or overflowing the inverse of a small time step.
=#

"""
The fields, snapshot weights, wave phase, and interpolation parameters for
sampling the tracker's velocity at a fraction of `step` after `t_ref`. Use a
zero `step` to sample the velocity at `t_ref` alone.
"""
function _velocity_arguments(tracker::ParticleTracker{T}, t_ref, step=0.0) where T
    config = tracker.config
    waves = config.wave_motion === :instantaneous
    fields(snapshot) = waves ? (snapshot.u, snapshot.v, snapshot.LA_r, snapshot.LA_i) :
                               (snapshot.u, snapshot.v)
    current, previous = tracker.current, tracker.previous
    t = Float64(t_ref)
    # Linear in time between the two snapshots; the current one alone when
    # there is no valid start-of-step snapshot.
    span = current.time - previous.time
    blend = previous.valid && span > 0
    θ₀ = blend ? (t - previous.time) / span : 1.0
    θ_step = blend ? step / span : 0.0
    f = tracker.inertial_frequency
    phase₀ = waves ? mod(f * t, 2π) : 0.0
    phase_step = waves ? f * step : 0.0
    z_min, z_max = tracker.z_bottom, tracker.z_top
    return (; now=fields(current), before=fields(previous),
            θ₀=T(θ₀), θ_step=T(θ_step), phase₀=T(phase₀), phase_step=T(phase_step),
            waves=Val(waves), stencil=_stencil(config.interpolation_method),
            grid_info=(dx=tracker.dx, dy=tracker.dy, dz=tracker.dz,
                       Lx=tracker.Lx, Ly=tracker.Ly, Lz=tracker.Lz,
                       z_min=z_min, z_max=z_max, z0=z_min + tracker.dz / 2),
            # The model's fields are periodic whatever the particles do at the
            # edge of the domain, so the stencil always wraps; `walls` says
            # where a particle is held at the edge instead of wrapped.
            boundaries=(periodic_x=true, periodic_y=true),
            walls=(x=!config.periodic_x, y=!config.periodic_y),
            x0=tracker.x0, y0=tracker.y0)
end

"""Stencil width of an interpolation method; `ADAPTIVE` is `TRICUBIC`."""
_stencil(method::InterpolationMethod) =
    method == TRILINEAR ? Val(2) : method == QUINTIC ? Val(6) : Val(4)

"""
Weight of the end-of-step velocity at `fraction` of the step. It is linear
between valid snapshots, and 1 when only the latest snapshot is valid.
"""
@inline _current_weight(velocity, fraction::T) where T =
    clamp(velocity.θ₀ + velocity.θ_step * fraction, zero(T), one(T))

"""
Horizontal velocity of one snapshot's `fields` at a position, with the wave
phase at `fraction` of the step. Horizontal velocities have zero
vertical derivative at the lid and the bottom, so every column is mirrored
evenly there.
"""
@inline function _snapshot_velocity(fields::NTuple{N, Any}, x, y, z, fraction,
                                    velocity) where N
    values = InterpolationSchemes._interpolate_stencil(velocity.stencil, fields,
        ntuple(_ -> 1, Val(N)), x - velocity.x0, y - velocity.y0, z,
        velocity.grid_info, velocity.boundaries)
    return _horizontal_velocity(velocity.waves, values, fraction, velocity)
end

@inline _horizontal_velocity(::Val{false}, (u, v), fraction, velocity) = (u, v)
@inline function _horizontal_velocity(::Val{true}, (u, v, LA_r, LA_i), fraction, velocity)
    # Wave velocity at time t: u + iv = e^{-ift} LA.
    s, c = sincos(velocity.phase₀ + velocity.phase_step * fraction)
    return (u + c * LA_r + s * LA_i, v + c * LA_i - s * LA_r)
end

"""
The horizontal velocity that advects a particle at `(x, y, z)` at
`fraction` of the step.
"""
@inline function _particle_velocity(x, y, z, fraction, velocity)
    θ = _current_weight(velocity, fraction)
    θ == 0 && return _snapshot_velocity(velocity.before, x, y, z, fraction, velocity)
    uc, vc = _snapshot_velocity(velocity.now, x, y, z, fraction, velocity)
    θ == 1 && return (uc, vc)
    up, vp = _snapshot_velocity(velocity.before, x, y, z, fraction, velocity)
    return (θ * uc + (1 - θ) * up, θ * vc + (1 - θ) * vp)
end

# Integration methods: one step of length dt at the fixed depth z.

@inline function _integrate(::Val{:euler}, x, y, z, dt, velocity)
    u, v = _particle_velocity(x, y, z, zero(dt), velocity)
    return x + dt * u, y + dt * v
end

@inline function _integrate(::Val{:rk2}, x0, y0, z, dt, velocity)
    u1, v1 = _particle_velocity(x0, y0, z, zero(dt), velocity)
    # Midpoint
    u2, v2 = _particle_velocity(x0 + dt / 2 * u1, y0 + dt / 2 * v1, z,
                                one(dt) / 2, velocity)
    return x0 + dt * u2, y0 + dt * v2
end

@inline function _integrate(::Val{:rk4}, x0, y0, z, dt, velocity)
    u1, v1 = _particle_velocity(x0, y0, z, zero(dt), velocity)
    u2, v2 = _particle_velocity(x0 + dt / 2 * u1, y0 + dt / 2 * v1, z,
                                one(dt) / 2, velocity)
    u3, v3 = _particle_velocity(x0 + dt / 2 * u2, y0 + dt / 2 * v2, z,
                                one(dt) / 2, velocity)
    u4, v4 = _particle_velocity(x0 + dt * u3, y0 + dt * v3, z, one(dt), velocity)
    return (x0 + dt * (u1 + 2*u2 + 2*u3 + u4) / 6,
            y0 + dt * (v1 + 2*v2 + 2*v3 + v4) / 6)
end

"""Wrap a position into a periodic domain, or clamp it into a bounded one."""
@inline function _horizontal_boundaries(x, y, velocity)
    x0, y0 = velocity.x0, velocity.y0
    Lx, Ly = velocity.grid_info.Lx, velocity.grid_info.Ly
    x = velocity.walls.x ? clamp(x, x0, x0 + Lx) : x0 + _periodic_offset(x, x0, Lx)
    y = velocity.walls.y ? clamp(y, y0, y0 + Ly) : y0 + _periodic_offset(y, y0, Ly)
    return x, y
end

# Each work item moves one particle over the step [t_ref, t_ref + dt] of
# `velocity`; z is read only, since particles keep their depth.
@kernel function _advect_particles_kernel!(x, y, @Const(z), u, v, wraps_x, wraps_y,
                                           velocity, integrator, dt)
    p = @index(Global, Linear)
    @inbounds begin
        zp = z[p]
        xf, yf = _integrate(integrator, x[p], y[p], zp, dt, velocity)
        xp, yp = _horizontal_boundaries(xf, yf, velocity)
        x[p] = xp
        y[p] = yp
        # Whole periods taken off by the wrapping, for the unwrapped position.
        # `unsafe_trunc` so that a non-finite position cannot throw in a kernel
        # (its interpolated velocity is NaN, see `_interpolate_stencil`).
        velocity.walls.x || (wraps_x[p] +=
            unsafe_trunc(Int32, round((xf - xp) / velocity.grid_info.Lx)))
        velocity.walls.y || (wraps_y[p] +=
            unsafe_trunc(Int32, round((yf - yp) / velocity.grid_info.Ly)))
        up, vp = _particle_velocity(xp, yp, zp, one(dt), velocity)
        # A particle held at a wall does not move through it: its recorded
        # velocity has no component into the wall.
        u[p] = velocity.walls.x && xp != xf ? zero(up) : up
        v[p] = velocity.walls.y && yp != yf ? zero(vp) : vp
    end
end

# The velocity at the reference time of `velocity`.
@kernel function _particle_velocity_kernel!(u, v, @Const(x), @Const(y), @Const(z),
                                            velocity)
    p = @index(Global, Linear)
    @inbounds u[p], v[p] = _particle_velocity(x[p], y[p], z[p], zero(eltype(u)),
                                              velocity)
end

@kernel function _point_velocity_kernel!(result, x, y, z, velocity)
    u, v = _particle_velocity(x, y, z, zero(x), velocity)
    @inbounds result[1] = u
    @inbounds result[2] = v
end

"""
Whether the history is split into files: after `enable_auto_file_splitting!`,
until the tracker is given new particles. The tracker's own switch decides,
not its configuration's `auto_split_files`, which a re-seeded tracker may
carry over from the particles before.
"""
_splits_files(tracker::ParticleTracker) =
    tracker.auto_file_splitting && !isempty(tracker.base_output_filename)

"""
Save current particle state to trajectory history.

If auto_split_files is enabled and max_save_points is reached, automatically
creates a new file and resets the trajectory history to continue saving.
"""
function save_particle_state!(tracker::ParticleTracker{T}) where T
    particles = tracker.particles
    
    # Check if we've reached max_save_points
    if length(particles.time_history) >= tracker.config.max_save_points
        if _splits_files(tracker)
            # Save current trajectory segment to file
            split_and_save_trajectory_segment!(tracker)
            
            # Reset trajectory history for next segment
            empty!(particles.x_history)
            empty!(particles.y_history) 
            empty!(particles.z_history)
            empty!(particles.id_history)
            empty!(particles.time_history)
            empty!(particles.wraps_x_history)
            empty!(particles.wraps_y_history)
            
            tracker.output_file_sequence += 1
        else
            if !tracker.history_full
                tracker.history_full = true
                @warn "Particle history reached max_save_points = " *
                      "$(tracker.config.max_save_points) at t = $(particles.time); " *
                      "later positions are not recorded. Raise max_save_points, " *
                      "call enable_auto_file_splitting!, or write trajectories " *
                      "with a ParticleOutputManager."
            end
            return tracker
        end
    end
    
    _push_particle_history!(particles)
    tracker.save_counter += 1
    tracker.last_save_time = particles.time
    _advance_history_deadline!(tracker)
    return tracker
end

"""Record host copies of the current positions, IDs, and time."""
function _push_particle_history!(particles::ParticleState)
    push!(particles.x_history, Array(particles.x))
    push!(particles.y_history, Array(particles.y))
    push!(particles.z_history, Array(particles.z))
    push!(particles.id_history, copy(particles.id))
    push!(particles.time_history, particles.time)
    push!(particles.wraps_x_history, Array(particles.wraps_x))
    push!(particles.wraps_y_history, Array(particles.wraps_y))
    return particles
end

"""
Set the next history deadline to the first multiple of `save_interval` after
the current time, so that late records do not delay later ones.
"""
function _advance_history_deadline!(tracker::ParticleTracker)
    interval = tracker.config.save_interval
    (isfinite(interval) && interval > 0) || return tracker
    tracker.next_history_time =
        _next_deadline(tracker.particles.time, interval, tracker.time_step)
    return tracker
end

"""
    split_and_save_trajectory_segment!(tracker)

Save current trajectory history to a sequentially numbered file and prepare for next segment.
Used internally by save_particle_state! when auto_split_files is enabled.
"""
function split_and_save_trajectory_segment!(tracker::ParticleTracker{T};
                                            extra_metadata::AbstractDict=Dict()) where T
    if isempty(tracker.particles.time_history)
        return tracker
    end
    
    # Create filename with sequence number
    base_name = tracker.base_output_filename
    if tracker.output_file_sequence == 0
        filename = "$(base_name).nc"
    else
        filename = "$(base_name)_part$(tracker.output_file_sequence).nc"
    end
    
    # Calculate time range for this segment
    start_time = tracker.particles.time_history[1]
    end_time = tracker.particles.time_history[end]
    n_points = length(tracker.particles.time_history)
    
    println("Auto-splitting: Saving trajectory segment to $filename")
    println("  Time range: $(round(start_time, digits=4)) - $(round(end_time, digits=4))")
    println("  Points: $n_points / $(tracker.config.max_save_points) (max)")
    
    # Create metadata for this segment
    metadata = Dict{Any, Any}(
        "segment_number" => tracker.output_file_sequence,
        "start_time" => start_time,
        "end_time" => end_time,
        "points_in_segment" => n_points,
        "max_points_per_file" => tracker.config.max_save_points,
        "auto_split_enabled" => true
    )
    merge!(metadata, extra_metadata)
    
    # ParticleIO is included after this module, so resolve its exported writer
    # from the parent at call time instead of capturing an undefined binding.
    writer = getfield(_PARENT, :write_particle_trajectories)
    # `enable_auto_file_splitting!` checked that the series' names are free.
    writer(filename, tracker; metadata=metadata, overwrite=true)
    println("  ✅ Successfully saved segment $(tracker.output_file_sequence)")
    
    return tracker
end

"""
    should_save_particles(tracker)

Whether the tracker's in-memory history is due a record: never for
`save_interval = Inf` (the default), every step for 0, and otherwise when a
run starts and at the multiples of `save_interval`, which late records do
not shift.
"""
function should_save_particles(tracker::ParticleTracker)
    interval = tracker.config.save_interval
    isfinite(interval) || return false
    interval > 0 || return true
    return _deadline_reached(tracker.particles.time, tracker.next_history_time,
                             tracker.time_step)
end

"""The files `base.nc` and `base_part<n>.nc` of a split series that exist."""
function _existing_segment_files(base_filename::AbstractString)
    directory = dirname(abspath(base_filename))
    isdir(directory) || return String[]
    base = basename(base_filename)
    is_segment(name) = name == "$base.nc" ||
        (startswith(name, "$(base)_part") && endswith(name, ".nc") &&
         all(isdigit, chop(name; head=length(base) + 5, tail=3)) &&
         length(name) > length(base) + 8)
    return [joinpath(directory, name) for name in readdir(directory)
            if is_segment(name) && isfile(joinpath(directory, name))]
end

"""
    enable_auto_file_splitting!(tracker, base_filename; max_points_per_file=1000,
                                overwrite=false)

Enable automatic file splitting for long particle trajectories.

When enabled, the tracker will automatically create new files when max_save_points
is reached, allowing unlimited trajectory length with manageable file sizes.
The tracker must keep a history: its configuration needs a finite
`save_interval`.

Parameters:
- tracker: ParticleTracker instance
- base_filename: Base name for output files (without .nc extension)
- max_points_per_file: Maximum trajectory points per file (default: 1000)
- overwrite: remove the files of an earlier series with this base name
  instead of raising an error (default: false)

Files created:
- "base_filename.nc" (first segment)
- "base_filename_part1.nc" (second segment)
- "base_filename_part2.nc" (third segment), etc.

Example:
```julia
using QGYBJplus.UnifiedParticleAdvection: enable_auto_file_splitting!,
                                          finalize_trajectory_files!

config = particles_in_box(-500.0; x_max=Lx, y_max=Ly, save_interval=600.0)
initialize_particles!(simulation, config)
enable_auto_file_splitting!(simulation.model.particles, "long_simulation";
                            max_points_per_file=500)

run!(simulation)   # writes long_simulation.nc, long_simulation_part1.nc, ...

# Write the final segment:
finalize_trajectory_files!(simulation.model.particles)
```
"""
function enable_auto_file_splitting!(tracker::ParticleTracker{T}, base_filename::String;
                                     max_points_per_file::Int=1000,
                                     overwrite::Bool=false) where T
    max_points_per_file > 0 ||
        throw(ArgumentError("max_points_per_file must be positive"))
    isfinite(tracker.config.save_interval) || throw(ArgumentError(
        "file splitting needs a tracker that keeps a history: give its " *
        "configuration a finite save_interval"))
    # Segments of an earlier series with this name would be replaced one by
    # one, and those past this run's last segment would be left among them.
    existing = _existing_segment_files(base_filename)
    if !isempty(existing)
        overwrite || throw(ArgumentError(
            "trajectory files of $base_filename already exist " *
            "($(join(basename.(existing), ", "))); choose another base name " *
            "or pass overwrite=true to remove them"))
        foreach(rm, existing)
    end

    # Update tracker configuration
    tracker.base_output_filename = base_filename
    tracker.auto_file_splitting = true
    tracker.output_file_sequence = 0

    # Create new config with updated max_save_points and auto_split_files
    # Use keyword arguments as ParticleConfig uses @kwdef
    old_config = tracker.config
    new_config = ParticleConfig{T}(
        use_ybj_w = old_config.use_ybj_w,
        x_min = old_config.x_min,
        x_max = old_config.x_max,
        y_min = old_config.y_min,
        y_max = old_config.y_max,
        z_level = old_config.z_level,
        nx_particles = old_config.nx_particles,
        ny_particles = old_config.ny_particles,
        wave_motion = old_config.wave_motion,
        use_3d_advection = old_config.use_3d_advection,
        particle_advec_time = old_config.particle_advec_time,
        integration_method = old_config.integration_method,
        interpolation_method = old_config.interpolation_method,
        periodic_x = old_config.periodic_x,
        periodic_y = old_config.periodic_y,
        save_interval = old_config.save_interval,
        max_save_points = max_points_per_file,
        auto_split_files = true
    )

    tracker.config = new_config

    println("✅ Auto file splitting enabled:")
    println("  Base filename: $base_filename")
    println("  Max points per file: $max_points_per_file")
    println("  Files will be created: $(base_filename).nc, $(base_filename)_part1.nc, ...")

    return tracker
end

"""
    finalize_trajectory_files!(tracker; final_metadata=Dict())

Save final trajectory segment for auto-splitting trackers.

Call this at the end of long simulations to ensure the final trajectory 
segment is saved to file. `final_metadata` is added to that file's global
attributes.
"""
function finalize_trajectory_files!(tracker::ParticleTracker; final_metadata::Dict=Dict())
    if !_splits_files(tracker) || isempty(tracker.particles.time_history)
        return tracker
    end
    
    println("Finalizing trajectory files...")
    
    # Save final segment
    split_and_save_trajectory_segment!(tracker; extra_metadata=final_metadata)
    
    total_files = tracker.output_file_sequence + 1
    total_points = tracker.save_counter
    
    println("✅ Trajectory finalization complete:")
    println("  Total files created: $total_files")
    println("  Total trajectory points: $total_points")
    println("  Average points per file: $(round(total_points/total_files, digits=1))")
    
    return tracker
end

end # module UnifiedParticleAdvection

using .UnifiedParticleAdvection
