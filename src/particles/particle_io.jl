"""
Particle I/O module for saving and loading particle trajectories.

Handles NetCDF output of particle trajectories with proper metadata.
Supports saving to a dedicated `particles/` directory with configurable
iteration-based intervals.

Key Features:
- ParticleOutputManager: Manages automatic saving at regular intervals
- Separate `particles/` directory for organized output
- Multiple output modes: snapshots, trajectories, streaming
- Automatic file creation and directory management
"""

module ParticleIO

using Dates
using NCDatasets
using ..UnifiedParticleAdvection: ParticleTracker, ParticleState, ParticleConfig

# NCDatasets is always available since it's a required dependency (using NCDatasets above)
const HAS_NCDS = true

const _UNITS_CONVENTION = parentmodule(@__MODULE__)._UNITS_CONVENTION
const _next_deadline = parentmodule(@__MODULE__)._next_deadline
const _deadline_reached = parentmodule(@__MODULE__)._deadline_reached
const _time_value = parentmodule(@__MODULE__)._time_value
const _existing_output_file = parentmodule(@__MODULE__)._existing_output_file
const _write_atomically = parentmodule(@__MODULE__)._write_atomically
const _iteration_attribute = parentmodule(@__MODULE__)._iteration_attribute

export write_particle_trajectories, read_particle_trajectories,
       write_particle_snapshot, create_particle_output_file,
       write_particle_trajectories_by_zlevel,
       # New exports for managed output
       ParticleOutputManager, setup_particle_output!,
       should_save_particles, save_particle_positions!,
       finalize_particle_output!

function _dim_length(ds, name::String)
    dim = ds.dim[name]
    return length(dim)
end

"""
Positions along a periodic direction without the wrapping into the domain:
`position + wraps * period`, the continuous trajectory. A wrap count of
another length (a state not yet advected) counts as zero.
"""
function _unwrapped(position::AbstractVector, wraps, period)
    counts = Array(wraps)
    length(counts) == length(position) || return copy(position)
    return position .+ counts .* period
end

"""
Host copies of the particle IDs, positions (wrapped into the domain, and
unwrapped), and horizontal velocities.
"""
function _particle_snapshot(tracker::ParticleTracker)
    particles = tracker.particles
    return (
        ids = copy(particles.id),
        x = Array(particles.x),
        y = Array(particles.y),
        z = Array(particles.z),
        u = Array(particles.u),
        v = Array(particles.v),
        x_unwrapped = _unwrapped(Array(particles.x), particles.wraps_x, tracker.Lx),
        y_unwrapped = _unwrapped(Array(particles.y), particles.wraps_y, tracker.Ly)
    )
end

"""
Write the user's `metadata` as global attributes of `ds`. NetCDF has no
Boolean or symbol attributes: a `Bool` is stored as 0 or 1 and a `Symbol` as
its name.
"""
function _write_metadata!(ds, metadata)
    for (key, value) in metadata
        ds.attrib[string(key)] = _attribute_value(value)
    end
    return ds
end

"""
Record how the stored x and y relate to the domain: positions in a periodic
direction are wrapped into `[origin, origin + period)`, so a trajectory that
leaves one side of the domain reappears at the other.
"""
function _write_domain_attributes!(ds, domain)
    ds.attrib["periodic_x"] = Int(domain.config.periodic_x)
    ds.attrib["periodic_y"] = Int(domain.config.periodic_y)
    ds.attrib["x_origin"] = Float64(domain.x0)
    ds.attrib["y_origin"] = Float64(domain.y0)
    ds.attrib["x_period"] = Float64(domain.Lx)
    ds.attrib["y_period"] = Float64(domain.Ly)
    ds.attrib["position_convention"] =
        "x and y are wrapped into [origin, origin + period) in periodic " *
        "directions; x_unwrapped and y_unwrapped follow each trajectory " *
        "across the boundary"
    return ds
end

"""
Refuse to replace an existing file unless `overwrite`, as the
`ParticleOutputManager` does.
"""
function _check_standalone_target(filename, overwrite::Bool)
    _existing_output_file(filename) && !overwrite && throw(ArgumentError(
        "particle output $filename already exists; choose another name or " *
        "pass overwrite=true to replace it"))
    return filename
end

_attribute_value(value::Bool) = Int(value)
_attribute_value(value::Symbol) = String(value)
_attribute_value(value) = value

#=
================================================================================
                    PARTICLE OUTPUT MANAGER
================================================================================
Manages automatic particle position saving at regular iteration intervals.
Creates a dedicated `particles/` subdirectory for organized output.
================================================================================
=#

function _check_file_prefix(prefix)
    # Collision checks and the snapshot summary enumerate one directory.
    (isempty(prefix) || basename(prefix) != prefix || occursin('\\', prefix) ||
     occursin('\0', prefix)) && throw(ArgumentError(
        "file_prefix must be a nonempty filename prefix without a directory"))
end

"""
    ParticleOutputManager(output_dir; save_interval_iter=0,
                          save_interval_time=0,
                          output_mode=:trajectory,
                          file_prefix="particles",
                          overwrite=false)

Schedule particle NetCDF output under `output_dir/particles` at the
multiples of `save_interval_iter` iterations (like an `IterationInterval`) or
of `save_interval_time` in the model's time units (from t = 0, like a
`TimeInterval`), so a restored run saves at the same iterations or times as
the original one: give one of them; the iteration interval wins when both
are positive. `output_mode` may
be:

- `:trajectory`: one file, `<prefix>_trajectory.nc`, written when the run ends;
- `:streaming`: one file, `<prefix>_stream.nc`, extended at every save, so a
  run that is killed keeps the trajectories saved so far;
- `:snapshots`: one file per save, `<prefix>_<iteration>.nc`, with the
  iteration padded to 8 digits so that the names sort in time order.

Each record holds the particle positions and their velocities at the
recorded time. Times are `Float64`; positions and velocities are stored in
the manager's precision, `T` in `ParticleOutputManager{T}` (`Float32` or the
default `Float64`). `file_prefix` must contain no directory separators.
Existing files of the same mode and prefix raise an error unless
`overwrite=true`. A restored simulation starts new trajectories because
restart files omit particle positions. Choose another directory or prefix,
or pass `overwrite=true`.

Pass the manager as `particle_output` when constructing a
[`QGYBJplus.Simulation`](@ref).
The simulation writes initial, scheduled, and final particle states and closes
the manager when its run ends, so each manager serves one run: give a new
simulation a new manager.
"""
mutable struct ParticleOutputManager{T<:AbstractFloat}
    # Directory configuration
    output_dir::String
    particle_dir::String

    # Save interval configuration (times are Float64, like the simulation clock)
    save_interval_iter::Int          # Save every N iterations (0 = use time)
    save_interval_time::Float64      # Save every T time units (0 = use iterations)

    # Output mode
    output_mode::Symbol              # :snapshots, :trajectory, :streaming
    file_prefix::String              # Prefix for output files
    overwrite::Bool                  # Remove existing files instead of failing

    # Current state
    current_file::String             # Current output file path
    save_count::Int                  # Number of saves performed
    last_save_iter::Int              # Last iteration saved
    last_save_time::Float64          # Last time saved
    next_save_time::Float64          # Next nominal time-based deadline
    time_step::Float64               # Time step of the run (schedule tolerance)

    # Accumulated data (for trajectory mode)
    time_series::Vector{Float64}
    x_series::Vector{Vector{T}}
    y_series::Vector{Vector{T}}
    z_series::Vector{Vector{T}}
    u_series::Vector{Vector{T}}
    v_series::Vector{Vector{T}}
    xu_series::Vector{Vector{T}}     # Positions not wrapped into the domain
    yu_series::Vector{Vector{T}}
    particle_ids::Vector{Int}

    # ModelFields flags
    initialized::Bool
    global_particle_count::Int
    closed::Bool

    function ParticleOutputManager{T}(output_dir::AbstractString;
                                      save_interval_iter::Integer=0,
                                      save_interval_time::Real=0,
                                      output_mode::Symbol=:trajectory,
                                      file_prefix::AbstractString="particles",
                                      overwrite::Bool=false) where T
        save_interval_iter >= 0 ||
            throw(ArgumentError("save_interval_iter must be non-negative"))
        isfinite(save_interval_time) && save_interval_time >= 0 ||
            throw(ArgumentError("save_interval_time must be finite and non-negative"))
        # No default schedule suits every run: a time interval means seconds
        # in a dimensional run and model units in a nondimensional one, and
        # saving every step can exhaust memory in :trajectory mode.
        save_interval_iter > 0 || save_interval_time > 0 ||
            throw(ArgumentError("give a positive save_interval_iter or save_interval_time"))
        output_dir = String(output_dir)
        file_prefix = String(file_prefix)
        save_interval_time = _time_value(save_interval_time)
        output_mode in (:snapshots, :trajectory, :streaming) ||
            throw(ArgumentError(
                "output_mode must be :snapshots, :trajectory, or :streaming"))
        isempty(output_dir) &&
            throw(ArgumentError("particle output directory cannot be empty"))
        _check_file_prefix(file_prefix)
        # Create particles subdirectory
        particle_dir = joinpath(output_dir, "particles")

        new{T}(
            output_dir,
            particle_dir,
            save_interval_iter,
            save_interval_time,
            output_mode,
            file_prefix,
            overwrite,
            "",                      # current_file (set during initialization)
            0,                       # save_count
            0,                       # last_save_iter
            0.0,                     # last_save_time
            save_interval_time,      # next_save_time
            0.0,                     # time_step (set when a run is set up)
            Float64[],               # time_series
            Vector{T}[],             # x_series
            Vector{T}[],             # y_series
            Vector{T}[],             # z_series
            Vector{T}[],             # u_series
            Vector{T}[],             # v_series
            Vector{T}[],             # xu_series
            Vector{T}[],             # yu_series
            Int[],                   # particle_ids
            false,                   # initialized
            0,                       # global_particle_count
            false                    # closed
        )
    end
end

# Convenience constructor
ParticleOutputManager(output_dir::AbstractString; kwargs...) =
    ParticleOutputManager{Float64}(output_dir; kwargs...)

"""
    setup_particle_output!(manager, tracker)

Initialize the particle output manager and create the output directory.

# Arguments
- `manager`: ParticleOutputManager instance
- `tracker`: ParticleTracker instance
"""
function setup_particle_output!(manager::ParticleOutputManager{T},
                                tracker::ParticleTracker{S}) where {T,S}

    manager.closed && error("cannot reuse a finalized particle output manager")
    manager.initialized && return manager
    np_global = tracker.particles.np

    # Create particles directory
    if !isdir(manager.particle_dir)
        mkpath(manager.particle_dir)
        println("Created particle output directory: $(manager.particle_dir)")
    end
    existing = _check_existing_particle_files(manager)

    # Set up initial file based on output mode
    if manager.output_mode == :streaming
        # Create streaming file with unlimited time dimension
        filename = joinpath(manager.particle_dir, "$(manager.file_prefix)_stream.nc")
        create_streaming_particle_file!(manager, tracker; np_global, filename)
        manager.current_file = filename
    elseif manager.output_mode == :trajectory
        # Keep the previous file until the replacement is complete.
        manager.current_file = joinpath(manager.particle_dir,
                                        "$(manager.file_prefix)_trajectory.nc")
    else
        foreach(rm, existing)
    end
    # Snapshot mode creates individual files per save

    manager.global_particle_count = np_global
    manager.initialized = true
    return manager
end

"""Whether `name` is a snapshot file `<prefix>_<digits>.nc`."""
function _is_snapshot_name(name::AbstractString, prefix::AbstractString)
    startswith(name, prefix * "_") && endswith(name, ".nc") || return false
    number = chop(name; head=length(prefix) + 1, tail=3)
    return !isempty(number) && all(isdigit, number)
end

"""The files this manager's mode and prefix would write that already exist."""
function _existing_particle_files(manager::ParticleOutputManager)
    isdir(manager.particle_dir) || return String[]
    prefix = manager.file_prefix
    names = if manager.output_mode == :trajectory
        ["$(prefix)_trajectory.nc"]
    elseif manager.output_mode == :streaming
        ["$(prefix)_stream.nc"]
    else
        [filter(name -> _is_snapshot_name(name, prefix),
                readdir(manager.particle_dir));
         "$(prefix)_summary.txt"]
    end
    return filter(_existing_output_file, joinpath.(manager.particle_dir, names))
end

function _check_particle_format(manager::ParticleOutputManager{T}) where T
    _check_file_prefix(manager.file_prefix)
    T in (Float32, Float64) || throw(ArgumentError(
        "particle NetCDF output requires Float32 or Float64 (got $T)"))
end

"""Error, changing no file, when existing files are in the way of `manager`."""
function _check_existing_particle_files(manager::ParticleOutputManager)
    _check_particle_format(manager)
    existing = _existing_particle_files(manager)
    isempty(existing) || manager.overwrite || throw(ArgumentError(
        "particle output $(join(basename.(existing), ", ")) already exists in " *
        "$(manager.particle_dir); choose another directory or prefix, or pass " *
        "overwrite=true to replace it"))
    return existing
end

# A manager can be initialized well before the first snapshot or the
# trajectory write. Check the actual destination again at write time.
function _check_particle_target(manager, filename)
    _check_particle_format(manager)
    _existing_output_file(filename) && !manager.overwrite &&
        throw(ArgumentError("particle output $filename already exists"))
end

"""
    should_save_particles(manager, iteration, time) -> Bool

Whether the particles are due a record at `iteration` and `time`: at the
multiples of `save_interval_iter`, or once `time` reaches the next multiple of
`save_interval_time` (up to the tolerance of the schedules for the time step
of the manager's run).
"""
function should_save_particles(manager::ParticleOutputManager{T},
                               iteration::Int, time::Real) where T
    if !manager.initialized
        return false
    end
    manager.closed && return false

    # Check iteration-based interval
    if manager.save_interval_iter > 0
        return iteration != manager.last_save_iter &&
               iteration % manager.save_interval_iter == 0
    end

    # Check time-based interval
    if manager.save_interval_time > 0
        return _deadline_reached(_time_value(time), manager.next_save_time,
                                 manager.time_step)
    end

    return false
end

"""
    save_particle_positions!(manager, tracker, iteration, time)

Save current particle positions based on the output mode.

# Arguments
- `manager`: ParticleOutputManager instance
- `tracker`: ParticleTracker with current particle positions
- `iteration`: Current simulation iteration
- `time`: Current simulation time
"""
function save_particle_positions!(manager::ParticleOutputManager{T},
                                  tracker::ParticleTracker{S},
                                  iteration::Int, time::Real) where {T,S}
    manager_time = _time_value(time)
    data = _particle_snapshot(tracker)

    if isempty(manager.particle_ids)
        manager.particle_ids = data.ids
    elseif manager.particle_ids != data.ids
        @warn "Particle ID ordering changed between saves; updating output ordering"
        manager.particle_ids = data.ids
    end

    if manager.output_mode == :snapshots
        # Save individual snapshot file
        save_particle_snapshot!(manager, tracker, iteration, manager_time; data=data)

    elseif manager.output_mode == :trajectory
        # Accumulate in memory
        push!(manager.time_series, manager_time)
        push!(manager.x_series, T.(data.x))
        push!(manager.y_series, T.(data.y))
        push!(manager.xu_series, T.(data.x_unwrapped))
        push!(manager.yu_series, T.(data.y_unwrapped))
        push!(manager.z_series, T.(data.z))
        push!(manager.u_series, T.(data.u))
        push!(manager.v_series, T.(data.v))

    elseif manager.output_mode == :streaming
        # Append to streaming file
        append_to_streaming_file!(manager, tracker, manager_time; data=data)
    end

    manager.save_count += 1
    manager.last_save_iter = iteration
    manager.last_save_time = manager_time
    if manager.save_interval_iter == 0 && manager.save_interval_time > 0
        manager.next_save_time =
            _next_deadline(manager_time, manager.save_interval_time,
                           manager.time_step)
    end

    return manager
end

"""
    save_particle_snapshot!(manager, tracker, iteration, time)

Save a single snapshot file with current particle positions.
"""
function save_particle_snapshot!(manager::ParticleOutputManager{T},
                                 tracker::ParticleTracker{S},
                                 iteration::Int, time::Real;
                                 data=nothing) where {T,S}
    data === nothing && (data = _particle_snapshot(tracker))
    ids, x, y, z, u, v = data.ids, data.x, data.y, data.z, data.u, data.v

    # Create filename with iteration number, padded so names sort in time order
    filename = joinpath(manager.particle_dir,
                       "$(manager.file_prefix)_$(lpad(iteration, 8, '0')).nc")
    _check_particle_target(manager, filename)

    HAS_NCDS || error("NCDatasets not available")

    _write_atomically(filename; format=:netcdf4) do ds
        # Define dimensions
        ds.dim["particle"] = length(ids)

        # Create variables
        defVar_particle = NCDatasets.defVar(ds, "particle", Int, ("particle",))
        defVar_x = NCDatasets.defVar(ds, "x", T, ("particle",))
        defVar_y = NCDatasets.defVar(ds, "y", T, ("particle",))
        defVar_xu = NCDatasets.defVar(ds, "x_unwrapped", T, ("particle",))
        defVar_yu = NCDatasets.defVar(ds, "y_unwrapped", T, ("particle",))
        defVar_z = NCDatasets.defVar(ds, "z", T, ("particle",))
        defVar_u = NCDatasets.defVar(ds, "u", T, ("particle",))
        defVar_v = NCDatasets.defVar(ds, "v", T, ("particle",))

        # Fill data
        defVar_particle[:] = ids
        defVar_x[:] = x
        defVar_y[:] = y
        defVar_xu[:] = data.x_unwrapped
        defVar_yu[:] = data.y_unwrapped
        defVar_z[:] = z
        defVar_u[:] = u
        defVar_v[:] = v

        # Set variable attributes
        defVar_x.attrib["long_name"] = "x position"
        defVar_y.attrib["long_name"] = "y position"
        defVar_xu.attrib["long_name"] = "x position, not wrapped into the domain"
        defVar_yu.attrib["long_name"] = "y position, not wrapped into the domain"
        defVar_z.attrib["long_name"] = "z position"
        defVar_u.attrib["long_name"] = "x velocity at the recorded time"
        defVar_v.attrib["long_name"] = "y velocity at the recorded time"

        # Global attributes
        ds.attrib["title"] = "QG-YBJ Particle Snapshot"
        ds.attrib["units_convention"] = _UNITS_CONVENTION
        ds.attrib["created_at"] = string(now())
        ds.attrib["time"] = time
        ds.attrib["iteration"] = _iteration_attribute(iteration)
        ds.attrib["number_of_particles"] = length(ids)
        ds.attrib["integration_method"] = string(tracker.config.integration_method)
        ds.attrib["wave_motion"] = String(tracker.config.wave_motion)
        _write_domain_attributes!(ds, tracker)
    end

    return filename
end

"""
    create_streaming_particle_file!(manager, tracker)

Create NetCDF file for streaming particle output with unlimited time dimension.
"""
function create_streaming_particle_file!(manager::ParticleOutputManager{T},
                                         tracker::ParticleTracker{S};
                                         np_global::Int=tracker.particles.np,
                                         filename=manager.current_file) where {T,S}
    particle_ids = isempty(manager.particle_ids) ? collect(1:np_global) :
                   manager.particle_ids

    HAS_NCDS || error("NCDatasets not available")

    _write_atomically(filename; format=:netcdf4) do ds
        # Define dimensions (time is unlimited)
        ds.dim["particle"] = np_global
        ds.dim["time"] = Inf

        # Create coordinate variables
        defVar_particle = NCDatasets.defVar(ds, "particle", Int, ("particle",))
        defVar_time = NCDatasets.defVar(ds, "time", Float64, ("time",))

        # Create trajectory variables
        defVar_x = NCDatasets.defVar(ds, "x", T, ("particle", "time"))
        defVar_y = NCDatasets.defVar(ds, "y", T, ("particle", "time"))
        defVar_xu = NCDatasets.defVar(ds, "x_unwrapped", T, ("particle", "time"))
        defVar_yu = NCDatasets.defVar(ds, "y_unwrapped", T, ("particle", "time"))
        defVar_z = NCDatasets.defVar(ds, "z", T, ("particle", "time"))
        defVar_u = NCDatasets.defVar(ds, "u", T, ("particle", "time"))
        defVar_v = NCDatasets.defVar(ds, "v", T, ("particle", "time"))

        # Fill particle IDs
        defVar_particle[:] = particle_ids

        # Set variable attributes
        defVar_particle.attrib["long_name"] = "particle identifier"
        defVar_time.attrib["long_name"] = "time"

        defVar_x.attrib["long_name"] = "x position"
        defVar_y.attrib["long_name"] = "y position"
        defVar_xu.attrib["long_name"] = "x position, not wrapped into the domain"
        defVar_yu.attrib["long_name"] = "y position, not wrapped into the domain"
        defVar_z.attrib["long_name"] = "z position"
        defVar_u.attrib["long_name"] = "x velocity at the recorded time"
        defVar_v.attrib["long_name"] = "y velocity at the recorded time"

        # Global attributes
        ds.attrib["title"] = "QG-YBJ Particle Trajectories (Streaming)"
        ds.attrib["units_convention"] = _UNITS_CONVENTION
        ds.attrib["created_at"] = string(now())
        ds.attrib["number_of_particles"] = np_global
        ds.attrib["output_mode"] = "streaming"
        ds.attrib["integration_method"] = string(tracker.config.integration_method)
        ds.attrib["wave_motion"] = String(tracker.config.wave_motion)
        _write_domain_attributes!(ds, tracker)
    end

    manager.particle_ids = particle_ids
    println("Created streaming particle file: $filename")

    return filename
end

"""
    append_to_streaming_file!(manager, tracker, time)

Append current particle positions to streaming NetCDF file.
"""
function append_to_streaming_file!(manager::ParticleOutputManager{T},
                                   tracker::ParticleTracker{S}, time::Real;
                                   data=nothing) where {T,S}
    data === nothing && (data = _particle_snapshot(tracker))
    ids, x, y, z, u, v = data.ids, data.x, data.y, data.z, data.u, data.v
    if isempty(manager.particle_ids)
        manager.particle_ids = ids
    end
    filename = manager.current_file

    HAS_NCDS || error("NCDatasets not available")

    NCDatasets.Dataset(filename, "a") do ds
        # Get current time index
        current_size = length(ds["time"])
        new_idx = current_size + 1

        # Append data
        ds["time"][new_idx] = time
        if haskey(ds, "particle")
            ds["particle"][:] = manager.particle_ids
        end
        ds["x"][:, new_idx] = x
        ds["y"][:, new_idx] = y
        ds["x_unwrapped"][:, new_idx] = data.x_unwrapped
        ds["y_unwrapped"][:, new_idx] = data.y_unwrapped
        ds["z"][:, new_idx] = z
        ds["u"][:, new_idx] = u
        ds["v"][:, new_idx] = v
    end

    return manager
end

"""
    finalize_particle_output!(manager, tracker; metadata=Dict())

Finalize particle output and write any accumulated data.

For trajectory mode, writes all accumulated positions to the output file.
For streaming mode, updates file metadata.
For snapshot mode, writes a summary file.

`metadata` is stored as global attributes of the trajectory or streaming
file, and listed in the summary of a snapshot series.
"""
function finalize_particle_output!(manager::ParticleOutputManager{T},
                                   tracker::ParticleTracker{S};
                                   metadata::Dict=Dict()) where {T,S}
    manager.closed && return manager
    if !manager.initialized
        manager.closed = true
        return manager
    end

    try
        println("\nFinalizing particle output...")
        println("  Output directory: $(manager.particle_dir)")
        println("  Output mode: $(manager.output_mode)")
        println("  Total saves: $(manager.save_count)")

        if manager.output_mode == :trajectory && !isempty(manager.time_series)
            # Write accumulated trajectory data
            write_accumulated_trajectories!(manager, tracker; metadata=metadata)

        elseif manager.output_mode == :streaming
            # Update streaming file metadata
            update_streaming_metadata!(manager; metadata)

        elseif manager.output_mode == :snapshots
            # Write summary file for snapshots
            write_snapshot_summary!(manager, tracker; metadata)
        end

        println("Particle output finalized successfully")
    finally
        manager.closed = true
    end

    return manager
end

"""
    write_accumulated_trajectories!(manager, tracker; metadata=Dict())

Write accumulated trajectory data to NetCDF file.
"""
function write_accumulated_trajectories!(manager::ParticleOutputManager{T},
                                         tracker::ParticleTracker{S};
                                         metadata::Dict=Dict()) where {T,S}
    filename = manager.current_file
    _check_particle_target(manager, filename)
    np = length(manager.x_series[1])
    nt = length(manager.time_series)
    ids = isempty(manager.particle_ids) ? collect(1:np) : manager.particle_ids
    if length(ids) != np
        @warn "Particle ID length ($(length(ids))) does not match trajectory data size ($np); using sequential IDs"
        ids = collect(1:np)
    end

    println("  Writing $(nt) time points for $(np) particles...")

    HAS_NCDS || error("NCDatasets not available")

    _write_atomically(filename; format=:netcdf4) do ds
        # Define dimensions
        ds.dim["particle"] = np
        ds.dim["time"] = nt

        # Create coordinate variables
        defVar_particle = NCDatasets.defVar(ds, "particle", Int, ("particle",))
        defVar_time = NCDatasets.defVar(ds, "time", Float64, ("time",))

        # Create trajectory variables
        defVar_x = NCDatasets.defVar(ds, "x", T, ("particle", "time"))
        defVar_y = NCDatasets.defVar(ds, "y", T, ("particle", "time"))
        defVar_xu = NCDatasets.defVar(ds, "x_unwrapped", T, ("particle", "time"))
        defVar_yu = NCDatasets.defVar(ds, "y_unwrapped", T, ("particle", "time"))
        defVar_z = NCDatasets.defVar(ds, "z", T, ("particle", "time"))
        defVar_u = NCDatasets.defVar(ds, "u", T, ("particle", "time"))
        defVar_v = NCDatasets.defVar(ds, "v", T, ("particle", "time"))

        # Fill coordinate data
        defVar_particle[:] = ids
        defVar_time[:] = manager.time_series

        # Fill trajectory data
        for (t_idx, _) in enumerate(manager.time_series)
            defVar_x[:, t_idx] = manager.x_series[t_idx]
            defVar_y[:, t_idx] = manager.y_series[t_idx]
            defVar_xu[:, t_idx] = manager.xu_series[t_idx]
            defVar_yu[:, t_idx] = manager.yu_series[t_idx]
            defVar_z[:, t_idx] = manager.z_series[t_idx]
            defVar_u[:, t_idx] = manager.u_series[t_idx]
            defVar_v[:, t_idx] = manager.v_series[t_idx]
        end

        # Set variable attributes
        defVar_particle.attrib["long_name"] = "particle identifier"
        defVar_time.attrib["long_name"] = "time"

        defVar_x.attrib["long_name"] = "x position"
        defVar_y.attrib["long_name"] = "y position"
        defVar_xu.attrib["long_name"] = "x position, not wrapped into the domain"
        defVar_yu.attrib["long_name"] = "y position, not wrapped into the domain"
        defVar_z.attrib["long_name"] = "z position"
        defVar_u.attrib["long_name"] = "x velocity at the recorded time"
        defVar_v.attrib["long_name"] = "y velocity at the recorded time"

        # Global attributes
        ds.attrib["title"] = "QG-YBJ Particle Trajectories"
        ds.attrib["units_convention"] = _UNITS_CONVENTION
        ds.attrib["created_at"] = string(now())
        ds.attrib["number_of_particles"] = np
        ds.attrib["number_of_timesteps"] = nt
        ds.attrib["start_time"] = manager.time_series[1]
        ds.attrib["end_time"] = manager.time_series[end]
        ds.attrib["output_mode"] = "trajectory"
        ds.attrib["integration_method"] = string(tracker.config.integration_method)
        ds.attrib["wave_motion"] = String(tracker.config.wave_motion)
        _write_domain_attributes!(ds, tracker)
        _write_metadata!(ds, metadata)
    end

    println("  Trajectory file written: $filename")

    return manager
end

"""
    update_streaming_metadata!(manager; metadata=Dict())

Update metadata in streaming file after simulation, adding the user's
`metadata` as global attributes.
"""
function update_streaming_metadata!(manager::ParticleOutputManager;
                                    metadata::AbstractDict=Dict())
    filename = manager.current_file

    HAS_NCDS || error("NCDatasets not available")

    NCDatasets.Dataset(filename, "a") do ds
        nt = length(ds["time"])
        times = Array(ds["time"][:])

        _write_metadata!(ds, metadata)
        ds.attrib["finalized_at"] = string(now())
        ds.attrib["number_of_timesteps"] = nt
        if nt > 0
            ds.attrib["start_time"] = times[1]
            ds.attrib["end_time"] = times[end]
        end
    end

    println("  Streaming file metadata updated: $filename")

    return manager
end

"""
    write_snapshot_summary!(manager, tracker; metadata=Dict())

Write summary file listing all snapshot files, and the user's `metadata`.
"""
function write_snapshot_summary!(manager::ParticleOutputManager, tracker::ParticleTracker;
                                 metadata::AbstractDict=Dict())
    summary_file = joinpath(manager.particle_dir, "$(manager.file_prefix)_summary.txt")
    _check_particle_target(manager, summary_file)
    np_global = manager.global_particle_count

    open(summary_file, "w") do f
        println(f, "QG-YBJ Particle Snapshot Summary")
        println(f, "================================")
        println(f, "Created: $(now())")
        println(f, "Number of particles: $np_global")
        println(f, "Number of snapshots: $(manager.save_count)")
        println(f, "Output directory: $(manager.particle_dir)")
        println(f, "")
        println(f, "Integration method: $(tracker.config.integration_method)")
        println(f, "Wave motion: $(tracker.config.wave_motion)")
        if !isempty(metadata)
            println(f, "")
            println(f, "Metadata:")
            for key in sort!(collect(keys(metadata)); by=string)
                println(f, "  $key: $(metadata[key])")
            end
        end
        println(f, "")
        println(f, "Files:")

        # List snapshot files in iteration order
        prefix = manager.file_prefix
        files = filter(name -> _is_snapshot_name(name, prefix),
                       readdir(manager.particle_dir))
        iteration(name) = parse(Int, chop(name; head=length(prefix) + 1, tail=3))
        for file in sort(files; by=iteration)
            println(f, "  $file")
        end
    end

    println("  Snapshot summary written: $summary_file")

    return manager
end

# Complete-trajectory output

"""
    write_particle_trajectories(filename, tracker; metadata=Dict(), overwrite=false)

Write the tracker's in-memory trajectory history to a NetCDF file. The
tracker keeps that history only when its configuration sets `save_interval`.
During a simulation a [`ParticleOutputManager`](@ref) writes trajectories
instead; its `:streaming` mode does so without holding them in memory.

An existing `filename` is an error unless `overwrite=true`. The file is
written whole or not at all. Positions in a periodic direction are wrapped
into the domain in `x` and `y`; `x_unwrapped` and `y_unwrapped` hold the
continuous trajectories.
"""
function write_particle_trajectories(filename::String, tracker::ParticleTracker;
                                    metadata::Dict=Dict(), overwrite::Bool=false)
    return _write_particle_trajectories(filename, tracker.particles, tracker.config;
                                        metadata, overwrite, domain=tracker)
end

function write_particle_trajectories(filename::String, tracker::NamedTuple;
                                    metadata::Dict=Dict(), overwrite::Bool=false)
    particles = getproperty(tracker, :particles)
    config = getproperty(tracker, :config)
    domain = hasproperty(tracker, :x0) ? tracker : nothing
    return _write_particle_trajectories(filename, particles, config;
                                        metadata, overwrite, domain)
end

function _write_particle_trajectories(filename::String, particles::ParticleState, config::ParticleConfig;
                                     metadata::Dict=Dict(), overwrite::Bool=false,
                                     domain=nothing)
    if isempty(particles.time_history)
        @warn "No particle history to save: the tracker records one only when " *
              "its configuration sets save_interval (see ParticleConfig)"
        return filename
    end
    ids = isempty(particles.id) ? collect(1:particles.np) : particles.id
    return _write_particle_trajectories_arrays(
        filename,
        ids,
        particles.time_history,
        particles.x_history,
        particles.y_history,
        particles.z_history,
        config;
        metadata, overwrite, domain,
        wraps_x=particles.wraps_x_history, wraps_y=particles.wraps_y_history
    )
end

"""
Record `index` of a history without the wrapping into the domain, or as it is
stored when the wrap counts or the domain's period are not known.
"""
function _history_unwrapped(series, wraps, index, domain, period::Symbol)
    (domain === nothing || length(wraps) != length(series)) && return series[index]
    return _unwrapped(series[index], wraps[index], getproperty(domain, period))
end

function _write_particle_trajectories_arrays(filename::String,
                                             ids::Vector{Int},
                                             time_series::Vector,
                                             x_series::Vector,
                                             y_series::Vector,
                                             z_series::Vector,
                                             config::ParticleConfig;
                                             metadata::Dict=Dict(),
                                             overwrite::Bool=false,
                                             domain=nothing,
                                             wraps_x::Vector=Vector{Int32}[],
                                             wraps_y::Vector=Vector{Int32}[])
    np = length(ids)
    nt = length(time_series)

    HAS_NCDS || error("NCDatasets not available")
    _check_standalone_target(filename, overwrite)

    _write_atomically(filename; format=:netcdf4) do ds
        # Define dimensions
        ds.dim["particle"] = np
        ds.dim["time"] = nt

        # Create coordinate variables
        particle_var = NCDatasets.defVar(ds, "particle", Int, ("particle",))
        time_var = NCDatasets.defVar(ds, "time", Float64, ("time",))

        # Create trajectory variables
        x_var = NCDatasets.defVar(ds, "x", Float64, ("particle", "time"))
        y_var = NCDatasets.defVar(ds, "y", Float64, ("particle", "time"))
        xu_var = NCDatasets.defVar(ds, "x_unwrapped", Float64, ("particle", "time"))
        yu_var = NCDatasets.defVar(ds, "y_unwrapped", Float64, ("particle", "time"))
        z_var = NCDatasets.defVar(ds, "z", Float64, ("particle", "time"))

        # Fill coordinate data
        particle_var[:] = ids
        time_var[:] = time_series

        # Fill trajectory data
        for (t_idx, _) in enumerate(time_series)
            x_var[:, t_idx] = x_series[t_idx]
            y_var[:, t_idx] = y_series[t_idx]
            xu_var[:, t_idx] = _history_unwrapped(x_series, wraps_x, t_idx, domain, :Lx)
            yu_var[:, t_idx] = _history_unwrapped(y_series, wraps_y, t_idx, domain, :Ly)
            z_var[:, t_idx] = z_series[t_idx]
        end

        # Set attributes
        particle_var.attrib["long_name"] = "particle identifier"
        time_var.attrib["long_name"] = "time"

        x_var.attrib["long_name"] = "x position (horizontal)"
        y_var.attrib["long_name"] = "y position (horizontal)"
        xu_var.attrib["long_name"] = "x position, not wrapped into the domain"
        yu_var.attrib["long_name"] = "y position, not wrapped into the domain"
        z_var.attrib["long_name"] = "z position (vertical)"

        # Global attributes
        ds.attrib["title"] = "QG-YBJ Particle Trajectories"
        ds.attrib["units_convention"] = _UNITS_CONVENTION
        ds.attrib["created_at"] = string(now())
        ds.attrib["number_of_particles"] = np
        ds.attrib["integration_method"] = string(config.integration_method)
        ds.attrib["wave_motion"] = String(config.wave_motion)
        ds.attrib["periodic_x"] = Int(config.periodic_x)
        ds.attrib["periodic_y"] = Int(config.periodic_y)
        domain === nothing || _write_domain_attributes!(ds, domain)
        _write_metadata!(ds, metadata)
    end

    @info "Particle trajectories written to: $filename"

    return filename
end

"""
    read_particle_trajectories(filename) -> NamedTuple

Read a trajectory file written by [`write_particle_trajectories`](@ref).
The returned named tuple contains `x`, `y`, and `z` matrices in
`(particle, time)` order, `x_unwrapped` and `y_unwrapped` (the positions
without the wrapping into a periodic domain), plus `time`, `particle_ids`,
and file `attributes`.

```julia
trajectories = read_particle_trajectories("particles.nc")
initial_x = trajectories.x[:, 1]
```
"""
function read_particle_trajectories(filename::String)
    try
        HAS_NCDS || error("NCDatasets not available")

        x = nothing
        y = nothing
        z = nothing
        x_unwrapped = nothing
        y_unwrapped = nothing
        time = nothing
        particle_ids = nothing
        attributes = Dict{String,Any}()

        NCDatasets.Dataset(filename, "r") do ds
            # Read dimensions
            np = _dim_length(ds, "particle")
            ntime = _dim_length(ds, "time")

            # Read coordinate variables
            if haskey(ds, "particle")
                particle_ids = Array(ds["particle"][:])
            else
                particle_ids = collect(1:np)
            end

            if haskey(ds, "time")
                time = Array(ds["time"][:])
            else
                time = collect(1:ntime)
            end

            # Read trajectory variables
            if haskey(ds, "x")
                x = Array(ds["x"][:, :])
            else
                error("Variable 'x' not found in $filename")
            end

            if haskey(ds, "y")
                y = Array(ds["y"][:, :])
            else
                error("Variable 'y' not found in $filename")
            end

            if haskey(ds, "z")
                z = Array(ds["z"][:, :])
            else
                error("Variable 'z' not found in $filename")
            end

            # Files written before the unwrapped positions were stored
            # give the wrapped ones.
            x_unwrapped = haskey(ds, "x_unwrapped") ? Array(ds["x_unwrapped"][:, :]) : x
            y_unwrapped = haskey(ds, "y_unwrapped") ? Array(ds["y_unwrapped"][:, :]) : y

            # Read global attributes
            for (name, value) in ds.attrib
                attributes[name] = value
            end
        end

        @info "Read particle trajectories from: $filename ($(size(x, 1)) particles, $(length(time)) time steps)"

        return (
            x = x,
            y = y,
            z = z,
            x_unwrapped = x_unwrapped,
            y_unwrapped = y_unwrapped,
            time = time,
            particle_ids = particle_ids,
            attributes = attributes
        )

    catch e
        @warn "Cannot read particle trajectories: $e"
        rethrow(e)
    end
end

"""
    write_particle_snapshot(filename, tracker, time; overwrite=false)

Write current particle positions to NetCDF file (single time snapshot). An
existing `filename` is an error unless `overwrite=true`; the file is written
whole or not at all.
"""
function write_particle_snapshot(filename::String, tracker::ParticleTracker, time::Real;
                                 overwrite::Bool=false)
    data = _particle_snapshot(tracker)

    HAS_NCDS || error("NCDatasets not available")
    _check_standalone_target(filename, overwrite)

    _write_atomically(filename; format=:netcdf4) do ds
        # Define dimensions
        ds.dim["particle"] = length(data.ids)

        # Create variables
        particle_var = NCDatasets.defVar(ds, "particle", Int, ("particle",))
        x_var = NCDatasets.defVar(ds, "x", Float64, ("particle",))
        y_var = NCDatasets.defVar(ds, "y", Float64, ("particle",))
        xu_var = NCDatasets.defVar(ds, "x_unwrapped", Float64, ("particle",))
        yu_var = NCDatasets.defVar(ds, "y_unwrapped", Float64, ("particle",))
        z_var = NCDatasets.defVar(ds, "z", Float64, ("particle",))
        u_var = NCDatasets.defVar(ds, "u", Float64, ("particle",))
        v_var = NCDatasets.defVar(ds, "v", Float64, ("particle",))

        # Fill data
        particle_var[:] = data.ids
        x_var[:] = data.x
        y_var[:] = data.y
        xu_var[:] = data.x_unwrapped
        yu_var[:] = data.y_unwrapped
        z_var[:] = data.z
        u_var[:] = data.u
        v_var[:] = data.v

        # Set attributes
        particle_var.attrib["long_name"] = "particle identifier"

        x_var.attrib["long_name"] = "x position (horizontal)"
        y_var.attrib["long_name"] = "y position (horizontal)"
        xu_var.attrib["long_name"] = "x position, not wrapped into the domain"
        yu_var.attrib["long_name"] = "y position, not wrapped into the domain"
        z_var.attrib["long_name"] = "z position (vertical)"

        u_var.attrib["long_name"] = "x velocity at the recorded time"
        v_var.attrib["long_name"] = "y velocity at the recorded time"

        # Global attributes
        ds.attrib["title"] = "QG-YBJ Particle Snapshot"
        ds.attrib["units_convention"] = _UNITS_CONVENTION
        ds.attrib["created_at"] = string(now())
        ds.attrib["time"] = time
        ds.attrib["number_of_particles"] = length(data.ids)
        ds.attrib["wave_motion"] = String(tracker.config.wave_motion)
        _write_domain_attributes!(ds, tracker)
    end

    return filename
end

"""
    create_particle_output_file(filename, tracker; append_mode=false, overwrite=false)

Create NetCDF file for time series particle output. An existing `filename`
is an error unless `overwrite=true` (or `append_mode=true`, which leaves the
file as it is).
"""
function create_particle_output_file(filename::String, tracker::ParticleTracker;
                                    append_mode::Bool=false, overwrite::Bool=false)
    particles = tracker.particles
    mode = append_mode ? "a" : "c"
    np_global = particles.np

    HAS_NCDS || error("NCDatasets not available")
    append_mode || _check_standalone_target(filename, overwrite)

    NCDatasets.Dataset(filename, mode) do ds
        if !append_mode
            # Define dimensions
            ds.dim["particle"] = np_global
            ds.dim["time"] = Inf

            # Create coordinate variables
            particle_var = NCDatasets.defVar(ds, "particle", Int, ("particle",))
            time_var = NCDatasets.defVar(ds, "time", Float64, ("time",))

            # Create trajectory variables
            x_var = NCDatasets.defVar(ds, "x", Float64, ("particle", "time"))
            y_var = NCDatasets.defVar(ds, "y", Float64, ("particle", "time"))
            xu_var = NCDatasets.defVar(ds, "x_unwrapped", Float64, ("particle", "time"))
            yu_var = NCDatasets.defVar(ds, "y_unwrapped", Float64, ("particle", "time"))
            z_var = NCDatasets.defVar(ds, "z", Float64, ("particle", "time"))
            u_var = NCDatasets.defVar(ds, "u", Float64, ("particle", "time"))
            v_var = NCDatasets.defVar(ds, "v", Float64, ("particle", "time"))

            # Fill particle IDs
            particle_var[:] = collect(1:np_global)

            # Set attributes
            particle_var.attrib["long_name"] = "particle identifier"
            time_var.attrib["long_name"] = "time"

            x_var.attrib["long_name"] = "x position (horizontal)"
            y_var.attrib["long_name"] = "y position (horizontal)"
            xu_var.attrib["long_name"] = "x position, not wrapped into the domain"
            yu_var.attrib["long_name"] = "y position, not wrapped into the domain"
            z_var.attrib["long_name"] = "z position (vertical)"

            u_var.attrib["long_name"] = "x velocity at the recorded time"
            v_var.attrib["long_name"] = "y velocity at the recorded time"

            # Global attributes
            ds.attrib["title"] = "QG-YBJ Particle Trajectories (Time Series)"
            ds.attrib["units_convention"] = _UNITS_CONVENTION
            ds.attrib["created_at"] = string(now())
            ds.attrib["number_of_particles"] = np_global
            ds.attrib["integration_method"] = string(tracker.config.integration_method)
            ds.attrib["wave_motion"] = String(tracker.config.wave_motion)
            _write_domain_attributes!(ds, tracker)
        end
    end

    return filename
end

"""
    append_particle_data!(filename, tracker, time_index=0)

Append the current particle state, at the particles' time, to a file made by
[`create_particle_output_file`](@ref). The record always follows the last
one, whatever `time_index` is: a record further on would leave unwritten
records before it, which read back as fill values.
"""
function append_particle_data!(filename::String, tracker::ParticleTracker,
                               time_index::Int=0)
    data = _particle_snapshot(tracker)

    HAS_NCDS || error("NCDatasets not available")

    NCDatasets.Dataset(filename, "a") do ds
        new_time_index = length(ds["time"]) + 1

        # Append time
        ds["time"][new_time_index] = tracker.particles.time

        # Append particle data
        if haskey(ds, "particle")
            ds["particle"][:] = data.ids
        end
        ds["x"][:, new_time_index] = data.x
        ds["y"][:, new_time_index] = data.y
        if haskey(ds, "x_unwrapped")
            ds["x_unwrapped"][:, new_time_index] = data.x_unwrapped
            ds["y_unwrapped"][:, new_time_index] = data.y_unwrapped
        end
        ds["z"][:, new_time_index] = data.z
        ds["u"][:, new_time_index] = data.u
        ds["v"][:, new_time_index] = data.v
    end

    return filename
end

"""
    write_particle_trajectories_by_zlevel(base_filename, tracker;
                                          z_tolerance=1e-6, metadata=Dict(),
                                          overwrite=false)

Write the tracker's in-memory trajectory history to one NetCDF file per
initial z level, to analyse particles at different depths separately.
Particles whose initial z differ by at most `z_tolerance` share a level. The
files are named after the level, `<base_filename>_z<z>.nc` with the decimal
point written `p` (for example `particles_z-250p0.nc`), and record it in
their `z_level` attribute. Returns a `Dict` from each level to its file.

The tracker keeps a history only when its configuration sets `save_interval`
(see [`ParticleConfig`](@ref)). Existing files are an error unless
`overwrite=true`; they are checked before any is written.

Example:
```julia
config = particles_in_layers(
    [-250.0, -500.0, -750.0];
    x_min=first(model.grid.x_faces), x_max=last(model.grid.x_faces),
    y_min=first(model.grid.y_faces), y_max=last(model.grid.y_faces),
    nx=4, ny=4, save_interval=3600.0,
)
initialize_particles!(simulation, config)
run!(simulation)

files = write_particle_trajectories_by_zlevel("particles", simulation.model.particles)
# particles_z-250p0.nc, particles_z-500p0.nc, particles_z-750p0.nc
```
"""
function write_particle_trajectories_by_zlevel(base_filename::String, tracker::ParticleTracker;
                                              z_tolerance::Float64=1e-6,
                                              metadata::Dict=Dict(),
                                              overwrite::Bool=false)
    particles = tracker.particles

    if isempty(particles.x_history)
        @warn "No particle history to save: the tracker records one only when " *
              "its configuration sets save_interval (see ParticleConfig)"
        return Dict()
    end

    # Get initial z positions (first time in history)
    initial_z = particles.z_history[1]
    T = eltype(initial_z)

    # Group particles by z-level
    z_groups = Dict{Float64, Vector{Int}}()

    for (i, z) in enumerate(initial_z)
        # Find existing group or create new one
        group_z = nothing
        for existing_z in keys(z_groups)
            if abs(z - existing_z) <= z_tolerance
                group_z = existing_z
                break
            end
        end

        if group_z === nothing
            group_z = z
            z_groups[group_z] = Int[]
        end

        push!(z_groups[group_z], i)
    end

    println("Found $(length(z_groups)) distinct z-levels:")
    for (z, indices) in z_groups
        println("  z = $(round(z, digits=3)): $(length(indices)) particles")
    end

    # Save each group to separate file
    output_files = Dict{Float64, String}()

    # The shortest decimal form of the level in the particles' precision
    # names it uniquely: distinct levels give distinct names.
    level_filename(z_level) =
        "$(base_filename)_z$(replace(string(T(z_level)), "." => "p")).nc"
    foreach(z_level -> _check_standalone_target(level_filename(z_level), overwrite),
            keys(z_groups))

    for (z_level, particle_indices) in z_groups
        filename = level_filename(z_level)

        println("Saving z=$(round(z_level, digits=3)) to $filename")

        # Create subset tracker for this z-level
        subset_tracker = create_zlevel_subset(tracker, particle_indices)

        # The level's attributes join the caller's metadata, whatever the
        # types of its keys and values.
        level_metadata = Dict{String, Any}(string(key) => value
                                           for (key, value) in metadata)
        level_metadata["z_level"] = z_level
        level_metadata["num_particles"] = length(particle_indices)
        level_metadata["particle_indices"] = particle_indices

        # Write trajectories for this z-level
        write_particle_trajectories(filename, subset_tracker;
                                    metadata=level_metadata, overwrite)

        output_files[z_level] = filename
    end

    println("Successfully saved $(length(output_files)) z-level files")

    return output_files
end

"""
    create_zlevel_subset(tracker, particle_indices)

Create a subset ParticleTracker containing only specified particles.
Used internally by write_particle_trajectories_by_zlevel.
"""
function create_zlevel_subset(tracker::ParticleTracker{T}, particle_indices::Vector{Int}) where T
    original = tracker.particles

    # Create new particle state with subset of particles
    subset_particles = ParticleState{T}(length(particle_indices))

    # Copy current positions and velocities for selected particles
    subset_particles.x = Array(original.x)[particle_indices]
    subset_particles.y = Array(original.y)[particle_indices]
    subset_particles.z = Array(original.z)[particle_indices]
    subset_particles.id = original.id[particle_indices]
    subset_particles.u = Array(original.u)[particle_indices]
    subset_particles.v = Array(original.v)[particle_indices]

    # Copy time information
    subset_particles.time = original.time
    subset_particles.np = length(particle_indices)

    # Copy trajectory history for selected particles
    subset_particles.x_history = [x_t[particle_indices] for x_t in original.x_history]
    subset_particles.y_history = [y_t[particle_indices] for y_t in original.y_history]
    subset_particles.z_history = [z_t[particle_indices] for z_t in original.z_history]
    subset_particles.id_history = isempty(original.id_history) ?
                                  Vector{Int}[] :
                                  [id_t[particle_indices] for id_t in original.id_history]
    subset_particles.time_history = copy(original.time_history)
    subset_particles.wraps_x = Array(original.wraps_x)[particle_indices]
    subset_particles.wraps_y = Array(original.wraps_y)[particle_indices]
    subset_particles.wraps_x_history =
        [wraps[particle_indices] for wraps in original.wraps_x_history]
    subset_particles.wraps_y_history =
        [wraps[particle_indices] for wraps in original.wraps_y_history]

    # Create a minimal subset tracker (only fields needed for I/O)
    # We use duck-typing here - return a NamedTuple that works with write_particle_trajectories
    return (
        particles = subset_particles,
        config = tracker.config,
        nx = tracker.nx, ny = tracker.ny, nz = tracker.nz,
        Lx = tracker.Lx, Ly = tracker.Ly, Lz = tracker.Lz,
        x0 = tracker.x0, y0 = tracker.y0,
    )
end

end # module ParticleIO

using .ParticleIO
