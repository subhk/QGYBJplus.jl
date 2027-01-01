"""Manager for a simulation-owned NetCDF output stream."""
mutable struct ModelOutputManager{T, S}
    specification::S
    counter::Int
    last_time::Union{Nothing, T}
    last_iteration::Union{Nothing, Int}
    next_time::Union{Nothing, T}
    # Time step of the run, for the tolerance of the schedule.
    time_step::Float64
    closed::Bool
end

@inline _to_xyz(array::AbstractArray) = permutedims(array, (2, 3, 1))
@inline _from_xyz(array::AbstractArray) = permutedims(array, (3, 1, 2))

function ModelOutputManager(specification::S, ::Type{T}, start_time=zero(T),
                            Δt=0.0) where {S, T}
    next_time = specification.schedule isa TimeInterval ?
                T(_next_deadline(start_time, specification.schedule.interval, Δt)) :
                nothing
    return ModelOutputManager{T, S}(
        specification, 1, nothing, nothing, next_time, Float64(Δt), false)
end

function _prepare_simulation_output!(simulation::Simulation, plan)
    specification = simulation.run_options.output
    if specification === false
        simulation.output_manager = nothing
        return simulation
    end

    specification isa NetCDFOutput ||
        throw(ArgumentError("simulation output must be NetCDFOutput or false"))
    manager = simulation.output_manager
    if manager !== nothing && !manager.closed
        manager.time_step = _time_step(simulation)
        return simulation
    end

    manager = ModelOutputManager(specification, typeof(simulation.clock.time),
                                 simulation.clock.time, _time_step(simulation))
    checkpoint = plan.checkpoint
    if checkpoint !== nothing
        manager.counter = checkpoint.index + 1
        manager.last_time = checkpoint.time
        manager.last_iteration = checkpoint.iteration
    end
    simulation.output_manager = manager
    return simulation
end

"""
An iteration count as a NetCDF attribute, which stores an `Int` as `Int32`:
past that range it is a `Float64`, exact up to 2⁵³ and read back with `Int`.
"""
_iteration_attribute(iteration::Integer) =
    iteration <= typemax(Int32) ? Int32(iteration) : Float64(iteration)

"""
The projection a step of `model` applies to B (see `_project_wave_envelope!`),
which depends on the formulation and on whether the dynamics are linear.
"""
function _projection_name(model::QGYBJModel)
    options = ETDModelOptions(model.physics, model.numerics)
    return _wave_formulation_name(model) * (_linear(options) ? "/linear" : "/nonlinear")
end

"""Global attribute recording that output carries the model's own units."""
const _UNITS_CONVENTION =
    "Quantities are in the units of the model configuration " *
    "(for example m, s, and m/s for a dimensional setup)."

"""Whether an output path holds a file, rejecting directories and other entries."""
function _existing_output_file(path::AbstractString)
    isfile(path) && return true
    (ispath(path) || islink(path)) &&
        throw(ArgumentError("output path $path is occupied by an entry that is not a regular file"))
    return false
end

"""
The state files (`state####.nc`, regular files only) already in `path`, in
numbering order, with the time, iteration, and series ID each records. A file
that cannot be read gets iteration `typemax(Int)`, so only `overwrite=true`
removes it.
"""
function _existing_state_files(path::AbstractString)
    files = NamedTuple{(:index, :path, :time, :iteration, :series_id),
                       Tuple{Int, String, Float64, Int, Union{Nothing, String}}}[]
    isdir(path) || return files
    for name in readdir(path)
        matched = match(r"^state(\d+)\.nc$", name)
        file = joinpath(path, name)
        (matched === nothing || !_existing_output_file(file)) && continue
        time, iteration, series_id = try
            NCDataset(file, "r") do dataset
                stored_id = get(dataset.attrib, "series_id", nothing)
                (Float64(dataset["time"][1]), Int(dataset.attrib["iteration"]),
                 stored_id isa AbstractString ? String(stored_id) : nothing)
            end
        catch exception
            exception isa InterruptException && rethrow()
            (NaN, typemax(Int), nothing)
        end
        push!(files, (index=parse(Int, matched[1]), path=file, time, iteration, series_id))
    end
    return sort!(files; by=file -> file.index)
end

"""
Identify the checkpoint to append after and any files to replace, without
changing the directory. A matching clock alone cannot identify a checkpoint
from another run, so the checkpoint is the file that was restored or, when
the simulation was restored from a copy or the file has since been touched,
the file of the same series (`series_id`) at the restart clock.
"""
function _check_simulation_output(simulation::Simulation)
    specification = simulation.run_options.output
    specification isa NetCDFOutput || return nothing
    manager = simulation.output_manager
    (manager !== nothing && !manager.closed) && return nothing
    existing = _existing_state_files(specification.path)
    source = simulation.restart_file
    checkpoint_index = if source === nothing
        nothing
    else
        at_clock(file) = file.iteration == simulation.clock.iteration &&
                         file.time == simulation.clock.time
        restored = findlast(file -> at_clock(file) &&
                                    _same_checkpoint(source, stat(file.path)), existing)
        restored !== nothing ? restored :
            findlast(file -> at_clock(file) &&
                             file.series_id == simulation.series_id, existing)
    end
    retained = something(checkpoint_index, 0)
    checkpoint = retained == 0 ? nothing : existing[retained]
    stale = [file for (index, file) in pairs(existing)
             if index > retained || !isfinite(file.time) ||
                file.iteration > simulation.clock.iteration]
    isempty(stale) || specification.overwrite || throw(ArgumentError(
        "$(specification.path) already holds state files " *
        "($(basename(first(stale).path)) to $(basename(last(stale).path))) " *
        (checkpoint === nothing ? "from another run" : "after the restart checkpoint") *
        "; choose a new path or pass NetCDFOutput(...; overwrite=true) to replace them"))
    return (; checkpoint, stale)
end

_same_checkpoint(saved, current) =
    Base.samefile(saved, current) && saved.size == current.size && saved.mtime == current.mtime

function _output_due(manager::ModelOutputManager, clock::Clock;
    initial::Bool=false)

    manager.closed && return false
    manager.last_iteration === clock.iteration && return false
    initial && return true

    schedule = manager.specification.schedule
    schedule === nothing && return false
    schedule isa IterationInterval &&
        return clock.iteration % schedule.interval == 0
    schedule isa TimeInterval && return manager.next_time !== nothing &&
        _deadline_reached(clock.time, manager.next_time, manager.time_step)
    error("unsupported output schedule $(typeof(schedule))")
end

function _advance_output_deadline!(manager::ModelOutputManager, time)
    schedule = manager.specification.schedule
    schedule isa TimeInterval || return manager
    manager.next_time = _next_deadline(time, schedule.interval, manager.time_step)
    return manager
end

"""Host copy of a model array, for writing to disk."""
_host_array(field) = Array(field)

_wave_formulation_name(model::QGYBJModel) =
    string(nameof(typeof(model.physics.formulation)))
_feedback_mode_name(model::QGYBJModel) =
    string(nameof(typeof(model.physics.feedback)))
_generalized_pv_convention(model::QGYBJModel) =
    _wave_feedback_enabled(ETDModelOptions(model.physics, model.numerics)) ?
    "total_with_wave_pv" : "balanced_only"
_flow_evolution_name(model::QGYBJModel) =
    string(nameof(typeof(model.physics.flow)))

"""
Bring the diagnostic fields that `specification` writes up to date with q and
B. With `as_stepped`, from `run!` straight after a step, ψ, A, u, and v are
already that (see `_fields_as_stepped`), and only w, which a step leaves
zero, is diagnosed; the next step then still reuses the others.
"""
function _refresh_output_diagnostics!(model::QGYBJModel,
    specification::NetCDFOutput; as_stepped::Bool=false)

    write_psi = _saves_psi(specification.fields)
    write_waves = _saves_waves(specification.fields)
    write_velocities = specification.velocities ||
                       :velocities in specification.fields

    if as_stepped && _fields_as_stepped(model)
        write_velocities && _compute_vertical_velocity!(model)
        return model
    end
    options = ETDModelOptions(model.physics, model.numerics)
    (write_psi || write_velocities) && !_fixed_flow(options) &&
        invert_q_to_psi!(model)
    write_waves && _refresh_wave_diagnostics!(model)
    write_velocities && compute_velocities!(model; compute_w=true)
    return model
end

function _define_field!(dataset, name::AbstractString, values,
    long_name::AbstractString; dimensions=("x", "y", "z"))

    variable = NCDatasets.defVar(dataset, name, Float64, dimensions)
    variable[:, :, :] = _to_xyz(values)
    variable.attrib["long_name"] = long_name
    return variable
end

"""Define a one-dimensional variable with its values and description."""
function _define_vector!(dataset, name::AbstractString, dimension, values,
    long_name::AbstractString)

    variable = NCDatasets.defVar(dataset, name, Float64, (dimension,))
    variable[:] = values
    variable.attrib["long_name"] = long_name
    return variable
end

function _write_model_state_file!(manager::ModelOutputManager,
    simulation::Simulation; as_stepped::Bool=false, projected::Bool=false)

    model = simulation.model
    runtime = model.runtime
    fields = model.fields
    grid = model.grid
    specification = manager.specification
    write_psi = _saves_psi(specification.fields)
    write_waves = _saves_waves(specification.fields)
    write_velocities = specification.velocities ||
                       :velocities in specification.fields

    _refresh_output_diagnostics!(model, specification; as_stepped)

    # Physical fields go through one scratch buffer, one at a time, straight
    # to the host, so writing output adds no device memory.
    psi_host, A_physical_host, LA_physical_host = with_scratch(runtime.workspace) do
        buffer = scratch_like(runtime.workspace, fields.B)
        physical_host(spectral) = _host_array(fft_backward!(buffer, spectral, runtime))
        psi_host = write_psi ? physical_host(fields.psi) : nothing
        A_host = write_waves ? physical_host(fields.A) : nothing
        LA_host = if write_waves
            _spectral_wave_velocity!(buffer, fields, model)
            physical_host(buffer)
        else
            nothing
        end
        (psi_host, A_host, LA_host)
    end

    q_host = _host_array(fields.q)
    B_host = _host_array(fields.B)
    # A fixed flow is prescribed by ψ, not inverted from q, so a restart needs it.
    fixed_flow = model.physics.flow isa FixedFlow
    psi_spectral_host = fixed_flow ? _host_array(fields.psi) : nothing
    u_host = write_velocities ? _host_array(fields.u) : nothing
    v_host = write_velocities ? _host_array(fields.v) : nothing
    w_host = write_velocities ? _host_array(fields.w) : nothing

    filename = @sprintf("state%04d.nc", manager.counter)
    filepath = joinpath(specification.path, filename)
    spectral = ("kx_index", "ky_index", "z")
    fourier = "horizontal Fourier coefficients (unnormalised forward FFT, " *
              "FFTW order; wavenumbers in kx and ky)"
    # Written whole or not at all: a restart never reads a partial state.
    _write_atomically(filepath; format=:netcdf4) do dataset
        nx, ny, nz = grid.size
        dataset.dim["x"] = nx
        dataset.dim["y"] = ny
        dataset.dim["z"] = nz
        dataset.dim["z_face"] = nz
        dataset.dim["kx_index"] = nx
        dataset.dim["ky_index"] = ny
        dataset.dim["time"] = 1

        _define_vector!(dataset, "x", "x", grid.x, "x coordinate of the grid points (the lower faces of the cells)")
        _define_vector!(dataset, "y", "y", grid.y, "y coordinate of the grid points (the lower faces of the cells)")
        # Heights in the grid's coordinates, which the CF attribute states
        # for other tools as well as for this package's file readers.
        _define_vector!(dataset, "z", "z", grid.z,
            "z coordinate of the cell centres").attrib["positive"] = "up"
        _define_vector!(dataset, "z_face", "z_face", grid.z_faces[2:end],
            "z coordinate of the upper face of each cell").attrib["positive"] = "up"
        _define_vector!(dataset, "kx", "kx_index", grid.kx,
            "x wavenumber of each Fourier coefficient (FFTW order)")
        _define_vector!(dataset, "ky", "ky_index", grid.ky,
            "y wavenumber of each Fourier coefficient (FFTW order)")
        _define_vector!(dataset, "time", "time", [simulation.clock.time], "time")

        if write_psi
            _define_field!(dataset, "psi", real.(psi_host),
                "balanced streamfunction (the Lagrangian-mean flow)")
        end
        if write_waves
            _define_field!(dataset, "A_real", real.(A_physical_host),
                "real part of the wave amplitude A")
            _define_field!(dataset, "A_imag", imag.(A_physical_host),
                "imaginary part of the wave amplitude A")
            _define_field!(dataset, "LA_real", real.(LA_physical_host),
                "real part of LA, the back-rotated wave velocity u + iv")
            _define_field!(dataset, "LA_imag", imag.(LA_physical_host),
                "imaginary part of LA, the back-rotated wave velocity u + iv")
        end

        _define_field!(dataset, "q_hat_real", real.(q_host),
            "real part of the potential vorticity q: " * fourier;
            dimensions=spectral)
        _define_field!(dataset, "q_hat_imag", imag.(q_host),
            "imaginary part of the potential vorticity q: " * fourier;
            dimensions=spectral)
        _define_field!(dataset, "B_hat_real", real.(B_host),
            "real part of the wave envelope B: " * fourier;
            dimensions=spectral)
        _define_field!(dataset, "B_hat_imag", imag.(B_host),
            "imaginary part of the wave envelope B: " * fourier;
            dimensions=spectral)
        if fixed_flow
            _define_field!(dataset, "psi_hat_real", real.(psi_spectral_host),
                "real part of the prescribed streamfunction: " * fourier;
                dimensions=spectral)
            _define_field!(dataset, "psi_hat_imag", imag.(psi_spectral_host),
                "imaginary part of the prescribed streamfunction: " * fourier;
                dimensions=spectral)
        end

        if write_velocities
            _define_field!(dataset, "u", u_host,
                "x velocity of the balanced flow (Lagrangian mean)")
            _define_field!(dataset, "v", v_host,
                "y velocity of the balanced flow (Lagrangian mean)")
            _define_field!(dataset, "w", w_host,
                "vertical velocity of the balanced flow (omega equation, " *
                "averaged from the faces to the centres)")
        end

        _define_vector!(dataset, "N2", "z", runtime.coefficients.N²,
            "squared buoyancy frequency at the cell centres")
        _define_vector!(dataset, "N2_face", "z_face",
            runtime.coefficients.N²_face,
            "squared buoyancy frequency at the upper cell faces")
        _define_vector!(dataset, "a_ell", "z_face", runtime.coefficients.a_ell,
            "f0^2 / N2 at the upper cell faces")

        dataset.attrib["title"] = "QG-YBJ model state"
        dataset.attrib["series_id"] = simulation.series_id
        dataset.attrib["units_convention"] = _UNITS_CONVENTION
        dataset.attrib["model_time"] = simulation.clock.time
        dataset.attrib["iteration"] = _iteration_attribute(simulation.clock.iteration)
        dataset.attrib["f0"] = model.physics.coriolis.f
        dataset.attrib["Lx"] = grid.extent[1]
        dataset.attrib["Ly"] = grid.extent[2]
        dataset.attrib["Lz"] = grid.extent[3]
        dataset.attrib["wave_formulation"] = _wave_formulation_name(model)
        # `projected` marks a restored B that nothing has written to since
        # (see `_restored_start`), which a step has projected just as well.
        dataset.attrib["wave_envelope_projection"] =
            projected || (as_stepped && model.runtime.step_state !== :new) ?
            _projection_name(model) : "none"
        origin = simulation.clock_origin
        if origin !== nothing
            dataset.attrib["clock_origin_time"] = origin[1]
            dataset.attrib["clock_origin_iteration"] = _iteration_attribute(origin[2])
            dataset.attrib["clock_origin_time_step"] = origin[3]
        end
        dataset.attrib["flow_evolution"] = _flow_evolution_name(model)
        dataset.attrib["feedback_mode"] = _feedback_mode_name(model)
        dataset.attrib["generalized_pv"] =
            _generalized_pv_convention(model)
    end

    manager.counter += 1
    manager.last_time = simulation.clock.time
    manager.last_iteration = simulation.clock.iteration
    _advance_output_deadline!(manager, simulation.clock.time)
    return filepath
end

"""
Write a state file if one is due. `as_stepped` says that the model's fields
are as the step just taken left them (see `_refresh_output_diagnostics!`).
"""
function _maybe_write_simulation_output!(simulation::Simulation;
    initial::Bool=false, as_stepped::Bool=false, projected::Bool=false)

    manager = simulation.output_manager
    manager === nothing && return simulation
    _output_due(manager, simulation.clock; initial) || return simulation
    _write_model_state_file!(manager, simulation; as_stepped, projected)
    return simulation
end

"""Simulation-owned accumulator for scheduled energy diagnostics."""
mutable struct EnergyDiagnosticsManager{T, S}
    specification::S
    last_time::Union{Nothing, T}
    last_iteration::Union{Nothing, Int}
    next_time::Union{Nothing, T}
    # Time step of the run, for the tolerance of the schedule.
    time_step::Float64
    time::Vector{T}
    wave_KE::Vector{T}
    wave_PE::Vector{T}
    wave_CE::Vector{T}
    mean_flow_KE::Vector{T}
    mean_flow_PE::Vector{T}
    # Wall-clock time (`Base.time()`) the files were last written.
    last_write::Float64
    # Number of records the files hold.
    written::Int
    closed::Bool
end

function EnergyDiagnosticsManager(specification::S, ::Type{T},
    start_time=zero(T), Δt=0.0) where {S, T}

    next_time = specification.schedule isa TimeInterval ?
                T(_next_deadline(start_time, specification.schedule.interval, Δt)) :
                nothing
    return EnergyDiagnosticsManager{T, S}(
        specification, nothing, nothing, next_time, Float64(Δt),
        T[], T[], T[], T[], T[], T[], 0.0, 0, false)
end

"""Wall-clock seconds between rewrites of the energy files during a run."""
const _ENERGY_WRITE_INTERVAL = 10.0

const _ENERGY_COMPONENTS = (
    (:wave_KE, "wave kinetic energy"),
    (:wave_PE, "wave potential energy"),
    (:wave_CE, "wave correction energy"),
    (:mean_flow_KE, "mean-flow kinetic energy"),
    (:mean_flow_PE, "mean-flow potential energy"),
)

_energy_files(path) = [joinpath(path, "$(name).nc")
                       for name in (first.(_ENERGY_COMPONENTS)..., :total_energy)]

function _diagnostics_specification(simulation::Simulation)
    configured = simulation.run_options.diagnostics
    configured === false && return false
    configured isa EnergyDiagnosticsOutput && return configured
    configured isa AbstractSchedule || throw(ArgumentError(
        "simulation diagnostics must be an EnergyDiagnosticsOutput, schedule, or false"))
    output = simulation.run_options.output
    base_path = output isa NetCDFOutput ? output.path :
                simulation.run_options.output_dir
    return EnergyDiagnosticsOutput(
        path=joinpath(base_path, "diagnostic"), schedule=configured,
        overwrite=output isa NetCDFOutput && output.overwrite)
end

"""Energy files under a replaced state directory belong to the discarded run."""
function _resume_energy_history(simulation, state_plan)
    state_plan === nothing && return true
    (state_plan.checkpoint !== nothing || isempty(state_plan.stale)) && return true
    diagnostics = _diagnostics_specification(simulation)
    (diagnostics === false || !isdir(diagnostics.path)) && return true
    state_directory = realpath(simulation.run_options.output.path)
    relative = relpath(realpath(diagnostics.path), state_directory)
    return isabspath(relative) || first(splitpath(relative)) == ".."
end

function _prepare_simulation_diagnostics!(simulation::Simulation; resume::Bool=true)
    specification = _diagnostics_specification(simulation)
    if specification === false
        simulation.diagnostics_manager = nothing
        return simulation
    end

    manager = simulation.diagnostics_manager
    if manager !== nothing && !manager.closed
        manager.time_step = _time_step(simulation)
        return simulation
    end
    mkpath(specification.path)
    manager = EnergyDiagnosticsManager(
        specification, typeof(simulation.clock.time), simulation.clock.time,
        _time_step(simulation))
    _resume_energy_series!(manager, simulation; resume)
    simulation.diagnostics_manager = manager
    return simulation
end

"""
Continue a matching energy series. A restored simulation keeps records up
to its restart time and does not record that time again, nor a restart time
that is off the schedule. Other series
require `overwrite=true` to replace them in full.
"""
function _resume_energy_series!(manager::EnergyDiagnosticsManager, simulation::Simulation; resume::Bool)
    specification = manager.specification
    clock = simulation.clock
    _, stored, keep, tolerance =
        _check_energy_series(specification, simulation; resume)
    stored === nothing && return manager

    T = eltype(manager.time)
    append!(manager.time, T.(stored.time[1:keep]))
    for (name, _) in _ENERGY_COMPONENTS
        append!(getfield(manager, name), T.(getfield(stored, name)[1:keep]))
    end
    # Records after the restart time are still in the files, to be replaced.
    manager.written = keep == length(stored.time) ? keep : 0
    # A run that was killed can have written its checkpoint without the
    # records before it, which then exist nowhere.
    schedule = specification.schedule
    interval = schedule isa TimeInterval ? schedule.interval :
               schedule isa IterationInterval ? schedule.interval * manager.time_step :
               nothing
    if keep > 0 && interval !== nothing &&
       clock.time - stored.time[keep] > interval + tolerance
        @warn "The energy series in $(specification.path) ends at time " *
              "$(stored.time[keep]), before this run's restart time " *
              "$(clock.time): the run that wrote it stopped before writing " *
              "the records between, so the series continues with a gap."
    end
    if keep > 0 && abs(stored.time[keep] - clock.time) <= tolerance
        # The restart time is already recorded.
        manager.last_time = T(clock.time)
        manager.last_iteration = clock.iteration
    elseif keep > 0 && !_on_schedule(specification.schedule, clock, manager.time_step)
        # An uninterrupted run has no record at an off-schedule restart time.
        manager.last_iteration = clock.iteration
    end
    return manager
end

"""Whether `clock` is at a point of `schedule`, up to `_time_tolerance`."""
_on_schedule(schedule::IterationInterval, clock, Δt) =
    clock.iteration % schedule.interval == 0
function _on_schedule(schedule::TimeInterval, clock, Δt)
    nearest = round(clock.time / schedule.interval) * schedule.interval
    return abs(clock.time - nearest) <= _time_tolerance(clock.time, nearest, Δt)
end
_on_schedule(schedule, clock, Δt) = false

"""
The existing energy files of `specification`, the series stored in them (for a
restored run), how many of its records precede the restart, and the time
tolerance (that of the schedules for the time step `Δt`, see
`_time_tolerance`); an error unless `overwrite=true` when records would be
replaced.
A series that cannot be read, such as one left by a killed run, is replaced
as a whole. Changes no file.
"""
function _check_energy_series(specification::EnergyDiagnosticsOutput, simulation::Simulation;
                              resume::Bool)
    clock = simulation.clock
    Δt = _time_step(simulation)
    existing = filter(_existing_output_file, _energy_files(specification.path))
    tolerance = _time_tolerance(clock.time, clock.time, Δt)
    isempty(existing) && return existing, nothing, 0, tolerance

    summary = joinpath(specification.path, "total_energy.nc")
    restored = resume && simulation.restart_file !== nothing && clock.iteration > 0
    stored = restored && isfile(summary) ? _try_read_energy_series(summary) : nothing
    # Even a different simulation can have exactly the same output times.
    if stored !== nothing && stored.series_id != simulation.series_id
        specification.overwrite || throw(ArgumentError(
            "energy diagnostics in $(specification.path) have no matching checkpoint series ID; " *
            "choose another path or pass overwrite=true to start a new series"))
        return existing, nothing, 0, tolerance
    end
    keep = stored === nothing ? 0 :
           count(time -> time <= clock.time + tolerance, stored.time)
    if stored === nothing || keep < length(stored.time)
        specification.overwrite || throw(ArgumentError(
            "$(specification.path) already holds energy diagnostics " *
            (!restored ? "from another run" :
             stored === nothing ? "whose series cannot be read" :
             "after this run's restart time $(clock.time)") *
            "; choose a new path or pass overwrite=true to replace them"))
    end
    return existing, stored, keep, tolerance
end

"""Check, changing no file, that the run's energy series can be written."""
function _check_simulation_diagnostics(simulation::Simulation; resume::Bool)
    specification = _diagnostics_specification(simulation)
    specification === false && return nothing
    manager = simulation.diagnostics_manager
    (manager !== nothing && !manager.closed) && return nothing
    _check_energy_series(specification, simulation; resume)
    return nothing
end

"""
Create the directories of the run's state output, energy diagnostics, and
particle output, and check that a file can be created in each, before setting
up any of them removes an old file.
"""
function _create_output_directories(simulation::Simulation)
    output = simulation.run_options.output
    diagnostics = _diagnostics_specification(simulation)
    particles = simulation.particle_output_manager
    output isa NetCDFOutput && _create_writable_directory(output.path)
    diagnostics isa EnergyDiagnosticsOutput &&
        _create_writable_directory(diagnostics.path)
    particles isa ParticleOutputManager &&
        _create_writable_directory(particles.particle_dir)
    return nothing
end

function _create_writable_directory(path::AbstractString)
    mkpath(path)
    # A file created and removed there shows that the run can write its own.
    mktemp((_, io) -> close(io), path)
    return path
end

"""Times and energy components stored in a `total_energy.nc` file."""
function _read_energy_series(path::AbstractString)
    return NCDataset(path, "r") do dataset
        components = map(_ENERGY_COMPONENTS) do (name, _)
            name => Vector{Float64}(dataset[String(name)][:])
        end
        (; series_id=get(dataset.attrib, "series_id", nothing),
           time=Vector{Float64}(dataset["time"][:]), components...)
    end
end

"""The energy series in `path`, or `nothing` when the file cannot be read."""
function _try_read_energy_series(path::AbstractString)
    try
        return _read_energy_series(path)
    catch exception
        exception isa InterruptException && rethrow()
        return nothing
    end
end

function _diagnostics_due(manager::EnergyDiagnosticsManager, clock::Clock;
    initial::Bool=false)

    manager.closed && return false
    manager.last_iteration === clock.iteration && return false
    initial && return true
    schedule = manager.specification.schedule
    schedule isa IterationInterval &&
        return clock.iteration % schedule.interval == 0
    schedule isa TimeInterval && return manager.next_time !== nothing &&
        _deadline_reached(clock.time, manager.next_time, manager.time_step)
    error("unsupported diagnostic schedule $(typeof(schedule))")
end

function _advance_diagnostics_deadline!(manager::EnergyDiagnosticsManager, time)
    schedule = manager.specification.schedule
    schedule isa TimeInterval || return manager
    manager.next_time = _next_deadline(time, schedule.interval, manager.time_step)
    return manager
end

@kernel function _energy_column_kernel!(energies, @Const(psi), @Const(A), @Const(C),
                                        @Const(kx), @Const(ky), wave_mask, flow_mask,
                                        @Const(a_ell), dz, nz, include_wave_correction)
    i, j = @index(Global, NTuple)
    mean_flow_KE = zero(eltype(energies))
    mean_flow_PE = zero(eltype(energies))
    wave_KE = zero(eltype(energies))
    wave_PE = zero(eltype(energies))
    wave_CE = zero(eltype(energies))
    keep_wave = keep_mode(wave_mask, i, j)
    keep_flow = keep_mode(flow_mask, i, j)
    if keep_wave || keep_flow
        opposite_i = i == 1 ? 1 : length(kx) - i + 2
        opposite_j = j == 1 ? 1 : length(ky) - j + 2
        @inbounds begin
            kₓ, kᵧ = kx[i], ky[j]
            opposite_kx, opposite_ky = kx[opposite_i], ky[opposite_j]
            kh² = kₓ^2 + kᵧ^2
        end
        for k in 1:nz
            @inbounds if keep_flow
                # Geostrophic u and v take the real part after the inverse
                # FFT. In Fourier space this averages each derivative with
                # its conjugate partner, canceling a real mode's derivative
                # along an even grid's Nyquist axis.
                ψ = psi[k, i, j]
                partner = conj(psi[k, opposite_i, opposite_j])
                mean_flow_KE += (abs2(kₓ * ψ - opposite_kx * partner) +
                                 abs2(kᵧ * ψ - opposite_ky * partner)) / 4

                if k < nz
                    Δψ = psi[k + 1, i, j] - ψ
                    Δpartner = conj(psi[k + 1, opposite_i, opposite_j]) - partner
                    ψz = (Δψ / 2 + Δpartner / 2) / dz
                    mean_flow_PE += a_ell[k] * abs2(ψz)
                end
            end
            keep_wave || continue

            @inbounds begin
                a = a_ell[k]
                LA = if nz == 1
                    zero(eltype(C))
                elseif k == 1
                    a * C[k, i, j] / dz
                elseif k == nz
                    -a_ell[k - 1] * C[k - 1, i, j] / dz
                else
                    (a * C[k, i, j] - a_ell[k - 1] * C[k - 1, i, j]) / dz
                end
                # WKE is an informational phase-averaged kinetic-energy
                # diagnostic; unlike the following two terms, it is not part
                # of the coupled invariant in Asselin & Young (2019), (3.7).
                wave_KE += abs2(LA)

                # The shared outer factor 1/2 turns these accumulators into
                # (a/4)|∇A_z|² and (1/16)|ΔA|², respectively, as in (3.7).
                wave_PE += a / 2 * kh² * abs2(C[k, i, j])
                if include_wave_correction
                    # The correction results from L → L⁺ and is absent from
                    # the original YBJ formulation. PassiveWave keeps the L⁺
                    # diagnostic convention used by `_refresh_wave_diagnostics!`.
                    wave_CE += kh²^2 * abs2(A[k, i, j]) / 8
                end
            end
        end
    end
    @inbounds begin
        energies[1, i, j] = wave_KE
        energies[2, i, j] = wave_PE
        energies[3, i, j] = wave_CE
        energies[4, i, j] = mean_flow_KE
        energies[5, i, j] = mean_flow_PE
    end
end

"""
Domain-integrated energy components of `fields`, in the order wave KE, wave
PE, wave correction energy, mean-flow KE, mean-flow PE. Each horizontal mode
column is summed by one kernel work item, then the columns are reduced.

Nonlinear runs keep only the modes inside the two-thirds cutoff, so their
energy is summed over those; linear runs evolve every mode, and all count. So
do all modes of a fixed flow, whose prescribed ψ, and so its velocity, keeps
them.
"""
_local_energy_components(model::QGYBJModel, fields::ModelFields) =
    _local_energy_components(model, fields.psi, fields.A, fields.C, fields.u)

function _local_energy_components(model::QGYBJModel, psi, A, C, real_template)
    runtime = model.runtime
    geometry = runtime.geometry
    nx, ny, nz = geometry.nx, geometry.ny, geometry.nz
    dz = vertical_spacing(geometry)
    options = ETDModelOptions(model.physics, model.numerics)
    wave_mask = _linear(options) ? KeepAllModes() : runtime.dealias_mask
    flow_mask = _fixed_flow(options) ? KeepAllModes() : wave_mask

    energies = similar(real_template, 5, nx, ny)
    launch!(_energy_column_kernel!, energies, (nx, ny),
            energies, psi, A, C, geometry.kx, geometry.ky,
            wave_mask, flow_mask, runtime.device_coefficients.a_ell, dz, nz,
            !(model.physics.formulation isa YBJ))
    totals = on_host(vec(sum(energies; dims=(2, 3))))

    normalization = 0.5 / ((nx * ny)^2 * nz)
    return Tuple(totals[index] * normalization for index in 1:5)
end

_energy_components(model::QGYBJModel, fields::ModelFields) =
    _local_energy_components(model, fields)

"""
Energy components rebuilt from the model's prognostic `q` and `B` (and a
fixed flow's prescribed ψ), so that a record never relies on, or mutates, the
live diagnostic fields: ETD-RK2 keeps only q and B prognostically.

ψ (the flow a step diagnoses from q, see `_diagnosed_psi`) and A, C (from B,
by the formulation's relation, as `_refresh_wave_diagnostics!` recovers them)
are rebuilt in scratch buffers, for every formulation by the one path.

With `as_stepped`, from `run!` straight after a step, the model's diagnostic
fields are the ones that would be rebuilt (see `_fields_as_stepped`), and the
record costs no inversion. Nothing else may pass it: a field written to
directly since the step would be missed.
"""
function _current_energy_components(model::QGYBJModel; as_stepped::Bool=false)
    fields = model.fields
    as_stepped && _fields_as_stepped(model) &&
        return _local_energy_components(model, fields)
    context = _operator_context(model)
    options = ETDModelOptions(model.physics, model.numerics)
    workspace = context.workspace
    return with_scratch(workspace) do
        psi = _diagnosed_psi(fields, context, options)
        A = scratch_like(workspace, fields.A)
        C = scratch_like(workspace, fields.C)
        _recover_wave_amplitude!((; psi, B=fields.B, A, C), context.grid,
            options, context.plans, context.a, context.mask, workspace,
            context.N2, context.N2_face; from_psi=true)
        _local_energy_components(model, psi, A, C, fields.u)
    end
end

function _record_energy_diagnostics!(manager::EnergyDiagnosticsManager,
    simulation::Simulation; as_stepped::Bool=false)

    values = _current_energy_components(simulation.model; as_stepped)
    T = eltype(manager.time)
    push!(manager.time, T(simulation.clock.time))
    push!(manager.wave_KE, T(values[1]))
    push!(manager.wave_PE, T(values[2]))
    push!(manager.wave_CE, T(values[3]))
    push!(manager.mean_flow_KE, T(values[4]))
    push!(manager.mean_flow_PE, T(values[5]))
    manager.last_time = T(simulation.clock.time)
    manager.last_iteration = simulation.clock.iteration
    _advance_diagnostics_deadline!(manager, simulation.clock.time)
    return manager
end

function _maybe_record_simulation_diagnostics!(simulation::Simulation;
    initial::Bool=false, as_stepped::Bool=false)

    manager = simulation.diagnostics_manager
    manager === nothing && return simulation
    due = _diagnostics_due(manager, simulation.clock; initial)
    due && _record_energy_diagnostics!(manager, simulation; as_stepped)
    length(manager.time) > manager.written || return simulation
    # Keep the files current, so that a run that is killed keeps its series.
    # A state file written at this iteration is a point a run can restart
    # from, so the series on disk reaches it and the restart leaves no gap.
    output = simulation.output_manager
    checkpoint = output !== nothing &&
                 output.last_iteration === simulation.clock.iteration
    if checkpoint ||
       (due && Base.time() - manager.last_write >= _ENERGY_WRITE_INTERVAL)
        _write_energy_diagnostics!(manager, simulation)
    end
    return simulation
end

"""
Write a NetCDF file through `build(dataset)` atomically: into a temporary file
that then replaces `path`, so a reader never sees a partly written file.
"""
function _write_atomically(build, path::AbstractString; format=:netcdf3_classic)
    _existing_output_file(path)
    # Let NetCDF create the file with the normal output permissions.
    mktempdir(dirname(abspath(path))) do directory
        temporary = joinpath(directory, basename(path))
        NCDataset(build, temporary, "c"; format)
        # A same-filesystem rename replaces a file atomically and refuses a
        # directory target, including one created after the preflight check.
        Base.Filesystem.rename(temporary, path)
    end
    return path
end

function _define_energy_time!(dataset, times, series_id)
    dataset.attrib["series_id"] = series_id
    dataset.dim["time"] = length(times)
    _define_vector!(dataset, "time", "time", times, "time")
    dataset.attrib["units_convention"] = _UNITS_CONVENTION
    return dataset
end

function _write_energy_diagnostics!(manager::EnergyDiagnosticsManager,
    simulation::Simulation)

    manager.last_write = Base.time()
    isempty(manager.time) && return manager
    records = length(manager.time)
    path = manager.specification.path
    for (name, long_name) in _ENERGY_COMPONENTS
        _write_atomically(joinpath(path, "$(name).nc")) do dataset
            _define_energy_time!(dataset, manager.time, simulation.series_id)
            _define_vector!(dataset, String(name), "time",
                            getfield(manager, name), long_name)
            dataset.attrib["title"] = "QG-YBJ energy diagnostic"
        end
    end

    total_wave = manager.wave_KE .+ manager.wave_PE .+ manager.wave_CE
    total_flow = manager.mean_flow_KE .+ manager.mean_flow_PE
    # Asselin & Young (2019), equation (3.7): wave kinetic energy is
    # informational and is not part of the conserved coupled energy.
    coupled_energy = total_flow .+ manager.wave_PE .+ manager.wave_CE
    _write_atomically(joinpath(path, "total_energy.nc")) do dataset
        _define_energy_time!(dataset, manager.time, simulation.series_id)
        for (name, long_name) in _ENERGY_COMPONENTS
            _define_vector!(dataset, String(name), "time",
                            getfield(manager, name), long_name)
        end
        _define_vector!(dataset, "total_wave_energy", "time", total_wave,
            "wave_KE + wave_PE + wave_CE")
        _define_vector!(dataset, "total_flow_energy", "time", total_flow,
            "mean_flow_KE + mean_flow_PE")
        _define_vector!(dataset, "coupled_energy", "time", coupled_energy,
            "total_flow_energy + wave_PE + wave_CE, conserved by the ideal " *
            "coupled system (Asselin & Young 2019, eq. 3.7)")
        _define_vector!(dataset, "total_energy", "time", total_wave .+ total_flow,
            "total_wave_energy + total_flow_energy")
        dataset.attrib["title"] = "QG-YBJ total energy diagnostics"
    end
    manager.written = records
    return manager
end

function _finish_simulation_diagnostics!(simulation::Simulation)
    manager = simulation.diagnostics_manager
    (manager === nothing || manager.closed) && return simulation
    try
        if simulation.state !== Failed &&
           manager.last_iteration !== simulation.clock.iteration
            _record_energy_diagnostics!(manager, simulation)
        end
        _write_energy_diagnostics!(manager, simulation)
    catch
        simulation.state = Failed
        rethrow()
    finally
        manager.closed = true
    end
    return simulation
end

function _finish_simulation_output!(simulation::Simulation; as_stepped::Bool=false)
    manager = simulation.output_manager
    (manager === nothing || manager.closed) && return simulation

    try
        if simulation.state !== Failed &&
           manager.last_iteration !== simulation.clock.iteration
            _write_model_state_file!(manager, simulation; as_stepped)
        end
    catch
        simulation.state = Failed
        rethrow()
    finally
        manager.closed = true
    end
    return simulation
end

function _read_restart(model::QGYBJModel, path::AbstractString)
    return NCDataset(path, "r") do dataset
        if haskey(dataset.attrib, "wave_formulation")
            stored = String(dataset.attrib["wave_formulation"])
            expected = _wave_formulation_name(model)
            stored == expected || throw(ArgumentError(
                "restart wave formulation is $stored; model uses $expected"))
        end
        if haskey(dataset.attrib, "generalized_pv")
            stored = String(dataset.attrib["generalized_pv"])
            expected = _generalized_pv_convention(model)
            stored == expected || throw(ArgumentError(
                "restart generalized-PV convention is $stored; " *
                "model requires $expected"))
        end
        _check_restart_configuration(model, dataset, path)
        fields = model.fields
        q = _read_restart_spectrum(dataset, "q", fields.q, path)
        B = _read_restart_spectrum(dataset, "B", fields.B, path)
        psi = model.physics.flow isa FixedFlow ?
              _read_restart_streamfunction(dataset, path, fields.psi) : nothing
        if haskey(dataset.attrib, "flow_evolution")
            stored = String(dataset.attrib["flow_evolution"])
            expected = _flow_evolution_name(model)
            stored == expected || model.physics.flow isa FixedFlow ||
                @warn "Restart file $path was written by a $stored model; this " *
                      "model's flow evolves, so its streamfunction is inverted " *
                      "from the file's q"
        end
        time = haskey(dataset, "time") ? Float64(dataset["time"][1]) : nothing
        iteration = haskey(dataset.attrib, "iteration") ?
                    Int(dataset.attrib["iteration"]) : nothing
        time !== nothing && !isfinite(time) &&
            throw(ArgumentError("restart file $path has a non-finite time"))
        series_id = get(dataset.attrib, "series_id", nothing)
        series_id === nothing || (series_id isa AbstractString && !isempty(series_id)) ||
            throw(ArgumentError("invalid checkpoint series ID in $path"))
        projected = get(dataset.attrib, "wave_envelope_projection", "none") ==
                    _projection_name(model)
        origin_names = ("clock_origin_time", "clock_origin_iteration",
                        "clock_origin_time_step")
        clock_origin = all(name -> haskey(dataset.attrib, name), origin_names) ?
            (Float64(dataset.attrib[origin_names[1]]),
             Int(dataset.attrib[origin_names[2]]),
             Float64(dataset.attrib[origin_names[3]])) : nothing
        (; q, B, psi, time, iteration, series_id, projected, clock_origin)
    end
end

"""Read both full x-y-z components of a checkpoint spectrum before combining them."""
function _read_restart_spectrum(dataset, field, destination, path)
    nz, nx, ny = size(destination)
    expected = (nx, ny, nz)
    re, im_part = map(("real", "imag")) do part
        name = "$(field)_hat_$part"
        haskey(dataset, name) || throw(ArgumentError("restart $path is missing $name"))
        variable = dataset[name]
        size(variable) == expected || throw(DimensionMismatch(
            "restart $name in $path has size $(size(variable)); expected $expected"))
        for (dim, axis) in zip(dimnames(variable), (:x, :y, :z))
            named = dim == "kx_index" ? :x : dim == "ky_index" ? :y : _axis_of(dim)
            (named === nothing || named === axis) || throw(DimensionMismatch(
                "restart $name in $path has dimension $dim on its $axis axis"))
        end
        return variable[:, :, :]
    end
    values = _from_xyz(re .+ im .* im_part)
    return _validated_restart_field(values, destination, field, path)
end

"""Validate and convert a checkpoint field on the host before modifying the model."""
function _validated_restart_field(values, destination, name, path)
    description = "restart $name in $path"
    numbers = _checked_field_values(values, description)
    typed = convert(Array{eltype(destination)}, numbers)
    typed === numbers || all(isfinite, typed) || throw(ArgumentError(
        "$description has values outside the model's precision"))
    return typed
end

"""
The streamfunction of a restart file, for a `FixedFlow` model, whose flow is
prescribed rather than inverted from q: the Fourier coefficients `psi_hat`,
or else the physical `psi` of an older file, transformed.
"""
function _read_restart_streamfunction(dataset, path, destination)
    if haskey(dataset, "psi_hat_real") || haskey(dataset, "psi_hat_imag")
        return _read_restart_spectrum(dataset, "psi", destination, path)
    end
    haskey(dataset, "psi") || throw(ArgumentError(
        "restart file $path holds no streamfunction, which a FixedFlow " *
        "model needs: its flow is prescribed, not inverted from q"))
    values = _from_xyz(dataset["psi"][:, :, :])
    size(values) == size(destination) ||
        throw(DimensionMismatch("restart ψ dimensions do not match restart q"))
    psi = ComplexF64.(_checked_field_values(values, "restart ψ in $path"))
    FFTW.fft!(psi, (2, 3))
    return _validated_restart_field(psi, destination, "ψ", path)
end

"""Check the grid locations recorded in a checkpoint, including its origin."""
function _check_restart_axis(dataset, path, name, expected, extent_name, extent, bound)
    haskey(dataset, name) || return
    variable = dataset[name]
    size(variable) == size(expected) || throw(DimensionMismatch(
        "restart $name dimensions in $path do not match the model grid"))
    stored = _checked_field_values(variable[:], "restart $name coordinates in $path")
    # State files write coordinates as Float64 and extents in the grid's
    # native precision. Account for how a Float32 grid formed its nodes.
    stored_float32 = if haskey(dataset.attrib, extent_name)
        dataset.attrib[extent_name] isa Float32
    else
        all(value -> value == Float32(value), stored)
    end
    mixed = stored_float32 != (eltype(expected) === Float32)
    precision = mixed ? eps(Float32) : eps(Float64)
    atol = 4 * precision * Float64(extent)
    matches = all(eachindex(expected)) do k
        if k == bound
            # Input bounds have no accumulated spacing error.
            return mixed ? Float32(stored[k]) == Float32(expected[k]) :
                           isapprox(stored[k], expected[k]; rtol=eps(Float64))
        end
        isapprox(stored[k], expected[k]; atol, rtol=mixed ? precision : 0)
    end
    matches || throw(ArgumentError("restart $name coordinates in $path differ from the model grid"))
    return nothing
end

"""Check the checkpoint grid and warn when f or N² would change the inversion."""
function _check_restart_configuration(model::QGYBJModel, dataset, path)
    attributes = dataset.attrib
    grid = model.grid
    for (name, value) in zip(("Lx", "Ly", "Lz"), grid.extent)
        haskey(attributes, name) || continue
        stored = Float64(attributes[name])
        isapprox(stored, value; rtol=1e-6) || throw(ArgumentError(
            "restart file $path is for a domain with $name = $stored; " *
            "the model has $name = $value"))
    end
    Lx, Ly, Lz = grid.extent
    _check_restart_axis(dataset, path, "x", grid.x, "Lx", Lx, 1)
    _check_restart_axis(dataset, path, "y", grid.y, "Ly", Ly, 1)
    _check_restart_axis(dataset, path, "z", grid.z, "Lz", Lz, nothing)
    _check_restart_axis(dataset, path, "z_face", @view(grid.z_faces[2:end]),
                        "Lz", Lz, length(grid.z))
    f = model.physics.coriolis.f
    if haskey(attributes, "f0") && !isapprox(Float64(attributes["f0"]), f; rtol=1e-6)
        @warn "Restart file $path was written with f0 = $(attributes["f0"]); " *
              "the model uses f0 = $f, which changes the flow inverted from q"
    end
    coefficients = model.runtime.coefficients
    for (name, expected) in (("N2", coefficients.N²), ("N2_face", coefficients.N²_face))
        haskey(dataset, name) || continue
        stored = dataset[name][:]
        matches = length(stored) == length(expected) && all(value -> value isa Real, stored) &&
                  isapprox(stored, expected; rtol=1e-6)
        matches && continue
        @warn "Restart file $path was written with a different N² profile ($name), " *
              "which changes the flow inverted from q"
        break
    end
    return nothing
end

"""
    restore!(model, path)
    restore!(simulation, path)

Restore the prognostic `q` and `B` fields from a simulation state file and
rebuild the model's diagnostic fields. The grid dimensions, extents, and
recorded coordinates must match. A different f or N² produces a warning.

A `FixedFlow` model takes its prescribed streamfunction from the file; an
evolving flow is inverted from the restored q.

Restoring a `Simulation` also sets its clock to the file's time and
iteration, so output, diagnostics, and particles continue from there, and
`stop_time` and `stop_iteration` keep counting from the original start.
"""
function restore!(model::QGYBJModel, path::AbstractString)
    _restore_fields!(model, path)
    return model
end

function restore!(simulation::Simulation, path::AbstractString)
    _assert_mutable(simulation)
    source = stat(path)
    restart = _restore_fields!(simulation.model, path)
    T = typeof(simulation.clock.time)
    restart.time === nothing || (simulation.clock.time = T(restart.time))
    restart.iteration === nothing ||
        (simulation.clock.iteration = restart.iteration)
    # The clock of the run that wrote the file counts from this origin, and
    # so does a run that continues it (see `_clock_origin!`).
    simulation.clock_origin = restart.clock_origin
    simulation.restart_file = source
    simulation.series_id = restart.series_id === nothing ? _new_series_id() : restart.series_id
    # A checkpoint written after a step holds a B this model's step has
    # already projected: the first step of the run takes it as it is.
    simulation.restart_fingerprint = nothing
    if restart.projected
        simulation.model.runtime.step_state = :projected
        simulation.restart_fingerprint = _state_fingerprint(simulation.model)
    end
    return simulation
end

function _restore_fields!(model::QGYBJModel, path::AbstractString)
    model.runtime.finalized && error("cannot restore a finalized model")
    restart = _read_restart(model, path)
    _state_changed!(model)
    copy_from_host!(model.fields.q, restart.q)
    copy_from_host!(model.fields.B, restart.B)
    if restart.psi === nothing
        invert_q_to_psi!(model)
    else
        copy_from_host!(model.fields.psi, restart.psi)
    end
    compute_velocities!(model; compute_w=false)
    _refresh_wave_diagnostics!(model)
    return restart
end

"""
The domain-mean energies of `model`'s current state, named as the energy
diagnostics record them, rebuilt from the prognostic fields without changing
any model field.
"""
function _model_energies(model::QGYBJModel)
    _operator_context(model)   # errors for a finalized model
    values = _current_energy_components(model)
    return NamedTuple{first.(_ENERGY_COMPONENTS)}(Float64.(values))
end

"""
    flow_kinetic_energy(model)

The domain-mean kinetic energy of the balanced flow, ½⟨u² + v²⟩ (m² s⁻² in a
dimensional setup): the `mean_flow_KE` that the energy diagnostics record. It
is computed from the prognostic q (or a `FixedFlow` model's prescribed ψ),
changes no model field, and is a host scalar, also on a GPU.
"""
Diagnostics.flow_kinetic_energy(model::QGYBJModel) =
    _model_energies(model).mean_flow_KE

"""
    wave_energy(model) -> (; kinetic, potential, correction)

The domain-mean wave energies of `model`, as the energy diagnostics record
them (`wave_KE`, `wave_PE`, and `wave_CE`): the kinetic energy ½⟨|LA|²⟩ of
the wave velocity, the potential energy, and the YBJ⁺ correction (zero for
`YBJ()`). With the balanced flow's energy, the potential and correction
energies make up the energy that the ideal coupled system conserves
(Asselin & Young 2019, eq. 3.7); the kinetic energy is informational. They
are rebuilt from the prognostic B and change no model field.
"""
function Diagnostics.wave_energy(model::QGYBJModel)
    energies = _model_energies(model)
    return (kinetic=energies.wave_KE, potential=energies.wave_PE,
            correction=energies.wave_CE)
end
