using Test
using NCDatasets
using QGYBJplus

@testset "Model-owned particle state and advection" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(
        grid=grid,
        coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0),
        closure=HorizontalHyperdiffusivity(
            flow=FlowHyperdiffusivity(coefficient=0),
            wave=WaveHyperdiffusivity(coefficient=0)),
        flow=FixedFlow(),
        formulation=PassiveWave(),
        linear=LinearDynamics(),
        no_dispersion=NoDispersion(),
        verbose=false,
    )

    try
        @test hasproperty(model, :particles)
        @test model.particles === nothing

        box = particles_in_box(
            Float64,
            -0.5;
            x_max=grid.extent[1],
            y_max=grid.extent[2],
            nx=2,
            ny=3,
        )
        @test initialize_particles!(model, box) === model
        @test model.particles isa ParticleTracker
        @test model.particles.model === model
        @test model.particles.particles.np == 6

        distributions = (
            (particles_in_grid_3d(
                x_max=grid.extent[1], y_max=grid.extent[2],
                z_max=grid.extent[3], nx=2, ny=2, nz=2,
                precision=Float64), 8),
            (particles_in_layers(
                [-0.75, -0.25];
                x_max=grid.extent[1], y_max=grid.extent[2],
                nx=2, ny=2, precision=Float64), 8),
            (particles_random_3d(
                5;
                x_max=grid.extent[1], y_max=grid.extent[2],
                z_max=grid.extent[3], seed=42, precision=Float64), 5),
            (particles_custom(
                [(0.2, 0.3, -0.8), (1.2, 1.3, -0.2)];
                precision=Float64), 2),
        )
        for (configuration, expected_count) in distributions
            initialize_particles!(model, configuration)
            @test model.particles.particles.np == expected_count
        end

        for interpolation in (TRILINEAR, TRICUBIC, QUINTIC)
            configuration = particles_in_box(
                Float64,
                -0.5;
                x_max=grid.extent[1],
                y_max=grid.extent[2],
                nx=2,
                ny=2,
                interpolation_method=interpolation,
            )
            initialize_particles!(model, configuration)
            tracker = model.particles
            # Uniform horizontal velocity is reproduced everywhere.
            @test_throws ArgumentError interpolate_velocity_at_position(
                Float64(π), Float64(π), -0.5, tracker)
            fill!(tracker.current.u, 1.0)
            fill!(tracker.current.v, -0.5)
            tracker.current.valid = true
            @test all((-0.5, -0.05, 0.0, -1.0)) do z
                velocity = interpolate_velocity_at_position(
                    Float64(π), Float64(π), z, tracker)
                all(isapprox.(velocity, (1.0, -0.5)))
            end
        end

        for method in (:euler, :rk2, :rk4)
            configuration = particles_in_box(
                Float64,
                -0.5;
                x_max=grid.extent[1],
                y_max=grid.extent[2],
                nx=2,
                ny=2,
                integration_method=method,
            )
            initialize_particles!(model, configuration)
            initial_positions = copy(model.particles.particles.x)
            @test advect_particles!(model, 0.1; current_time=0.0) === model
            @test model.particles.particles.x ≈ initial_positions
            @test model.particles.particles.time ≈ 0.1
        end

        @testset "particles keep their depth and wrap around the domain" begin
            initialize_particles!(model, box)
            tracker = model.particles
            particles = tracker.particles
            fill!(tracker.current.u, 1.0)
            fill!(tracker.current.v, -0.5)
            x₀, y₀, z₀ = copy(particles.x), copy(particles.y), copy(particles.z)

            # Far enough to cross the periodic boundaries several times.
            QGYBJplus.UnifiedParticleAdvection._advance_particles!(tracker, 0.0, 20.0)

            @test particles.x ≈ mod.(x₀ .+ 20, 2π)
            @test particles.y ≈ mod.(y₀ .- 10, 2π)
            @test particles.z == z₀
            @test particles.u ≈ fill(1.0, 6)
            @test particles.v ≈ fill(-0.5, 6)
        end

        @testset "single-precision particles and the default output interoperate" begin
            @test particles_in_box(-0.5; x_max=grid.extent[1],
                                   y_max=grid.extent[2]) isa ParticleConfig{Float64}
            single_box = particles_in_box(
                Float32,
                -0.5;
                x_max=grid.extent[1],
                y_max=grid.extent[2],
                nx=2,
                ny=2,
            )
            @test single_box isa ParticleConfig{Float32}
            initialize_particles!(model, single_box)
            tracker = model.particles

            mktempdir() do output_dir
                manager = ParticleOutputManager(
                    output_dir;
                    save_interval_iter=1,
                    save_interval_time=0.0,
                    output_mode=:trajectory,
                )
                @test QGYBJplus.setup_particle_output!(manager, tracker) === manager
                @test QGYBJplus.save_particle_positions!(manager, tracker, 0, 0.0) === manager
                @test QGYBJplus.finalize_particle_output!(manager, tracker) === manager
                @test manager.time_series == [0.0]
                @test length(manager.x_series) == 1
                @test eltype(only(manager.x_series)) === Float64
                @test only(manager.x_series) ≈ Float64.(tracker.particles.x)
                @test isfile(joinpath(
                    output_dir, "particles", "particles_trajectory.nc"))
            end
        end

        @testset "automatic trajectory splitting is transactional" begin
            # Splitting needs a tracker that keeps a history.
            initialize_particles!(model, box)
            @test_throws ArgumentError QGYBJplus.UnifiedParticleAdvection.enable_auto_file_splitting!(
                model.particles, "unused"; max_points_per_file=1)
            history_box = particles_in_box(Float64, -0.5; x_max=grid.extent[1],
                y_max=grid.extent[2], nx=2, ny=3, save_interval=0.0)
            initialize_particles!(model, history_box)
            tracker = model.particles
            particles = tracker.particles
            empty!(particles.x_history)
            empty!(particles.y_history)
            empty!(particles.z_history)
            empty!(particles.id_history)
            empty!(particles.time_history)

            mktempdir() do output_dir
                base = joinpath(output_dir, "trajectory")
                @test_throws ArgumentError QGYBJplus.UnifiedParticleAdvection.enable_auto_file_splitting!(
                    tracker, base; max_points_per_file=0)
                QGYBJplus.UnifiedParticleAdvection.enable_auto_file_splitting!(
                    tracker, base; max_points_per_file=1)
                particles.time = 0.0
                QGYBJplus.UnifiedParticleAdvection.save_particle_state!(tracker)
                particles.time = 1.0
                QGYBJplus.UnifiedParticleAdvection.save_particle_state!(tracker)

                first_segment = "$(base).nc"
                @test isfile(first_segment)
                if isfile(first_segment)
                    NCDataset(first_segment, "r") do dataset
                        @test dataset["time"][:] ≈ [0.0]
                    end
                end
                @test particles.time_history ≈ [1.0]
                @test tracker.output_file_sequence == 1
            end

            initialize_particles!(model, history_box)
            tracker = model.particles
            particles = tracker.particles
            empty!(particles.x_history)
            empty!(particles.y_history)
            empty!(particles.z_history)
            empty!(particles.id_history)
            empty!(particles.time_history)
            mktempdir() do output_dir
                base = joinpath(output_dir, "missing", "trajectory")
                QGYBJplus.UnifiedParticleAdvection.enable_auto_file_splitting!(
                    tracker, base; max_points_per_file=1)
                particles.time = 0.0
                QGYBJplus.UnifiedParticleAdvection.save_particle_state!(tracker)
                particles.time = 1.0

                # The segment's directory is missing, so writing it fails.
                @test_throws Base.IOError QGYBJplus.UnifiedParticleAdvection.save_particle_state!(tracker)
                @test particles.time_history ≈ [0.0]
                @test tracker.output_file_sequence == 0
            end
        end

        # A tracker that also keeps its in-memory history.
        initialize_particles!(model, particles_in_box(
            Float64, -0.5; x_max=grid.extent[1], y_max=grid.extent[2],
            nx=2, ny=3, save_interval=0.1))
        mktempdir() do output_dir
            particle_output = ParticleOutputManager(
                output_dir;
                save_interval_iter=1,
                save_interval_time=0.0,
                output_mode=:trajectory,
            )
            simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=2,
                output=false,
                particle_output=particle_output,
                verbose=false,
            )
            @test simulation.particle_output_manager === particle_output
            run!(simulation)
            @test model.particles.particles.time ≈ simulation.clock.time
            @test model.particles.particles.time_history ≈ [0.0, 0.1, 0.2]
            @test particle_output.save_count == 3
            @test particle_output.time_series ≈ [0.0, 0.1, 0.2]
            @test particle_output.closed
            trajectory_path = joinpath(
                output_dir, "particles", "particles_trajectory.nc")
            @test isfile(trajectory_path)
            NCDataset(trajectory_path, "r") do dataset
                @test dataset["time"][:] ≈ [0.0, 0.1, 0.2]
                @test size(dataset["x"]) == (6, 3)
            end
        end

        mktempdir() do output_dir
            blocked_snapshot = joinpath(
                output_dir, "particles", "particles_00000000.nc")
            mkpath(blocked_snapshot)
            particle_output = ParticleOutputManager(
                output_dir;
                save_interval_iter=1,
                save_interval_time=0.0,
                output_mode=:snapshots,
            )
            failing_simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=1,
                output=false,
                particle_output=particle_output,
                verbose=false,
            )
            @test_throws ArgumentError run!(failing_simulation)
            @test failing_simulation.state == Ready
            @test isdir(blocked_snapshot)
            @test !particle_output.initialized
            @test !particle_output.closed

            # The same collision, introduced after successful manager setup,
            # fails during the write and closes the manager.
            rm(blocked_snapshot)
            QGYBJplus.setup_particle_output!(particle_output, model.particles)
            mkdir(blocked_snapshot)
            # Atomic output checks the destination before opening NetCDF.
            @test_throws ArgumentError run!(failing_simulation)
            @test isdir(blocked_snapshot)
            @test failing_simulation.state == Failed
            @test particle_output.save_count == 0
            @test particle_output.closed
        end
    finally
        finalize_model!(model)
    end
end

@testset "Single-precision particles advect with every integrator" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), verbose=false)
    try
        set!(model; ψ=(x, y, z) -> 0.1sin(x) * cos(y), pv_method=:barotropic,
             verbose=false)
        for method in (:euler, :rk2, :rk4)
            box = particles_in_box(Float32, -0.5; x_max=grid.extent[1],
                                   y_max=grid.extent[2], nx=2, ny=2,
                                   integration_method=method)
            initialize_particles!(model, box)
            advect_particles!(model, 0.1; current_time=0.0)
            positions = model.particles.particles.x
            @test eltype(positions) === Float32
            @test all(isfinite, positions)
        end
    finally
        finalize_model!(model)
    end
end

"""Model with a prescribed wave field B(x, y, z), no mean flow and no feedback."""
function wave_only_model(wave_at; f=1.0)
    grid = RectilinearGrid(size=(32, 32, 16), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=f),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), formulation=YBJPlus(), verbose=false)
    nx, ny, nz = grid.size
    wave = ComplexF64[wave_at(grid.x[i], grid.y[j], grid.z[k])
                      for k in 1:nz, i in 1:nx, j in 1:ny]
    set!(model; B=FieldArray(wave), verbose=false)
    return model
end

"""Advect particles in `model` for `periods` inertial periods; displacements."""
function particle_displacements(model, motion; periods=1, steps=128, f=1.0)
    initialize_particles!(model, particles_in_box(Float64, -0.3;
        x_min=0.5, x_max=5.5, y_min=0.5, y_max=5.5, nx=3, ny=3,
        wave_motion=motion, integration_method=:rk4,
        interpolation_method=TRICUBIC))
    particles = model.particles.particles
    x0, y0 = copy(particles.x), copy(particles.y)
    Δt = 2π / f / steps
    half = nothing
    for n in 0:(periods * steps - 1)
        advect_particles!(model, Δt; current_time=n * Δt)
        n + 1 == steps ÷ 2 && (half = hypot.(particles.x .- x0, particles.y .- y0))
    end
    return (horizontal=hypot.(particles.x .- x0, particles.y .- y0), half=half)
end

@testset "Particles follow the Lagrangian mean or the inertial oscillation" begin
    profile(z) = cos(π * (z + 1))   # zero depth mean
    # A horizontally uniform wave: no Stokes drift and no mean flow.
    LA = 0.05 + 0.02im
    model = wave_only_model((x, y, z) -> LA * profile(z))
    try
        averaged = particle_displacements(model, :averaged)
        @test maximum(averaged.horizontal) == 0
        # Instantaneous particles trace inertial circles of diameter 2|LA|/f.
        instantaneous = particle_displacements(model, :instantaneous)
        @test maximum(instantaneous.horizontal) < 1e-12
        @test instantaneous.half ≈ fill(2abs(LA * profile(-0.3)), 9) rtol=1e-3
    finally
        finalize_model!(model)
    end

    # Waves with horizontal structure and no mean flow: the Lagrangian mean is
    # zero, so over a period the orbits' own Stokes drift cancels the
    # Eulerian mean, -Stokes drift. Adding the drift instead would leave twice
    # the Stokes displacement.
    a = 0.01
    model = wave_only_model((x, y, z) -> a * profile(z) * (1 + 0.5cos(x) + 0.3im * sin(y)))
    try
        compute_velocities!(model)
        compute_wave_velocities!(model; include_wave_velocity=false)
        stokes = maximum(hypot.(model.fields.u, model.fields.v)) * 2π
        drift = particle_displacements(model, :instantaneous; steps=256)
        @test maximum(drift.horizontal) < 0.02 * stokes
    finally
        finalize_model!(model)
    end

    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), verbose=false)
    try
        @test_throws ArgumentError initialize_particles!(model,
            particles_in_box(Float64, -0.5; x_max=2π, y_max=2π, use_ybj_w=true))
        @test_throws ArgumentError initialize_particles!(model,
            particles_in_box(Float64, -0.5; x_max=2π, y_max=2π, wave_motion=:eulerian))
        # Particles move horizontally.
        @test_throws ArgumentError initialize_particles!(model,
            particles_in_box(Float64, -0.5; x_max=2π, y_max=2π, use_3d_advection=true))
        @test_throws ArgumentError particles_in_grid_3d(x_max=2π, y_max=2π, z_max=1.0,
            nx=2, ny=2, nz=2, use_3d_advection=true)
    finally
        finalize_model!(model)
    end
end

@testset "Particle defaults and method validation" begin
    configuration = ParticleConfig{Float64}(x_max=1.0, y_max=1.0, z_level=-0.5)
    @test configuration.integration_method === :rk2
    @test configuration.interpolation_method == TRICUBIC
    volume = particles_in_grid_3d(x_max=1.0, y_max=1.0, z_max=1.0,
                                  nx=2, ny=2, nz=2, precision=Float64)
    @test volume.integration_method === :rk2
    @test volume.interpolation_method == TRICUBIC

    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), verbose=false)
    try
        @test_throws ArgumentError initialize_particles!(model, particles_in_box(
            Float64, -0.5; x_max=2π, y_max=2π, integration_method=:rk3))
        @test_logs (:warn, r"ADAPTIVE") initialize_particles!(model,
            particles_in_box(Float64, -0.5; x_max=2π, y_max=2π,
                             interpolation_method=ADAPTIVE))
    finally
        finalize_model!(model)
    end

    # ADAPTIVE interpolates exactly as TRICUBIC.
    u = [sin(1.0i + 2.0j + 3.0k) for k in 1:4, i in 1:8, j in 1:8]
    v, w = cos.(u), u .^ 2
    info = (dx=2π / 8, dy=2π / 8, dz=0.25, Lx=2π, Ly=2π, Lz=1.0,
            z_min=-1.0, z_max=0.0, z0=-0.875)
    bc = (periodic_x=true, periodic_y=true)
    for (x, y, z) in ((0.3, 5.9, -0.97), (2.2, 1.1, -0.4), (6.1, 0.2, -0.02))
        @test interpolate_velocity_advanced(x, y, z, u, v, w, info, bc, ADAPTIVE) ==
              interpolate_velocity_advanced(x, y, z, u, v, w, info, bc, TRICUBIC)
    end
end

@testset "Particle interpolation reproduces grid values and converges" begin
    interpolate_fields = QGYBJplus.UnifiedParticleAdvection.interpolate_fields
    L = 2π
    # cos(πz) is even and sin(πz) odd about both z = 0 and z = -1, like the
    # horizontal and the vertical velocity, so their mirrored columns are
    # smooth and the order holds in the boundary cells too.
    even(x, y, z) = sin(x + 0.3) * cos(2y) * cos(π * z)
    odd(x, y, z) = sin(x + 0.3) * cos(2y) * sin(π * z)
    function sampled(n)
        dx, dz = L / n, 1 / n
        z0 = -1 + dz / 2
        values(f) = [f((i - 1) * dx, (j - 1) * dx, z0 + (k - 1) * dz)
                     for k in 1:n, i in 1:n, j in 1:n]
        info = (dx=dx, dy=dx, dz=dz, Lx=L, Ly=L, Lz=1.0,
                z_min=-1.0, z_max=0.0, z0=z0)
        return values(even), values(odd), info
    end
    bc = (periodic_x=true, periodic_y=true)
    # Quasi-random points over the whole domain, plus the boundaries.
    points = [(L * mod(0.618034m, 1), L * mod(0.414214m, 1), -mod(0.732051m, 1))
              for m in 1:200]
    append!(points, [(1.3, 2.1, 0.0), (4.4, 0.7, -1.0), (2.9, 5.5, -0.003)])
    expected_order = Dict(TRILINEAR => 1.8, TRICUBIC => 2.8, QUINTIC => 5.5)
    for method in (TRILINEAR, TRICUBIC, QUINTIC)
        errors = map((16, 32)) do n
            e, o, info = sampled(n)
            maximum(points) do (x, y, z)
                ie, io = interpolate_fields((e, o), (1, -1), x, y, z, info, bc, method)
                max(abs(ie - even(x, y, z)), abs(io - odd(x, y, z)))
            end
        end
        @test log2(errors[1] / errors[2]) > expected_order[method]

        e, o, info = sampled(8)
        for (k, i, j) in ((1, 1, 1), (2, 5, 8), (8, 3, 4))
            x, y = (i - 1) * info.dx, (j - 1) * info.dy
            z = info.z0 + (k - 1) * info.dz
            ie, io = interpolate_fields((e, o), (1, -1), x, y, z, info, bc, method)
            @test ie ≈ e[k, i, j] atol=1e-14
            @test io ≈ o[k, i, j] atol=1e-14
        end
        # Vertical velocity vanishes at the lid and the bottom.
        for z in (0.0, -1.0)
            @test abs(interpolate_fields((o,), (-1,), 1.3, 2.1, z, info, bc, method)[1]) < 1e-14
        end
    end
end

@testset "Particle interpolation rejects incompatible velocity grids" begin
    info = (dx=1.0, dy=1.0, dz=1.0, Lx=2.0, Ly=2.0, Lz=2.0)
    bc = (periodic_x=true, periodic_y=true)
    field = ones(2, 2, 2)
    @test_throws DimensionMismatch interpolate_velocity_advanced(
        1.0, 1.0, -0.5, field, zeros(1, 1, 1), field, info, bc, TRILINEAR)
    empty_field = zeros(0, 2, 2)
    @test_throws ArgumentError interpolate_velocity_advanced(
        1.0, 1.0, -0.5, empty_field, empty_field, empty_field, info, bc, TRILINEAR)
end

@testset "Particles stay in place until their release time" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), verbose=false)
    try
        set!(model; ψ=(x, y, z) -> 0.1sin(x) * cos(y), verbose=false)
        initialize_particles!(model, particles_in_box(Float64, -0.5;
            x_min=0.3, x_max=2.3, y_min=0.4, y_max=2.4, nx=2, ny=2,
            particle_advec_time=0.25))
        particles = model.particles.particles
        x₀ = copy(particles.x)
        for n in 0:1
            advect_particles!(model, 0.1; current_time=0.1n)
        end
        @test particles.x == x₀
        # Released at 0.25, within the third step: the particles move over the
        # rest of it, 0.05 at a speed of at most 0.1, not over the whole step.
        advect_particles!(model, 0.1; current_time=0.2)
        @test particles.x != x₀
        @test maximum(abs, particles.x .- x₀) <= 0.05 * 0.1
        @test particles.time ≈ 0.3
        x₀ = copy(particles.x)
        # The velocities at 0.3 are the flow's, not zero.
        velocity = [interpolate_velocity_at_position(particles.x[i], particles.y[i],
                        particles.z[i], model.particles, particles.time)
                    for i in 1:particles.np]
        @test particles.u == first.(velocity)
        @test particles.v == last.(velocity)
        @test all(>(0), particles.u .^ 2 .+ particles.v .^ 2)
        advect_particles!(model, 0.1; current_time=0.3)
        @test particles.x != x₀
    finally
        finalize_model!(model)
    end
end

@testset "Initial particle velocity uses the projected flow" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(; grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0),
        flow=EvolvingFlow(), feedback=NoFeedback(), verbose=false)
    try
        # The prescribed mode lies outside the nonlinear cutoff. It is in the
        # cached initial ψ but contributes no velocity to the first ETD step.
        set!(model; ψ=(x, y, z) -> -sin(3y),
            particles=particles_in_box(-0.5; x_min=0.3, x_max=0.3,
                y_min=0.0, y_max=0.0, nx=1, ny=1))
        tracker = model.particles
        x₀ = copy(tracker.particles.x)
        simulation = Simulation(model; Δt=0.1, stop_iteration=1,
                                output=false, diagnostics=false, verbose=false)
        run!(simulation)
        @test maximum(abs, tracker.previous.u) < 1e-12
        @test tracker.particles.x ≈ x₀ atol=1e-12 rtol=0
    finally
        finalize_model!(model)
    end
end

@testset "Particle trajectories are second-order accurate in time" begin
    # One Fourier mode ψ = -c(t) sin y decays under Laplacian damping,
    # c = exp(-t), which ETD-RK2 integrates exactly. Particles move with
    # u = c(t) cos y, so x(1) - x₀ = cos(y₀)(1 - e⁻¹). Starting on grid nodes
    # in y makes the interpolation exact, leaving only the time error.
    grid = RectilinearGrid(size=(16, 16, 4), extent=(2π, 2π, 1.0))
    y₀ = [grid.y[3], grid.y[6]]
    function displacement_error(method, steps; manual=false)
        model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
            stratification=ConstantStratification(N²=1.0), flow=EvolvingFlow(),
            closure=FlowHyperdiffusivity(coefficient=1.0, order=2),
            feedback=NoFeedback(), verbose=false)
        try
            set!(model; ψ=(x, y, z) -> -sin(y), verbose=false)
            initialize_particles!(model, particles_custom(
                [(1.0, y₀[1], -0.5), (2.0, y₀[2], -0.5)]; precision=Float64,
                integration_method=method))
            particles = model.particles.particles
            x₀ = copy(particles.x)
            Δt = 1 / steps
            if manual
                timestepper = ExponentialRungeKutta2(Δt=Δt)
                for n in 0:(steps - 1)
                    step!(model, timestepper)
                    advect_particles!(model, Δt; current_time=n * Δt)
                end
            else
                run!(Simulation(model; Δt, stop_iteration=steps, output=false,
                                verbose=false))
            end
            return maximum(abs, (particles.x .- x₀) .- cos.(y₀) .* (1 - exp(-1)))
        finally
            finalize_model!(model)
        end
    end

    order(e) = log2(e[1] / e[2])
    rk2 = [displacement_error(:rk2, steps) for steps in (10, 20)]
    @test order(rk2) > 1.95
    # Linear interpolation in time: the trapezoidal rule's error.
    @test rk2[1] ≈ 0.1^2 / 12 * (1 - exp(-1)) * maximum(abs, cos.(y₀)) rtol=0.02
    @test order([displacement_error(:rk4, steps) for steps in (10, 20)]) > 1.95
    @test 0.9 < order([displacement_error(:euler, steps) for steps in (10, 20)]) < 1.1
    @test order([displacement_error(:rk2, steps; manual=true) for steps in (10, 20)]) > 1.9
end

"""Model with a steady depth-dependent flow, no damping, for output tests."""
function particle_output_test_model()
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0),
        closure=HorizontalHyperdiffusivity(
            flow=FlowHyperdiffusivity(coefficient=0),
            wave=WaveHyperdiffusivity(coefficient=0)),
        verbose=false)
    set!(model; ψ=(x, y, z) -> 0.3sin(x) * cos(y) * cos(π * z), verbose=false)
    return model
end

"""Times and (particle, time) matrices of positions and velocities in a run's output."""
function read_particle_output(path, mode)
    directory = joinpath(path, "particles")
    if mode === :snapshots
        files = sort(filter(name -> endswith(name, ".nc"), readdir(directory)))
        snapshots = [NCDataset(joinpath(directory, file), "r") do dataset
                         (dataset.attrib["time"],
                          [dataset[name][:] for name in ("x", "y", "z", "u", "v")])
                     end for file in files]
        columns(k) = reduce(hcat, [last(snapshot)[k] for snapshot in snapshots])
        return (time=first.(snapshots), x=columns(1), y=columns(2), z=columns(3),
                u=columns(4), v=columns(5))
    end
    file = mode === :trajectory ? "particles_trajectory.nc" : "particles_stream.nc"
    NCDataset(joinpath(directory, file), "r") do dataset
        (time=dataset["time"][:], x=dataset["x"][:, :], y=dataset["y"][:, :],
         z=dataset["z"][:, :], u=dataset["u"][:, :], v=dataset["v"][:, :])
    end
end

@testset "Particle output modes agree and store velocities at the recorded times" begin
    records = Dict{Symbol, Any}()
    run_with(model, path, mode; overwrite=false) = redirect_stdout(devnull) do
        simulation = Simulation(model; Δt=0.05, stop_iteration=3, output=false,
            particle_output=ParticleOutputManager(path; save_interval_iter=1,
                save_interval_time=0.0, output_mode=mode, overwrite),
            verbose=false)
        run!(simulation)
    end
    for mode in (:trajectory, :streaming, :snapshots)
        model = particle_output_test_model()
        try
            initialize_particles!(model, particles_in_box(Float64, -0.4;
                x_min=0.2, x_max=6.0, y_min=0.3, y_max=6.1, nx=3, ny=2))
            mktempdir() do path
                run_with(model, path, mode)
                records[mode] = read_particle_output(path, mode)
                @test records[mode].time ≈ [0.0, 0.05, 0.1, 0.15]
                tracker = model.particles
                particles = tracker.particles
                @test records[mode].x[:, end] == particles.x
                velocity = [interpolate_velocity_at_position(particles.x[i],
                                particles.y[i], particles.z[i], tracker, particles.time)
                            for i in 1:particles.np]
                @test records[mode].u[:, end] == first.(velocity)
                @test records[mode].v[:, end] == last.(velocity)
                # Particles keep their depth.
                @test all(records[mode].z .== records[mode].z[:, 1])
                # The initial record holds the initial velocities too.
                @test all(>(0), records[mode].u[:, 1] .^ 2 .+ records[mode].v[:, 1] .^ 2)

                # Another run may not replace these files, unless asked to.
                @test_throws ArgumentError run_with(model, path, mode)
                run_with(model, path, mode; overwrite=true)
                @test length(read_particle_output(path, mode).time) == 4
            end
        finally
            finalize_model!(model)
        end
    end
    @test records[:streaming] == records[:trajectory]
    @test records[:snapshots] == records[:trajectory]
end

@testset "Tracker history is opt-in and keeps its schedule" begin
    model = particle_output_test_model()
    box(; kwargs...) = particles_in_box(Float64, -0.5; x_max=2π, y_max=2π,
                                        nx=2, ny=1, kwargs...)
    advance!(steps) = foreach(n -> advect_particles!(model, 0.05;
                                                      current_time=0.05n), 0:(steps - 1))
    try
        mktempdir() do path
            initialize_particles!(model, box())
            advance!(4)
            @test isempty(model.particles.particles.time_history)
            @test_logs (:warn, r"save_interval") write_particle_trajectories(
                joinpath(path, "none.nc"), model.particles)

            # Records fall on the nominal times despite rounding (0.25 + 0.05
            # is below 0.3 in floating point).
            initialize_particles!(model, box(save_interval=0.1))
            advance!(10)
            history = model.particles.particles
            @test history.time_history ≈ 0.0:0.1:0.5

            file = joinpath(path, "trajectories.nc")
            write_particle_trajectories(file, model.particles)
            # An existing file is kept unless overwrite is asked for.
            @test_throws ArgumentError write_particle_trajectories(file, model.particles)
            write_particle_trajectories(file, model.particles; overwrite=true)
            NCDataset(file, "r") do dataset
                @test dataset.attrib["y_period"] ≈ 2π
            end
            trajectories = read_particle_trajectories(file)
            @test trajectories.x == reduce(hcat, history.x_history)
            @test trajectories.z == reduce(hcat, history.z_history)
            @test trajectories.time == history.time_history

            # A full history warns once instead of dropping records silently.
            initialize_particles!(model, box(save_interval=0.0, max_save_points=3))
            @test_logs (:warn, r"max_save_points") advance!(6)
            @test length(model.particles.particles.time_history) == 3
        end
    finally
        finalize_model!(model)
    end
end

@testset "Particle trajectories without coordinate variables" begin
    mktempdir() do path
        file = joinpath(path, "trajectories.nc")
        positions = reshape(collect(1.0:12.0), 3, 4)
        NCDataset(file, "c") do dataset
            dataset.dim["particle"] = 3
            dataset.dim["time"] = 4
            for name in ("x", "y", "z")
                defVar(dataset, name, positions, ("particle", "time"))
            end
        end
        data = read_particle_trajectories(file)
        @test data.particle_ids == 1:3
        @test data.time == 1:4
        @test data.x == data.y == data.z == positions
    end
end

@testset "Standalone particle files grow and report errors" begin
    model = particle_output_test_model()
    try
        initialize_particles!(model, particles_in_box(Float64, -0.5;
            x_max=2π, y_max=2π, nx=2, ny=2))
        tracker = model.particles
        mktempdir() do path
            file = joinpath(path, "series.nc")
            create_particle_output_file(file, tracker)
            for n in 0:2
                advect_particles!(model, 0.05; current_time=0.05n)
                QGYBJplus.ParticleIO.append_particle_data!(file, tracker, 0)
            end
            NCDataset(file, "r") do dataset
                @test dataset["time"][:] ≈ [0.05, 0.1, 0.15]
                @test dataset["x"][:, end] == tracker.particles.x
                @test dataset["u"][:, end] == tracker.particles.u
            end
            # An index past the next record left fill values that read back
            # as positions; the record follows the last one instead.
            QGYBJplus.ParticleIO.append_particle_data!(file, tracker, 6)
            NCDataset(file, "r") do dataset
                @test dataset["time"][:] ≈ [0.05, 0.1, 0.15, 0.15]
                @test dataset["x"][:, end] == tracker.particles.x
            end
            missing_directory = joinpath(path, "missing")
            @test_throws Base.IOError write_particle_snapshot(
                joinpath(missing_directory, "snapshot.nc"), tracker, 0.0)
            # Existing files are kept unless overwrite is asked for.
            snapshot = joinpath(path, "snapshot.nc")
            write_particle_snapshot(snapshot, tracker, 0.0)
            @test_throws ArgumentError write_particle_snapshot(snapshot, tracker, 0.0)
            write_particle_snapshot(snapshot, tracker, 0.0; overwrite=true)
            @test_throws ArgumentError create_particle_output_file(file, tracker)
            NCDataset(snapshot, "r") do dataset
                @test dataset.attrib["x_period"] ≈ 2π
                @test dataset.attrib["x_origin"] == 0
                @test dataset.attrib["periodic_x"] == 1
            end
            @test_throws NCDatasets.NetCDFError create_particle_output_file(
                joinpath(missing_directory, "series.nc"), tracker)
        end
    finally
        finalize_model!(model)
    end
end

@testset "Particles use the grid's vertical extent" begin
    # u = U(z) cos(2πy/L), linear in z, so a particle on a level must read
    # that level's value even when the domain's top is not z = 0.
    L = 100e3
    for z_bounds in ((-4000.0, 0.0), (-4100.0, -100.0))
        grid = RectilinearGrid(size=(16, 16, 8), x=(0.0, L), y=(0.0, L), z=z_bounds)
        model = QGYBJModel(; grid, flow=FixedFlow(), verbose=false)
        try
            levels = grid.z
            U(z) = 0.1 * (z - levels[1]) / (levels[end] - levels[1])
            set!(model; ψ=(x, y, z) -> -U(z) * L / (2π) * sin(2π * y / L))
            for k in (1, 3, 8)
                initialize_particles!(model, particles_in_box(Float64, levels[k];
                    x_max=L, y_max=L, nx=2, ny=2))
                tracker = model.particles
                QGYBJplus.UnifiedParticleAdvection.update_velocity_fields!(
                    tracker, model.fields, model.runtime.geometry; time=0.0)
                u, _ = interpolate_velocity_at_position(0.0, 0.0, levels[k], tracker, 0.0)
                @test u ≈ model.fields.u[k, 1, 1]
            end
        finally
            finalize_model!(model)
        end
    end

    # Summed in Float32, the top face missed the lid (z = -6e-5 for 15
    # levels), and particles at z = 0 were rejected.
    grid = RectilinearGrid(Float32; size=(8, 8, 15), extent=(1e5, 1e5, 1000.0))
    @test (first(grid.z_faces), last(grid.z_faces)) == grid.z_bounds
    model = QGYBJModel(; grid, verbose=false)
    try
        initialize_particles!(model, particles_in_grid_3d(x_max=1e5, y_max=1e5,
                                                          z_max=1000.0, nx=1, ny=1, nz=3))
        @test (model.particles.z_bottom, model.particles.z_top) == grid.z_bounds
        @test sort(Array(model.particles.particles.z)) == [-1000.0, -500.0, 0.0]
    finally
        finalize_model!(model)
    end

    # A Float32 grid cannot store a bound such as -1000.3, so Float64
    # particles placed exactly on it were rejected; one beyond it still is.
    grid = RectilinearGrid(Float32; size=(8, 8, 4), x=(0.0, 1e5), y=(0.0, 1e5),
                           z=(-1000.3, 0.0))
    model = QGYBJModel(; grid, verbose=false)
    try
        initialize_particles!(model, particles_in_layers([-1000.3, -500.0];
                                                         x_max=1e5, y_max=1e5, nx=2, ny=2))
        @test minimum(Array(model.particles.particles.z)) == -1000.3
        @test_throws ArgumentError initialize_particles!(model,
            particles_in_layers([-1000.4]; x_max=1e5, y_max=1e5, nx=2, ny=2))
    finally
        finalize_model!(model)
    end
end

@testset "Instantaneous particles leave the model's velocity the Lagrangian mean" begin
    L = 100e3
    grid = RectilinearGrid(size=(16, 16, 8), x=(0.0, L), y=(0.0, L), z=(-1000.0, 0.0))
    model = QGYBJModel(; grid, verbose=false)
    try
        nx, ny, nz = grid.size
        # Waves that vary horizontally, so that they have a Stokes drift.
        B = [ComplexF64(0.1 * exp(grid.z[k] / 200) * cis(4π * grid.x[i] / L))
             for k in 1:nz, i in 1:nx, j in 1:ny]
        set!(model; ψ=(x, y, z) -> 1e3 * sin(2π * x / L) * cos(2π * y / L), B)
        initialize_particles!(model, particles_in_box(Float64, -100.0;
            x_max=L, y_max=L, nx=2, ny=2, wave_motion=:instantaneous))
        simulation = Simulation(model; Δt=60.0, stop_iteration=3, output=false,
                                diagnostics=false, verbose=false)
        run!(simulation)
        u, v = copy(model.fields.u), copy(model.fields.v)
        compute_velocities!(model; compute_w=false)
        @test model.fields.u == u
        @test model.fields.v == v
        # The particles themselves still feel the mean less the drift.
        @test maximum(abs, model.particles.current.u .- u) > 1e-4
    finally
        finalize_model!(model)
    end
end

@testset "Particle times keep double precision" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(; grid, coriolis=FPlane(f=1.0),
                       stratification=ConstantStratification(N²=1.0),
                       flow=FixedFlow(), verbose=false)
    try
        set!(model; ψ=(x, y, z) -> sin(x) * cos(y))
        initialize_particles!(model, particles_in_box(Float32, -0.5;
            x_max=2π, y_max=2π, nx=2, ny=2))
        tracker = model.particles
        # Neither time is representable in Float32.
        t₀ = 1e8 + 0.5
        advect_particles!(model, 0.25; current_time=t₀)
        @test tracker.particles.time === t₀ + 0.25
        @test tracker.current.time === t₀ + 0.25

        # Snapshot weights and the inertial phase are formed in Float64.
        P = QGYBJplus.UnifiedParticleAdvection
        for t in (1e8, 1e8 + 20)
            P.update_velocity_fields!(tracker, model.fields,
                                      model.runtime.geometry; time=t)
        end
        velocity = P._velocity_arguments(tracker, 1e8 + 5, 10.0)
        @test velocity.θ₀ === 0.25f0
        @test velocity.θ_step === 0.5f0
        @test P._current_weight(velocity, 0.5f0) === 0.5f0
    finally
        finalize_model!(model)
    end
end

@testset "Float16 particle snapshots blend over a short step" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(; grid, flow=FixedFlow(), feedback=NoFeedback(), verbose=false)
    try
        initialize_particles!(model, particles_in_box(Float16, -0.5;
            x_max=1.0, y_max=1.0, nx=1, ny=1))
        dt = 1e-5  # 1 / dt exceeds Float16's finite range.
        set!(model; ψ=(x, y, z) -> -sin(y))
        advect_particles!(model, dt)
        set!(model; ψ=(x, y, z) -> -3sin(y))
        advect_particles!(model, dt)

        tracker = model.particles
        @test tracker.particles.time === 2dt
        @test only(tracker.particles.x) ≈ Float16(3dt) atol=2eps(Float16(3dt))
        u, v = interpolate_velocity_at_position(Float16(0), Float16(0),
                                                Float16(-0.5), tracker, 1.5dt)
        @test u ≈ Float16(2)
        @test iszero(v)
    finally
        finalize_model!(model)
    end
end

@testset "Particle output needs a schedule" begin
    mktempdir() do path
        @test ParticleOutputManager(path; save_interval_time=3600).save_interval_time === 3600.0
        @test ParticleOutputManager(path; save_interval_iter=10).save_interval_iter == 10
        @test_throws ArgumentError ParticleOutputManager(path)
        @test_throws ArgumentError ParticleOutputManager(path; save_interval_time=-1)
    end
end

@testset "A Float32 output manager writes Float32 records" begin
    model = particle_output_test_model()
    try
        initialize_particles!(model, particles_in_box(-0.4; x_min=0.2, x_max=6.0,
                                                      y_min=0.3, y_max=6.1, nx=2, ny=1))
        tracker = model.particles
        for mode in (:trajectory, :streaming, :snapshots)
            mktempdir() do path
                manager = ParticleOutputManager{Float32}(path; save_interval_iter=1,
                                                         output_mode=mode)
                redirect_stdout(devnull) do
                    QGYBJplus.setup_particle_output!(manager, tracker)
                    QGYBJplus.save_particle_positions!(manager, tracker, 0, 0.0)
                    QGYBJplus.finalize_particle_output!(manager, tracker)
                end
                directory = joinpath(path, "particles")
                file = only(filter(endswith(".nc"), readdir(directory; join=true)))
                NCDataset(file, "r") do dataset
                    # They were Float64, as the manager's precision was ignored.
                    @test eltype(dataset["x"].var) === Float32
                    @test eltype(dataset["u"].var) === Float32
                    @test vec(Array(dataset["x"])) == Float32.(tracker.particles.x)
                    mode === :snapshots || @test eltype(dataset["time"].var) === Float64
                end
                original = read(file)
                unsupported = ParticleOutputManager{Float16}(path; save_interval_iter=1,
                    output_mode=mode, overwrite=true)
                @test_throws ArgumentError QGYBJplus.setup_particle_output!(unsupported, tracker)
                @test !unsupported.initialized
                @test read(file) == original
                if mode === :trajectory
                    replacement = ParticleOutputManager(path; save_interval_iter=1,
                        output_mode=mode, overwrite=true)
                    redirect_stdout(devnull) do
                        QGYBJplus.setup_particle_output!(replacement, tracker)
                        QGYBJplus.save_particle_positions!(replacement, tracker, 0, 0.0)
                        @test read(file) == original
                        # NetCDF rejects a slash in an attribute name, after the
                        # trajectory variables and their data have been written.
                        @test_throws NCDatasets.NetCDFError QGYBJplus.finalize_particle_output!(
                            replacement, tracker; metadata=Dict("invalid/name" => 1))
                        @test read(file) == original
                    end
                end
            end
        end
    finally
        finalize_model!(model)
    end
end

@testset "Re-initialized particles start without file splitting" begin
    # Splitting stayed on for the new particles, continuing the earlier
    # particles' file series.
    model = particle_output_test_model()
    try
        Advection = QGYBJplus.UnifiedParticleAdvection
        config(; kwargs...) = particles_in_box(-0.5; x_max=2π, y_max=2π, nx=2, ny=2,
                                               save_interval=0.1, kwargs...)
        initialize_particles!(model, config())
        tracker = model.particles
        redirect_stdout(devnull) do
            Advection.enable_auto_file_splitting!(tracker, joinpath(mktempdir(), "split");
                                                  max_points_per_file=3)
        end
        @test tracker.auto_file_splitting
        Advection.initialize_particles!(tracker, config(auto_split_files=true))
        @test !tracker.auto_file_splitting
        @test isempty(tracker.base_output_filename)
        @test tracker.output_file_sequence == 0
        # The configuration's own switch, still on, wrote the new history to
        # a file named ".nc" in the working directory.
        @test !isempty(tracker.particles.time_history)
        cd(mktempdir()) do
            redirect_stdout(devnull) do
                Advection.finalize_trajectory_files!(tracker)
            end
            @test isempty(readdir())
        end
    finally
        finalize_model!(model)
    end
end

@testset "Particle files take any metadata" begin
    model = particle_output_test_model()
    try
        initialize_particles!(model, particles_in_layers([-0.75, -0.25]; x_max=2π,
            y_max=2π, nx=2, ny=1, save_interval=0.0))
        tracker = model.particles
        advect_particles!(model, 0.05; current_time=0.0)
        mktempdir() do path
            # NetCDF has no Bool attributes: the manager raised a KeyError.
            manager = ParticleOutputManager(path; save_interval_iter=1)
            redirect_stdout(devnull) do
                QGYBJplus.setup_particle_output!(manager, tracker)
                QGYBJplus.save_particle_positions!(manager, tracker, 0, 0.0)
                QGYBJplus.finalize_particle_output!(manager, tracker;
                    metadata=Dict("adaptive" => true, "mode" => :fast))
            end
            NCDataset(joinpath(path, "particles", "particles_trajectory.nc"), "r") do dataset
                @test dataset.attrib["adaptive"] == 1
                @test dataset.attrib["mode"] == "fast"
            end

            # Streaming files and snapshot series dropped the metadata.
            for mode in (:streaming, :snapshots)
                directory = joinpath(path, String(mode))
                manager = ParticleOutputManager(directory; save_interval_iter=1,
                                                output_mode=mode)
                redirect_stdout(devnull) do
                    QGYBJplus.setup_particle_output!(manager, tracker)
                    QGYBJplus.save_particle_positions!(manager, tracker, 0, 0.0)
                    QGYBJplus.finalize_particle_output!(manager, tracker;
                        metadata=Dict("adaptive" => true, "mode" => :fast))
                end
                particle_dir = joinpath(directory, "particles")
                if mode === :streaming
                    NCDataset(joinpath(particle_dir, "particles_stream.nc"), "r") do dataset
                        @test dataset.attrib["adaptive"] == 1
                        @test dataset.attrib["mode"] == "fast"
                    end
                else
                    summary = read(joinpath(particle_dir, "particles_summary.txt"), String)
                    @test occursin("adaptive: true", summary)
                    @test occursin("mode: fast", summary)
                end
            end

            # A typed Dict could not take the level's own attributes.
            for (name, metadata) in (("text", Dict("run" => "A")),
                                     ("flag", Dict(:run => true)))
                files = redirect_stdout(devnull) do
                    write_particle_trajectories_by_zlevel(joinpath(path, name),
                                                          tracker; metadata)
                end
                @test length(files) == 2
                NCDataset(files[-0.25], "r") do dataset
                    @test dataset.attrib["run"] == (name == "text" ? "A" : 1)
                    @test dataset.attrib["z_level"] == -0.25
                end
            end
        end
    finally
        finalize_model!(model)
    end
end

@testset "A non-periodic direction holds particles at the edge" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), verbose=false)
    try
        # u = -ψ_y = 0.5 along y = π/2, and v = 0.
        set!(model; ψ=(x, y, z) -> 0.5cos(y), verbose=false)
        initialize_particles!(model, particles_custom([(6.0, π / 2, -0.5), (1.0, π / 2, -0.5)];
            periodic_x=false))
        particles = model.particles.particles
        for n in 0:9
            advect_particles!(model, 0.1; current_time=0.1n)
        end
        # The first particle reaches the edge and stays, with no velocity into
        # it; the second moves freely with the flow's velocity.
        @test particles.x[1] == 2π
        @test particles.u[1] == 0
        @test particles.x[2] ≈ 1.5
        @test particles.u[2] ≈ 0.5
    finally
        finalize_model!(model)
    end
end

@testset "Trajectory splitting does not replace an earlier series" begin
    model = particle_output_test_model()
    enable! = QGYBJplus.UnifiedParticleAdvection.enable_auto_file_splitting!
    try
        initialize_particles!(model, particles_in_box(Float64, -0.5;
            x_max=2π, y_max=2π, nx=2, ny=2, save_interval=0.0))
        mktempdir() do path
            base = joinpath(path, "split")
            touch("$base.nc")
            touch("$(base)_part3.nc")
            touch("$(base)_partial.nc")
            @test_throws ArgumentError enable!(model.particles, base)
            @test isfile("$base.nc")
            enable!(model.particles, base; overwrite=true)
            @test !isfile("$base.nc") && !isfile("$(base)_part3.nc")
            @test isfile("$(base)_partial.nc")
        end
    finally
        finalize_model!(model)
    end
end

@testset "Unwrapped positions follow particles across the boundary" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), verbose=false)
    try
        # u = 0.5 along y = π/2 and -0.5 along y = 3π/2; v = 0.
        set!(model; ψ=(x, y, z) -> 0.5cos(y), verbose=false)
        mktempdir() do path
            for mode in (:trajectory, :streaming, :snapshots)
                initialize_particles!(model, particles_custom(
                    [(6.0, π / 2, -0.5), (0.2, 3π / 2, -0.5)]; save_interval=0.0))
                simulation = Simulation(model; Δt=0.1, stop_iteration=20,
                    output=false, diagnostics=false, verbose=false,
                    particle_output=ParticleOutputManager(joinpath(path, String(mode));
                        save_interval_iter=5, output_mode=mode))
                run!(simulation)
                particles = model.particles.particles
                # Both cross a boundary: the stored positions are wrapped,
                # the unwrapped ones are the straight paths.
                @test Array(particles.x) ≈ [7.0 - 2π, -0.8 + 2π]
                @test Array(particles.wraps_x) == [1, -1]
                @test Array(particles.wraps_y) == [0, 0]
                directory = joinpath(path, String(mode), "particles")
                file = joinpath(directory, last(sort(filter(endswith(".nc"), readdir(directory)))))
                NCDataset(file, "r") do dataset
                    # One record per file for snapshots, all of them otherwise.
                    final(name) = (values = Array(dataset[name]);
                                   ndims(values) == 1 ? values : values[:, end])
                    @test final("x_unwrapped") ≈ [7.0, -0.8]
                    @test final("x") ≈ [7.0 - 2π, -0.8 + 2π]
                    @test Array(dataset["y_unwrapped"]) == Array(dataset["y"])
                end
            end
            # The tracker's own history records them too.
            file = joinpath(path, "history.nc")
            write_particle_trajectories(file, model.particles)
            trajectories = read_particle_trajectories(file)
            @test trajectories.x_unwrapped[:, end] ≈ [7.0, -0.8]
            @test trajectories.x_unwrapped[:, 1] ≈ [6.0, 0.2]
            @test all(abs.(diff(trajectories.x_unwrapped; dims=2)) .< 0.06)
            # New particles start with no crossings.
            initialize_particles!(model, particles_custom([(6.0, π / 2, -0.5)]))
            @test Array(model.particles.particles.wraps_x) == [0]
        end
    finally
        finalize_model!(model)
    end
end

@testset "Particles placed outside a periodic domain are stored wrapped" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), verbose=false)
    try
        initialize_particles!(model, particles_custom(
            [(-1.0, 7.0, -0.5), (3.0 + 4π, 1.0, -0.5)]; save_interval=0.0))
        particles = model.particles.particles
        @test Array(particles.x) ≈ [2π - 1, 3.0]
        @test Array(particles.y) ≈ [7 - 2π, 1.0]
        @test Array(particles.wraps_x) == [-1, 2]
        @test Array(particles.wraps_y) == [1, 0]
        # The unwrapped positions are where the particles were placed.
        mktempdir() do path
            file = joinpath(path, "history.nc")
            write_particle_trajectories(file, model.particles)
            trajectories = read_particle_trajectories(file)
            @test trajectories.x_unwrapped[:, 1] ≈ [-1.0, 3.0 + 4π]
            @test trajectories.y_unwrapped[:, 1] ≈ [7.0, 1.0]
        end
        # Several particles of a row need a row to lie along.
        @test_throws ArgumentError initialize_particles!(model,
            particles_in_box(-0.5; x_min=1.0, x_max=1.0, y_max=1.0, nx=3, ny=2))
        initialize_particles!(model,
            particles_in_box(-0.5; x_min=1.0, x_max=1.0, y_max=1.0, nx=1, ny=2))
        @test Array(model.particles.particles.x) == [1.0, 1.0]
    finally
        finalize_model!(model)
    end
end

@testset "A non-finite position interpolates to NaN" begin
    interpolate_fields = QGYBJplus.UnifiedParticleAdvection.interpolate_fields
    info = (dx=0.5, dy=0.5, dz=0.25, Lx=2.0, Ly=2.0, Lz=1.0,
            z_min=-1.0, z_max=0.0, z0=-0.875)
    bc = (periodic_x=true, periodic_y=true)
    fields = (ones(4, 4, 4), ones(4, 4, 4))
    for method in (TRILINEAR, TRICUBIC, QUINTIC),
        position in ((NaN, 0.5, -0.5), (0.5, Inf, -0.5), (0.5, 0.5, NaN))
        @test all(isnan, interpolate_fields(fields, (1, 1), position..., info, bc, method))
    end
    @test all(==(1), interpolate_fields(fields, (1, 1), 0.5, 0.5, -0.5, info, bc, TRILINEAR))
end

@testset "Particles released within the first step have its starting velocity" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
        feedback=NoFeedback(), verbose=false)
    try
        set!(model; ψ=(x, y, z) -> 0.1sin(x) * cos(y), verbose=false)
        initialize_particles!(model, particles_in_box(Float64, -0.5;
            x_min=0.3, x_max=2.3, y_min=0.4, y_max=2.4, nx=2, ny=2,
            particle_advec_time=0.05))
        tracker = model.particles
        QGYBJplus._align_particle_time!(tracker, 0.0, 0.1)
        QGYBJplus._record_particle_velocity!(tracker, model, 0.0)
        # The snapshot is kept, but the particles are still at rest.
        @test tracker.current.valid
        @test tracker.current.time == 0.0
        @test !tracker.released
        @test all(iszero, tracker.particles.u)
        # A release after the first step takes no snapshot.
        initialize_particles!(model, particles_in_box(Float64, -0.5;
            x_max=2.3, y_max=2.4, nx=2, ny=2, particle_advec_time=0.25))
        tracker = model.particles
        QGYBJplus._align_particle_time!(tracker, 0.0, 0.1)
        QGYBJplus._record_particle_velocity!(tracker, model, 0.0)
        @test !tracker.current.valid
    finally
        finalize_model!(model)
    end
end
