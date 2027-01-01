using Test
using NCDatasets
using QGYBJplus
using Random
using FFTW

module EnergyExample
include(joinpath(@__DIR__, "..", "examples", "compute_energy.jl"))
end

@testset "Fixed-flow observation preserves the prescribed streamfunction" begin
    grid = RectilinearGrid(size=(8, 8, 2), extent=(2π, 2π, 1.0))
    model = QGYBJModel(
        grid=grid,
        coriolis=FPlane(f=1.0),
        stratification=ConstantStratification(N²=1.0),
        closure=HorizontalHyperdiffusivity(
            flow=FlowHyperdiffusivity(coefficient=0),
            wave=WaveHyperdiffusivity(coefficient=0)),
        flow=FixedFlow(),
        feedback=NoFeedback(),
        formulation=PassiveWave(),
        linear=LinearDynamics(),
        no_dispersion=NoDispersion(),
        verbose=false,
    )
    try
        prescribed_flow = (x, y, z) -> sin(x) + 0.4cos(y)
        set!(model; ψ=prescribed_flow, pv_method=:none, verbose=false)
        prescribed_psi = copy(parent(model.fields.psi))

        mktempdir() do output_dir
            specification = NetCDFOutput(
                path=output_dir, fields=(:ψ,), velocities=true)
            QGYBJplus._refresh_output_diagnostics!(model, specification)
            @test parent(model.fields.psi) == prescribed_psi

            # Energy diagnostics operate on a snapshot, but must likewise use
            # the prescribed ψ rather than deriving a different one from q.
            set!(model; ψ=prescribed_flow, pv_method=:none, verbose=false)
            simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=1,
                output=false,
                diagnostics=EnergyDiagnosticsOutput(
                    path=output_dir, schedule=IterationInterval(1)),
                verbose=false,
            )
            QGYBJplus._prepare_simulation_diagnostics!(simulation)
            QGYBJplus._record_energy_diagnostics!(
                simulation.diagnostics_manager, simulation)
            @test only(simulation.diagnostics_manager.mean_flow_KE) > 0
            @test parent(model.fields.psi) == prescribed_psi
        end
    finally
        finalize_model!(model)
    end
end

@testset "Simulation-owned NetCDF output and restart" begin
    mktempdir() do output_dir
        grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
        N²_function = z -> 4.0 + 0.2z
        stratification = AnalyticalProfile{Float64, typeof(N²_function)}(
            N²_function, true)
        model = QGYBJModel(
            grid=grid,
            coriolis=FPlane(f=2.0),
            stratification=stratification,
            closure=HorizontalHyperdiffusivity(
                flow=FlowHyperdiffusivity(coefficient=0),
                wave=WaveHyperdiffusivity(coefficient=0)),
            flow=FixedFlow(),
            formulation=PassiveWave(),
            linear=LinearDynamics(),
            no_dispersion=NoDispersion(),
            verbose=false,
        )
        model.fields.q[2, 2, 1] = 0.25 - 0.1im
        model.fields.B[2, 2, 1] = 0.5 + 0.2im

        simulation = Simulation(
            model;
            Δt=0.1,
            stop_iteration=2,
            output=NetCDFOutput(
                path=output_dir,
                schedule=IterationInterval(1),
                fields=(:ψ, :waves),
                velocities=true,
            ),
            verbose=false,
        )

        try
            run!(simulation)
            files = sort(filter(name -> endswith(name, ".nc"), readdir(output_dir)))
            @test files == ["state0001.nc", "state0002.nc", "state0003.nc"]

            last_file = joinpath(output_dir, last(files))
            NCDataset(last_file, "r") do ds
                @test ds.attrib["iteration"] == 2
                @test ds["time"][1] ≈ 0.2
                @test collect((ds.attrib["Lx"], ds.attrib["Ly"],
                               ds.attrib["Lz"])) ≈ collect(grid.extent)
                @test ds.attrib["wave_formulation"] == "PassiveWave"
                @test dimnames(ds["N2"]) == ("z",)
                @test ds["N2"][:] ≈ N²_function.(grid.z)
                @test !all(==(first(ds["N2"][:])), ds["N2"][:])
                @test dimnames(ds["z_face"]) == ("z_face",)
                @test ds["z_face"][:] ≈ grid.z_faces[2:end]
                @test dimnames(ds["N2_face"]) == ("z_face",)
                @test ds["N2_face"][:] ≈
                      N²_function.(grid.z_faces[2:end])
                @test dimnames(ds["a_ell"]) == ("z_face",)
                @test ds["a_ell"][:] ≈
                      model.physics.coriolis.f^2 ./ ds["N2_face"][:]
                @test all(name -> haskey(ds, name),
                    ("psi", "A_real", "A_imag", "LA_real", "LA_imag",
                     "q_hat_real", "q_hat_imag", "B_hat_real",
                     "B_hat_imag", "u", "v", "w"))

                A = ds["A_real"][:, :, :] .+
                    im .* ds["A_imag"][:, :, :]
                LA = ds["LA_real"][:, :, :] .+
                     im .* ds["LA_imag"][:, :, :]
                B_hat = ds["B_hat_real"][:, :, :] .+
                        im .* ds["B_hat_imag"][:, :, :]
                kh² = reshape(grid.kx .^ 2, :, 1, 1) .+
                     reshape(grid.ky .^ 2, 1, :, 1)
                forward = FFTW.plan_fft(A, (1, 2))
                @test forward * LA ≈
                      B_hat .+ 0.25 .* kh² .* (forward * A)

            end

            analysis_grid = EnergyExample.grid_from_snapshot(last_file)
            @test analysis_grid.size == grid.size
            @test collect(analysis_grid.extent) ≈ collect(grid.extent)
            @test analysis_grid.kx ≈ grid.kx
            @test analysis_grid.ky ≈ grid.ky

            energy_file = joinpath(output_dir, "energy0003.nc")
            EnergyExample.write_energy_snapshot(
                last_file, energy_file, analysis_grid)
            NCDataset(energy_file, "r") do ds
                @test size(ds["flow_KE"]) == grid.size
                @test size(ds["wave_KE"]) == grid.size
                @test ds["total_KE"][:, :, :] ≈
                      ds["flow_KE"][:, :, :] .+ ds["wave_KE"][:, :, :]
                @test all(isfinite, ds["total_KE"][:, :, :])
            end

            q_saved = copy(parent(model.fields.q))
            B_saved = copy(parent(model.fields.B))
            fill!(parent(model.fields.q), 0)
            fill!(parent(model.fields.B), 0)
            restore!(model, last_file)
            @test parent(model.fields.q) ≈ q_saved
            @test parent(model.fields.B) ≈ B_saved
            @test simulation.output_manager.closed

            # The model's energies are domain means: the wave kinetic energy
            # is ½⟨|LA|²⟩ of the wave velocity the state file records, and
            # the prescribed flow (ψ = 0, restored from the file) has none.
            LA = NCDataset(last_file, "r") do ds
                ds["LA_real"][:, :, :] .+ im .* ds["LA_imag"][:, :, :]
            end
            @test maximum(abs, LA) > 0
            @test wave_energy(model).kinetic ≈ 0.5 * sum(abs2, LA) / length(LA)
            @test flow_kinetic_energy(model) == 0
            # Computing them changes no field.
            fill!(parent(model.fields.A), 0)
            @test wave_energy(model).kinetic ≈ 0.5 * sum(abs2, LA) / length(LA)
            @test all(iszero, parent(model.fields.A))
            restore!(model, last_file)

            selected_path = joinpath(output_dir, "selected")
            selected_simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=3,
                output=NetCDFOutput(
                    path=selected_path,
                    schedule=IterationInterval(2),
                    fields=(:ψ,),
                ),
                verbose=false,
            )
            run!(selected_simulation)
            @test sort(readdir(selected_path)) ==
                  ["state0001.nc", "state0002.nc", "state0003.nc"]
            NCDataset(joinpath(selected_path, "state0003.nc"), "r") do ds
                @test ds.attrib["iteration"] == 3
                @test haskey(ds, "psi")
                @test haskey(ds, "B_hat_real")
                @test !haskey(ds, "LA_real")
                @test !haskey(ds, "u")
            end

            timed_path = joinpath(output_dir, "timed")
            timed_simulation = Simulation(
                model;
                Δt=0.6,
                stop_time=3.0,
                output=NetCDFOutput(
                    path=timed_path,
                    schedule=TimeInterval(1.0),
                    fields=(:ψ,),
                ),
                verbose=false,
            )
            run!(timed_simulation)
            timed_files = sort(filter(
                name -> endswith(name, ".nc"), readdir(timed_path)))
            @test timed_files == [
                "state0001.nc", "state0002.nc", "state0003.nc", "state0004.nc"]
            timed_values = map(timed_files) do name
                NCDataset(joinpath(timed_path, name), "r") do dataset
                    dataset["time"][1]
                end
            end
            @test timed_values ≈ [0.0, 1.2, 2.4, 3.0]

            original_override_path = joinpath(output_dir, "override_original")
            effective_override_path = joinpath(output_dir, "override_effective")
            override_simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=2,
                output=NetCDFOutput(
                    path=original_override_path,
                    schedule=IterationInterval(2),
                    fields=(:ψ,),
                ),
                verbose=false,
            )
            run!(override_simulation;
                output_dir=effective_override_path,
                save_interval=0.15,
                save_psi=false,
                save_waves=true,
                save_velocities=true)
            @test !isdir(original_override_path)
            @test sort(readdir(effective_override_path)) ==
                  ["state0001.nc", "state0002.nc"]
            NCDataset(joinpath(effective_override_path, "state0002.nc"), "r") do ds
                @test !haskey(ds, "psi")
                @test haskey(ds, "LA_real")
                @test haskey(ds, "u")
            end

            diagnostic_path = joinpath(output_dir, "diagnostic_output")
            diagnostic_simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=2,
                output=false,
                diagnostics=EnergyDiagnosticsOutput(
                    path=diagnostic_path,
                    schedule=IterationInterval(1),
                ),
                verbose=false,
            )
            run!(diagnostic_simulation)
            @test diagnostic_simulation.diagnostics_manager.closed
            @test sort(readdir(diagnostic_path)) == [
                "mean_flow_KE.nc",
                "mean_flow_PE.nc",
                "total_energy.nc",
                "wave_CE.nc",
                "wave_KE.nc",
                "wave_PE.nc",
            ]
            NCDataset(joinpath(diagnostic_path, "total_energy.nc"), "r") do ds
                @test ds["time"][:] ≈ [0.0, 0.1, 0.2]
                @test all(name -> haskey(ds, name), (
                    "wave_KE", "wave_PE", "wave_CE",
                    "mean_flow_KE", "mean_flow_PE",
                    "total_wave_energy", "total_flow_energy",
                    "coupled_energy", "total_energy"))
                @test ds["total_wave_energy"][:] ≈
                      ds["wave_KE"][:] .+ ds["wave_PE"][:] .+
                      ds["wave_CE"][:]
                @test ds["total_flow_energy"][:] ≈
                      ds["mean_flow_KE"][:] .+ ds["mean_flow_PE"][:]
                @test ds["coupled_energy"][:] ≈
                      ds["total_flow_energy"][:] .+
                      ds["wave_PE"][:] .+ ds["wave_CE"][:]
                @test all(isfinite, ds["total_energy"][:])
                @test first(ds["wave_KE"][:]) > 0
                @test ds["wave_KE"][:] ≈ fill(first(ds["wave_KE"][:]), 3)
            end

            for dispersion in (Dispersive(), NoDispersion())
                tag = string(nameof(typeof(dispersion)))
                ybj_model = QGYBJModel(
                    grid=grid,
                    coriolis=FPlane(f=2.0),
                    stratification=stratification,
                    closure=HorizontalHyperdiffusivity(
                        flow=FlowHyperdiffusivity(coefficient=0),
                        wave=WaveHyperdiffusivity(coefficient=0)),
                    flow=FixedFlow(),
                    feedback=NoFeedback(),
                    formulation=YBJ(),
                    linear=LinearDynamics(),
                    no_dispersion=dispersion,
                    verbose=false,
                )
                try
                    B = zeros(ComplexF64, 4, 8, 8)
                    B[:, 2, 1] .= (1, -1, 1, -1)
                    set!(ybj_model;
                        B=FieldArray(B; space=:spectral), verbose=false)
                    @test sum(abs2, parent(ybj_model.fields.A)) > 0
                    @test sum(abs2, parent(ybj_model.fields.C)) > 0

                    fill!(parent(ybj_model.fields.A), 0)
                    fill!(parent(ybj_model.fields.C), 0)
                    # The energies are rebuilt from B, leaving A as it is.
                    energy = wave_energy(ybj_model)
                    @test energy.kinetic > 0
                    @test energy.potential > 0
                    @test energy.correction == 0
                    @test all(iszero, parent(ybj_model.fields.A))

                    state_path = joinpath(output_dir, "normal_ybj_state_$tag")
                    state_simulation = Simulation(
                        ybj_model;
                        Δt=0.1,
                        stop_iteration=1,
                        output=NetCDFOutput(
                            path=state_path,
                            schedule=IterationInterval(1),
                            fields=(:waves,),
                        ),
                        diagnostics=false,
                        verbose=false,
                    )
                    run!(state_simulation)
                    initial_state = joinpath(state_path, "state0001.nc")
                    NCDataset(initial_state, "r") do ds
                        LA = ds["LA_real"][:, :, :] .+
                             im .* ds["LA_imag"][:, :, :]
                        B_hat = ds["B_hat_real"][:, :, :] .+
                                im .* ds["B_hat_imag"][:, :, :]
                        @test sum(abs2, LA) > 0
                        @test fft(LA, (1, 2)) ≈ B_hat
                    end

                    fill!(parent(ybj_model.fields.A), 0)
                    fill!(parent(ybj_model.fields.C), 0)
                    restore!(ybj_model, initial_state)
                    @test sum(abs2, parent(ybj_model.fields.A)) > 0
                    @test sum(abs2, parent(ybj_model.fields.C)) > 0

                    fill!(parent(ybj_model.fields.A), 0)
                    fill!(parent(ybj_model.fields.C), 0)
                    ybj_diagnostic_path = joinpath(
                        output_dir, "normal_ybj_diagnostic_$tag")
                    diagnostic_simulation = Simulation(
                        ybj_model;
                        Δt=0.1,
                        stop_iteration=1,
                        output=false,
                        diagnostics=EnergyDiagnosticsOutput(
                            path=ybj_diagnostic_path,
                            schedule=IterationInterval(1),
                        ),
                        verbose=false,
                    )
                    run!(diagnostic_simulation)
                    NCDataset(joinpath(
                        ybj_diagnostic_path, "total_energy.nc"), "r") do ds
                        @test ds["time"][:] ≈ [0.0, 0.1]
                        @test all(>(0), ds["wave_KE"][:])
                        @test all(isfinite, ds["total_energy"][:])
                    end
                finally
                    finalize_model!(ybj_model)
                end
            end

            feedback_model = QGYBJModel(
                grid=grid,
                coriolis=FPlane(f=2.0),
                stratification=stratification,
                closure=HorizontalHyperdiffusivity(
                    flow=FlowHyperdiffusivity(coefficient=0),
                    wave=WaveHyperdiffusivity(coefficient=0)),
                flow=EvolvingFlow(),
                feedback=WaveMeanFeedback(),
                formulation=YBJ(),
                linear=NonlinearDynamics(),
                no_dispersion=Dispersive(),
                verbose=false,
            )
            try
                rng = MersenneTwister(41)
                parent(feedback_model.fields.q) .=
                    1e-2 .* randn(rng, ComplexF64,
                                   size(parent(feedback_model.fields.q)))
                parent(feedback_model.fields.q)[:, 1, 1] .= 0
                parent(feedback_model.fields.B) .=
                    1e-2 .* randn(rng, ComplexF64,
                                   size(parent(feedback_model.fields.B)))
                # A valid YBJ envelope: B = LA has zero depth mean.
                QGYBJplus.sumB!(feedback_model.fields.B,
                    feedback_model.runtime.geometry;
                    Lmask=feedback_model.runtime.dealias_mask)
                invert_q_to_psi!(feedback_model)
                baseline_psi = copy(parent(feedback_model.fields.psi))
                prognostic_q = copy(parent(feedback_model.fields.q))

                expected = QGYBJplus.copy_fields(feedback_model.fields)
                context = QGYBJplus._operator_context(feedback_model)
                options = QGYBJplus.ETDModelOptions(
                    feedback_model.physics, feedback_model.numerics)
                QGYBJplus._finalize_etdrk2_state!(
                    expected, context.grid, options, context.plans,
                    context.a, context.mask;
                    workspace=context.workspace,
                    N2_profile=context.N2,
                    N2_face_profile=context.N2_face,
                )
                @test maximum(abs,
                    parent(expected.psi) .- baseline_psi) > 1e-10

                QGYBJplus._refresh_wave_diagnostics!(feedback_model)
                # The refresh recovers A and C only; the flow is left as it is.
                @test parent(feedback_model.fields.psi) == baseline_psi
                @test parent(feedback_model.fields.A) ≈ parent(expected.A)
                @test parent(feedback_model.fields.C) ≈ parent(expected.C)
                @test parent(feedback_model.fields.q) == prognostic_q
            finally
                finalize_model!(feedback_model)
            end

            failure_path = joinpath(output_dir, "forced_failure")
            blocked_state = mkpath(joinpath(failure_path, "state0001.nc"))
            failing_simulation = Simulation(
                model;
                Δt=0.1,
                stop_iteration=1,
                output=NetCDFOutput(path=failure_path),
                verbose=false,
            )
            @test_throws ArgumentError run!(failing_simulation)
            @test failing_simulation.state === Ready
            @test failing_simulation.output_manager === nothing
            @test isdir(blocked_state)

            # A collision introduced after setup still fails during the
            # write and closes the active manager.
            rm(blocked_state)
            QGYBJplus._prepare_run_output!(failing_simulation)
            mkdir(blocked_state)
            @test_throws ArgumentError run!(failing_simulation)
            @test failing_simulation.state == Failed
            @test failing_simulation.output_manager.closed
        finally
            finalize_simulation!(simulation)
        end
    end
end

"""Small undamped model for the output-continuation tests."""
function continuation_test_model(; extent=(2π, 2π, 1.0), f=1.0, N²=1.0)
    grid = RectilinearGrid(size=(8, 8, 4), extent=extent)
    model = QGYBJModel(grid=grid, coriolis=FPlane(f=f),
        stratification=ConstantStratification(N²=N²),
        closure=HorizontalHyperdiffusivity(
            flow=FlowHyperdiffusivity(coefficient=0),
            wave=WaveHyperdiffusivity(coefficient=0)),
        verbose=false)
    set!(model; ψ=(x, y, z) -> 0.3sin(x) * cos(y), verbose=false)
    return model
end

state_stamps(path) = map(sort(filter(endswith(".nc"), readdir(path)))) do name
    NCDataset(joinpath(path, name), "r") do dataset
        (name, dataset["time"][1], Int(dataset.attrib["iteration"]))
    end
end

energy_times(path) = NCDataset(joinpath(path, "diagnostic", "total_energy.nc"), "r") do dataset
    dataset["time"][:]
end

@testset "State files describe their variables" begin
    model = continuation_test_model()
    mktempdir() do path
        simulation = Simulation(model; Δt=0.1, stop_iteration=1,
            output=NetCDFOutput(path=path, fields=(:ψ, :waves), velocities=true),
            diagnostics=IterationInterval(1), verbose=false)
        try
            run!(simulation)
            NCDataset(joinpath(path, "state0001.nc"), "r") do dataset
                # Fourier coefficients have wavenumber axes, not positions.
                for name in ("q_hat_real", "q_hat_imag", "B_hat_real", "B_hat_imag")
                    @test dimnames(dataset[name]) == ("kx_index", "ky_index", "z")
                end
                @test dataset["kx"][:] == model.grid.kx
                @test dataset["ky"][:] == model.grid.ky
                @test dimnames(dataset["psi"]) == ("x", "y", "z")
                @test all(name -> haskey(dataset[name].attrib, "long_name"), keys(dataset))
                @test !any(name -> haskey(dataset[name].attrib, "units"), keys(dataset))
                @test haskey(dataset.attrib, "units_convention")
            end
            NCDataset(joinpath(path, "diagnostic", "total_energy.nc"), "r") do dataset
                @test !haskey(dataset["time"].attrib, "units")
                @test haskey(dataset["coupled_energy"].attrib, "long_name")
                @test haskey(dataset.attrib, "units_convention")
            end
        finally
            finalize_simulation!(simulation)
        end
    end
end

@testset "Restored simulations continue their output" begin
    output(path; kwargs...) = NetCDFOutput(; path=path,
        schedule=IterationInterval(2), kwargs...)
    simulation(model, path, stop; kwargs...) = Simulation(model; Δt=0.1,
        stop_iteration=stop, output=output(path; kwargs...),
        diagnostics=IterationInterval(1), verbose=false)
    mktempdir() do path
        first_run = simulation(continuation_test_model(), path, 4)
        run!(first_run)
        finalize_simulation!(first_run)

        # restore! sets the clock, and the output carries on after the
        # restart file without writing it again.
        continued = simulation(continuation_test_model(), path, 8)
        restore!(continued, joinpath(path, "state0003.nc"))
        @test continued.clock.time ≈ 0.4
        @test continued.clock.iteration == 4
        run!(continued)
        finalize_simulation!(continued)
        stamps = state_stamps(path)
        @test first.(stamps) == ["state000$n.nc" for n in 1:5]
        @test getindex.(stamps, 3) == [0, 2, 4, 6, 8]
        @test getindex.(stamps, 2) ≈ [0.0, 0.2, 0.4, 0.6, 0.8]
        @test energy_times(path) ≈ 0.0:0.1:0.8

        # Continuing from the same restart file is the same run, bitwise.
        uninterrupted = continuation_test_model()
        run!(Simulation(uninterrupted; Δt=0.1, stop_iteration=8, output=false,
                        verbose=false))
        NCDataset(joinpath(path, "state0005.nc"), "r") do dataset
            q = dataset["q_hat_real"][:, :, :] .+ im .* dataset["q_hat_imag"][:, :, :]
            @test q == permutedims(Array(uninterrupted.fields.q), (2, 3, 1))
        end
        finalize_model!(uninterrupted)

        # A new run may not replace another run's files ...
        fresh = simulation(continuation_test_model(), path, 2)
        @test_throws ArgumentError run!(fresh)
        @test length(state_stamps(path)) == 5
        # ... unless asked to.
        replaced = simulation(continuation_test_model(), path, 2; overwrite=true)
        run!(replaced)
        finalize_simulation!(replaced)
        @test getindex.(state_stamps(path), 3) == [0, 2]
        @test energy_times(path) ≈ [0.0, 0.1, 0.2]
    end

    # Restarting from an earlier file keeps the files up to it and, with
    # overwrite=true, replaces the later ones.
    mktempdir() do path
        long_run = simulation(continuation_test_model(), path, 8)
        run!(long_run)
        finalize_simulation!(long_run)
        early = simulation(continuation_test_model(), path, 6)
        restore!(early, joinpath(path, "state0002.nc"))
        @test_throws ArgumentError run!(early)
        rerun = simulation(continuation_test_model(), path, 6; overwrite=true)
        restore!(rerun, joinpath(path, "state0002.nc"))
        run!(rerun)
        finalize_simulation!(rerun)
        @test getindex.(state_stamps(path), 3) == [0, 2, 4, 6]
        @test energy_times(path) ≈ 0.0:0.1:0.6
    end
end

@testset "Replacing checkpoints respects the location of explicit diagnostics" begin
    grid = RectilinearGrid(size=(8, 8, 2), extent=(2π, 2π, 1))
    function fixed_flow(amplitude)
        model = QGYBJModel(; grid, flow=FixedFlow(), coriolis=1, stratification=1,
                           inviscid=true, verbose=false)
        return set!(model; ψ=(x, y, z) -> amplitude * sin(x), pv_method=:none)
    end
    diagnostics(path; overwrite=false) =
        EnergyDiagnosticsOutput(; path, schedule=IterationInterval(1), overwrite)
    function energy_series(path)
        NCDataset(joinpath(path, "total_energy.nc"), "r") do ds
            return ds["time"][:], ds["mean_flow_KE"][:]
        end
    end
    for under_destination in (true, false)
        mktempdir() do root
            source = joinpath(root, "source")
            destination = joinpath(root, "destination")
            energy = under_destination ? joinpath(destination, "records", "energy") :
                                         joinpath(root, "destination-energy")
            for (path, amplitude, records) in
                ((destination, 1, under_destination), (source, 2, !under_destination))
                simulation = Simulation(fixed_flow(amplitude); Δt=1.0, stop_iteration=1,
                    output=NetCDFOutput(; path), diagnostics=records ? diagnostics(energy) : false,
                    verbose=false)
                run!(simulation)
            end
            simulation = Simulation(fixed_flow(0); Δt=1.0, stop_iteration=2,
                output=NetCDFOutput(path=destination, overwrite=true),
                diagnostics=diagnostics(energy), verbose=false)
            restore!(simulation, joinpath(source, "state0002.nc"))
            if under_destination
                stamps = state_stamps(destination)
                @test_throws ArgumentError run!(simulation)
                @test state_stamps(destination) == stamps
                @test energy_series(energy)[2] ≈ [0.25, 0.25]
                run!(simulation; diagnostics=diagnostics(energy; overwrite=true))
            else
                run!(simulation)
            end
            time, kinetic = energy_series(energy)
            @test time == (under_destination ? [1, 2] : [0, 1, 2])
            @test kinetic ≈ ones(length(time))
            @test getindex.(state_stamps(destination), 2) == [1, 2]
        end
    end
end

@testset "Restart files must match the model's domain" begin
    model = continuation_test_model()
    mktempdir() do path
        simulation = Simulation(model; Δt=0.1, stop_iteration=1,
            output=NetCDFOutput(path=path), verbose=false)
        try
            run!(simulation)
            restart = joinpath(path, "state0002.nc")
            wider = continuation_test_model(extent=(4π, 2π, 1.0))
            deeper = continuation_test_model(extent=(2π, 2π, 3.0))
            other_f = continuation_test_model(f=2.0)
            other_N² = continuation_test_model(N²=5.0)
            try
                @test_throws ArgumentError restore!(wider, restart)
                @test_throws ArgumentError restore!(deeper, restart)
                @test_logs (:warn, r"f0") restore!(other_f, restart)
                @test_logs (:warn, r"N²") restore!(other_N², restart)
                @test other_f.fields.q == model.fields.q
            finally
                foreach(finalize_model!, (wider, deeper, other_f, other_N²))
            end
        finally
            finalize_simulation!(simulation)
        end
    end
end

@testset "Restart validates grid coordinates across precisions" begin
    x = (1e6, 1e6 + 2π)
    y = (-π, π)
    # Keep the offset large while resolving every Float32 cell centre.
    z = (5e5, 5e5 + 1)
    make_model(T, x, y, z) = QGYBJModel(
        grid=RectilinearGrid(T; size=(8, 8, 10), x, y, z),
        flow=FixedFlow(), coriolis=1, stratification=1, verbose=false)
    for (source_type, target_type) in ((Float32, Float64), (Float64, Float32))
        mktempdir() do path
            model = make_model(source_type, x, y, z)
            set!(model; ψ=(x, y, z) -> sin(y))
            run!(Simulation(model; Δt=1.0, stop_iteration=1,
                            output=NetCDFOutput(; path), verbose=false))
            file = joinpath(path, "state0002.nc")
            matched = make_model(target_type, x, y, z)
            restore!(matched, file)
            @test matched.fields.psi ≈ model.fields.psi
            for bounds in ((x .+ 0.5, y, z), (x, y .+ 1e-6, z), (x, y, z .+ 0.5))
                shifted = Simulation(make_model(target_type, bounds...); Δt=1.0,
                    stop_iteration=2, output=NetCDFOutput(; path), verbose=false)
                @test_throws ArgumentError restore!(shifted, file)
                @test shifted.clock.iteration == shifted.clock.time == 0
                @test shifted.restart_file === nothing
                @test all(iszero, shifted.model.fields.psi)
            end
            # A file with the same bounds can still have an incorrect interior face.
            NCDataset(file, "a") do ds
                ds["z_face"][3] += 0.5
            end
            @test_throws ArgumentError restore!(matched, file)

            # Some early checkpoints have no coordinate variables or extent attributes.
            legacy = joinpath(path, "legacy.nc")
            NCDataset(file) do source
                NCDataset(legacy, "c") do dest
                    dims = ("x", "y", "z")
                    for (dim, n) in zip(dims, model.grid.size)
                        dest.dim[dim] = n
                    end
                    for field in ("q", "B", "psi"), part in ("real", "imag")
                        name = "$(field)_hat_$(part)"
                        defVar(dest, name, Array(source[name]), dims)
                    end
                end
            end
            @test restore!(matched, legacy) === matched
            @test matched.fields.psi ≈ model.fields.psi
        end
    end
end

@testset "Every restart Fourier component must fit the grid" begin
    grid = RectilinearGrid(size=(4, 4, 2), extent=(2π, 2π, 2))
    model = QGYBJModel(; grid, flow=FixedFlow(), verbose=false)
    simulation = Simulation(model; stop_iteration=2, output=false, verbose=false)
    names = [field * "_hat_" * part for field in ("q", "B", "psi")
             for part in ("real", "imag")]
    cases = [(name, ("x", "one", "z")) for name in names]
    push!(cases, ("B_hat_real", ("y", "x", "z")))
    mktempdir() do directory
        path = joinpath(directory, "restart.nc")
        for (bad, dims) in cases
            NCDataset(path, "c") do ds
                for (dim, n) in (("x", 4), ("y", 4), ("z", 2), ("one", 1))
                    defDim(ds, dim, n)
                end
                for name in names
                    variable = defVar(ds, name, Float64, name == bad ? dims : ("x", "y", "z"))
                    variable[:, :, :] = ones(size(variable))
                end
                ds.attrib["iteration"] = 5
            end
            @test_throws DimensionMismatch restore!(simulation, path)
            @test simulation.clock.iteration == 0
            @test all(iszero, model.fields.q) && all(iszero, model.fields.B) &&
                  all(iszero, model.fields.psi)
        end
    end
    finalize_model!(model)
end

@testset "Original YBJ kinetic energy agrees with the saved wave velocity" begin
    for T in (Float32, Float64)
        grid = RectilinearGrid(T; size=(8, 8, 2), extent=(2π, 2π, 2e-4))
        model = QGYBJModel(; grid, flow=FixedFlow(), formulation=YBJ(), coriolis=1,
                           stratification=1, inviscid=true, verbose=false)
        s(z) = z < -1e-4 ? 1 : -1
        wave = Complex{T}[s(z)*(1+cos(x)) for z in grid.z, x in grid.x, y in grid.y]
        set!(model; ψ=(x,y,z) -> s(z)*cos(x), B=wave)
        # The depth-independent part of A hides its first-mode vertical
        # difference in Float32. The flux and the wave velocity remain resolved.
        @test model.fields.C[1,2,1] ≈ grid.dz * model.fields.B[1,2,1]
        @test wave_energy(model).kinetic ≈ 0.75 rtol=5eps(T)
        mktempdir() do path
            simulation = Simulation(model; Δt=1e-10, stop_iteration=1, verbose=false,
                output=NetCDFOutput(; path), diagnostics=IterationInterval(1))
            run!(simulation)
            reference = NCDataset(joinpath(path, "state0001.nc")) do ds
                velocity = complex.(ds["LA_real"][:, :, :], ds["LA_imag"][:, :, :])
                sum(abs2, velocity) / (2length(velocity))
            end
            NCDataset(joinpath(path, "diagnostic", "total_energy.nc")) do ds
                @test ds["wave_KE"][1] ≈ reference rtol=5eps(T)
            end
            finalize_simulation!(simulation)
        end
        finalize_model!(model)
    end
end

@testset "Energy files are written while the run goes" begin
    model = continuation_test_model()
    mktempdir() do path
        simulation = Simulation(model; Δt=0.1, stop_iteration=1, output=false,
            diagnostics=EnergyDiagnosticsOutput(path=path), verbose=false)
        try
            QGYBJplus._prepare_simulation_diagnostics!(simulation)
            QGYBJplus._maybe_record_simulation_diagnostics!(simulation; initial=true)
            # The first record is on disk before the run ends.
            NCDataset(joinpath(path, "total_energy.nc"), "r") do dataset
                @test dataset["time"][:] == [0.0]
                @test dataset["mean_flow_KE"][1] > 0
            end
            @test !any(endswith(".tmp"), readdir(path))
        finally
            finalize_simulation!(simulation)
        end
    end
end

@testset "Output and diagnostics do not change the solution" begin
    for formulation in (YBJPlus(), YBJ())
        final_states = map((false, true)) do write
            grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
            model = QGYBJModel(grid=grid, coriolis=FPlane(f=1.0),
                stratification=ConstantStratification(N²=1.0),
                closure=HorizontalHyperdiffusivity(
                    flow=FlowHyperdiffusivity(coefficient=0),
                    wave=WaveHyperdiffusivity(coefficient=0)),
                feedback=WaveMeanFeedback(), formulation=formulation,
                verbose=false)
            set!(model; ψ=(x, y, z) -> 0.3sin(x) * cos(y) * (1 + z),
                 waves=SurfaceWave(amplitude=0.1, scale=0.3), verbose=false)
            mktempdir() do path
                simulation = Simulation(model; Δt=0.05, stop_iteration=4,
                    output=write ? NetCDFOutput(path=path, schedule=IterationInterval(1),
                                                fields=(:ψ, :waves), velocities=true) : false,
                    diagnostics=write ? IterationInterval(1) : false, verbose=false)
                run!(simulation)
                state = (Array(model.fields.q), Array(model.fields.B))
                finalize_simulation!(simulation)
                state
            end
        end
        @test final_states[1] == final_states[2]
    end
end

@testset "Energy diagnostics count every mode of a linear run" begin
    L = 100e3
    grid = RectilinearGrid(size=(32, 32, 4), x=(0.0, L), y=(0.0, L), z=(-1000.0, 0.0))
    # Wavenumber 14 lies outside the two-thirds cutoff, ⌊32/3⌋ = 10, which
    # linear runs keep and nonlinear runs remove.
    ψ(x, y, z) = 1e3 * sin(2π * 14 * x / L)
    for (linear, expected) in ((true, :all), (false, :none))
        model = QGYBJModel(; grid, linear, verbose=false)
        try
            set!(model; ψ)
            mean_flow_KE = QGYBJplus._local_energy_components(model, model.fields)[4]
            u, v = model.fields.u, model.fields.v
            if expected === :all
                @test mean_flow_KE ≈ sum(u .^ 2 .+ v .^ 2) / (2 * length(u))
            else
                @test mean_flow_KE < 1e-20
            end
        finally
            finalize_model!(model)
        end
    end
end

@testset "Energy diagnostics count every mode of a fixed flow" begin
    # A fixed flow keeps its prescribed ψ, and so its velocity, beyond the
    # two-thirds cutoff (⌊8/3⌋ = 2), where nonlinear runs dropped its energy.
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    ψ(x, y, z) = 0.3sin(3x) * (2 + z)
    energies = map((false, true)) do linear
        model = QGYBJModel(; grid, coriolis=FPlane(f=1.0),
            stratification=ConstantStratification(N²=1.0), flow=FixedFlow(),
            linear, verbose=false)
        try
            set!(model; ψ, pv_method=:none)
            u, v = model.fields.u, model.fields.v
            @test flow_kinetic_energy(model) ≈ sum(u .^ 2 .+ v .^ 2) / (2 * length(u))
            QGYBJplus._model_energies(model)
        finally
            finalize_model!(model)
        end
    end
    # The potential energy counts the same modes, as in a linear run.
    @test energies[1].mean_flow_PE ≈ energies[2].mean_flow_PE
    @test energies[1].mean_flow_PE > 0
end

@testset "Flow KE uses the same first derivatives as velocity at Nyquist" begin
    grid = RectilinearGrid(size=(8, 8, 4), extent=(2π, 2π, 1.0))
    for flow in (FixedFlow(), EvolvingFlow())
        model = QGYBJModel(; grid, flow, linear=true, verbose=false)
        for psi in ((x,y,z) -> cos(4x), (x,y,z) -> cos(x)*cos(4y),
                    (x,y,z) -> cos(4x)*sin(y))
            set!(model; ψ=psi)
            u, v = model.fields.u, model.fields.v
            ke = (sum(abs2, u) + sum(abs2, v)) / (2length(u))
            @test flow_kinetic_energy(model) ≈ ke atol=1e-13
        end
    end
end

@testset "Nyquist flow energy matches the real geostrophic velocities" begin
    for (nx, ny) in ((8, 8), (8, 7), (7, 8))
        grid = RectilinearGrid(size=(nx, ny, 2), extent=(2π, 2π, 1))
        model = QGYBJModel(; grid, flow=FixedFlow(), verbose=false)
        kx, ky = nx ÷ 2, ny ÷ 2
        try
            for amplitude in (1, 1 + 0.5im)
                set!(model; ψ=(x, y, z) -> amplitude * cos(kx*x) * cos(ky*y),
                     pv_method=:none)
                u, v = model.fields.u, model.fields.v
                expected = (sum(abs2, u) + sum(abs2, v)) / (2length(u))
                @test flow_kinetic_energy(model) ≈ expected atol=1e-26 rtol=1e-12
            end
        finally
            finalize_model!(model)
        end
    end
end

@testset "Flow potential energy uses the physical streamfunction" begin
    grid = RectilinearGrid(size=(8, 7, 4), extent=(2π, 2π, 4))
    model = QGYBJModel(; grid, flow=FixedFlow(), coriolis=1, stratification=1, verbose=false)
    try
        for real_part in (0, 1)
            ψ = [z * (real_part*sin(x) + im*(1+cos(y)))
                 for z in grid.z, x in grid.x, y in grid.y]
            set!(model; ψ, pv_method=:none)
            gradient = diff(real.(ψ); dims=1) ./ grid.dz
            expected = sum(abs2, gradient) / (2length(ψ))
            @test QGYBJplus._model_energies(model).mean_flow_PE ≈ expected rtol=5eps() atol=1e-28
        end
    finally
        finalize_model!(model)
    end
end

@testset "An unreadable energy series is replaced with overwrite=true" begin
    mktempdir() do path
        first_run = Simulation(continuation_test_model(); Δt=0.1, stop_iteration=4,
            output=NetCDFOutput(path=path, schedule=IterationInterval(2)),
            diagnostics=IterationInterval(1), verbose=false)
        run!(first_run)
        finalize_simulation!(first_run)
        # A run killed while writing leaves a file that cannot be read, which
        # blocked a restored run even with overwrite=true.
        summary = joinpath(path, "diagnostic", "total_energy.nc")
        write(summary, "truncated")
        function restored(overwrite)
            simulation = Simulation(continuation_test_model(); Δt=0.1,
                stop_iteration=6, diagnostics=IterationInterval(1), verbose=false,
                output=NetCDFOutput(path=path, schedule=IterationInterval(2),
                                    overwrite=overwrite))
            return restore!(simulation, joinpath(path, "state0002.nc"))
        end
        blocked = restored(false)
        @test_throws ArgumentError run!(blocked)
        @test read(summary, String) == "truncated"

        replaced = restored(true)
        run!(replaced)
        finalize_simulation!(replaced)
        # The series starts again at the restart time.
        @test energy_times(path) ≈ 0.2:0.1:0.6
    end
end

@testset "Energies follow fields written to directly" begin
    # A step's diagnostics were reused for the energies and the particle
    # velocity whenever the model's own operators had not overwritten them,
    # but a write to `model.fields`, which the model cannot see, left them
    # stale: doubling B left the wave energy unchanged.
    function stepped_model(formulation)
        grid = RectilinearGrid(size=(16, 16, 8), extent=(2π, 2π, 1.0))
        model = QGYBJModel(; grid, coriolis=FPlane(f=1.0),
            stratification=ConstantStratification(N²=1.0), formulation,
            verbose=false)
        set!(model; ψ=(x, y, z) -> 0.2sin(x) * cos(2y) * (1 + z) + 0.05cos(3x + y),
             waves=SurfaceWave(amplitude=0.1, scale=0.3), verbose=false)
        step!(model, ExponentialRungeKutta2(Δt=0.01))
        return model
    end
    model = stepped_model(YBJPlus())
    waves, flow = wave_energy(model), flow_kinetic_energy(model)
    model.fields.B .*= 2
    @test wave_energy(model).potential ≈ 4 * waves.potential
    @test wave_energy(model).kinetic ≈ 4 * waves.kinetic
    model.fields.q .*= 3
    @test flow_kinetic_energy(model) ≈ 9 * flow

    # The particles take the velocity of the streamfunction as it is.
    advected = stepped_model(YBJPlus())
    initialize_particles!(advected, particles_in_box(-0.4; x_max=2π, y_max=2π,
                                                     nx=2, ny=2))
    velocity = copy(advected.fields.u)
    advected.fields.psi .*= 2
    advect_particles!(advected, 0.01)
    @test advected.particles.current.u ≈ 2 .* velocity

    # A new simulation records the fields as they are, whatever an earlier
    # run left.
    mktempdir() do directory
        energy_output(name) = EnergyDiagnosticsOutput(
            path=joinpath(directory, name), schedule=IterationInterval(1))
        first_run = Simulation(model; Δt=0.01, stop_iteration=2, output=false,
                               diagnostics=energy_output("first"), verbose=false)
        run!(first_run)
        finalize_simulation!(first_run)
        model.fields.q .*= 2
        expected = flow_kinetic_energy(model)
        second_run = Simulation(model; Δt=0.01, stop_iteration=1, output=false,
                                diagnostics=energy_output("second"), verbose=false)
        run!(second_run)
        finalize_simulation!(second_run)
        recorded = NCDataset(dataset -> dataset["mean_flow_KE"][1],
                             joinpath(directory, "second", "total_energy.nc"))
        @test recorded ≈ expected
    end
end

@testset "State files after a step hold the fields a refresh gives" begin
    # A state write straight after a step takes ψ, A, u, and v as the step
    # left them and diagnoses only w; the file is the one that rebuilding
    # every diagnostic from q and B gives.
    for (formulation, feedback, flow) in (
            (YBJPlus(), WaveMeanFeedback(), EvolvingFlow()),
            (YBJ(), WaveMeanFeedback(), EvolvingFlow()),
            (YBJ(), NoFeedback(), FixedFlow()))
        grid = RectilinearGrid(size=(16, 16, 8), extent=(2π, 2π, 1.0))
        model = QGYBJModel(; grid, coriolis=FPlane(f=1.0),
            stratification=ConstantStratification(N²=1.0), formulation, feedback,
            flow, verbose=false)
        set!(model; ψ=(x, y, z) -> 0.2sin(x) * cos(2y) * (1 + z) + 0.05cos(3x + y),
             waves=SurfaceWave(amplitude=0.1, scale=0.3), verbose=false)
        mktempdir() do directory
            output = NetCDFOutput(path=directory, schedule=IterationInterval(1),
                                  fields=(:ψ, :waves), velocities=true)
            simulation = Simulation(model; Δt=0.01, stop_iteration=3, output,
                                    diagnostics=false, verbose=false)
            run!(simulation)
            # The run's steps reused each other's diagnosis across the writes.
            @test QGYBJplus._fields_as_stepped(model)
            names = ("psi", "A_real", "A_imag", "u", "v", "w")
            written = NCDataset(joinpath(directory, "state0004.nc")) do dataset
                [Array(dataset[name]) for name in names]
            end
            QGYBJplus._refresh_output_diagnostics!(model, output)
            @test !QGYBJplus._fields_as_stepped(model)
            fields = model.fields
            physical(field) = QGYBJplus._to_xyz(ifft(Array(field), (2, 3)))
            A = physical(fields.A)
            rebuilt = [real.(physical(fields.psi)), real.(A), imag.(A),
                       QGYBJplus._to_xyz(Array(fields.u)),
                       QGYBJplus._to_xyz(Array(fields.v)),
                       QGYBJplus._to_xyz(Array(fields.w))]
            for (name, file, model_field) in zip(names, written, rebuilt)
                @test file ≈ model_field rtol=1e-12 atol=1e-14
            end
            @test maximum(abs, written[end]) > 0
            finalize_simulation!(simulation)
        end
    end
end
