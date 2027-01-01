#=
================================================================================
                    diagnostics.jl - Energy and Field Diagnostics
================================================================================

This file provides diagnostic routines for analyzing QG-YBJ+ simulations,
including energy computations, the omega equation RHS, and field slicing.

ENERGY DIAGNOSTICS:
-------------------
Energy is a key diagnostic for verifying model behavior:

1. FLOW KINETIC ENERGY:
   KE = (1/2) ∫∫∫ (u² + v²) dx dy dz

   In QG, KE is related to enstrophy and streamfunction.
   Conservation/decay of KE indicates model stability.

2. WAVE ENERGY:
   WE_B = (1/2) ∫∫∫ |B|² dx dy dz   (envelope-based)
   WE_A = (1/2) ∫∫∫ |A|² dx dy dz   (amplitude-based)

   Wave energy transfer between scales indicates cascade direction.
   Energy exchange with mean flow shows wave-mean interaction.

OMEGA EQUATION RHS:
-------------------
The omega equation RHS drives ageostrophic vertical motion:

    N² ∇²w + f² ∂²w/∂z² = 2∇·Q
                        = 2f [J(ψ_z, ∇²ψ) - J(ψ_x, ψ_xz) - J(ψ_y, ψ_yz)]

It combines differential vorticity advection with the Laplacian of buoyancy
advection, and is strong near fronts and eddy boundaries. The discrete form
makes w satisfy the model's own vorticity and buoyancy equations exactly.

The omega RHS runs on the fields' architecture. The per-mode spectral energy
sums are evaluated on a host copy of their input.

FORTRAN CORRESPONDENCE:
-----------------------
- omega_eqn_rhs! → omega_eqn_rhs in diagnostics.f90, which keeps only the
  2J(ψ_z, ∇²ψ) part of the forcing (Trenberth's approximation)
- wave_energy → energy diagnostics in diagnostics.f90
- flow_kinetic_energy → ke_flow in diagnostics.f90

================================================================================
=#

module Diagnostics

using KernelAbstractions: @kernel, @index, @Const, get_backend
using ..QGYBJplus: RuntimeGeometry
using ..QGYBJplus: fft_forward!, fft_backward!
using ..QGYBJplus: allocate_fft_backward_dst
using ..QGYBJplus: with_scratch, scratch_like, scratch_physical, scratch_phys_like
using ..QGYBJplus: launch!, kernel_mask, keep_mode, dealias!, on_host, _check_mask_size,
                   KeepAllModes, vertical_spacing

# Alias for internal use
const _allocate_fft_dst = allocate_fft_backward_dst

#=
================================================================================
                    OMEGA EQUATION RHS COMPUTATION
================================================================================
The RHS of the omega equation drives the ageostrophic vertical velocity.
================================================================================
=#

"""
    omega_eqn_rhs!(rhs, psi, G, plans; Lmask=nothing, workspace=nothing)

Forcing of the QG omega equation, divided by `f`, at the interior faces.

# Physical Background
With geostrophic velocity `(u, v) = (-ψ_y, ψ_x)` and buoyancy `b = f ψ_z`, the
QG vorticity and buoyancy equations

    ζ_t + J(ψ, ζ) = f w_z,        b_t + J(ψ, b) + N² w = 0

combine into the omega equation

    N² ∇²w + f² w_zz = 2∇·Q = f [∂_z J(ψ, ζ) - ∇²J(ψ, ψ_z)]
                            = 2f [J(ψ_z, ζ) - J(ψ_x, ψ_xz) - J(ψ_y, ψ_yz)].

This function returns `2∇·Q / f`; the solver applies the `f/N²` scaling. The
deformation terms `J(ψ_x, ψ_xz) + J(ψ_y, ψ_yz)` are part of the exact forcing
(dropping them gives Trenberth's approximation `2f J(ψ_z, ζ)`).

# Discretization
`w` lives on the faces between levels, where the model's buoyancy
`b = f (ψ[k+1] - ψ[k]) / Δz` lives. Using `ψ[k] + ψ[k+1]` over two on a face,
`J(ψ_face, b) = (f/Δz) J(ψ[k], ψ[k+1])`, and the forcing at the face above
level `k`, stored at index `k`, is

    rhs[k] = (J(ψ[k+1], ζ[k+1]) - J(ψ[k], ζ[k]) + kₕ² Ĵ(ψ[k], ψ[k+1])) / Δz

with every Jacobian projected by `Lmask`, and `rhs[nz] = 0` at the top face.
With this forcing the omega-equation `w` satisfies the model's discrete
vorticity and buoyancy equations exactly, for the PV inversion's flux-form
stencil and any N²(z).

# Arguments
- `rhs`: Output spectral forcing `(nz, nx, ny)`, modified in place
- `psi`: Spectral streamfunction
- `G::RuntimeGeometry`: RuntimeGeometry structure
- `plans`: FFT plans
- `Lmask`: Dealiasing mask applied to ψ before and to the products after
  multiplication (`nothing` keeps every mode)
- `workspace`: Optional model workspace for scratch buffers
- `accumulate`: Add the forcing to `rhs` instead of overwriting it
"""
function omega_eqn_rhs!(rhs, psi, G::RuntimeGeometry, plans; Lmask=nothing,
                        workspace=nothing, accumulate::Bool=false)
    with_scratch(workspace) do
        _omega_eqn_rhs!(rhs, psi, G, plans, Lmask, workspace, accumulate)
    end
    return rhs
end

"""Projected `∂ₓψ`, `∂ᵧψ`, `∂ₓζ`, `∂ᵧζ` with `ζ̂ = -kₕ² ψ̂`."""
@kernel function _omega_gradient_kernel!(ψx, ψy, ζx, ζy, @Const(ψ), @Const(kx),
                                         @Const(ky), mask)
    k, i, j = @index(Global, NTuple)
    @inbounds if keep_mode(mask, i, j)
        ikₓ = im * kx[i]
        ikᵧ = im * ky[j]
        ψ̂ = ψ[k, i, j]
        ζ̂ = -(kx[i]^2 + ky[j]^2) * ψ̂
        ψx[k, i, j] = ikₓ * ψ̂
        ψy[k, i, j] = ikᵧ * ψ̂
        ζx[k, i, j] = ikₓ * ζ̂
        ζy[k, i, j] = ikᵧ * ζ̂
    else
        ψx[k, i, j] = zero(eltype(ψx))
        ψy[k, i, j] = zero(eltype(ψy))
        ζx[k, i, j] = zero(eltype(ζx))
        ζy[k, i, j] = zero(eltype(ζy))
    end
end

"""
Physical `J(ψ[k], ζ[k])` at every level, written over `ζx`, and
`J(ψ[k], ψ[k+1])` on every face, written over `ζy`. Each work item reads only
its own `ζ` entries, so the overwrite is safe.
"""
@kernel function _omega_jacobian_kernel!(ζx, ζy, @Const(ψx), @Const(ψy), nz)
    k, i, j = @index(Global, NTuple)
    @inbounds begin
        ψxₖ = real(ψx[k, i, j])
        ψyₖ = real(ψy[k, i, j])
        ζxₖ = real(ζx[k, i, j])
        ζyₖ = real(ζy[k, i, j])
        ζx[k, i, j] = ψxₖ * ζyₖ - ψyₖ * ζxₖ
        ζy[k, i, j] = k < nz ?
            ψxₖ * real(ψy[k + 1, i, j]) - ψyₖ * real(ψx[k + 1, i, j]) :
            zero(eltype(ζy))
    end
end

@kernel function _omega_forcing_kernel!(rhs, @Const(Jζ), @Const(Jψ), @Const(kx),
                                        @Const(ky), mask, Δz, nz, accumulate)
    k, i, j = @index(Global, NTuple)
    @inbounds begin
        previous = accumulate ? rhs[k, i, j] : zero(eltype(rhs))
        if k < nz && keep_mode(mask, i, j)
            kₕ² = kx[i]^2 + ky[j]^2
            rhs[k, i, j] = previous +
                (Jζ[k + 1, i, j] - Jζ[k, i, j] + kₕ² * Jψ[k, i, j]) / Δz
        else
            rhs[k, i, j] = previous
        end
    end
end

function _omega_eqn_rhs!(rhs, psi, G::RuntimeGeometry, plans, Lmask, workspace,
                         accumulate::Bool=false)
    nz = G.nz
    backend = get_backend(rhs)
    mask = kernel_mask(Lmask, rhs, KeepAllModes())
    Δz = vertical_spacing(G)
    size(psi, 1) == nz || throw(DimensionMismatch(
        "ψ has $(size(psi, 1)) levels; the grid has $nz"))
    size(rhs) == size(psi) || throw(DimensionMismatch(
        "rhs has size $(size(rhs)); ψ has $(size(psi))"))
    rhs === psi && throw(ArgumentError("rhs and ψ must be distinct arrays"))

    # Four buffers, transformed in place; the two products then replace ζx, ζy.
    ψx = scratch_like(workspace, psi); ψy = scratch_like(workspace, psi)
    ζx = scratch_like(workspace, psi); ζy = scratch_like(workspace, psi)
    launch!(_omega_gradient_kernel!, backend, size(psi),
            ψx, ψy, ζx, ζy, psi, G.kx, G.ky, mask)
    fft_backward!(ψx, ψx, plans)
    fft_backward!(ψy, ψy, plans)
    fft_backward!(ζx, ζx, plans)
    fft_backward!(ζy, ζy, plans)

    launch!(_omega_jacobian_kernel!, backend, size(ζx), ζx, ζy, ψx, ψy, nz)

    # fft_backward! is normalized, so the products are already correctly scaled.
    fft_forward!(ζx, ζx, plans)
    fft_forward!(ζy, ζy, plans)
    launch!(_omega_forcing_kernel!, backend, size(rhs),
            rhs, ζx, ζy, G.kx, G.ky, mask, Δz, nz, accumulate)
    return rhs
end

#=
================================================================================
                    ENERGY DIAGNOSTICS
================================================================================
Energy measures for monitoring simulation health and physics.
================================================================================
=#

# The energies of a model, `flow_kinetic_energy(model)` and
# `wave_energy(model)`, are defined with the model (see core/io.jl).
function flow_kinetic_energy end
function wave_energy end

"""Host Bool matrix for a diagnostic `Lmask` (`nothing` keeps every mode)."""
_host_mask(::Nothing, nx, ny) = trues(nx, ny)
_host_mask(mask::AbstractMatrix{Bool}, nx, ny) =
    (_check_mask_size(mask, nx, ny); on_host(mask))
_host_mask(rule, nx, ny) = [keep_mode(rule, i, j) for i in 1:nx, j in 1:ny]

"""
    flow_kinetic_energy_spectral(uk, vk, G; Lmask=nothing) -> KE

The domain-mean kinetic energy ½⟨u² + v²⟩ of the spectral velocities `uk`,
`vk` (horizontal Fourier coefficients of the model's unnormalised FFT), over
the modes that `Lmask` keeps (all by default). By Parseval's theorem the
horizontal mean of u² is Σ|û|²/(nx ny)² at each level; the levels are
averaged. Evaluated on a host copy of the fields.
"""
function flow_kinetic_energy_spectral(uk, vk, G::RuntimeGeometry; Lmask=nothing)
    nx, ny, nz = G.nx, G.ny, G.nz
    L = _host_mask(Lmask, nx, ny)
    uk_arr = on_host(uk)
    vk_arr = on_host(vk)
    size(uk_arr) == size(vk_arr) == (nz, nx, ny) || throw(DimensionMismatch(
        "uk and vk must have size $((nz, nx, ny))"))

    total = 0.0
    @inbounds for j in 1:ny, i in 1:nx, k in 1:nz
        L[i, j] && (total += abs2(uk_arr[k, i, j]) + abs2(vk_arr[k, i, j]))
    end
    return 0.5 * total / ((nx * ny)^2 * nz)
end

_potential_energy_coefficients(a_ell::AbstractVector, nz) = on_host(a_ell)
_potential_energy_coefficients(par, nz) = fill(par.f₀^2 / par.N², nz)

"""
    flow_potential_energy_spectral(bk, G, a_ell; Lmask=nothing) -> PE

The domain-mean potential energy ½⟨a b²⟩ of the spectral field `bk`
(horizontal Fourier coefficients of the model's unnormalised FFT), over the
modes that `Lmask` keeps (all by default), with `a_ell = f²/N²` at each
level. For QG, with `b = ψ_z`, this is ½⟨(f²/N²) ψ_z²⟩, the available
potential energy. `a_ell` may also be an object with `f₀` and `N²`
properties, for a constant coefficient. Evaluated on a host copy of `bk`.
"""
function flow_potential_energy_spectral(bk, G::RuntimeGeometry, a_ell; Lmask=nothing)
    nx, ny, nz = G.nx, G.ny, G.nz
    L = _host_mask(Lmask, nx, ny)
    a = _potential_energy_coefficients(a_ell, nz)
    length(a) == nz || throw(DimensionMismatch("a_ell must have length $nz"))
    bk_arr = on_host(bk)
    size(bk_arr) == (nz, nx, ny) ||
        throw(DimensionMismatch("bk must have size $((nz, nx, ny))"))

    total = 0.0
    @inbounds for j in 1:ny, i in 1:nx, k in 1:nz
        L[i, j] && (total += a[k] * abs2(bk_arr[k, i, j]))
    end
    return 0.5 * total / ((nx * ny)^2 * nz)
end

end # module

# Export basic diagnostics
using .Diagnostics: omega_eqn_rhs!, wave_energy, flow_kinetic_energy

# Export spectral energy diagnostics (Fortran-compatible)
using .Diagnostics: flow_kinetic_energy_spectral, flow_potential_energy_spectral
