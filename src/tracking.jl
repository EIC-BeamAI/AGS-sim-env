using BeamDistributions, BeamTracking
import BeamTracking: chargeof, massof, C_LIGHT
import Statistics: mean
import Random: default_rng
include("ags_apertures.jl")


# =================================================================
# Set Machine Parameters

mm_ad_misalignments = 1e-2*randn(length(mm_ad))
mm_af_misalignments = 1e-2*randn(length(mm_af))
mm_bd_misalignments = 1e-2*randn(length(mm_bd))
mm_bf_misalignments = 1e-2*randn(length(mm_bf))
mm_cd_misalignments = 1e-2*randn(length(mm_cd))
mm_cf_misalignments = 1e-2*randn(length(mm_cf))

setproperty!.(values(mm_ad), :x_offset, mm_ad_misalignments)
setproperty!.(values(mm_af), :x_offset, mm_af_misalignments)
setproperty!.(values(mm_bd), :x_offset, mm_bd_misalignments)
setproperty!.(values(mm_bf), :x_offset, mm_bf_misalignments)
setproperty!.(values(mm_cd), :x_offset, mm_cd_misalignments)
setproperty!.(values(mm_cf), :x_offset, mm_cf_misalignments)


#=
qh_misalignments = 3.4e-4*randn(length(qh))
qv_misalignments = 3.4e-4*randn(length(qv))
qp_misalignments = 3.4e-4*randn(length(qp))

# Can loop over `qh`, `qv`, `qp` but this is easier to read
setproperty!.(values(qh), :x_offset, qh_misalignments)
setproperty!.(values(qv), :x_offset, qv_misalignments)
setproperty!.(values(qp), :x_offset, qp_misalignments)
=#

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~






# =================================================================
# Set Beam Parameters

ref = ReferenceParticle(
    charge_e=chargeof(ags.species_ref), 
    rest_energy_eV=massof(ags.species_ref), 
    momentum_eVc=ags.pc_ref
)

frame = PhaseSpaceFrame(id="example", reference_particle=ref)

beam = normal_coupling_gaussian(frame=frame,
    centroid=(-0.0146, -0.0011, 0.0, 0.0, 0.0, 0.0),
    eigenemittances=(2.0e-6/3, 2.0e-6/3), sigma_z=2.5,
    sigma_delta=1.0e-4, dispersion=(-2.14, -0.15),
    beta1=20.17, alpha1=1.57, beta2=11.77, alpha2=1.02,
    coupling=(q1q2=0.00, q1p2=0.00, p1q2=0.00, p1p2=0.00),
    bunch_population = 2.5e10
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~





# =================================================================
# Set Controls

#HTUNE_CTRL_it = 100*(2*rand()-1)
#VTUNE_CTRL_it = 100*(2*rand()-1)

for ele_name in keys(I_dhc) 
    I_dhc[ele_name] = 10*(2*rand()-1)
end

for ele_name in keys(I_dvc) 
    I_dvc[ele_name] = 10*(2*rand()-1)
end

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~




# =================================================================
# Measure and Get Observables


# Electrical RMS noise: σ_S, σ_Dx, σ_Dy
_dS = _dX = _dY = 1e-3

# Calibration factor: signal-to-bunch_charge_C ratio
_pue_cal = 2.5e9
bunch_C = bunch_charge_C(beam)


"""
    _ring_pass!(bunch, ring, bpm; pue_cal, dS, dX, dY, rng, verbose=false)

Track `bunch` through ONE full pass of `ring.line` (one AGS revolution),
mutating `bunch`'s particle coordinates and alive/lost state IN PLACE. This
is the single physics kernel shared by `measure_observables!` (one pass,
fresh bunch every call) and `measure_observables_multiturn!` (the SAME bunch
passed back in across repeated calls, so losses/coordinates accumulate
turn-to-turn) -- the per-element tracking/measurement logic is written once
here so both stay identical to the physics branch.

`N` (the particle count used for the alive-fraction denominator) is always
the bunch's CURRENT `length(bunch.state)`, i.e. the originally injected
macroparticle count -- this never shrinks when particles are lost, so
`alive_fraction`/`survival` below are always relative to the one initial
distribution, which is what makes repeated calls on the same bunch an
honest multi-turn cumulative-survival measurement.

Returns `(observables, survival)`:
  - `observables::Dict{String,Dict{Symbol,Float64}}` -- this PASS's
    (:S, :Dx, :Dy) at every BPM in `bpm` (electrical noise pre-seeded in,
    same convention as the original single-pass function).
  - `survival::Float64` -- fraction of `N` still alive after the LAST
    element of `ring.line` (a ring-wide number, not tied to one BPM).
"""
function _ring_pass!(
    bunch,
    ring,
    bpm;
    pue_cal = _pue_cal,
    dS      = _dS,
    dX      = _dX,
    dY      = _dY,
    rng     = default_rng(),
    verbose = false,
)
    N = length(bunch.state)

    observables = Dict(
        obj.name => Dict(
            :S  => randn(rng) * dS,
            :Dx => randn(rng) * dX,
            :Dy => randn(rng) * dY,
        )
        for obj in values(bpm)
    )

    S = bunch_C

    for ele in ring.line
        iszero(S) && break

        track!(bunch, ele)

        # This element is not a pickup, so there is nothing to measure.
        haskey(observables, ele.name) || continue

        alive_inds = findall(==(0x01), bunch.state)
        n_alive = length(alive_inds)
        alive_fraction = n_alive / N

        S = bunch_C * alive_fraction
        signal = S * pue_cal

        obs = observables[ele.name]
        obs[:S] += signal

        if n_alive > 0
            x_mean  = mean(@view bunch.coords.v[alive_inds, 1])
            px_mean = mean(@view bunch.coords.v[alive_inds, 2])
            y_mean  = mean(@view bunch.coords.v[alive_inds, 3])

            obs[:Dx] += x_mean * signal
            obs[:Dy] += y_mean * signal

            if verbose
                println("Fraction at $(ele.name): $alive_fraction")
                println(
                    "(x, px) = (",
                    round(x_mean; sigdigits=3),
                    ", ",
                    round(px_mean; sigdigits=3),
                    ")",
                )
            end
        elseif verbose
            println("Fraction at $(ele.name): 0.0")
            println("No surviving particles")
        end
    end

    survival = length(findall(==(0x01), bunch.state)) / N
    return observables, survival
end


function measure_observables!(
    beam,
    ring,
    bpm;
    dS      = _dS,
    dX      = _dX,
    dY      = _dY,
    pue_cal = _pue_cal,
    rng     = default_rng(),
    verbose = false,
)

    particles = sample(beam, 2^10;
        sampler=SobolRmsTorusSampler(exact_moments=true)
    )

    bunch = Bunch(
        transpose(coordinates(particles)), 
        species = Species("proton"), 
        p_over_q_ref = ref.momentum_eVc/ref.charge_e/C_LIGHT
    )

    observables, _ = _ring_pass!(bunch, ring, bpm; pue_cal, dS, dX, dY, rng, verbose)
    return observables
end


"""
    measure_observables_multiturn!(beam, ring, bpm, n_turns; dS, dX, dY, pue_cal, rng, verbose)

Fixed-current multi-turn beam-survival measurement ("Approach 1: Fixed-
Current Multi-Turn Optimization"): ONE macroparticle distribution is
injected (sampled once, exactly as in `measure_observables!`), then tracked
through `n_turns` CONSECUTIVE revolutions of `ring.line`, with whatever
corrector currents (`I_dhc`/`I_dvc`) are set at call time held FIXED for
every turn. The same `Bunch` object -- and therefore each surviving
particle's updated coordinates and alive/lost state -- is carried over from
turn to turn (never resampled or reset): a particle that clips an aperture
on turn k is permanently lost and stays inert for turns k+1..n_turns,
exactly like a real coasting/circulating bunch.

Returns a `NamedTuple`:
  - `bpm_turns::Dict{String,Dict{Symbol,Vector{Float64}}}` -- for every BPM
    name, a length-`n_turns` vector of that BPM's (:S, :Dx, :Dy) at each
    turn (`[1]` = turn 1, ..., `[n_turns]` = the last turn).
  - `survival::Vector{Float64}` (length `n_turns`) -- the fraction of the
    ORIGINAL injected macroparticle count still alive after completing
    each turn (ring-wide, measured after the last element of `ring.line`
    each pass; monotonically non-increasing, since losses are permanent).
  - `objective::Float64` -- the overall multi-turn beam-survival objective,
    `mean(survival)`: the area under the turn-by-turn survival curve,
    normalized to [0, 1]. Full survival on every turn scores 1.0; a beam
    that fully dies after turn k scores ~k/n_turns (every later turn
    contributes 0, since loss is permanent) -- this rewards keeping the
    beam alive for the WHOLE multi-turn window, not just at the end.

Electrical BPM noise (`dS`, `dX`, `dY`) is redrawn fresh each turn (same
convention as `measure_observables!`'s single pass, just repeated once per
revolution instead of once per call).
"""
function measure_observables_multiturn!(
    beam,
    ring,
    bpm,
    n_turns::Integer;
    dS      = _dS,
    dX      = _dX,
    dY      = _dY,
    pue_cal = _pue_cal,
    rng     = default_rng(),
    verbose = false,
)
    n_turns >= 1 || throw(ArgumentError("n_turns must be >= 1, got $n_turns"))

    # Inject ONE initial particle distribution -- this bunch (coordinates
    # AND alive/lost state) is reused, NOT recreated, for every turn below.
    particles = sample(beam, 2^10;
        sampler=SobolRmsTorusSampler(exact_moments=true)
    )

    bunch = Bunch(
        transpose(coordinates(particles)),
        species = Species("proton"),
        p_over_q_ref = ref.momentum_eVc/ref.charge_e/C_LIGHT
    )

    bpm_turns = Dict(
        obj.name => Dict(
            :S  => Vector{Float64}(undef, n_turns),
            :Dx => Vector{Float64}(undef, n_turns),
            :Dy => Vector{Float64}(undef, n_turns),
        )
        for obj in values(bpm)
    )
    survival = Vector{Float64}(undef, n_turns)
    for turn in 1:n_turns
        verbose && println("--- turn $turn/$n_turns ---")

        obs_t, survival[turn] = _ring_pass!(
            bunch, ring, bpm;
            pue_cal, dS, dX, dY, rng, verbose,
        )

        for (name, o) in obs_t
            dest = bpm_turns[name]
            dest[:S][turn]  = o[:S]
            dest[:Dx][turn] = o[:Dx]
            dest[:Dy][turn] = o[:Dy]
        end
    end

    return (bpm_turns = bpm_turns, survival = survival, objective = mean(survival))
end


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
