# What Does a Five-Sigma Polarization Rotation Identify?

*Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*

**Henry Arellano-Peña · Version 3.45 · 1 January 2027**

[Download the article, 154 pages](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_v3_45.pdf) · [Technical supplement, 289 pages](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_Technical_Supplement_v3_45.pdf) · [All 69 verification programs and results](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_Verification_v3_45.zip) · [SHA-256 checksums](SHA256SUMS)

## What the measurement establishes

The joint ACT–Planck and POSSUM estimate is **0.2801° ± 0.0566°** for a 0.30° uncertainty in the radio offset. Radio galaxies carry only 1.51% of the statistical weight. The maximized likelihood favors equal rotation over zero radio rotation by just **1.563 to 1**.

The electromagnetic coupling ξ remains undetermined. The reductions examined here leave the Extrinsic Constitutive Law (ECL) unexhausted. Under the stated profile and clock assumptions, **normalizing** the recombination angle to 0.28° gives a rotation of only 2.86 × 10⁻¹² degrees at redshift one. An absolute radio rotation comparable to the CMB angle would reject that assignment.

## Reading the paper

The article and its embedded technical supplement form one manuscript. Download the article and open its attachments panel in a PDF reader to access the supplement, 14 source manuscripts and the computation files. The separate supplement linked above is identical to the embedded copy.

| Question | Where to look |
| --- | --- |
| What does the joint significance establish? | Section 5 compares the radio likelihoods. Section 12 gives the joint radio and CMB test. |
| What can the source data determine? | Theorem 8.8 on p. 26 identifies the allowed leading direct term and explains the remaining freedom in its coefficient. See also Proposition Y.1 and Theorem AF.4 in the attachment. |
| How could a measurement determine the sign? | Section AG.4 on pp. S138–S140 gives the transmitted phase test for a calibrated ramp with a known phase branch, then the two-power method. |
| When does the model require zero rotation? | Theorem 9.2A and Corollary 9.2B describe the stationary material branch. Section JS.111 compares shear and trace tests under illumination. JS.60 checks the fixed-intercept prescription. |

- [Reading guide](Review_notes.md) and [map of 1,065 numbered equations](equation_map.csv). The final three columns give the v3.45 equation number, page and document. Pages prefixed with S belong to the supplement.
- [All 55 references](REFERENCES.md), [source index](reference_index.csv) and [bibliographic records](references.bib).
- [Programs 1–47](supplement/), [numerical tables](supplement/results/), [program 48](revision_324/) and the subsequent revision directories through [program 69](revision_345/verify_phase_and_shear.py). The [complete manifest](program_checksums.sha256) lists all 69 paths and hashes. The separate [prototype](supplement/source/reciprocal_foam_2d_prototype.py) is reference 53.
- [Version 3.24](https://github.com/hyrucanji77/Five-Sigma_Polarization/tree/v3.24) and the [six original programs](https://github.com/hyrucanji77/Five-Sigma_Polarization/tree/411590512d7a9e4e1133b34e87348464c683ff6f) remain available for historical comparisons.

## Checking the downloads

The [historical archive](Verification_history_v3_23_to_v3_44.tar.xz) preserves the 21 earlier verification ZIPs byte for byte. The GitHub PDF uses compressed copies of references 8, 12, 13, 33, 49, 52 and 54. The technical supplement and all 69 verification programs are byte-identical to the full project copies. The public ZIP reproduces the version 3.44 availability statement as plain text extracted from the published pages. Page 56 of the article gives the resulting ZIP checksum. No Overleaf project or LaTeX manuscript source is included.

Run the following commands from the repository root before regenerating any results. The first command checks both PDFs and the current and historical archives. The second also works from the extracted verification ZIP. On macOS use `shasum -a 256` in place of `sha256sum`.

~~~sh
sha256sum -c SHA256SUMS
sha256sum -c program_checksums.sha256
~~~

## Running the checks

Use a working copy and a clean Python environment. The reference run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0. Programs can regenerate CSVs in their own directories. The final digits can vary across platforms. The following commands work in a POSIX shell from the repository root or the extracted archive.

~~~sh
set -e
python -m pip install -r supplement/requirements.txt
export OPENBLAS_NUM_THREADS=1
for dir in supplement revision_3??; do
    (
        cd "$dir"
        sha256sum -c SHA256SUMS
        for program in verify_*.py; do
            python "$program"
        done
    )
done
~~~

The [new verification](revision_345/verify_phase_and_shear.py) checks 70 circular channels, 20 phase inversions and 24 stress comparisons. Its [reference output](revision_345/phase_and_shear_checks.txt) uses synthetic inputs. A trial slope of 0.01 at unit dimensionless frequency gives a transmitted angle of 0.009999837276 radians and a reflected-power contrast of about 1.014 × 10⁻⁶.

<details>
<summary>Match each program to its recorded output</summary>

| Program | Reference console output | Checks |
| --- | --- | --- |
| verify_birefringence.py | verified_output.txt | Summary likelihoods, angular harmonics, paired simulations, rank and orientation tests |
| verify_constitutive_closure.py | constitutive_checks.txt | Trace extraction, normalization, normal-current sign, exact profiles and three-bin cancellation |
| verify_calibration_cmb.py | calibration_cmb_checks.txt | Two SPICE-RACS estimates, radio sensitivity, Fieller interval, ACT split, two-epoch covariance, separate 5.6, 3.1 and 2.8 forecast scenarios, torus periods and stress |
| verify_readout.py | readout_checks.txt | Paired ECL derivatives, restricted rank, local wave constraints, signed response, stationary elimination, isotropic speed bounds and anisotropic control |
| verify_reciprocal_bvp.py | bvp_checks.txt | Two meshes, six curvature probes, conformal ambiguity and the circulation solutions |
| verify_weights_and_scale.py | weights_and_scale_checks.txt | Paired field weights, 312-field simulations, frequency transfer, endpoint bounds and radio–CMB test |
| verify_six_variations.py | six_variation_checks.txt | Field derivative reconstruction, two-leaf transfer, rank and circulation tests, integrability and source reaction |
| verify_backreaction.py | backreaction_checks.txt | Stationary force, fixed displacement, cell closure, flux constraint, crossed waves, ball solution and two exact mesh assemblies |
| verify_mixed_functional.py | mixed_functional_checks.txt | Mixed derivative, variable weight, Maxwell solutions, six-component recovery, energy closure and signed projections |
| verify_traction.py | traction_checks.txt | Reciprocal stress, traction, four field preparations, quadratic response space, metric strain and homogeneous flux |
| verify_embedding.py | embedding_checks.txt | Helicoidal embedding, projected carrier current, local bulk solution, generator bracket and directional light speeds |
| verify_potential.py | potential_checks.txt | Constrained energy, analytic weights, gradients, archived phase diagnostic and two four-ball meshes |
| verify_weight.py | weight_checks.txt | Profile inversion, decay-rate ratios, finite loaded walls and exact ranks of the two mesh problems |
| verify_spectra.py | spectra_checks.txt | Coupled equilibrium, stability, degeneration of the gradient term, finite-slab inversion and tangential loading |
| verify_compliance.py | compliance_checks.txt | Constrained inverse, dual fields, slab loads, spherical and affine shape calculations, directional rank and work contrast |
| verify_signed_variation.py | signed_variation_checks.txt | Moving pullbacks, matched currents, constraint work, angular rank, signed tilt and the optical trace |
| verify_signed_traces.py | signed_traces_checks.txt | Signed projections, constraint variations, exact regular-mesh elimination, proper rotations and the periodic continuum calculation |
| verify_contrast_registration.py | contrast_registration_checks.txt | Differential contrast, electromagnetic registration, phase solve and regular mesh bounds |
| verify_stationary_branch.py | stationary_branch_checks.txt | Duality, spatial stress, shear bound, plateau stiffnesses and matched quartic |
| verify_six_optical.py | six_optical_checks.txt | Full field and excitation columns, current residuals, initial derivatives and varying admittance |
| verify_binary_closure.py | binary_closure_checks.txt | Exact closure test for 222 classes, work fractions and scalar-weight bounds |
| verify_phase_onset.py | phase_onset_checks.txt | Tenth-order expansion, exact seven-coordinate checks and the small-phase limit of the nonlinear control |
| verify_phase_response.py | phase_response_checks.txt | Cell means and work fractions, constrained central derivative, convexity and sharp held rotation ceiling |
| verify_weight_registration.py | weight_registration_checks.txt | Projected equilibrium, fixed-energy derivatives, registered six-column solutions and per-cell comparison |
| verify_source_columns.py | source_columns_checks.txt | Full reciprocal fields and excitations in 16 cells, interface jumps, closure for every central phase and the 192 rotations |
| verify_jet_transfer.py | jet_transfer_checks.txt | Exact ranks for affine source probes, including the speed-dependent two-closure test |
| verify_optical_tangents.py | optical_tangents_checks.txt | Six optical field and excitation derivatives, curl equations, endpoint readings and spatial reconstruction |
| verify_optical_area.py | optical_area_checks.txt | Reconstruction of the cone, admittance and signed change using only optical field histories |
| verify_carrier_flux.py | carrier_flux_checks.txt | Spatial fluxes, work reexpression and the two sets of six column derivatives |
| verify_work_transfer.py | work_transfer_checks.txt | Anisotropic flux conversion, stationary third derivatives, fixed-sign relaxation and the three-constraint example |
| verify_interface_shape.py | interface_shape_checks.txt | Moving source interface, two-layer Dirichlet solution, optical signatures, magnetic derivative and specimen slopes |
| verify_end_work.py | end_work_checks.txt | Separate end contributions, opposite curl, quarter-period recovery and the single-frequency and high-mode inversions |
| verify_sheet_relaxation.py | sheet_relaxation_checks.txt | Shared material sheet, field and shape elimination, response signs and constrained normal motion |
| verify_reciprocal_ends.py | reciprocal_ends_checks.txt | Effective slab, jump transmission, propagation kernels and quarter-period comparison |
| verify_cell_end_response.py | cell_end_response_checks.txt | Linear preparation, 192 orientations, signed radial equations, nonlinear two-layer check and singular tilt |
| verify_forward_readout.py | forward_readout_checks.txt | Initial-data measurement of the two-end contrast and a field transfer test at and away from resonance |
| verify_source_endpoints.py | source_endpoints_checks.txt | Two independent reciprocal columns, signed projections and the relative transfer trace |
| verify_endpoint_frames.py | endpoint_frames_checks.txt | Magnetic pullback, sampling motion and rotations of the field frame |
| verify_bubble_fields.py | bubble_fields_checks.txt | Exact simplex integrals, residual ranks, source and optical interior variations |
| verify_volume_quadrature.py | volume_quadrature_checks.txt | Independent volume quadrature with simultaneous stationary solves |
| verify_endpoint_fields.py | endpoint_fields_checks.txt | Field and excitation columns, magnetic preparation, reflected profiles and the continuum test |
| verify_multiphase_cell.py | multiphase_cell_checks.txt | Seventeen phase coordinates, equilibrium and two derivatives on a fixed carrier |
| verify_carrier_modes.py | carrier_modes_checks.txt | Two active sheets, common central averages and distinct incident fields |
| verify_affine_joint.py | affine_joint_checks.txt | Exact joint phase and strain derivatives at three field levels |
| verify_affine_volumes.py | affine_volumes_checks.txt | Volume integration, perturbed domains and independent simultaneous field solves |
| verify_joint_twenty.py | joint_twenty_checks.txt | All seventeen phase coordinates and three strains in one stationary problem |
| verify_strength_projection.py | strength_projection_checks.txt | Constrained third derivative and finite contrasts over five strengths |
| verify_revision_324.py | verification_324.txt | Conditional radio profile, strength ratios and Proposition X.3A |
| [verify_direct_probe.py](revision_325/verify_direct_probe.py) | [direct_probe_checks.txt](revision_325/direct_probe_checks.txt) | Direct probe term |
| [verify_signed_flux.py](revision_326/verify_signed_flux.py) | [signed_flux_checks.txt](revision_326/signed_flux_checks.txt) | Signed displacement flux |
| [verify_mixed_voltage.py](revision_327/verify_mixed_voltage.py) | [mixed_voltage_checks.txt](revision_327/mixed_voltage_checks.txt) | Mixed voltage and magnetic response |
| [verify_lapse_moment.py](revision_328/verify_lapse_moment.py) | [lapse_moment_checks.txt](revision_328/lapse_moment_checks.txt) | Lapse variation and the mixed moment |
| [verify_magnetic_curvature.py](revision_329/verify_magnetic_curvature.py) | [magnetic_curvature_checks.txt](revision_329/magnetic_curvature_checks.txt) | Magnetic curvature |
| [verify_mixed_compliance.py](revision_330/verify_mixed_compliance.py) | [mixed_compliance_checks.txt](revision_330/mixed_compliance_checks.txt) | Mixed compliance |
| [verify_interface_reaction.py](revision_331/verify_interface_reaction.py) | [interface_reaction_checks.txt](revision_331/interface_reaction_checks.txt) | Interface reaction |
| [verify_coupling_identification.py](revision_332/verify_coupling_identification.py) | [coupling_identification_checks.txt](revision_332/coupling_identification_checks.txt) | Identifiability of the coupling |
| [verify_signed_response.py](revision_333/verify_signed_response.py) | [signed_response_checks.txt](revision_333/signed_response_checks.txt) | Signed electric and magnetic responses |
| [verify_reflected_powers.py](revision_334/verify_reflected_powers.py) | [reflected_powers_checks.txt](revision_334/reflected_powers_checks.txt) | Reflected powers |
| [verify_joint_solution.py](revision_335/verify_joint_solution.py) | [joint_checks.txt](revision_335/joint_checks.txt) | Joint source and probe solution |
| [verify_reciprocal_reactions.py](revision_336/verify_reciprocal_reactions.py) | [reaction_checks.txt](revision_336/reaction_checks.txt) | Normalized reciprocal reactions |
| [verify_illuminated_stress.py](revision_337/verify_illuminated_stress.py) | [stress_checks.txt](revision_337/stress_checks.txt) | Illuminated reciprocal stress |
| [verify_stress_contrasts.py](revision_338/verify_stress_contrasts.py) | [contrast_checks.txt](revision_338/contrast_checks.txt) | Dimensionless stress contrasts |
| [verify_null_phase.py](revision_339/verify_null_phase.py) | [phase_checks.txt](revision_339/phase_checks.txt) | Relative optical phase |
| [verify_coherent_response.py](revision_340/verify_coherent_response.py) | [coherent_checks.txt](revision_340/coherent_checks.txt) | Coherent boundary response |
| [verify_illuminated_response.py](revision_341/verify_illuminated_response.py) | [response_checks.txt](revision_341/response_checks.txt) | Illuminated reciprocal response |
| [verify_spatial_rank.py](revision_342/verify_spatial_rank.py) | [rank_checks.txt](revision_342/rank_checks.txt) | Spatial rank of remaining stresses |
| [verify_local_stress.py](revision_343/verify_local_stress.py) | [local_checks.txt](revision_343/local_checks.txt) | Local stress coefficient |
| [verify_independent_term.py](revision_344/verify_independent_term.py) | [independent_checks.txt](revision_344/independent_checks.txt) | Independent signed term |
| [verify_phase_and_shear.py](revision_345/verify_phase_and_shear.py) | [phase_and_shear_checks.txt](revision_345/phase_and_shear_checks.txt) | Transmitted rotation and high-frequency shear |

</details>

## Attribution

Cite Henry Arellano-Peña, *What Does a Five-Sigma Polarization Rotation Identify? Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*, version 3.45 (2027), together with the commit used for reproduction.

© 2026 Henry Arellano-Peña. The article and original computational supplement are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain their respective terms.
