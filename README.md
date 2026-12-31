# What Does a Five-Sigma Polarization Rotation Identify?

*Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*

**Henry Arellano-Peña · Version 3.24 · 30 December 2026**

[Download the paper · PDF, 229 pages](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_v3_24.pdf) · [Download all 48 checks · ZIP](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_Verification_v3_24.zip) · [SHA-256 checksums](SHA256SUMS)

## What the measurement establishes

The joint ACT–Planck and POSSUM estimate is **0.2801° ± 0.0566°** for a 0.30° uncertainty in the radio offset. Radio galaxies carry only 1.51% of the statistical weight. The maximized likelihood favors equal rotation over zero radio rotation by just **1.563 to 1**.

The electromagnetic coupling ξ remains undetermined. The reductions examined here leave the Extrinsic Constitutive Law (ECL) unexhausted. Under the stated profile and clock assumptions, **normalizing** the recombination angle to 0.28° gives a rotation of only 2.86 × 10⁻¹² degrees at redshift one. An absolute radio rotation comparable to the CMB angle would reject that assignment.

## Reading the paper

The [article and technical supplement](TCGS_Cosmic_Birefringence_v3_24.pdf) form one manuscript. Section 5 compares the radio likelihoods. Corollary 9.2B identifies the conditions under which a local material response yields zero rotation. Section 12 gives the joint radio and CMB test. Proposition X.3A examines the strained cells. The numerical slopes in Appendix X depend on the chosen field spaces.

- [Reading guide](Review_notes.md) and [equation and page map for version 3.24](equation_map.csv)
- [All 54 references](REFERENCES.md), [source index with evidence](reference_index.csv) and [bibliographic records](references.bib)
- [Original 47 verification programs](supplement/) and [recorded numerical tables](supplement/results/)
- [Verification program 48](revision_324/verify_revision_324.py), [reference output](revision_324/verification_324.txt) and [radio profile](revision_324/profile_radio.csv)

To open the 14 embedded manuscripts, download the PDF and use a reader with an attachments panel. The PDF preserves the original 47 programs and their historical version 3.23 ZIP. Use the [version 3.24 verification archive](TCGS_Cosmic_Birefringence_Verification_v3_24.zip) for all 48 programs and the current page map. The repository also provides the files individually. The first six programs remain available at their [version 3.3 commit](https://github.com/hyrucanji77/Five-Sigma_Polarization/tree/411590512d7a9e4e1133b34e87348464c683ff6f).

## Checking the downloads

From the repository root, run `sha256sum -c SHA256SUMS` to check the PDF and ZIP. Each computational directory also has its own checksum manifest. On macOS use `shasum -a 256 -c SHA256SUMS`. Check the files before running the programs in a working copy. Floating-point rounding can change the final digits of regenerated CSV files across platforms.

## Running the checks

Use a clean Python environment. The reference run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and SymPy 1.14.0. From the repository root or the extracted verification archive, run the following commands.

```sh
cd supplement
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python verify_birefringence.py
python verify_constitutive_closure.py
python verify_calibration_cmb.py
python verify_readout.py
python verify_reciprocal_bvp.py
python verify_weights_and_scale.py
python verify_six_variations.py
python verify_backreaction.py
python verify_mixed_functional.py
python verify_traction.py
python verify_embedding.py
python verify_potential.py
python verify_weight.py
python verify_spectra.py
python verify_compliance.py
python verify_signed_variation.py
python verify_signed_traces.py
python verify_contrast_registration.py
python verify_stationary_branch.py
python verify_six_optical.py
python verify_binary_closure.py
python verify_phase_onset.py
python verify_phase_response.py
python verify_weight_registration.py
python verify_source_columns.py
python verify_jet_transfer.py
python verify_optical_tangents.py
python verify_optical_area.py
python verify_carrier_flux.py
python verify_work_transfer.py
python verify_interface_shape.py
python verify_end_work.py
python verify_sheet_relaxation.py
python verify_reciprocal_ends.py
python verify_cell_end_response.py
python verify_forward_readout.py
python verify_source_endpoints.py
python verify_endpoint_frames.py
python verify_bubble_fields.py
python verify_volume_quadrature.py
python verify_endpoint_fields.py
python verify_multiphase_cell.py
python verify_carrier_modes.py
python verify_affine_joint.py
python verify_affine_volumes.py
python verify_joint_twenty.py
python verify_strength_projection.py
sha256sum -c SHA256SUMS
cd ../revision_324
sha256sum -c SHA256SUMS
python verify_revision_324.py
sha256sum -c SHA256SUMS
```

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

</details>

## Attribution

Cite Henry Arellano-Peña, *What Does a Five-Sigma Polarization Rotation Identify? Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*, version 3.24 (2026), together with the commit used for reproduction.

© 2026 Henry Arellano-Peña. The article and original computational supplement are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain their respective terms.
