# What Does a Five-Sigma Polarization Rotation Identify?

**Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION**  
Henry Arellano-Peña · Article and computational supplement · Version 3.3 · 29 December 2026

**[Read the article (PDF, 55 pages)](TCGS_Cosmic_Birefringence_v3_3.pdf)** · [Download the PDF](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_v3_3.pdf)

The PDF contains the six manuscripts cited as [13], [31] and [41]–[44], along with the complete verification package. Download the file and use a PDF reader with an attachments panel to open them.

[Exact computational snapshot](https://github.com/hyrucanji77/Five-Sigma_Polarization/tree/411590512d7a9e4e1133b34e87348464c683ff6f) · [Verification ZIP](TCGS_Cosmic_Birefringence_Verification_v3_3.zip) · [Article and ZIP checksums](SHA256SUMS)

The joint angle and the radio contribution answer different questions. Under the baseline calibration assumptions, the common angle is 0.2801° ± 0.0566°. A separate comparison of equal angles against zero mean radio rotation gives a maximized likelihood ratio of 1.563. It falls to 1.088 when the trial radio offset width is 1°.

Version 3.3 compares a within-field radio redshift difference with the CMB angle difference between recombination and reionization. For a specified profile with one common amplitude, the joint test eliminates the unknown optical coupling and permits a separate common angle offset for each survey. Differential calibration and the relation between source geometry and redshift still require independent checks.

[Reading guide](Review_notes.md) · [Verification programs](supplement/) · [Numerical tables](supplement/results/) · [Integrity manifest](supplement/SHA256SUMS) · [Annotated references](REFERENCES.md) · [Reference data](reference_index.csv)

## Reproduce the results

Download and extract the repository ZIP or clone it. Run the following commands in the root directory with Python 3.12. The reference environment used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. These are POSIX shell commands.

```sh
python3 -m venv .venv
. .venv/bin/activate
cd supplement
sha256sum -c SHA256SUMS
python -m pip install -r requirements.txt
python verify_birefringence.py
python verify_calibration_cmb.py
python verify_constitutive_closure.py
python verify_readout.py
python verify_reciprocal_bvp.py
python verify_weights_and_scale.py
sha256sum -c SHA256SUMS
```

On macOS, use `shasum -a 256 -c SHA256SUMS` for both hash checks. Run Python with assertions enabled. Check integrity before running the scripts because the first two and the sixth program regenerate the ten CSVs. The second hash check compares the regenerated tables with the reference bytes. Minor floating-point differences are possible on other platforms.

## Which program checks each result?

| Program | Tests | Recorded output |
| --- | --- | --- |
| [verify_birefringence.py](supplement/verify_birefringence.py) | Gaussian combinations and ratio intervals, angular harmonics, synthetic trials and carrier restrictions | [Main checks](supplement/verified_output.txt) |
| [verify_calibration_cmb.py](supplement/verify_calibration_cmb.py) | Radio sensitivity, both Jackson estimates, ACT split, CMB forecast, torus periods, covariance and stress | [Calibration and CMB](supplement/calibration_cmb_checks.txt) |
| [verify_constitutive_closure.py](supplement/verify_constitutive_closure.py) | Response normalization, traces, boundary signs, source profiles and the three-bin test | [Constitutive checks](supplement/constitutive_checks.txt) |
| [verify_readout.py](supplement/verify_readout.py) | Paired field and excitation derivatives, transverse waves, stationary elimination and the speed bound | [Response checks](supplement/readout_checks.txt) |
| [verify_reciprocal_bvp.py](supplement/verify_reciprocal_bvp.py) | The two V10.16 meshes, conformal ambiguity and prescribed-current solutions | [Boundary checks](supplement/bvp_checks.txt) |
| [verify_weights_and_scale.py](supplement/verify_weights_and_scale.py) | Field weights, 312-field simulations, redshift transfer, endpoint bounds and the joint radio–CMB test | [Weighting and scale checks](supplement/weights_and_scale_checks.txt) |

## Scope of the calculations

- The observational inputs are published summaries. The programs require no CMB maps, survey catalogues or external data services. The [2,000 paired trials](supplement/results/simulation.csv) use synthetic data with seed 20261229.
- The [312-field benchmark](supplement/results/field_weight_summary.csv) uses [2,000 synthetic trials](supplement/results/field_weight_trials.csv) with seed 20261230. The simulated standard deviation falls from 1.103° with equal field weights to 0.739° with counts and 0.705° with the known population moments. The [endpoint bounds](supplement/results/scale_sensitivity.csv) assume the shared scale assignment of Section 12.3.
- For the specified nonzero homogeneous pairing, the two-epoch ratio is about 3.8981 × 10⁻⁹. For a true recombination angle of 0.28°, the expected signal-to-noise ratio is 5.6 at the 0.05° benchmark with signal and instrumental noise only. With residual foregrounds, the conservative 0.09° uncertainty gives **3.1**. In a separate forecast excluding ℓ < 6 without residual foregrounds, a representative 0.10° uncertainty gives **2.8**, depending on delensing. These cases use the uncertainties in [Sherwin and Namikawa, Sections 3–4 and Figures 1–2](https://doi.org/10.1093/mnras/stac3146) separately. The exact homogeneous torus case gives zero rotation at both epochs, making the ratio undefined.
- Appendix E derives a conditional local speed bound for isotropic stationary elimination. The numerical program checks 512 examples, ten equality cases and a direction-dependent counterexample. The 0.487498% endpoint bound assumes the stated mechanism supplies the entire 0.28° rotation. The calculation makes no measurement of a speed change.
- No optical coupling is fitted to the rotational signal. The source problem uses specified geometry and boundary data. Reference [13] supplies the sign convention and the geometric test input.

## Attribution

Cite Henry Arellano-Peña, *What Does a Five-Sigma Polarization Rotation Identify? Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*, version 3.3 (2026), together with the Git commit used for reproduction.

© 2026 Henry Arellano-Peña. The article and original computational supplement are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each cited work retains its own terms.

[Previous article, version 3.2](TCGS_Cosmic_Birefringence_v3_2.pdf)
