# What Does a Five-Sigma Polarization Rotation Identify?

*Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*

**Henry Arellano-Peña · Version 3.45 · 1 January 2027**

[Download the article](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/refs/heads/main/TCGS_Cosmic_Birefringence_v3_45.pdf) · [Download the verification ZIP](https://github.com/hyrucanji77/Five-Sigma_Polarization/raw/d268c66ad78bdc59d946e9e55645f4e9f7bccad4/TCGS_Cosmic_Birefringence_Verification_v3_45.zip) · [Checksums](SHA256SUMS)

The joint ACT–Planck and POSSUM estimate is **0.2801° ± 0.0566°** for a 0.30° uncertainty in the radio offset. Radio galaxies carry only 1.51% of the statistical weight. The maximized likelihood favors equal rotation over zero radio rotation by just **1.563 to 1**.

The electromagnetic coupling ξ remains undetermined. The reductions examined here leave the Extrinsic Constitutive Law (ECL) unexhausted. Under the stated profile and clock assumptions, normalizing the recombination angle to 0.28° gives a rotation of only 2.86 × 10⁻¹² degrees at redshift one. An absolute radio rotation comparable to the CMB angle would reject that assignment.

## Reading the paper

The **154-page article** contains the **289-page technical supplement**, 14 reference manuscripts and all 69 verification programs. Download the article and open the attachments panel of a desktop PDF reader. The embedded supplement is the release copy. Check the [supplement checksum](SUPPLEMENT.sha256) after extracting it.

Start with Theorem 8.8 on page 26 for the identification result. Section 12 gives the sky tests. For the signed transmission measurement, see pages S138–S140. The high-frequency stress comparison is on page S261.

[Reading guide](Review_notes.md) · [Equation map](equation_map.csv) · [55 references](REFERENCES.md) · [Reference index](reference_index.csv)

## Verifying the programs

Page 56 cites [commit d268c66ad78b](https://github.com/hyrucanji77/Five-Sigma_Polarization/commit/d268c66ad78bdc59d946e9e55645f4e9f7bccad4) for the complete 69-program archive. The same ZIP is embedded in the article. From the extracted ZIP directory or the repository root, run

~~~sh
sha256sum -c program_checksums.sha256
~~~

All 69 entries should report `OK`. On macOS use `shasum -a 256 -c program_checksums.sha256`. See the [reproduction instructions and program index](VERIFICATION.md) for dependencies, commands and expected outputs.

## Attribution

Cite Henry Arellano-Peña, *What Does a Five-Sigma Polarization Rotation Identify? Cosmic birefringence, dark energy and constitutive accessibility in TCGS–SEQUENTION*, version 3.45 (2027), together with the commit used for reproduction.

© 2026 Henry Arellano-Peña. The article and original computational supplement are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party materials retain their respective terms.
