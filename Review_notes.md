# Reading guide for version 3.45

**What Does a Five-Sigma Polarization Rotation Identify?**  
Henry Arellano-Peña · 1 January 2027

## Version 3.45

Read Theorem 8.8 in Section 8.10 first. In the specified local class the leading signed interaction has one form. At fixed intercept the unilluminated source data leave one slope free. The proof covers regular stationary relaxation. Appendix Y classifies the allowed terms and Appendix AF gives the comparison of joint actions. The restriction concerns the supplied reduction of the ECL.

| Where to look | What to test |
| --- | --- |
| Article, Sections 8.10 and 9 | Compare the affine law with a measured phase on a registered ramp. Distinguish shear stationarity of the dark branch from released or supported shear under illumination. |
| Supplement, Section AG.4 | The calibrated transmitted phase is strictly increasing on the continuous branch. At unit dimensionless frequency a trial slope 0.01 gives 0.009999837276 rad. The signed reflected-power contrast is about 0.000001014. |
| Supplement, Section JS.111 | The range in (JS.52) falls as 3 times the squared slope divided by frequency. The actual exit reaction tends to one quarter in the specified units. A standing wave has a different limit. The operator test has no universal decay law. |
| Supplement, Sections JS.118 and JS.135 | JS.60 checks the metric-vacuum hypothesis with a constant intercept. The assumed optical law already removes the independent signed term. |

Program 69 reproduces these numerical checks. Use program_checksums.sha256 at the root of the current verification ZIP. The 68 earlier programs have been retained. The historical page numbers below refer to their own versions. Use the v3_45_page and v3_45_part columns of equation_map.csv for the present edition.

## Independent signed response in version 3.44

The 1027 earlier numbered equations keep their original pages and numbers. Sections JS.116–JS.135 add Eqs. (JS.272)–(JS.309), beginning on page 413. Program 68 is in revision_344. The references start on page 433.

1. Start with Eq. (JS.271) on page 411. Sections JS.116–JS.119 extract the independent signed term before using the conformal equation. Compare [9], Eqs. (6)–(8), [12], Eqs. (16)–(24), [13], Eqs. (101), (119) and (130), and [33], Appendix A. A zero ambient wedge projection of a single carrier does not exclude a cross term between different carriers.
2. Sections JS.120–JS.123 test stationary elimination with singular material blocks and a variable-admittance propagation law. The matched-state theorem requires stability only on the constrained tangent. The two frequency quadratures have dense joint span. Projected conditions leave the discarded amplitudes to be checked independently.
3. Sections JS.124–JS.127 give the crossed-current construction, two examples with additional content dependence, and a single-scalar endpoint test. The optical gradients are local solutions. No boundary measurement is supplied by these constructions.
4. Sections JS.128–JS.133 derive the simultaneous scalar obstruction and its exact power-law exception. Compare the nonlinear function in [13], Proposition 14.1. The proof requires the full weak trace equation on a band, axial conservation on the dark branch, fixed metric during the driven test and an algebraic signed work with no scalar gradients. The control with a pure power law has a deliberately chosen potential and signed interaction.
5. Sections JS.134–JS.135 give the symbolic and numerical checks and distinguish the conditional numerical zero from a universal prediction. Non-exhaustion follows the scope in [43], Theorem 5.3, Remark 5.4 and Corollary 5.5.

## Local stress in version 3.43

The unified article keeps all 993 prior numbered equations and their pages. Sections JS.98–JS.115 follow the spatial rank analysis and add Eqs. (JS.238)–(JS.271). The printed references start on page 413. Program 67 is in revision_343. The two source volumes and the previous embedded manuscripts suffice for the cited material.

1. Start with Eq. (JS.220) on page 385. It states a necessary coefficient under full conformal balance. Sections JS.98–JS.101 calculate a product column before imposing balance, using [12], Eqs. (16)–(24), and [13], Eqs. (101), (109), (112) and (130). A scalar trace can have nonzero response with zero local coefficient.
2. Sections JS.102–JS.106 separate free stability, a moving scale, a support multiplier and elimination with local constraints. The partial derivative at fixed field and momentum can differ from the derivative along a spatial preparation.
3. Sections JS.107–JS.108 check content, gauge and embedding terms against [8], Sec. 6.1, [9], Eqs. (6)–(8), [13], Prop. 9.1, [31], Criterion 9.1, and [33], Sec. 8. The material-current traction is a shape derivative.
4. Sections JS.109–JS.111 use the reflection of the signed frequency. The exact all-or-none conclusion for the weak trace equation assumes a common dark solution rule and no residual finite patterns. If a finite-dimensional output is projected away, that part must still be tested separately.
5. Sections JS.112–JS.115 give a conditional inversion, numerical tests and the source criterion. The slope of −0.375 is imposed on synthetic data. No coupling is fitted to the sky angle. The ECL distinction follows [43], Theorem 5.3, Remark 5.4 and Corollary 5.5.

## Spatial rank in version 3.42

The single article preserves all 957 earlier equation numbers and page positions. The new material comprises Sections JS.80–JS.97 and Eqs. (JS.202)–(JS.237). Use the original 19 and 20 volumes for the source locations indexed below. No additional manuscript is required.

1. Sections JS.80–JS.83 distinguish the explicit scalar trace, the required compensator and the admissible metric variations. Compare [12], Eqs. (16) and (20)–(24), [13], Eqs. (101), (109), (112) and (130)–(134), and [9], Eqs. (6)–(7). The reduced scale Hessian is singular when its only local potential vanishes in the manner stated. The finite-drive sign argument needs its own sign hypotheses.
2. Sections JS.84–JS.87 give the held reaction, exact ranks, projected rank and completeness. Count distinct values of the wave parameter before counting spatial columns. The nonzero compensating trace has dense closed span on a continuous frequency interval. A vanishing sensitivity restricts what is observed.
3. Sections JS.88–JS.91 separate a local trace coefficient from compact response and derive the end-force and material-current observables. The two CSV files distinguish an imposed test operator from recoveries using synthetic integrated forces. Only an independently computed operator could supply a numerical prediction.
4. Sections JS.92–JS.95 give the pressure inversions, two-frequency gain cancellation, finite-aperture conditions and a quantitative bound on apparent low rank. The definite pressure form requires registered entry coordinates. The two-ratio result requires separable gains and the stated phase range.
5. Sections JS.96–JS.97 summarize checks and the scope of each branch. A material surface current, a distributed metric constraint and a free local metric equation have different variational meanings. The calculations do not set the universal optical coefficient to zero.

## Illuminated source response in version 3.41

The single article preserves the numbers and page locations of all 910 earlier equations. The equation map contains 957 entries. Program 65 tests the continuation of (JS.149).

1. Sections JS.59–JS.64 distinguish the derivative of the measured quantity from the reciprocal field and its kinetic stress. Fixed conormal, fixed tangential flux and supported metric are explicit choices in the local solution. In the dual work experiment the two controls move together. Compare the trace and normal channel in the blind cases.
2. Sections JS.65–JS.66 use three signed readings in each polarization at a common frequency. The unknown sensitivity must multiply the same local product in the three drives. The two-depth formula requires a known phase branch. The numerical integral in three_probes.csv runs from 0.025 to 0.975. With variable admittance its target is half the integral of the optical gradient divided by admittance.
3. Sections JS.67–JS.68 allow nonlocal response under fixed linear maps. A reflection centre determines the ratio of coupling to clock. Detector reach is relevant for recovering the clock.
4. Sections JS.69–JS.75 reconstruct from the zeros of an active local response. In spectral.csv the first gap and the ratio are distinct quantities. The two-direction interval uses a known clock. The bound on the half-gap uses profile norms. The Green sums pair signed inverse frequencies before summation. The variable-admittance calculation needs a nondispersive continuation and matching endpoint normalization.
5. Sections JS.76–JS.79 test the role of remaining trace patterns, give numerical controls and exhibit the failure of uniqueness for the reported geometric inputs. Within the specified class the result under free conformal variations is a necessary condition. No coupling was fitted to the sky rotation.

## Coherent response in version 3.40

The paper remains one article. All 874 earlier equations retain their numbers and pages. This version has 910 numbered equations and 64 verification programs.

1. Sections JS.45–JS.47 solve the two source constraints separately. Under equal right waves, the sign disappears from the limiting normal field and stress. Opposite right phases recover the sign in the left source reading. Fixed mean and fixed conormal cannot be silently imposed together.
2. Section JS.48 proves the finite-frequency interval in (JS.129). Apply it only without an electric zero or an independent optical current sheet. Sections JS.49–JS.51 show what six power readings identify, how to test matched lead admittance and how to eliminate frequency-independent sheets from a bulk moment.
3. Sections JS.52–JS.53 replace induction nulls with electric nodes. For the finite-drive affine spectrum keep intensity times squared frequency fixed. The integral in (JS.144) applies much more generally and requires subtracting the nodal reference before integration. The two channels in (JS.145) can have different mode indices.
4. Sections JS.54–JS.56 use a left electric node and the local source response. Equation (JS.148) holds intensity times frequency fixed. Equations (JS.149)–(JS.150) recover the endpoint contrast for a general smooth profile, with the clock and spatial gains removed. Data must be comparable across frequencies. Small differences make the limit sensitive to noise.
5. Sections JS.57–JS.58 distinguish numerical checks from the physical determination. The clean two-sided optical limit in (JS.154) is compared with independently registered changes of the material state. The numerical trials in the archive do not constitute such observations.

Program 64 integrates the original curls for both source constraints. Its first CSV contains six pairs of electric-node frequencies, including three at finite illumination. The signed trial slope is −0.6. Its second CSV crosses three signed inputs, three frequency conversions and three profile shapes. Negative and positive zero can result from extrapolating noiseless records to seven decimal places.

## Relative optical phase in version 3.39

All 847 earlier equations retain their numbers and pages. This single paper contains 874 numbered equations and 63 verification programs.

1. Sections JS.34–JS.35 derive the signed phase from the two right fields and solve for the left drive. The observable is the relative phase of two waves at a fixed plane. It differs from a cosmological polarization rotation.
2. Sections JS.36–JS.38 use the two induction nulls. Compare (JS.101) with the weak ratio (JS.103). Pair the oscillatory roots only. The nodeless solution of Proposition JS.22 occurs in just one channel for a nonzero slope. Equation (JS.106) quantifies the first nonlinear departure for the paired roots.
3. Section JS.39 compares two limiting experiments on a more general interior. Equation (JS.107) is the signed low-frequency test. Equation (JS.108) takes the weak limit first and assumes a sufficiently broad nondispersive response.
4. Sections JS.40–JS.41 isolate the axial pressure at an electric node. The derivative ratio (JS.110) needs an isolated inner pressure. A net jump can have zero denominator. Five phase settings allow a fixed exterior load in the affine comparison.
5. Sections JS.42–JS.44 test the proposed path, clock and free-shear identifications, then report numerical controls. The restrictions on the graph and clock comparisons are essential.

Program 63 starts from the curl equations and searches the circular channels separately. Its six CSV rows give synthetic oscillatory pairs, the common spectral parameter z, the required incident amplitudes and the predicted relative phase in radians for a separate preparation. The trial value 0.8 tests recovery. The nonlinear convergence case uses 0.35. Neither value is inferred from the sky or source geometry.

## Dimensionless contrasts in version 3.38

All 824 earlier equations retain their numbers and pages. This single paper contains 847 numbered equations and 62 verification programs.

1. Sections JS.26–JS.28 derive the two contrasts. The isolated current term and the total axial stress have different phase parity. Only use an inversion with its corresponding stress components.
2. Section JS.29 replaces two intensity levels with two known conormal settings at a single level. The four readings share the same gain and offset. For the original two-level protocol with only a known relative intensity, check (JS.81) before inversion.
3. In Section JS.30 a nonlinear normal variation agrees with the affine comparison on the dual family through first order. The apparent unit slope recovered with (JS.67) tends to 91/1369 in that example. Section JS.31 gives a test of the dual slope using only the location of a phase null. The inner induction must vanish and the lead preparation must stay fixed.
4. Section JS.32 explains why the zero-slope result for the spatial projection in JS.19 cannot be transferred to the fixed-conormal drive. Section JS.33 reports synthetic controls. The physical coefficient remains undetermined.

The new CSV holds two polarization labels for each of five trial slopes. The per-wave squared field amplitudes are 1/9 and 2/9. The X columns give the combined axial components divided by the common stress scale. The phase column uses a separate dual preparation and is in radians. Program 62 also tests nonlinear laws and uses high precision to check the small-drive limit.

## Illuminated stress in version 3.37

All 801 earlier equations retain their numbers and pages. This single paper contains 824 numbered equations and 61 verification programs.

1. Sections JS.18–JS.20 distinguish a prescribed metric, a released spatial shear and the additional normal variation. Equation (JS.48) includes diagonal metric and scalar weight changes. The vanishing slope in Theorem JS.11 belongs to the specified spatial projection.
2. Sections JS.21–JS.22 calculate the exit derivative from a variation of the weak scattering amplitudes. Keep the lead coefficients and reference planes fixed. Dropping the face terms changes the work.
3. Section JS.23 holds the potential difference fixed. Two beams use the same laboratory circular basis. The sign labels on the phase contrast denote relative phases. In JS.24 the full reciprocal conormal is fixed instead. This separate test requires only the ratio of the two per-wave squared amplitudes.
4. In the new CSV the first five fields give the ramp frequency, trial coefficient, circular label, normalized derivative and virtual work. M_excess is the integral in (JS.55). The finite-conormal columns use J equal to 1/9 and 2/9. The last column uses a flat strip and u equal to π/2. Each number is a synthetic control.

The code checks 30 weak problems, 30 phase pairs in each of two geometries, ten clamped derivative sequences and ten fixed-conormal problems at two levels. No observed sky angle is an input.

## Reactions derived in version 3.36

All 781 existing numbered equations retain their numbers and pages. The single manuscript now has 801 numbered equations and 60 verification programs.

1. Pages 308–309 distinguish reciprocal stress, work at fixed flux and total momentum balance. Equation (JS.26) gives both normalized reactions at the inner exit. In the illustrated transfer the axial divergence cancels for every slope.
2. Pages 310–311 give two independent reconstructions. Theorem JS.8 cancels fixed gains and offsets in the normalized spatial response. Theorem JS.9 needs just one face and a common gain. Both require the specified strip, channel convention and frequency scale.
3. Page 312 explains preparation reversal and the transmission phase check. Page 313 shows how an unchanged optical profile can mask a different variation normal to the dual family. Page 314 separates numerical controls from the physical coefficient.
4. Program 60 verifies the stress and wave identities, three spatial samples, reaction ratios, six finite-drive sequences and low-frequency phase. Its output and table are in revision_336. Neither the sky angle nor a fitted source constant enters these tests.

## One calculation across the geometry papers

Version 3.35 preserves the labels, numbers and pages of all 756 previous equations. The complete version 3.35 archive contains 59 programs and 781 numbered equations.

| Pages | Question | Result |
|---|---|---|
| 297–298 | What can the equations determine jointly? | Every prescribed experiment has its own state. They share the response. A calculated output adds no independent equation. |
| 299–300 | Does one field serve as source and probe? | The dual branch restricts the normal and tangential fields. Theorem JS.3 requires a specific conversion for a nonzero slope and excludes it for the common stationary harmonic family. |
| 301–302 | Does backreaction remove the ambiguity? | A regular independent probe changes the state at second order. A grounded specimen is invariant under simultaneous reversal of the coupling and induced electric field. A mixed voltage and magnetic response tests the sign. |
| 303–304 | What if the reciprocal profile is allowed to respond? | The two mean constraints fix the static fields exactly. The driven layer solves for two complex amplitudes, the longitudinal source component and its boundary reaction. |
| 305–306 | Can independent data determine the slope? | The two source reactions per transmitted squared field amplitude have a unique signed inverse on the specified frequency range. Equations (JS.23) and (JS.24) test transfer and profile dependence. |
| 307 | What does the numerical comparison establish? | The two signs preserve the static mechanical reaction and exchange the circular powers. The numerical laws are tests. No observed angle enters. |

### Scope of the source review

The supplied Core 19 governs A1–A4. Core 20 contains the V10.16 geometry and methods preprints. The 14 embedded papers and the full index in reference_index.csv provide the individual source locators. The adopted labels in the manuscript remain bibliographic numbers, independent of the volume contents numbers.

| Source | Location and use |
|---|---|
| Core 19, volume 1 | Contents entries 01, 21, 30, 33 and 34 provide the foundation, ECL constraints, gauge dynamics and domain scope. See [8], [9], [44], [43] and [42]. Entry 31, section 51, volume p. 910, reviews an interferometer claim from a different model [55]. |
| Core 20, volume 2 | Entries 01–05 supply the earlier foam actions, methods, V10.16 source and spectral checks [52], [54], [13], [12], [49]. In [12] see equations (16)–(24). In [13] compare section 5.4, Proposition 9.1, sections 12.1–12.12 and Table 15. |
| Core 20, volume 2 | Entries 08 and 09 give Criterion 9.1 for interactions [31], and electromagnetic constitutive scope, flux and energy [33]. The latter explicitly separates sectoral response and the ECL on volume p. 373 and discusses the constitutive decomposition on p. 396. |
| Additional clock studies | [41], Proposition 14, fixes a joint image once the component maps are specified. [48], sections 3.1 and 12.3, distinguishes clock registration from assumptions about a universal transfer. |

The locator indexes each of 105 contents entries by volume, item and both end pages. The three term columns contain volume page numbers matching the exact expressions in the corpus function. The last column gives the intersection of field and response hits. A hit helps locate a passage. It does not assert relevance, and a blank column cannot prove absence. The proofs use the stated equations and hypotheses. The screening does not constitute independent verification of every assertion in the 3,332 pages.

Program 59 also supports rebuilding the optional text locator with Poppler pdftotext and both original 14 December 2026 compilations. From revision_335, supply their local paths in this order.

~~~sh
python verify_joint_solution.py --corpus TCGS-SEQUENTION_core19.pdf TCGS-SEQUENTION_core20.pdf
~~~

Text extraction may differ between Poppler versions. The 69 mathematical checks need no corpus files.

## Can the source determine the reflected powers?

Start with Equation (AG.14) on page 288 and Appendix AH on page 290. All 735 earlier equations retain their numbers and page locations.

1. Equations (AH.1) and (AH.2) give the full derivative and the role of relative phase. Two circular powers can be computed from the complex return of one linear launch in the specified rotationally invariant system.
2. Equations (AH.3)–(AH.5) test direct transfer of the stationary source map. Both stationary examples violate the optical model. Theorem AH.1 gives a sharp lower bound for positive semidefinite maps and explains why a failed comparison cannot be read as a zero coupling.
3. Theorem AH.2 and Equation (AH.13) recover the coupling from the initial return and from an early interval before the far face contributes. A common real gain cancels in the delay formula. The pulse method requires stronger frequency assumptions. Corollary AH.3 is conditional on a work-conjugate input and output in a retarded response.
4. Equations (AH.15)–(AH.19) give the momentum and force calculation. Equation (AH.20) checks the complex contrast independently at one frequency. Equation (AH.21) bounds the number of exact reflection matches for the finite pencil and gives an example attaining the bound.
5. The numerical table in Section AH.6 distinguishes failed registrations, the metric prescription and assigned optical controls. The full source and interface equations have yet to supply a general registered return for the illuminated layer.

The 3.34 verification archive preserves the first 58 programs and the earlier equation map.

## Which signed difference would determine the coupling?

Start with Equation (AF.32) on page 283 and Appendix AG on page 285. All 720 earlier equations remain at their previous locations.

1. Equation (AG.1) reduces the normalized electric–magnetic difference to the change of the identity coefficient. Equation (AG.2) states the zeros from the specified held terms and the metric-vacuum domain law.
2. Proposition AG.1 reconstructs the signed difference using the intensity along a lossless layer and the transmitted power. The profile need not be linear.
3. Theorem AG.2 changes the invariant while keeping the reciprocal boundary map fixed. The complex derivative of reflection supplies a signed response. If the optical return depends only on those unchanged data, the derivative must vanish. This restriction goes beyond the general ECL.
4. Theorem AG.3 uses incident circular polarizations with a common orientation. On the positive linear profile, the stronger power gives the sign and magnitude and the weaker power checks consistency. The power contrast is cubic at small coupling. Noise can hide its sign.
5. The numerical table contains controlled comparisons only. The supplied source equations do not predict the pair of powers. The 3.33 verification archive preserves the first 57 programs and the earlier equation map.

## What determines the coupling?

Appendix AF begins on page 276. The first 687 equation numbers and page locations are unchanged.

1. Theorem AF.1 and Equations (AF.1)–(AF.5) recover a magnitude from the two signed central work matrices. A second tilt distinguishes the two possible directions when the magnetic launch is unknown. One physical orientation is needed for the sign.
2. Equations (AF.6)–(AF.17) differentiate the stationary solution, transported metric, fields, surface work, constraints and the secondary quantities of Appendix AE. The recursions apply to each order for which the stated regularity holds.
3. Equations (AF.18)–(AF.23) give a signed shear test, the optical requirements on the derivatives and a check for stable internal null modes.
4. Theorem AF.2 derives a zero weight load under a single free scalar boundary target. Corollary AF.3 classifies the compatible two-terminal responses in that class. Equation (AF.27) is an exact conditional zero.
5. Equations (AF.28)–(AF.29) reject both supported candidates under any common invertible change of terminal coordinates. The table is a numerical exclusion test.
6. Theorem AF.4 distinguishes source derivatives from the independent quadratic optical response after material relaxation. Equation (AF.32) gives one signed difference that would identify the coefficient within the calibrated affine class. The six-channel test of Theorem 8.5 still checks the operator itself.

The 3.32 archive preserves the first 56 programs and the earlier equation map.

## Which reaction supports the driven source?

Read Equation (AD.4) on page 263 and Appendix AE beginning on page 269. The first 658 equation numbers and page locations remain unchanged.

1. Equation (AE.1) realizes the shear as a motion inside the fixed conformal collar. Equation (AE.4) gives the work of the transported scalars and the surface. A material variation and an ambient variation have different terms.
2. Theorem AE.1 expresses the reaction through two constrained equilibrium solves. Theorem AE.2 tests positivity of the resulting terminal work. Equation (AE.17) gives the independent optical requirement at the central preparation.
3. Theorem AE.3 tests strict stability if an overall change of scale is admitted. It imposes no dilation test on a specimen with size fixed by a constraint. Equation (AE.23) gives a separate test of a fixed family of tilted boxes.
4. Equation (AE.25) applies to free potential data on the complete oriented boundary. The two optical controls instead require independent boundary reactions.
5. Equation (AE.27) calculates the force of the support in the two constrained phase examples. Releasing it gives the negative opposite stiffness in (AE.29). All numerical work is dimensionless.

The 3.31 archive preserves the first 55 programs and the earlier equation map.

## Can the source determine the mixed compliance derivative?

Read Equation (AC.12) on page 256 and Appendix AD beginning on page 262. The 637 earlier equation numbers and page locations are unchanged.

1. Theorem AD.1 derives a normal stress response. Equation (AD.4) gives the corresponding mechanical reaction. Equation (AD.7) isolates the moving boundary contribution for a fixed conformal ambient metric.
2. Theorem AD.2 uses the phase and scalar potential equations with free interior variations, constant loading and the specified linear coupling. A compatible stationary family has zero weight load. A stationary solution need not exist for arbitrarily prescribed data.
3. Theorem AD.3 tests a missing load at one preparation. Equation (AD.13) also bounds the coupling using both compliances at the reference state under the stated positivity hypotheses.
4. Sections AD.5 and AD.6 retain the full interior field response while restricting the phase and shear variations. Even a positive mixed derivative can conflict with the magnetic and electric work on that same specimen. The examples are mathematical tests with no fitted value of the cosmic rotation.

The 3.30 archive preserves the first 54 programs and the earlier equation map.

## Can a source magnetic curvature determine the optical coefficient?

Start at Equation (AB.17) on page 251 and Appendix AC on page 254. The 613 earlier equation numbers and page locations are unchanged.

1. Equations (AC.1)–(AC.4) distinguish fixed displacement from fixed voltage. The normalized second derivative must lie in [0, 2/3) in the specified affine optical class.
2. Equation (AC.5) differentiates the complete stationary Hessian. Equations (AC.7)–(AC.12) specialize it to reciprocal loads with material boundary traces. A common conversion of source work to fixed-displacement energy and a fixed carrier flux convention are additional physical assumptions.
3. Proposition AC.2 solves the internal potential response of a specimen admitting a longitudinal strain. It gives a nonzero curvature outside the optical range. Section AC.5 gives an independent bound for the limit of the finite-dimensional strain calculations. Neither number estimates the coupling.
4. Theorem AC.3 checks the full pair of work matrices under a common change of controls. The sign depends on an independent orientation. Section AC.7 identifies what the remaining material calculation must supply.

The 3.29 archive preserves the first 53 programs and the earlier equation map.

## What does the lapse variation determine?

Read Equations (AA.16) and (AA.17) on page 245 and Appendix AB on pages 247–253. The 592 earlier equation numbers and page locations are unchanged.

1. Equation (AB.4) gives the exact centered difference at fixed profiles. Equation (AB.8) separates the response of the probes from changes in the material and the assignment of coordinates.
2. Equations (AB.9)–(AB.11) evaluate the held source, solve a free uniform shear and give the derivative for coupled material modes. Source controls still need independent identification with voltage and magnetic flux.
3. Theorem AB.1 uses three lapse settings in one electrode orientation. A clamped coefficient constant in space and a change of rank at most one at each setting force zero slope within the affine class. These are additional hypotheses on a candidate reduction.
4. Equation (AB.17) determines a magnitude from magnetic curvature. Equation (AB.18) gives opposite signs for the longitudinal and transverse moments when the coupling is nonzero. The bounds in Section AB.5 follow from admissible continuum test fields. They are conditional on the trial coupling.

The 3.28 archive preserves the first 52 programs and the earlier equation map.

## What can generate the voltage and magnetic response?

Read Equation (Z.6) on page 234 and Appendix AA on pages 240–246. All 574 earlier equation numbers and page locations are unchanged.

1. Proposition AA.1 evaluates the signed reciprocal derivative on the two finite dual preparations. The scalar and shear cross terms cancel even with coupled constraints. The physical assignment of the two controls remains a separate requirement.
2. Theorem AA.3 compares longitudinal and transverse electrode pairs. A common direction of ordering of the clamped and relaxed responses forces equality of their mixed entries. This precludes generation of the coupling by that route from a metric-only clamped response. A direct term may survive unchanged.
3. Equation (AA.14) quantifies how strongly a common ordering must fail to create a given slope in the specified constant-admittance class. The finite-space examples check the algebra and do not establish a continuum limit.
4. The unweighted mixed stored energy in Equation (AA.15) vanishes. The first spatial moment in Equation (AA.16) recovers the signed slope under the affine law and common calibration. Equation (AA.18) tests affinity separately from the common intercept assumption.

The 3.27 verification archive preserves the first 51 programs and the earlier map. Earlier ZIP files retain the maps current when they were made.

## From the boundary flux to the optical coefficient

Read Equation (Y.16) together with Appendix Z on pages 233–239. All 554 earlier equation numbers and page locations are preserved.

1. Equations (Z.1)–(Z.4) distinguish the signed source flux from the part of the optical displacement that reverses with the applied magnetic field. Rescaling a dual source also changes the voltage.
2. Equations (Z.5)–(Z.8) derive the required mixed voltage and magnetic derivative of the stationary action. Evaluating it in an assumed trial law returns the input coefficient.
3. Proposition Z.1 gives the finite-order local transfer restriction. Its comparison of the two preparations needs the specified harmonic interpolation. Equations (Z.12)–(Z.13) provide two tests with matched geometric boundary data.
4. Theorem Z.2 and Equation (Z.19) give a conditional zero and a quantitative bound using the interior magnetic field. Matching the prescribed normal flux alone is insufficient. The numerical rows check the equations at trial values and do not estimate a physical coefficient.

The 3.26 ZIP preserves the first 50 programs. The 3.23 and 3.25 ZIP files preserve their original maps. The 3.24 public release is unchanged.

## How to test the direct probe term

Read Equation (37) on page 22 and Appendix Y on pages 227–232 together. The original 537 equation numbers and page locations are unchanged. The new 17 equations concern the same paper and use the same reference list.

1. Proposition Y.1 counts the allowed mixed densities. The full transverse family and fixed admittance retain one signed term on general preparations and on the two self-duality branches. An allowed term can have a zero coefficient.
2. Equations (Y.5)–(Y.8) construct six compact exact fields. The signed sum removes every trace-free part of the action Hessian. The 36 paired derivatives separate an interior coupling from a pure boundary convention. Their physical use requires independent control of the fields and knowledge of the action or the driven currents.
3. Theorem Y.3 shows when a grounded specimen has a magnetic work that is strictly increasing in the squared coupling. The value from the bare reciprocal field alone cannot replace the registered electromagnetic work.
4. In the prescribed two-profile test, Equation (Y.16) uses right-face displacement fluxes for opposite normal source preparations. A separate voltage calibration removes the common admittance. Equation (Y.17) compares this answer with the work on a varying homogeneous branch. The numerical rows are sign checks. None uses the observed sky angle to choose the coefficient.

The 3.25 ZIP supplies all 49 programs. The PDF retains the historical 3.23 ZIP alongside it for the earlier page map. The separate 3.24 release is unchanged.

## What changes in version 3.24

Section 5 compares the conditional profile against each radio substitution. Section 9 gives Corollary 9.2B and Section 12 states the absolute radio test. The discussion now summarizes the material and optical experiments in one table. The extended discussion and Appendices R–X follow Appendix Q in this same manuscript. Proposition X.3A separates the exterior preparation from interior duality. The numerical slopes in X.6 and X.7 remain specific to their chosen field spaces.

## What changes in version 3.23

Appendix X extends the single-coordinate calculation in (W.27). Core19 [8] governs the interpretation. Geometry manuscripts [12] and [13] fix the representative regular work and its declared boundary terms. Source [54] is the earlier integrated foam formulation in Core20. X.1 compares its proposed phase–potential term with the later primitive.

| Location | Result | Scope |
| --- | --- | --- |
| X.1 | One stationary factorization supplies six probe lifts and the preparation tangent. | The contraction requires a specified physical probe Hessian. |
| X.2 | At a common reference each distinct nonzero strength eigenvalue must have zero signed residue for a constant slope. | A strength-null direction can retain a constant. Changes in background require the full drift equation. |
| X.3 | Releasing sixteen interior functions of the same phase yields a unique fixed-shape phase equilibrium throughout the tested range. | The ratio in fixed units is 0.91610813 and the reference admittance drifts. |
| X.4 | Two independently translating current sheets can give positive, zero or negative source derivatives at identical central averages. | The three incident preparations differ and the measured curl channels mix. |
| X.5–X.6 | The central phase and three material strains give a nonconstant slope for every fixed finite nonnegative face cost in three field spaces. | The sign already differs between levels zero and two at unit strength for every common face cost. No continuum value follows. |
| X.7 | Re-equilibrating all seventeen phase coordinates and the three strains together gives a common-unit ratio of 0.15186019. | The original radial probe space and no separate face energy are used. |
| X.8 | Five judiciously spaced strengths remove the four-mode material response in a common-reference problem with invertible strength stiffness. | Even exact cancellation leaves the physical interpretation of a residual to be established. |

Version 3.23 preserves all 507 prior equation numbers, adds 30 numbered equations in Appendix X and adds reference [54]. No angle is used to normalize an optical coefficient.

## What changes in version 3.22

Appendix W derives the independent fields in (V.27) and tests the number in (V.19). The governing source is Core19 [8]. The reciprocal and carrier calculations use [12] and [13] in Core20. The optical extension is tested under the sign assignment of [9] and the qualifications in [33] and [48].

| Location | Result | Scope |
| --- | --- | --- |
| W.1 | A common change of endpoint variables preserves the relative trace of the two transfers. This trace exceeds two in the positive reciprocal slab. | Both signs are needed. A distinct optical propagation after initial registration remains possible. |
| W.2 | Magnetic traces and their derivatives recover both rows. Motion of the sampling immersion cancels in (V.27). | The reference modes have equal pointwise norms. An unknown mixing of electric and magnetic rows can imitate a signed response. |
| W.3 | Two independent initial columns per sign give all four terminal field variations and their excitation responses. | The propagation law and reference normalization are explicit. The symmetric numerical test has zero first variation of speed and admittance. |
| W.4 | One magnetic control with two release phases and two readings supplies the full field matrices. | Calibrated free intervals must be available. A reflected preparation gives a shorter test away from resonance. |
| W.5 | Every nonzero combination of the six coarse optical columns has an interior residual. Two enrichments change the inferred sign. | The test resolves the quadratic weight inside each simplex and retains the prescribed nodal phase space. |
| W.6 | A finite residual bound gives a sign test. The two-sided continuum optical form has zero infimum of the unit residual in the curvature norm. | Boundary convergence for selected loads is a separate problem. |
| W.7 | Exact stationary elimination, independent quadrature and differentiated finite propagation check the five sign and magnitude comparisons. The two-strength test excludes a universal nonzero slope in the specified single-phase family. | The transverse finite observations do not identify a universal cosmological coupling. |

Version 3.22 preserves all 480 prior equation numbers and adds 27 numbered equations in Appendix W. The ECL remains unexhausted.

## What changes in version 3.21

Appendix V computes the numerator of (U.25) with two independently controlled end traces. Core19 governs the single ECL. The comparison uses the precise source and boundary laws of [12] and [13] in Core20, the clock sign of [9] with the qualification of [48], and the electromagnetic distinction in [33]. No registration is selected using an observed rotation.

| Location | Result | Scope |
| --- | --- | --- |
| V.1 | The stationary derivative contains direct work and both end loadings of a common internal Hessian. | All total derivatives use one preparation and a regular gauge-fixed solution. |
| V.2 | A movable sheet can link two end traces. For one translation with fixed current projections, a matched diagonal response has zero signed derivative. | An interior sheet is a two-sided extension of the closed-current candidate. |
| V.3 | The source and optical propagation kernels differ even when the local registration is fixed. | No constant gain transfers their contrast on an open band of the stated local model. |
| V.4 | Lateral control can realize a first-order ramp. | A periodic slab about the same uniform state has a conserved spatial mean and cannot use the same intervention. |
| V.5 | The 16-cell field solve produces a nonzero signed response without inserting an axial coefficient. | Requires stationary optical edge variables, local cell action and the stated 192 orientations. |
| V.6 | A constrained optical field yields zero. A tilted finite solve has a visible pole. | The finite average cannot be replaced by a smooth average of all differentiated responses. |
| V.7 | Two initial conditions per sign recover the signed derivative from the endpoint field matrices. | The comparison requires common gain and orientation controls. It also works at Dirichlet resonance. |
| V.8 | The sign, magnitude and distinction from a cosmological constant coupling are tabulated. | Fixed-strength and shear-stationary variations follow different directions. |

Version 3.21 preserves all 453 prior equation numbers and adds 27 numbered equations in Appendix V.

## What changes in version 3.20

Equation (T.24) specifies the mixed derivative in optical flux units. Appendix U keeps the preparation fixed during each probe, then varies the preparation at fixed positive strength. Core19 governs the single ECL. The geometric input is the reciprocal and fixed-current surface law of [12] and [13] in Core20. The optical energy and action are read in the conventions of [33] and Appendix G.

| Location | Result | Condition to check |
| --- | --- | --- |
| U.1 | The prescribed current has zero second derivative in the potential. | The embedding and material current are fixed during the two probes. |
| U.2 and U.3 | The transferred mixed slope is a difference of lifted third derivatives at a matched mark. A pure exchange producing an isotropic slope requires at least three constraints in the stated convex class. | Use the conserved conjugate of the same reduced source work. |
| U.4 | The shape potential gives a signed jump of the ratio n/a. | The source layers share a trace and a prescribed current jump. Applying the effective cell work locally is an additional hypothesis. |
| U.5 | A stationary optical plane has an indefinite signed block when nonzero. | The same invertible map acts on both trace triples. |
| U.6 | For reflected preparations, matching spatial shape work gives the same signed term as matching the first magnetic derivative. | Matching both normal flux derivatives fails. Matching the full energies gives zero instead. |
| U.7 | A difference of two optical boundary responses cancels separate contact terms. | Independent end control, matched even blocks, no intervening unknown sheet and unique Dirichlet solutions are needed. |
| U.8 | The normalized optical diagnostic distinguishes 0, +1 and −1 without a fitted amplitude. | The derivative of the specimen must be nonzero. The optical numerator is still required. |

Version 3.20 preserves all 428 prior equation numbers and adds 25 numbered equations in Appendix U.

## What changes in version 3.19

Equations (S.20) and (S.21) are evaluated on matched variations. Section 13.17 summarizes the conclusions. Each derivative is taken at fixed physical input, including the variation of the field basis when reconstructing the operator.

| Location | Result | Boundary of the inference |
| --- | --- | --- |
| T.1 | All six source fields and excitations and their signed derivatives are calculated in each of the 16 simplices. | The mean excitation has interface jumps. The individual work matrix fails optical closure for every central phase and every normal. |
| T.2 | A pointwise linear field map from a positive reciprocal system cannot carry both source-free optical equations under the stated derivative tests. | A zero map gives no coupling. Independent initial-data transfer and nonlocal mappings are separate cases. |
| T.3 | Two endpoint readings recover the signed tangent and separate a weighted admittance variation. | The test uses the same reference field calibration for the two curl signs. |
| T.4 | The change of the signed coefficient is reconstructed as a sum of two signed integrals. | This needs two independent field preparations at each curl sign and one common homogeneous isotropic law. |
| T.5 | Spatial variations fix a local transfer of the two conserved fluxes after calibration. | Spatially homogeneous comparisons alone cannot impose this test. |
| T.6 | The equal-work transfer gives zero signed optical slope. The mixed optical work gives an independent test. | Flux conservation alone does not select the probe work. |
| T.7 | Physical interpretation and remaining input. | Neither test assigns the universal coupling from the static action alone. |

## What changes in version 3.18

Equation (R.22) is now evaluated on the stationary phase, including the response of the reciprocal fields. Section 13.16 summarizes the findings. The new calculation separates material preparation, fixed-state optical probing and propagation.

| Location | Result | Domain |
| --- | --- | --- |
| S.1 | Two projected solves give every signed log derivative. At reflection symmetry the held slope is a negative squared norm. | Stable equilibrium with fixed constraints and material dependence only through the weights. |
| S.2 | Increasing the signed invariant at constant stationary work cannot increase the held angle. | Both inputs must follow the energy level. The ordinary fixed-strength derivative differs away from symmetry. |
| S.3 | Contrast alone bounds the held response in units of a calculated differential compliance. | Regular mesh and proper averages. |
| S.4 | Common midpoints imply a zero signed trace at any contrast. | Exact simplex means of one continuous positive scalar law. |
| S.5 | The first possible signed term has degree ten in nodal phase perturbations. | Regular mesh, piecewise affine phase and smooth scalar law. |
| S.6 | The sixteen signed responses, their cancellation and the sharp all-load rotation ceiling are calculated. | The central phase, boundary preparation and held registration of Section Q.3. |
| S.7 | Six closed fields and excitations give an explicit nonuniqueness test and a matrix condition for optical registration. | Calibration on one reference leaf alone permits distinct continuations. |

## What changes in version 3.17

Equation (Q.30) is now evaluated on varying spatial patterns and tested against discrete six-column solves. The new results concern specific reductions of the single, unexhausted ECL. No coupling is fitted to the empirical angle.

| Location | Result | Boundary of the inference |
| --- | --- | --- |
| R.1 | The shear tangent has three local directions at fixed metric. | Additional stress reactions or independent optical increments can change the rank. |
| R.2 | Directly lifted modes give opposite signed derivatives for opposite curl. | The statement concerns common optical coefficients and controlled currents. |
| R.3 | Finite local derivatives of the single duality sector cannot generate the full source-free optical field on the stated family. | The mode set and both closure equations are required. |
| R.4 | Starting from the same reference patterns, field values recover full rank nearby. The first three magnetic derivatives test the signed derivative and admittance. | Transverse calibration and independent electromagnetic continuation are required. |
| R.5 | Metric vacuum gives determinant −8 at the marked point, ξ = 0 and zero residual. | The unit-slope completion is a counterexample to determination by initial data alone. |
| R.6 | None of the binary patterns with a nonzero signed level passes the direct optical test before averaging. | A zero trace alone is insufficient to establish closure. |
| R.7 | The averaged derivative is calculated from the work fractions of six solves. | A weight change per unit signed field and the physical optical transfer remain necessary. |
| R.8 | The complete joint comparison requires both an admittance derivative and a signed derivative. | A transport coefficient on one path need not be a common affine coupling. |

## What changes in version 3.16

The likelihood result and all 361 numbered equation identifiers are preserved. The measured angle is not an absolute prediction. The ECL remains unexhausted.

1. Theorem 9.2A imposes stationarity against spatial shear and isotropy of every remaining contribution in aggregate. Isotropy of a coordinate ansatz alone cannot supply the metric equation. The nonzero branch forces a constant reciprocal weight, nonzero flux pairing and vanishing reciprocal stress. On a varying interval the regular local cell of (G.7) then has zero phase-mediated signed response. That conditional result does not set a universal ξ.
2. Section 12.3 separates the clock condition from a common optical coefficient. The two varying-profile exclusions (G.5 and I.4) are specific to the stated mechanisms. The prescribed-background sensitivity test with M = 2 remains for comparison. The stationary case uses M = 1.
3. The source inversions in K–N now give the normalized susceptibility of the relevant specimen or axis. The phase-only estimate in (M.20) is a lower bound. The historical output field conditional_xi2_scaled gives the conversion −k/2, which requires separate angular and optical hypotheses. The averaged scalar prescription gives −k/6, and a single relaxing scalar cell fails the required closure. A common physical registration has to be selected independently.
4. To test the angular law, follow the fixed-field protocol after (L.20). Measure both stiffnesses on the same tangential plateau. The ratio slope and cubic work contrast check the same angular coefficient. A second check uses the absolute parallel response. The nineteenth program verifies the stress algebra, the two signs and the full quartic comparison. Compare results/plateau_stiffness.csv with (M.18) and the text of Appendix L.
5. Appendix I.6 separately varies the angular energy under shear. For its nonzero flux on a varying scale this extra condition forces k = 0. Appendix Q.4 separately varies the paired energy and shows why the longitudinal derivative on a duality ray cannot be substituted for the transverse derivative at fixed strength. The latter weak limit vanishes if the ray reaches the same regular reflection-symmetric unloaded state under the stated stability assumptions.

## Computing the coupling

Read Theorem 8.5 first. It reconstructs the six-dimensional optical operator when both matched field and excitation columns are independently registered. The following results identify other sufficient data and test the direct geometric identification.

| Location | What fixes the response | Limitation |
| --- | --- | --- |
| Section 8.9, Theorem 8.7 | Six electromagnetic fields and their position derivatives determine the gradient of the signed response in the stated Maxwell class. | The fields must solve the current-free equations on the same fixed background. A nonzero gradient of the source invariant is needed for the local slope. |
| Section 9.9, Theorem 9.3 | Follow the same homogeneous fields across two slices. Divide the trace of the magnetic-to-electric transfer block by three times the change of the source invariant. | A compatible direct lift gives zero for a varying profile. Incompatible diagonal blocks reject that lift. |
| Section 9.9, Corollary 9.4 | Nonzero signed transfer differs from any simplicity-preserving map by rank at least three. | Rank counts independent directions, not physical constants. |
| Appendix F.1 | Six exact source controls test local finite-order magnetic maps on a spatially homogeneous chart. | The test assumes the stated spectral range, mode resolution, and source-free optical equations. |
| Appendix F.2 | A differentiable excitation of the very same six variables satisfies a field-space integrability identity. | It leaves distinct probe graphs at different background configurations free. |
| Appendix F.3 | Six directional second derivatives of a coupled source force recover the slope under a specified variational completion. | The fixed-sector source functional lacks these derivatives. |
| Appendix G.1, Theorem G.1 | The force is a contraction of one third derivative on seven first-order variations. | The action must include the independently normalized optical response. |
| Appendix G.2, Corollary G.2 | Metric feedback has zero signed contrast. An independent energy Hessian at fixed displacement determines the normalized optical term. | The energy expressed at fixed electric and magnetic fields loses that term. |
| Appendix G.3, Proposition G.3 | A phase change can create a mixed Hessian block. | A single relaxing cell fails the full metric closure test in the proposed registration. |
| Appendix G.4, Corollary G.4 and Theorem G.5 | A conditional weak slope is given by a source susceptibility. | The constant-admittance homogeneous solution excludes a nonzero affine slope under the stated local assumptions. |
| Appendix G.5, Proposition G.6 | An independently measured mixed curvature determines the coefficient in the test interaction. | The crossed-wave solution with prescribed load verifies the response per unit coupling. |
| Appendix G.6 | The two fixed meshes give exact nonzero responses to the prescribed bulk load. | A constant wedge square gives zero bulk forcing with fixed boundary potential. |
| Appendix H.1, Theorem H.1 | A double trace of the joint fourth derivative isolates the signed coefficient. | Scalar and metric exchange alone have zero signed contraction in the specified class. |
| Appendix H.2, Proposition H.2 | The quadratic incident profile cancels arbitrary mixed scalar weight changes. | A general anisotropic source metric response can still imitate the current. |
| Appendix H.3, Proposition H.3 | Six real Maxwell fields per coordinate weight recover the signed projection. Three gradients determine the full wedge gradient. | The optical perturbation must be local, and the source Hessian must be known independently. |
| Appendix H.4, Theorem H.4 | The single canonical energy needs a particular square-root dependence with an angular term. | A change of physical registration and the pure-axis susceptibility are additional inputs. |
| Appendix H.5 | A simultaneous dual comparison removes the cone contribution for the crossed waves in this example. | The factor of two is specific to this response. |
| Appendix I.1–I.2 | The stress commutator and the exact deficit in (A.4) give the squared traction. | Identifying an invariant leaves its energy coefficient open. |
| Appendix I.3, Theorem I.1 | A contrast of four cubic work coefficients has opposite signs under the stable geometric model and the angular energy for positive susceptibility. | Use the same calibration, fixed boundary prescription and axis response. |
| Appendix I.4–I.5 | Equations (I.10)–(I.14) give a local classification, two conditional realizations and three consistent estimates required for the weak slope. | The constrained internal variation or the field-dependent metric requires additional constitutive structure. |
| Appendix I.6, Corollary I.4 | Solving the modified flux law gives (I.16). | A varying branch with nonzero signed flux product fails exact affine transfer. |
| Section 13.7 and Appendix J.1–J.2 | Equation (J.3) constrains the functional form of the strain. The curvature in (J.6) independently measures its slope. | Every pitch in the example has zero mean curvature. |
| Appendix J.3–J.4 | The proper-normal excitation and a zero carrier current fix the derivative in (J.9). The local bulk equation admits other pitches. | Check pointwise transfer of the axis weight, the cubic field correction and the current convention. |
| Appendix J.5 | Equations (J.18)–(J.21) recover the same derivative within the canonical energy class. | The operational reference metric is fixed, and the field must account for the entire tangential generator. |
| Appendix J.6–J.7 | The two directional speeds and the slope of the squared curvature give checks of (J.24). | A common induced and optical spatial metric forces zero slope in this registration. A weak slope alone cannot predict rotation across a varying profile. |
| Section 13.8 and Appendix K.1–K.2 | Equations (K.1)–(K.11) reduce the full regular action and recover its curvature and third derivative on the specified branch. | A response of the specimen must be shown to represent the magnetic axis. |
| Appendix K.3 | Both analytic weight laws preserve the quartic well and satisfy (J.25) identically. | Their normalized susceptibilities differ by a factor of four. |
| Appendix K.4 | Equation (K.16) constrains the gradient response in a radial collar. | Equation (K.18) shows what changes when normal variation is allowed. |
| Appendix K.5–K.6 | The frozen weight, two-dimensional diagnostic and twelve constrained mesh calculations distinguish three different notions of curvature. | No active phase derivative is calibrated by these controls. |
| Section 13.9 and Appendix L.1–L.2 | Joint stationary residuals recover the weight and its derivative wherever the data have sufficient rank. A planar first integral supplies another inverse. | A constant input value gives no phase derivative. |
| Appendix L.3–L.4 | Equations (L.10), (L.13) and (L.17) use paired stationary profiles and decay rates. | Calibrate a common squared amplitude. Test the optical transfer independently with (L.20). |
| Appendix L.5 | The exact quadratic example and the two finite slabs test the response without a polarization measurement. | The interior solutions and their work can differ despite identical prescribed traces. |
| Appendix L.6–L.7 | All six uniform probes leave five cell-weight moments undetermined on the two meshes. The regular sharp-interface limit has zero bulk slope. | Probe rank differs from the six-dimensional optical field rank. The limit assumes bounded derivatives and fixed physical scales. |
| Appendix M.1–M.2 | The phase and potential equations give the squared rates in (M.3). | The earlier linear coupling fails the homogeneous stability test if both fields vary freely. A numerical regulator cannot set a physical length. |
| Appendix M.3–M.4 | The paired spectra determine the susceptibility. The two end conditions recover all rates. With a phase-only weight the integrated response gives the product through (M.12). | Material boundary work must be known. A constraint on total phase changes the problem. |
| Appendix M.5 | Table 8 compares two exact controls with the same unloaded rates and different loaded derivatives. | The numbers are synthetic checks in the units of Appendix L. |
| Appendix M.6–M.7 | With conjugate force calibration, a single orientation gives (M.19) or the sharp phase bound (M.20). | A physical numerical coupling additionally requires the registered source response and transfer to optics. The ECL remains unexhausted. |
| Appendix N.1–N.2 | Equations (N.2), (N.6) and (N.7) determine the constrained derivative, missing work and dual-field separation. | Field-dependent constraints have extra terms in (N.5). |
| Appendix N.3 | Equation (N.9) shows why end forcing and body forcing differ with a pinned far end. | Use conjugate loads on the same admissible space. |
| Appendix N.4–N.5 | Table 9 and (N.15) give exact numerical work ratios from two embedding tests. | The conditional surface law fixes a specimen response. Its two nonzero work contrasts have the wrong sign for the optical identification. |
| Appendix N.6–N.7 | Equation (N.18) is the conditional zero for normal motion. Equation (N.19) is a separate work test for stable mixed variations. | The full ECL remains unexhausted. |
| Appendix O.1 | The signed helicity derivative (O.2) and the moving flux condition (O.3) follow from the pullback. | Fixed material and ambient traces give different experiments. |
| Appendix O.2 | The current and trace potentials agree through fourth order after the applied work is removed. Table 10 checks (O.8). | Matching refers to the same field at the reference geometry. |
| Appendix O.3–O.4 | Equations (O.10) and (O.11) include the reaction work. The angular test (O.13) is necessary and sufficient in the stated scalar and signed cell. | Initial reactions, metric loads and nonlocal constraints require separate treatment. |
| Appendix O.5 | An independent mixed derivative gives the signed tilt in (O.15). | Equation (O.16) requires transfer of this slope and independent optical matching. |
| Appendix O.6 | The bordered solve (O.18) gives the signed optical trace (O.19) and six-direction extraction (O.20). | The zero applies to the source-only constraint with an independent metric probe and a regular branch. The full ECL remains unexhausted. |
| Appendix O.7–O.8 | Equations (O.21) and (O.22) relate the same mechanical reaction to the signed optical variation. | The two controls in (O.23) have identical source work and opposite optical slopes. Neither is an input from the physical geometry. |
| Appendix P.1–P.2 | Equations (P.3) through (P.8) give the material and optical derivatives in the geometry and the one-plane projection. | The independent metric-vacuum test yields zero. A term joining two planes may have nonzero trace. |
| Appendix P.3 | Equation (P.10) is independent of the extension away from the constraint surface. Equation (P.11) gives its metric specialization. | Separate field reversal and a regular stationary branch are essential. The full angular test is (P.12). |
| Appendix P.4 | The two roots in (P.18) have the same c, h and stationary source work but opposite signed slopes. | The source displacements differ and neither control is selected by the papers. |
| Appendix P.5 | A rational regular-mesh calculation and an independent periodic continuum example show how scalar material contrast can generate signed response. | The order bound in Theorem P.3 assumes fixed periods, a flat periodic cell and the stated contrast range. |
| Appendix P.6 | Orientation averaging isolates the signed material derivative. | Equation (P.29) concerns a controlled differential contrast and a conditional optical registration. |
| Appendix Q.1 | (Q.3) gives the differential contrast derivative. Stationary work gives the held optical slope in (Q.4) and (Q.6). | The signed load must lie in the admissible material space. Moving constraints require (Q.5). |
| Appendix Q.2 | (Q.8) tests the intensity dependence without the unloaded stiffness. | A fixed common contrast and field-independent material potential are needed. |
| Appendix Q.3 | A nodal scalar weight gives zero signed trace on both meshes. A separate nonlinear phase control gives the nonzero derivative in (Q.15). | Prescribed boundary values and a shared central phase define this experiment. |
| Appendix Q.4 | The same conserved six columns give (Q.17). Relaxing the material inside the optical increment changes the propagation speeds in (Q.21). | These experiments require distinct physical identifications. |
| Appendix Q.5–Q.6 | The held registration gives a 0.128755 degree ceiling on the original mask and a 0.299855 degree ceiling over all binary masks. | The ceilings apply to specified regular mesh tests with two freely set endpoints. They do not establish an equilibrium path. |
| Appendix Q.7 | (Q.30) compares six independent optical fields with stationary source work. | A full current and admittance check is required before interpreting any slope. |

The eighteenth program checks the material solve in two gauges. It constructs all 222 binary classes, performs exact integer solves and evaluates the separate contrast and optical diagnostics.

The seventeenth program checks the constrained trace formula, sign controls, cell derivative and the order-five continuum calculation. Input profiles are prescribed tests.

The sixteenth program checks the moving constraint, boundary ensembles, optical sign, angular ranks and graph solutions. The new rows in the two CSVs are synthetic controls.

The fifteenth program tests the constrained inverse, five pinned slabs, the round boundary, all nine affine deformations of the regular mesh and the directional ranks. It independently solves the nonlinear shape equations at 40 combinations of load and orientation.

The fourteenth program tests both spectra, 54 paired slab inversions and the single-orientation reconstruction. Run it without optimization so that all assertions are active.

The thirteenth program tests the weight inverse, profile response and two-field stiffness matrices, then solves the finite slabs and assembles the discrete edge equations.

The twelfth program tests the source reduction. It checks the archived constants of [53], the two positive analytic laws, field redistribution, radial response and all twelve boundary restrictions on the meshes.

Equation (J.25) gives a necessary shape of the relaxed source energy along the measured weight axis. A quadratic constrained energy fails the fifth-order current test (J.26) at nonzero slope. The eleventh program checks this test, the embeddings, both strain tests, the bulk equation through cubic order and the mode speeds. The synthetic controls distinguish agreement at the origin from agreement on a finite interval.

The tenth program tests Appendix I on the two meshes and verifies the analytic identities. The clock paper [48] supplies the scope of the ECL reduction in Section 6.1. A numerical coupling requires independent source and optical information.

The ninth program verifies these results with exact algebra. The external comparison in reference [47] gives the related Hamiltonian electromagnetic class. The full references index includes a DOI and an arXiv link.

The eighth program checks the identities in Appendix G. The numerical sign of a synthetic response is tied to the displayed orientations and Legendre convention. No rotation fit is used.

The seventh verification program uses the fixture normalization and exact algebra. Compare the two rows in `supplement/results/six_variation_controls.csv`. The source profile, the initial field and excitation columns, and all tangential field restrictions agree. The later electric responses differ. The slopes were specified as distinct constitutive examples.

## One question for the two observations

The same geometric profile must give consistent angle differences across redshift bins and CMB emission epochs. Section 12.3 gives the joint residual. A constant offset cancels within each comparison. The test requires independent control of differential errors, a common signed amplitude and a specified profile. It cannot measure the coupling by itself.

| Location | Result | How to check it |
| --- | --- | --- |
| Section 6.1 | The four axioms and the single ECL specify what a domain calculation must supply. | See [8], Sections 2–3, and [43], Corollary 5.5. |
| Section 9.7 | The reciprocal stress has zero trace. A scalar potential in the comparison model has a separate gravitational role. | Hold the fields fixed in the metric variation of the electromagnetic interaction. |
| Section 10.5, Proposition 10.3 | For independent fields the optimal weight of each raw product is its mean length divided by its transverse variance. | Expand the imaginary part in the mean frame and apply Cauchy–Schwarz. The minimum is for the linearized phase. |
| Section 11.4 | The symmetric two-field design already gives equal weights. In 312 synthetic fields the simulated standard deviations are 1.103° for equal weights, 0.739° for counts and 0.705° for known population moments. | Compare the paired trials and summary statistics in the two field-weight CSV files. The inverse-variance comparison uses the transverse variance alone and gives 0.743°. |
| Section 12.3 | Outside the shear-stationary branch, with aligned clock and optical scales, a factor-of-two envelope at each endpoint keeps the ideal reionization ratio below 1.56 × 10⁻⁸. | Evaluate the two opposite corners of the endpoint rectangle. These bounds concern emission planes. |
| Section 12.3 and Table 6 | For a constant reciprocal weight and the same scale assignment, a CMB difference of 0.28° implies only 2.08 × 10⁻¹² degrees between redshifts 1 and 0.5. | Use the ratio of differences of the dimensionless profile. A radio null alone supplies little information at present precision. |

The sixth program from version 3.3, `verify_weights_and_scale.py`, reproduces the weighting and transfer checks of that edition. The five earlier programs and their outputs are unchanged.

## Other results and qualifications

| Location | Result | How to check it |
| --- | --- | --- |
| Sections 9.8 and 12.3, immediately after equation (77) | The ratios require a nonzero product of the coupling and the signed flux pairing. In the homogeneous exact torus case all three tangential periods vanish. The rotation at each epoch is zero and the ratio is undefined. | Integrate the constant tangential curvature over the three coordinate two-tori. The discrete check uses a periodic potential and sums the three oriented fluxes. |
| Section 12.3 and Table 6 | The difference of recombination and reionization angles tests common late rotation. For a true recombination angle of 0.28°, the expected signal-to-noise ratio is 5.6 at 0.05° with signal and instrumental noise only. Foreground residuals give about 3.1 at 0.09°. The separate ℓ ≥ 6 case without residual foregrounds gives about 2.8 at 0.10°, depending on delensing. | Reference [45], Sections 3–4 and Figures 1–2. Divide the predicted difference by each forecast uncertainty separately. The ratio of measured angles still depends on calibration. |
| Appendix E, Corollary E.2 and equations (E.3)–(E.5) | A definite auxiliary block that generates the full identity shift in an isotropic reduction forces a related shift of the local optical cone. The exact endpoint bound for a true 0.28° is 0.4874981% to the precision shown. | Inspect the two-by-two determinant and completing-the-square identity. The program checks the principal wave equation, equality cases and an anisotropic counterexample. |
| Data and computational availability | All forty-seven verification scripts and their recorded results can be recovered from the verification ZIP embedded in the article. The AI disclosure covers drafting and computations with ChatGPT and independent checks and revision suggestions with Claude. | Extract the ZIP, enter the supplement directory and verify SHA256SUMS before running the programs. |

The last bound assumes a constant bare identity coefficient, constant reduced admittance, an independently specified reference metric and a rotation entirely generated by the stated elimination. The speed is local to an endpoint. No change of arrival time is inferred from the angle alone.

## Individual manuscripts included in the article PDF

Page numbers below refer to each source manuscript. Download the article and open its attachments panel to read these fourteen manuscripts.

| Reference | File and locations | Role |
| --- | --- | --- |
| [8] | 08_foundation.pdf, Sections 2–3, 6.1 and 8.2 | Axioms, spatial pullback and the separate gravitational scale. |
| [9] | 09_ecl.pdf, Sections 8.4 and 10.3 | Photon response program and Maxwell recovery. |
| [12] | 12_geometry.pdf, V10.16, Section 5, equations (16)–(19) | Static source energy and magnetostatic restriction. |
| [13] | 13_methods.pdf, V10.16, pp. 30–31, equations (77)–(83), and pp. 41–42, equations (119)–(121) | Positive surface-current variation, negative traction variation, potential and mesh data. Appendix C supplies the equilibrium calculation. |
| [31] | 31_forces.pdf, pp. 11, 19–20, 26, especially (34)–(37) | Registered derivative of a physical readout and the sensitivity norm. |
| [33] | 33_energy.pdf, Appendix A, equations (83)–(85) | Maxwell equations, sectoral excitation and the metric-vacuum law. |
| [41] | 41_clockphase.pdf, Proposition 14 and Sections 9.2 and 10.4 | Physical assignment of clock, phase and detector outputs. |
| [42] | 42_gauge.pdf, pp. 4–5 and 7–8, equation (13) | Selector transfer and the constant-coefficient restriction. |
| [43] | 43_ontic.pdf, pp. 12–13, Corollary 5.5 and Section 5.4 | Scope of an ECL reduction. Differentiability is a further assumption. |
| [44] | 44_stabilizer.pdf, p. 26, Section 14.4, equation (14.11) | Couplings and identification of the physically registered curvature. |
| [48] | 48_clock_sign.pdf, Sections 3.1 and 12.3, equation (1) | The unexhausted ECL, physical registration and transfer across preparations. |
| [49] | 49_feedback.pdf, Theorem 7.6 | The V10.16 scalar tensor relation and the limits of its transfer to a magnetic two-form. |
| [52] | 52_foam.pdf, Section 2, p. 2 | Explicit phase well in the finite-width calculation. |
| [54] | 54_integrated_foam.pdf, Section 4, p. 4 | Earlier phase–potential interaction and kinetic energy. X.1 checks their variation. |

The source program [53] accompanies the verification ZIP under supplement/source/. Its energy diagnostic and its update are distinguished in Appendix K.5.

## Preserved results

The baseline likelihood ratio of 1.563, the one-degree sensitivity value of 1.088 and both SPICE-RACS reductions are reproduced by the numerical supplement. The source boundary solutions, conformal counterexample, radio simulations and all 107 numbered equations of version 3 retain their numbers. The file equation_map.csv tracks each equation from version 2 onward by its LaTeX label. The 110 numbered equations of version 3.3 retain their numbers. Appendix F added four equations in version 3.4. Version 3.5 retains all 114 previous numbers and adds 21 equations in Appendix G. Version 3.6 preserves the 135 prior equation numbers and adds 18 equations in Appendix H. Version 3.7 retains all 153 earlier equation numbers and adds 17 equations in Appendix I. Version 3.8 retains all 170 earlier equation numbers and adds 26 equations in Appendix J. Version 3.9 retains all 196 earlier equation numbers and adds 20 equations in Appendix K. Version 3.10 retains all 216 earlier equation numbers and adds 24 equations in Appendix L. Version 3.11 retains all 240 earlier equation numbers and adds 20 equations in Appendix M. Version 3.12 preserves all 260 previous equation numbers and adds 19 equations in Appendix N. Version 3.13 preserves all 279 previous equation numbers and adds 23 equations in Appendix O. Version 3.14 preserves all 302 previous equation numbers and adds 29 equations in Appendix P. Version 3.15 preserves all 331 previous equation numbers and adds 30 equations in Appendix Q. Version 3.16 keeps all 361 equation numbers and adds Theorem 9.2A, a notation guide and unnumbered stiffness and shear tests. Version 3.17 preserves those 361 equation numbers and adds 22 numbered equations in Appendix R. Version 3.18 preserves all 383 prior numbers and adds 21 numbered equations in Appendix S. Version 3.19 preserves all 404 prior numbers and adds 24 numbered equations in Appendix T.
