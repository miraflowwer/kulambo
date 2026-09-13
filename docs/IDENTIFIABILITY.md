# Transmission Identifiability Diagnostic

## What this document is

This document explains one diagnostic check of the v1.0 episode
validation. It does not change the model. It does not pass the
validation gate.

## The problem

The model has two transmission numbers. `beta_mh` is the rate at which
an infectious mosquito infects people. `beta_hm` is the rate at which an
infectious person infects mosquitoes.

Reported cases are the only transmission data in this project. Reported
cases cannot separate these two numbers. Many pairs of values give the
same outbreak shape. One pair can be large and the other small, or both
can be medium, and the weekly case counts look the same.

This is a known result for vector-borne models. The model paper list
includes Kao and Eisenberg (2018) on this exact unidentifiability.

## What we did instead

We stopped fitting the two numbers separately. We fit one quantity, the
product

```
B = beta_mh * beta_hm
```

The product is what drives the size of the outbreak. One number is
easier to reason about than two numbers that trade off.

To get two numbers from one product we use a fixed ratio. The default
ratio is 1.0, which means the two coefficients are equal. This is a
convention, not a biological finding. We also test ratios of 0.1 and
10.0 to show that the conclusion does not depend on the choice.

We do not claim the two coefficients are identified on their own.

## Reporting fraction

The reporting fraction `rho` is the share of real infections that appear
as reported cases. We do not fit `rho` in this diagnostic. We fix it to
one of two values that the project already supports:

- `overall_reporting`, `rho` 0.05. This is close to the overall reporting
  fraction implied by published expansion factors (Undurraga EF 4.7,
  Edillo and Shepard EF 7.2).
- `hospital_biased`, `rho` 0.20. Reported cases concentrate on severe and
  hospital treated infections when many infections are mild or have no
  symptoms.

Both values are analysis choices. Neither is optimized here.

## The profile grid

For each episode and each `rho` value we run a grid of R0 values from
0.10 to 3.00 in steps of 0.05. That is 59 runs per profile. R0 below 1
means a small outbreak that fades. R0 above 1 means an outbreak that can
grow.

For each R0 we:

1. compute the product `B` from the engine R0 formula,
2. split `B` into `beta_mh` and `beta_hm` with the fixed ratio,
3. run the unchanged engine for 52 weeks,
4. score the first 40 weeks with Poisson deviance,
5. compare against a simple train-mean baseline scored the same way,
6. record peak size, peak week, smallest susceptible share, and mosquito
   infection states.

## Episodes

The model is a single outbreak model. It is not a full 2010 to 2025
immune history. Each episode starts with its own reset: `R_h` is zero and
the susceptible pool is nearly the whole population.

We pick complete calendar years, then keep four of them:

- the smallest total,
- the middle total,
- the largest total,
- the latest peak week.

Dengue seasonality in this climate is not one clean yearly wave, so
episodes have different shapes. Size alone does not describe the shape.

## What counts as a match

A grid point matches the episode scale when predicted total cases divided
by observed total cases lies between 0.5 and 2.0.

A grid point matches the episode timing when the predicted peak week is
within 4 weeks of the observed peak week.

A joint match needs both, at the same R0, with R0 above 1.

## What we found

No R0 above 1 gives a joint match in any episode or `rho` scenario. Some
supercritical points match the scale. Many supercritical points match the
timing. None matches both at the same transmission level.

The exact numbers are in
`reference/qc_transmission_identifiability.json`.

One more fact matters. The earlier fit script searched `beta_mh` and
`beta_hm` between 0.05 and 0.6. The largest product in that box is 0.36,
which gives R0 about 0.303. Any R0 above 1 needs a product near 3.91. So
every supercritical point in this profile uses coefficient values outside
the earlier box. The artifact reports those contacts instead of widening
the box.

## What the result means

The result separates three possible explanations:

1. Calibration or identifiability limit. The profile cannot place the
   transmission level at all.
2. Structural model and data incompatibility. Supercritical points can
   match scale or timing, but not both. The single episode structure and
   the fixed reporting fraction cannot reproduce the observed shape.
3. Evidence-compatible supercritical solution. At least one R0 above 1
   matches scale and timing together.

The current evidence supports explanation 2. The saved artifact records
that code and a short statement.

## What the result does not mean

This result does not prove the model is wrong in every setting. It shows
that this configuration cannot reproduce the observed episode shape. The
fixed rates, the vector starting state, the recruitment rate `Lambda_m`,
the one week reporting delay, and the single episode reset are all
assumptions. Any of them could be wrong.

The result also does not justify widening bounds just to get a better
score. It does not justify adding a climate multiplier to the fitted
transmission.

## Missing data

The repository holds weekly case counts, climate variables, and
population. It holds no serology, no entomology, and no vector-abundance
measurements. This diagnostic uses none of those, because they are not
present. Nothing is filled in or guessed.

## How to reproduce

```
python scripts/profile_qc_transmission.py
python -m pytest tests/test_v13_identifiability.py
```

The first command writes `reference/qc_transmission_identifiability.json`.
The second command checks the diagnostic math and reads the saved file.

## Gate status

The v1.0 episode validation gate stays FAIL. This diagnostic explains
part of why, and it does not replace the gate.
