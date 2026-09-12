# Model Specification

This document defines the approved scientific core for the v0.2 dengue transmission engine. Implementation must follow these equations and semantics unless this specification is explicitly revised.

## Scope

v0.2 is a deterministic, well-mixed human-mosquito transmission model for Quezon City. Humans follow SEIR dynamics and adult female mosquitoes follow SEI dynamics.

The v0.2 model is an effective single-serotype outbreak model. It is not a four-serotype immunity model and must not be interpreted as a complete continuous immune history for 2010-2025. Dengue has four serotypes; infection with one serotype provides long-term protection against that serotype and only transient protection against the others. Multi-year calibration therefore requires an explicitly approved treatment of reintroduction, susceptibility, or multi-serotype immunity before it is scientifically valid.

The model contains no climate forcing, reporting model, calibration procedure, barangay transmission, or intervention logic in v0.2.

## Time convention

The differential equations use continuous time measured in days. All biological rates are per day.

The source dataset uses fixed 52-block yearly indexing. `WN` is treated as a dataset weekly-block index, not as a strict ISO week key. Model outputs intended for comparison with the dataset are aggregated into consecutive 7-day blocks.

Do not convert daily rates into weekly rates by simple multiplication when a probability or survival term is required. Numerical integration operates on the daily-time continuous system; weekly values are derived from the integrated trajectories and flows.

## State variables

Human states are counts:

- `S_h`: susceptible humans
- `E_h`: infected humans not yet infectious to mosquitoes
- `I_h`: viremic/infectious humans, whether symptomatic or asymptomatic
- `R_h`: humans removed from the modeled transmission cycle by recovery and immunity to the modeled infection episode/serotype

Mosquito states are counts of adult female vectors:

- `S_m`: susceptible mosquitoes
- `E_m`: infected mosquitoes in the extrinsic incubation period
- `I_m`: infectious mosquitoes

The human population is

\[
N_h=S_h+E_h+I_h+R_h.
\]

The adult female mosquito population is

\[
N_m=S_m+E_m+I_m.
\]

`I_h` is a transmission state, not a clinical-case state. Dengue-infected people can infect mosquitoes before symptoms, during symptomatic illness, or without recognized symptoms. Reported dengue cases therefore must not be equated directly with `I_h`.

## Transmission

Use frequency-dependent host-vector contact with effective transmission coefficients:

\[
\lambda_h=\beta_{mh}\frac{I_m}{N_h}
\]

and

\[
\lambda_m=\beta_{hm}\frac{I_h}{N_h}.
\]

Here:

- `lambda_h` is the per-susceptible-human force of infection
- `lambda_m` is the per-susceptible-mosquito force of infection
- `beta_mh` is the effective mosquito-to-human transmission rate per infectious mosquito per day
- `beta_hm` is the effective human-to-mosquito transmission rate per susceptible mosquito per day

The effective coefficients may later be decomposed into biting rate and per-bite transmission probabilities when data and identifiability justify doing so. v0.2 does not require those primitive factors to be estimated separately.

## Human equations

The v0.2 human population is closed over a simulation episode: births, non-dengue deaths, migration, and dengue mortality are omitted.

\[
\frac{dS_h}{dt}=-\lambda_h S_h
\]

\[
\frac{dE_h}{dt}=\lambda_h S_h-\sigma_h E_h
\]

\[
\frac{dI_h}{dt}=\sigma_h E_h-\gamma_h I_h
\]

\[
\frac{dR_h}{dt}=\gamma_h I_h.
\]

`1/sigma_h` is the mean latent period from infection to becoming infectious to mosquitoes. It is not automatically equal to the clinical incubation period from infection to symptom onset, because dengue infectiousness can begin before symptoms.

`1/gamma_h` is the mean duration of the infectious/viremic state represented by `I_h`.

These equations conserve `N_h` exactly in the continuous model.

## Mosquito equations

Adult mosquitoes are recruited into the susceptible class at constant rate `Lambda_m`. All adult states experience mortality at rate `mu_m`. Mosquitoes do not recover from dengue infection.

\[
\frac{dS_m}{dt}=\Lambda_m-\lambda_m S_m-\mu_m S_m
\]

\[
\frac{dE_m}{dt}=\lambda_m S_m-(\sigma_m+\mu_m)E_m
\]

\[
\frac{dI_m}{dt}=\sigma_m E_m-\mu_m I_m.
\]

`1/sigma_m` is the mean extrinsic incubation period. `1/mu_m` is the mean adult mosquito lifetime under the exponential-mortality assumption.

For a constant mosquito population benchmark, initialize at `N_m* = Lambda_m / mu_m`. The general equations retain explicit recruitment so later climate forcing or interventions can act on vector demography without changing the compartment definitions.

## Incident-flow outputs

The core simulator must expose transmission flows separately from compartment prevalence.

Human infection incidence rate:

\[
j_{h,exp}(t)=\lambda_hS_h.
\]

Human infectious-onset rate:

\[
j_{h,inf}(t)=\sigma_hE_h.
\]

Mosquito infection incidence rate:

\[
j_{m,exp}(t)=\lambda_mS_m.
\]

The implementation should accumulate these flows so exact interval totals can be obtained by differences in cumulative counters. Weekly model incidence is a 7-day integral of the relevant flow, not a snapshot of `I_h`.

Which human flow is linked to `DC_QC`, with what reporting fraction, delay, and observation distribution, is a v0.3 decision.

## Parameters and units

| Parameter | Meaning | Unit | Constraint |
|---|---|---|---|
| `beta_mh` | effective mosquito-to-human transmission rate | day^-1 | >= 0 |
| `beta_hm` | effective human-to-mosquito transmission rate | day^-1 | >= 0 |
| `sigma_h` | human latent-to-infectious progression rate | day^-1 | > 0 |
| `gamma_h` | human recovery/removal rate | day^-1 | > 0 |
| `sigma_m` | mosquito exposed-to-infectious progression rate | day^-1 | > 0 |
| `mu_m` | adult mosquito mortality rate | day^-1 | > 0 |
| `Lambda_m` | adult female mosquito recruitment rate | mosquitoes/day | >= 0 |
| `N_h` | human population represented by the simulation | persons | > 0 |

v0.2 must not ship unsourced production defaults for transmission parameters. Synthetic test fixtures may use explicit arbitrary values for numerical verification. Biologically informed priors/defaults belong to later parameterization work and must carry citations.

## Biological interpretation constraints

The following constraints are part of the model semantics:

1. `E_h` means infected but not yet infectious to mosquitoes. It does not mean "presymptomatic".
2. `I_h` includes infectious people regardless of whether they are clinically apparent or reported.
3. `R_h` means removed from the current modeled infection cycle. It must not be described as permanent immunity to all dengue serotypes.
4. `E_m` is required because dengue has a nonzero extrinsic incubation period in mosquitoes.
5. Once a mosquito reaches `I_m`, it remains infectious until death.
6. Human-to-human direct transmission is excluded from the core transmission cycle.
7. Mosquito vertical transmission is excluded from v0.2.
8. Human and mosquito mixing is homogeneous within the modeled Quezon City population in v0.2.
9. No barangay-level transmission is implied by city-level weekly data or annual barangay totals.

## Evidence used for the v0.2 structure

Deterministic dengue models with susceptible, exposed, infectious, and recovered/removed humans together with susceptible, exposed, and infectious mosquitoes are established in the dengue modeling literature. Newton and Reiter described a deterministic dengue host-vector SEIR framework in 1992, and later vector-borne modeling work formalized the same SEIR-SEI structure and its force-of-infection terms.

WHO reports that dengue symptoms usually begin 4-10 days after infection, that people may transmit DENV to mosquitoes before symptoms and while asymptomatic, and that most people are viremic for about 4-5 days although viremia can last longer. These facts are why the v0.2 `I_h` state is defined by infectiousness rather than symptoms and why the clinical incubation period is not used directly as `1/sigma_h`.

WHO reports an extrinsic incubation period of about 8-12 days at 25-28 degrees C and that infectious mosquitoes can transmit virus for the rest of their lives. Temperature dependence of the EIP and other vector traits is intentionally deferred to the climate-forcing milestone.

Dengue parameter inference also has important identifiability limits. Published identifiability analyses show that transmission parameters in simple vector-borne models can be practically unidentifiable when estimated separately from human incidence data. v0.2 therefore uses effective transmission coefficients and does not claim that biting rate, vector abundance, and per-bite transmission probabilities can all be independently inferred from `DC_QC`.

## Analytical reference quantity

At the disease-free vector equilibrium

\[
N_m^*=\frac{\Lambda_m}{\mu_m},
\]

a reference basic reproduction number for this v0.2 system is

\[
R_0=\sqrt{
\frac{\beta_{mh}\beta_{hm}}{\gamma_h\mu_m}
\frac{N_m^*}{N_h}
\frac{\sigma_m}{\sigma_m+\mu_m}
}.
\]

This expression is a model diagnostic, not an observed quantity. The factor `sigma_m/(sigma_m + mu_m)` represents survival through the exposed mosquito stage under exponential progression and mortality.

## Required v0.2 implementation tests

An implementation is conformant only if automated tests verify all of the following:

- all states remain nonnegative within numerical tolerance for valid inputs
- human population is conserved within numerical tolerance
- cumulative incident-flow counters are monotone nondecreasing
- a disease-free initial state remains disease-free
- setting `beta_mh = 0` prevents new human infections
- setting `beta_hm = 0` prevents new mosquito infections
- with no infection and `N_m(0) = Lambda_m / mu_m`, adult mosquito population remains at equilibrium
- exposed mosquitoes can die before becoming infectious
- infectious mosquitoes leave `I_m` only through mortality
- weekly incidence equals the integral of the corresponding daily-time flow over each 7-day block
- solver output is stable under tighter integration tolerances for a fixed deterministic fixture

Tests must check scientific invariants, not only successful execution.

## v0.3 boundary

v0.3 may begin once the equations above are implemented and their tests pass.

v0.3 is responsible for the data/observation boundary, including:

- loading the verified Quezon City weekly series
- representing fixed 52-block years without silently converting them to ISO weeks
- defining how latent infections or infectious onsets become expected reported cases
- reporting fraction and observation noise
- reporting/detection delay if used
- treatment of 2020-2021 surveillance flags
- deciding whether long-horizon analysis uses independent/linked seasonal episodes or requires a richer immunity model

A single irreversible `S_h -> E_h -> I_h -> R_h` trajectory must not be calibrated across all 2010-2025 data and described as the full dengue immune history without an approved extension addressing multiple serotypes and renewed susceptibility.

## References

- Newton EA, Reiter P. A model of the transmission of dengue fever with an evaluation of the impact of ultra-low volume (ULV) insecticide applications on dengue epidemics. *American Journal of Tropical Medicine and Hygiene*. 1992;47(6):709-720. https://doi.org/10.4269/ajtmh.1992.47.709
- Brauer F, Castillo-Chavez C, Mubayi A, Towers S. Some models for epidemics of vector-transmitted diseases. *Infectious Disease Modelling*. 2016;1(1):79-87. https://doi.org/10.1016/j.idm.2016.08.001
- Andraud M, Hens N, Marais C, Beutels P. Dynamic epidemiological models for dengue transmission: a systematic review of structural approaches. *PLoS ONE*. 2012;7(11):e49085. https://doi.org/10.1371/journal.pone.0049085
- Aguiar M, et al. Mathematical models for dengue fever epidemiology: A 10-year systematic review. *Physics of Life Reviews*. 2022;40:65-92. https://doi.org/10.1016/j.plrev.2022.02.001
- Duong V, et al. Asymptomatic humans transmit dengue virus to mosquitoes. *Proceedings of the National Academy of Sciences*. 2015;112(47):14688-14693. https://doi.org/10.1073/pnas.1508114112
- World Health Organization. Dengue fact sheet. https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue
- Kao YH, Eisenberg MC. Practical unidentifiability of a simple vector-borne disease model: implications for parameter estimation and intervention assessment. *Epidemics*. 2018;25:89-100. https://doi.org/10.1016/j.epidem.2018.05.010
