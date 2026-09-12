# Model Specification: v0.2 Scientific Core

This document is the normative specification for the v0.2 dengue transmission engine. The implementation must reproduce the state definitions, equations, units, incident flows, and scientific constraints defined here unless the specification is explicitly revised.

| Item | Specification |
|---|---|
| Study area | Quezon City, Philippines |
| Human model | SEIR |
| Mosquito model | SEI, adult female vectors |
| Time scale | Continuous time in days |
| Spatial structure | Well mixed, city level |
| Serotype treatment | Effective single-serotype outbreak model |
| Climate forcing | Not included in v0.2 |
| Observation model | Deferred to v0.3 |

## 1. Model boundary

### 1.1 Included in v0.2

v0.2 defines a deterministic host-vector transmission system with:

- susceptible, exposed, infectious, and removed humans;
- susceptible, exposed, and infectious adult female mosquitoes;
- bidirectional human-mosquito transmission;
- explicit mosquito recruitment and mortality;
- human and mosquito infection-flow outputs; and
- analytical and numerical invariants required for implementation testing.

### 1.2 Excluded from v0.2

The scientific core does **not** yet include:

- climate forcing;
- a reported-case observation model;
- parameter calibration or inference;
- reporting delays or reporting fractions;
- barangay-level transmission;
- interventions;
- multiple dengue serotypes; or
- long-term immune-history dynamics.

The v0.2 system therefore represents an effective single-serotype outbreak process. It must not be interpreted as a complete dengue immune history for 2010–2025. Dengue has four serotypes; infection with one serotype does not imply permanent protection against all others. Multi-year calibration requires an explicitly approved treatment of renewed susceptibility, serotype dynamics, or episode structure.

## 2. Time convention and weekly aggregation

The differential equations use continuous time $t$ measured in days. All biological rates are per day unless stated otherwise.

The source dataset uses fixed 52-block yearly indexing. `WN` is treated as the dataset's weekly-block index rather than as a strict ISO week key. Model outputs used for comparison with the dataset are aggregated into consecutive 7-day intervals.

Daily rates must not be converted to weekly probabilities by simple multiplication when survival or transition probabilities are required. Numerical integration operates on the continuous-time system; weekly quantities are derived from integrated state trajectories or integrated flows.

## 3. State variables

### 3.1 Human compartments

| State | Meaning | Unit |
|---|---|---|
| $S_h$ | Susceptible humans | persons |
| $E_h$ | Infected humans not yet infectious to mosquitoes | persons |
| $I_h$ | Viremic/infectious humans, symptomatic or asymptomatic | persons |
| $R_h$ | Humans removed from the current modeled infection cycle | persons |

The human population is

$$
N_h = S_h + E_h + I_h + R_h.
$$

The compartment progression is

$$
S_h \xrightarrow{\lambda_h} E_h
\xrightarrow{\sigma_h} I_h
\xrightarrow{\gamma_h} R_h.
$$

$E_h$ is defined by infectiousness, not by symptom status. Likewise, $I_h$ is a transmission state rather than a clinical-case state. Reported dengue cases must therefore not be equated directly with $I_h$.

### 3.2 Mosquito compartments

| State | Meaning | Unit |
|---|---|---|
| $S_m$ | Susceptible adult female mosquitoes | mosquitoes |
| $E_m$ | Infected mosquitoes in the extrinsic incubation period | mosquitoes |
| $I_m$ | Infectious adult female mosquitoes | mosquitoes |

The adult female mosquito population is

$$
N_m = S_m + E_m + I_m.
$$

Ignoring recruitment and mortality arrows, infection progression is

$$
S_m \xrightarrow{\lambda_m} E_m
\xrightarrow{\sigma_m} I_m.
$$

Mosquitoes do not recover from dengue infection. Infectious mosquitoes remain in $I_m$ until death.

## 4. Core assumptions

The v0.2 equations use the following assumptions:

1. Humans and mosquitoes mix homogeneously within the modeled Quezon City population.
2. Human population size is closed over a simulation episode: births, non-dengue deaths, migration, and dengue mortality are omitted.
3. Adult female mosquitoes are recruited into $S_m$ at rate $\Lambda_m$.
4. All adult mosquito states experience mortality at the same per-capita rate $\mu_m$.
5. Human-to-human direct transmission is excluded.
6. Mosquito vertical transmission is excluded.
7. The mosquito extrinsic incubation period is explicitly represented by $E_m$.
8. No barangay-level transmission process is implied by city-level weekly surveillance or annual barangay totals.

## 5. Forces of infection

Transmission uses frequency-dependent host-vector contact with effective transmission coefficients.

The force of infection on susceptible humans is

$$
\lambda_h = \beta_{mh}\frac{I_m}{N_h}.
$$

The force of infection on susceptible mosquitoes is

$$
\lambda_m = \beta_{hm}\frac{I_h}{N_h}.
$$

Here, $\beta_{mh}$ is the effective mosquito-to-human transmission rate per infectious mosquito per day, and $\beta_{hm}$ is the effective human-to-mosquito transmission rate per susceptible mosquito per day.

These are effective coefficients. They may later be decomposed into biting rates, vector abundance, and per-bite transmission probabilities when data and identifiability support that decomposition. v0.2 does not estimate those primitive factors separately.

## 6. Governing equations

### 6.1 Human SEIR system

$$
\begin{aligned}
\frac{dS_h}{dt} &= -\lambda_h S_h, \\
\frac{dE_h}{dt} &= \lambda_h S_h - \sigma_h E_h, \\
\frac{dI_h}{dt} &= \sigma_h E_h - \gamma_h I_h, \\
\frac{dR_h}{dt} &= \gamma_h I_h.
\end{aligned}
$$

The mean latent period represented by the model is

$$
\frac{1}{\sigma_h}.
$$

It is the mean time from infection to becoming infectious to mosquitoes. It is not automatically equal to the clinical incubation period from infection to symptom onset because infectiousness can begin before symptoms.

The mean duration of the infectious/viremic state is

$$
\frac{1}{\gamma_h}.
$$

Summing the four human equations gives

$$
\frac{dN_h}{dt}=0,
$$

so the continuous model conserves human population exactly.

### 6.2 Mosquito SEI system

$$
\begin{aligned}
\frac{dS_m}{dt} &= \Lambda_m - \lambda_m S_m - \mu_m S_m, \\
\frac{dE_m}{dt} &= \lambda_m S_m - (\sigma_m+\mu_m)E_m, \\
\frac{dI_m}{dt} &= \sigma_m E_m - \mu_m I_m.
\end{aligned}
$$

The mean extrinsic incubation period under exponential progression is

$$
\frac{1}{\sigma_m},
$$

and the mean adult mosquito lifetime under exponential mortality is

$$
\frac{1}{\mu_m}.
$$

Summing the mosquito equations gives

$$
\frac{dN_m}{dt}=\Lambda_m-\mu_m N_m.
$$

Therefore the disease-free adult-vector equilibrium is

$$
N_m^*=\frac{\Lambda_m}{\mu_m}.
$$

For constant-population benchmark tests, initialize $N_m(0)=N_m^*$.

## 7. Incident-flow outputs

The simulator must expose incidence flows separately from compartment prevalence.

### 7.1 Human exposure incidence

$$
j_{h,\mathrm{exp}}(t)=\lambda_h S_h.
$$

### 7.2 Human infectious-onset incidence

$$
j_{h,\mathrm{inf}}(t)=\sigma_h E_h.
$$

### 7.3 Mosquito exposure incidence

$$
j_{m,\mathrm{exp}}(t)=\lambda_m S_m.
$$

The implementation should maintain cumulative counters for these flows so interval totals can be obtained by differencing cumulative values.

For any human flow $j_h(t)$, the model total for weekly block $k$ is

$$
J_{h,k}=\int_{t_k}^{t_k+7}j_h(t)\,dt.
$$

Weekly incidence is therefore a 7-day flow integral, not a snapshot of $I_h$.

The mapping from model-generated infections or infectious onsets to observed `DC_QC` cases is not part of v0.2. The reporting fraction, delay structure, and observation distribution are defined at the v0.3 observation boundary.

## 8. Parameters and units

| Parameter | Meaning | Unit | Constraint |
|---|---|---|---|
| $\beta_{mh}$ | Effective mosquito-to-human transmission rate | $\mathrm{day}^{-1}$ | $\ge 0$ |
| $\beta_{hm}$ | Effective human-to-mosquito transmission rate | $\mathrm{day}^{-1}$ | $\ge 0$ |
| $\sigma_h$ | Human latent-to-infectious progression rate | $\mathrm{day}^{-1}$ | $>0$ |
| $\gamma_h$ | Human recovery/removal rate | $\mathrm{day}^{-1}$ | $>0$ |
| $\sigma_m$ | Mosquito exposed-to-infectious progression rate | $\mathrm{day}^{-1}$ | $>0$ |
| $\mu_m$ | Adult mosquito mortality rate | $\mathrm{day}^{-1}$ | $>0$ |
| $\Lambda_m$ | Adult female mosquito recruitment rate | $\mathrm{mosquitoes}\,\mathrm{day}^{-1}$ | $\ge 0$ |
| $N_h$ | Human population represented by the simulation | persons | $>0$ |

v0.2 must not ship unsourced production defaults for biological or transmission parameters. Synthetic numerical tests may use clearly identified arbitrary fixtures. Biologically informed defaults, priors, or bounds belong to later parameterization work and require citations.

## 9. Analytical reference quantities

### 9.1 Mosquito survival through incubation

Under exponential progression and mortality, the probability that an exposed mosquito progresses to infectiousness before death is

$$
P(E_m\rightarrow I_m)=\frac{\sigma_m}{\sigma_m+\mu_m}.
$$

### 9.2 Basic reproduction number

At the disease-free vector equilibrium $N_m^*=\Lambda_m/\mu_m$, a reference basic reproduction number for the v0.2 system is

$$
R_0=
\sqrt{
\frac{\beta_{mh}\beta_{hm}}{\gamma_h\mu_m}
\frac{N_m^*}{N_h}
\frac{\sigma_m}{\sigma_m+\mu_m}
}.
$$

This is a model diagnostic, not an observed quantity. The factor

$$
\frac{\sigma_m}{\sigma_m+\mu_m}
$$

accounts for mortality during the exposed mosquito stage.

## 10. Biological interpretation constraints

The following statements are part of the model semantics and must remain true in code, documentation, and analysis:

1. $E_h$ means infected but not yet infectious to mosquitoes; it does not mean "presymptomatic."
2. $I_h$ includes infectious people regardless of symptoms, diagnosis, or reporting status.
3. $R_h$ means removed from the current modeled infection cycle; it does not mean permanent immunity to all dengue serotypes.
4. $E_m$ cannot be removed without changing the biological model because dengue has a nonzero extrinsic incubation period in mosquitoes.
5. Once a mosquito enters $I_m$, it remains infectious until death.
6. Reported dengue cases are observations of the transmission process, not a compartment definition.
7. City-level weekly data do not identify weekly barangay transmission states.
8. Effective transmission coefficients must not be presented as separately identified biting, abundance, and per-bite transmission effects unless a later model and data analysis support that interpretation.

## 11. Required implementation invariants and tests

A v0.2 implementation is conformant only if automated tests verify all of the following:

- all compartment states remain nonnegative within numerical tolerance for valid inputs;
- $N_h$ is conserved within numerical tolerance;
- cumulative incident-flow counters are monotone nondecreasing;
- a disease-free initial state remains disease free;
- setting $\beta_{mh}=0$ prevents new human infections;
- setting $\beta_{hm}=0$ prevents new mosquito infections;
- with no infection and $N_m(0)=\Lambda_m/\mu_m$, the adult mosquito population remains at equilibrium;
- exposed mosquitoes can die before becoming infectious;
- infectious mosquitoes leave $I_m$ only through mortality;
- weekly incidence equals the integral of the corresponding continuous-time flow over each 7-day block; and
- deterministic outputs are stable under tighter integration tolerances for a fixed numerical fixture.

Tests must evaluate scientific invariants, not only successful program execution.

## 12. v0.3 observation-model boundary

v0.3 may begin after the v0.2 equations are implemented and the conformance tests pass.

The next model layer is responsible for:

- loading the verified Quezon City weekly series;
- preserving the source dataset's fixed 52-block yearly indexing;
- defining which latent transmission flow is linked to `DC_QC`;
- defining reporting fraction and observation noise;
- introducing a reporting or detection delay if justified;
- specifying treatment of the 2020–2021 surveillance flags; and
- deciding whether long-horizon analysis uses independent or linked outbreak episodes, renewed susceptibility, or a richer multi-serotype immunity model.

A single irreversible $S_h\rightarrow E_h\rightarrow I_h\rightarrow R_h$ trajectory must not be calibrated across the full 2010–2025 series and described as a complete dengue immune history without an approved extension that addresses multiple serotypes or renewed susceptibility.

## 13. Scientific basis

The SEIR-SEI structure is established in dengue and vector-borne disease modeling. Newton and Reiter described a deterministic dengue host-vector framework, and later work formalized related host-vector compartment structures and force-of-infection formulations.

WHO documentation reports that dengue can be transmitted from infected people to mosquitoes before symptoms and from asymptomatic infections, supporting a transmission-defined $I_h$ state rather than a symptom-defined state. WHO also reports a nonzero extrinsic incubation period in mosquitoes and that infectious mosquitoes can transmit virus for the remainder of their lives, supporting the explicit $E_m$ and terminal $I_m$ states.

Published identifiability analyses of vector-borne models show that separate transmission components may be practically unidentifiable from human incidence data alone. v0.2 therefore uses effective transmission coefficients and does not claim independent identification of biting rate, vector abundance, and per-bite transmission probabilities from `DC_QC`.

Temperature dependence of the extrinsic incubation period and other vector traits is intentionally deferred to the climate-forcing model layer.

## 14. References

1. Newton EA, Reiter P. A model of the transmission of dengue fever with an evaluation of the impact of ultra-low volume (ULV) insecticide applications on dengue epidemics. *American Journal of Tropical Medicine and Hygiene*. 1992;47(6):709–720. [doi:10.4269/ajtmh.1992.47.709](https://doi.org/10.4269/ajtmh.1992.47.709)
2. Brauer F, Castillo-Chavez C, Mubayi A, Towers S. Some models for epidemics of vector-transmitted diseases. *Infectious Disease Modelling*. 2016;1(1):79–87. [doi:10.1016/j.idm.2016.08.001](https://doi.org/10.1016/j.idm.2016.08.001)
3. Andraud M, Hens N, Marais C, Beutels P. Dynamic epidemiological models for dengue transmission: a systematic review of structural approaches. *PLoS ONE*. 2012;7(11):e49085. [doi:10.1371/journal.pone.0049085](https://doi.org/10.1371/journal.pone.0049085)
4. Aguiar M, et al. Mathematical models for dengue fever epidemiology: A 10-year systematic review. *Physics of Life Reviews*. 2022;40:65–92. [doi:10.1016/j.plrev.2022.02.001](https://doi.org/10.1016/j.plrev.2022.02.001)
5. Duong V, et al. Asymptomatic humans transmit dengue virus to mosquitoes. *Proceedings of the National Academy of Sciences*. 2015;112(47):14688–14693. [doi:10.1073/pnas.1508114112](https://doi.org/10.1073/pnas.1508114112)
6. World Health Organization. *Dengue and severe dengue*. [WHO fact sheet](https://www.who.int/news-room/fact-sheets/detail/dengue-and-severe-dengue)
7. Kao YH, Eisenberg MC. Practical unidentifiability of a simple vector-borne disease model: implications for parameter estimation and intervention assessment. *Epidemics*. 2018;25:89–100. [doi:10.1016/j.epidem.2018.05.010](https://doi.org/10.1016/j.epidem.2018.05.010)