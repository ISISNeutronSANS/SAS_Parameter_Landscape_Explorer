# Scientific Models & Mathematical Assumptions: SAS Landscape Explorer (SLE)

This document formalizes the physical equations, mathematical foundations, objective conventions, numerical approximations, and scientific assumptions implemented in the SAS Landscape Explorer (SLE) framework.

---

## 1. Physical Foundations of Small-Angle Scattering

In Small-Angle Neutron and X-ray Scattering (SANS/SAXS), the measured macroscopic cross section or scattering intensity $I(q)$ is recorded as a function of the momentum transfer magnitude $q$:

$$q = \frac{4\pi}{\lambda} \sin\left(\frac{\theta}{2}\right)$$

where $\lambda$ is the incident radiation wavelength and $\theta$ is the scattering angle.

For monodisperse, isotropic, centrosymmetric particles in a uniform background matrix, the 1D scattering curve follows:

$$I(q) = c \cdot (\Delta\rho)^2 \cdot V^2 \cdot P(q) \cdot S(q) + B_{\text{bkg}}$$

where:
- $c$ is the particle number density or volume fraction scale factor ($c \ge 0$).
- $\Delta\rho = \rho_{\text{particle}} - \rho_{\text{solvent}}$ is the scattering length density (SLD) contrast ($10^{-6}\text{ \AA}^{-2}$).
- $V$ is the particle volume ($\text{\AA}^3$).
- $P(q)$ is the single-particle intra-particle form factor normalized such that $P(0) = 1$.
- $S(q)$ is the inter-particle structure factor describing spatial correlations ($S(q) \to 1$ as $q \to \infty$ or in dilute regimes).
- $B_{\text{bkg}}$ is the flat incoherent / background scattering contribution ($\text{cm}^{-1}$).

---

## 2. Mathematical Nature of the Inverse Problem

The SAS inverse problem seeks to recover physical structural parameters $\theta \in \mathbb{R}^P$ from discrete experimental observations $\{ (q_i, I_i^{\text{exp}}, \sigma_i) \}_{i=1}^N$.

This problem is fundamentally **ill-posed** in the sense of Hadamard:
1. **Dimension Reduction**: 3D spatial electron or nuclear density distributions $\rho(\mathbf{r})$ are spherically averaged into a 1D scalar curve $I(q)$.
2. **Bandwidth Limitation**: Data is available only over a finite dynamic window $q \in [q_{\min}, q_{\max}]$ contaminated by measurement noise $\sigma_i$.
3. **Compensatory Parameter Degeneracy**: Multiple distinct parameter combinations yield virtually identical scattering curves. For example, simultaneously varying scale $c$ and radius $R$ in power-law regimes, or trade-offs between core and shell contrast in core-shell morphologies.
4. **Brown-Sethna "Sloppiness"**: The Hessian eigenvalues of model fits typically span many orders of magnitude ($\lambda_{\max} / \lambda_{\min} > 10^4$). A few "stiff" parameter combinations dominate the fit, while an extended subspace of "sloppy" directions can vary widely with almost no measurable effect on $\chi^2$.
5. **Multi-basin Landscapes**: The $\chi^2$ hypersurface often contains multiple local minima corresponding to physically distinct morphology interpretations (e.g. spherical vs cylindrical, or different aspect ratios).

---

## 3. Objective Function Formulation & Conventions

### 3.1 Chi-Squared Definition
The objective function minimized during optimization is the weighted sum of squared residuals:

$$\chi_{\text{sum}}^2(\theta) = \sum_{i=1}^N r_i(\theta)^2 = \sum_{i=1}^N \left( \frac{I_i^{\text{calc}}(q_i; \theta) - I_i^{\text{exp}}}{\sigma_i} \right)^2$$

### 3.2 Degrees of Freedom & Normalization Discrepancy (SCIENTIFIC FINDING)

In rigorous scientific inference, the **reduced chi-squared** $\chi_{\nu}^2$ accounts for the degrees of freedom $\nu = N - P$, where $N$ is the number of data points and $P$ is the number of freely adjusted parameters:

$$\chi_{\nu}^2 = \frac{\chi_{\text{sum}}^2}{N - P}$$

Expected value for a correct model fitting Gaussian noise is $\mathbb{E}[\chi_{\nu}^2] = 1.0$.

#### Discrepancy across SLE Modules:
1. In `sle.core.evaluator.ModelEvaluator.chi2`:
   $$\chi_{\text{eval}}^2 = \frac{1}{N} \sum_{i=1}^N r_i^2 \quad (\text{divided by } N, \text{ not } N - P)$$
2. In `sle.core.sampler.LandscapeSampler.fit`:
   $$\chi_{\min}^2 = \frac{1}{N} \sum_{i=1}^N r_i^2 \quad (\text{divided by } N, \text{ while } \text{dof} = N - P \text{ is calculated but unused})$$
3. In `sle.core.smart_sans.solve_bvls`:
   $$\chi_{\text{bvls}}^2 = \frac{1}{N - P} \sum_{i=1}^N r_i^2 \quad (\text{divided by } N - P)$$

> **Scientific Implication**: When $N \gg P$ (e.g., $N = 100, P = 2$), $N \approx N - P$ (within 2%). However, when fitting multi-parameter models with fewer data points (e.g., $N = 25, P = 8$), the difference between $\chi^2 / N$ and $\chi^2 / (N - P)$ is $32\%$, causing inconsistent filtering thresholds.

---

## 4. Curvature, Hessian, and Identifiability Formulations

### 4.1 Gauss-Newton Hessian Approximation
The exact Hessian matrix of $\chi_{\text{sum}}^2(\theta)$ with respect to parameters $\theta$ is:

$$\frac{\partial^2 \chi_{\text{sum}}^2}{\partial \theta_j \partial \theta_k} = 2 \left( \sum_{i=1}^N \frac{\partial r_i}{\partial \theta_j} \frac{\partial r_i}{\partial \theta_k} + \sum_{i=1}^N r_i \frac{\partial^2 r_i}{\partial \theta_j \partial \theta_k} \right)$$

In SLE, the second-order term $\sum r_i \nabla^2 r_i$ is dropped, yielding the standard **Gauss-Newton approximation**:

$$H \approx 2 J^T J, \quad \text{where } J_{ij} = \frac{\partial r_i}{\partial \theta_j} = \frac{1}{\sigma_i} \frac{\partial I_{\text{calc}}(q_i)}{\partial \theta_j}$$

*(Note: SLE defines $H = J^T J$ without the factor of 2, which is consistent with the definition of covariance $C = (J^T J)^{-1}$).*

**Validity Condition**: The Gauss-Newton approximation is asymptotically exact near a good fit where residuals $r_i$ are small and random, such that $\sum r_i \nabla^2 r_i \to 0$. Far from the minimum, this approximation guarantees positive semi-definiteness ($H \succeq 0$) but omits residual curvature.

### 4.2 Parameter Covariance & Cramer-Rao Bound
Under the assumption of local linearity and independent Gaussian errors, the parameter covariance matrix is given by the pseudo-inverse:

$$C = H^+ = (J^T J)^+$$

The estimated 1-$\sigma$ standard error for parameter $\theta_j$ is:

$$\sigma(\theta_j) = \sqrt{C_{jj}}$$

The parameter correlation matrix $R$ is:

$$R_{jk} = \frac{C_{jk}}{\sqrt{C_{jj} C_{kk}}} \in [-1, 1]$$

### 4.3 Eigendecomposition & Sloppy Direction Analysis
The Hessian is factored into principal curvature axes:

$$H = V \Lambda V^T = \sum_{k=1}^P \lambda_k \mathbf{v}_k \mathbf{v}_k^T$$

where $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_P \ge 0$.
- **Stiff Modes** ($\lambda_k \ge 0.01 \lambda_1$): Directions in parameter space where small deviations cause a rapid increase in $\chi^2$.
- **Sloppy Modes** ($\lambda_k < 0.01 \lambda_1$): Flat valleys where parameter combinations can vary extensively with negligible impact on fit quality.
- **Participation Ratio / Loadings**: The relative contribution of parameter $j$ to eigenmode $k$ is $v_{jk}^2$, where $\sum_j v_{jk}^2 = 1.0$.

### 4.4 FFSAS Sensitivity Score
Inspired by Free-Form Small-Angle Scattering (FFSAS) theory, the dimensionless sensitivity score for parameter $\theta_j$ is defined as:

$$S_j = \frac{|\theta_j|}{\sqrt{N}} \| J_{:, j} \|_2 = \frac{|\theta_j|}{\sqrt{N}} \sqrt{H_{jj}}$$

Normalized across all parameters:

$$s_j = \frac{S_j}{\max_k S_k} \in [0, 1]$$

This score measures the percentage change in the scattering curve per fractional change in the parameter value.

---

## 5. Numerical Phenomena & Implementation Criticalities

### 5.1 Kernel Discretization vs. Finite-Difference Step Size
`sasmodels` compiles analytical scattering functions into C or OpenCL kernels. Numerical quadrature and single-precision internal variables mean that very small parameter perturbations ($\Delta\theta < 10^{-6} \theta$) result in identical floating-point output:

$$I(q; \theta + 10^{-7}) - I(q; \theta) \equiv 0.0$$

- When SciPy's `least_squares` calculates finite differences using machine epsilon $\sqrt{\epsilon} \approx 1.49 \times 10^{-8}$, the computed derivative is zero.
- Consequently, finite-difference perturbations must be explicitly configured to $h_j = \max(10^{-4} |\theta_j|, 10^{-6})$ for both optimization and numerical Jacobian calculation.

### 5.2 Negative $\Delta\chi^2$ from Auto-Refinement
In `LandscapeSampler.sample_manifold`, if a sampled point exhibits $\chi^2 < \chi_{\min}^2 - 10^{-4}$, the fit is re-refined. However, if a point exhibits a microscopic improvement ($\chi^2 < \chi_{\min}^2$ by $< 10^{-4}$), $\chi_{\min}^2$ is not updated. Consequently, $\Delta\chi^2 = \chi^2 - \chi_{\min}^2$ can be slightly negative (e.g. $-2.7 \times 10^{-5}$). Range filtering must incorporate numerical tolerance:

$$\Delta\chi^2 \in [\min - \epsilon, \max + \epsilon], \quad \epsilon = 10^{-6}$$

to prevent rejecting valid minimum points.
