Package Overview
================

BSSunfold is a Python package for neutron spectrum unfolding from Bonner Sphere
Spectrometers (BSS). It provides 108 unfolding algorithms, 41 spectrum
comparison metrics, ICRP-116 dose calculations, and Monte Carlo uncertainty
quantification. Iterative solvers are accelerated with Numba JIT compilation.

.. contents::
   :local:
   :depth: 2

Unfolding Methods
-----------------

All 108 methods are accessible as instance methods on the
:class:`bssunfold.Detector` class. They are organised into the following
categories:

.. mermaid::

   graph TD
       A["Unfolding Methods"] --> B["Tikhonov-type"]
       A --> C["Iterative"]
       A --> D["Bayesian"]
       A --> E["Maximum Entropy"]
       A --> F["Statistical Regularization"]
        A --> G["Optimization-based"]
        A --> P["Dictionary / Sparse"]
        A --> H["Pipeline"]
       A --> I["Parametric"]
       A --> J["Krylov/hybrid"]
       A --> K["EM family"]
         A --> L["Multi-sphere ratio"]
       A --> M["Advanced proximal"]
       A --> N["Evolutionary"]
       A --> O["Classic RSICC codes"]
       A --> Q["Optimization course"]
       A --> R["Interval analysis"]

       B --> B1["unfold_cvxpy"]
       B --> B2["unfold_qpsolvers"]
       B --> B3["unfold_tsvd"]
       B --> B4["unfold_tikhonov_legendre"]
       B --> B5["unfold_pspline_reml"]
       B --> B6["unfold_tikhonov_sobolev_dp"]
       B --> B7["unfold_tikhonov_tv"]

       J --> J1["unfold_lanczos"]
       J --> J2["unfold_gks"]
       J --> J3["unfold_cgls"]
       J --> J4["unfold_hybrid_gmres"]
       J --> J5["unfold_fista"]
       J --> J6["unfold_amg"]

       C --> C1["unfold_landweber"]
        C --> C2["unfold_mlem"]
        C --> C3["unfold_mlem_stop"]
        C --> C4["unfold_mlem_odl"]
        C --> C5["unfold_gravel"]
        C --> C6["unfold_doroshenko"]
        C --> C7["unfold_kaczmarz"]
       C --> C8["unfold_sart"]
       C --> C9["unfold_randomized_kaczmarz"]
       C --> C10["unfold_mlem_bs"]

       K --> K1["unfold_osem"]
       K --> K4["unfold_osem_anlm"]
       K --> K2["unfold_mapem"]
       K --> K3["unfold_bsrem"]

       L --> L1["unfold_sandii"]
       L --> L2["unfold_bunki"]
       L --> L3["unfold_bunkiut"]
       L --> L4["unfold_rebunki"]
       L --> L5["unfold_nsduaz"]
        L --> L6["unfold_ferdor"]
        L --> L7["unfold_directed_divergence"]

        D --> D1["unfold_bayes"]
        D --> D2["unfold_bayes_spline_regularization"]
        D --> D3["unfold_mcmc"]
        D --> D4["unfold_zfit"]
        D --> D5["unfold_eki"]
        D --> D6["unfold_cuqi"]
        D --> D7["unfold_bayesian_foils"]

        E --> E1["unfold_maxed"]
        E --> E2["unfold_imaxed"]
        E --> E3["unfold_amaxed"]
        E --> E4["unfold_amaxed_regularization"]
        F --> F1["unfold_statreg"]
        F --> F2["unfold_reconst"]
        F --> F3["unfold_ssr"]
        F --> F4["unfold_gee"]

       G --> G1["unfold_lmfit"]
       G --> G2["unfold_scipy_direct_method"]
       G --> G3["unfold_mystic"]
       G --> GH["unfold_mystic_hybrid"]
       G --> G4["unfold_smt"]
        G --> G5["unfold_genetic"]
        G --> G7["unfold_scip"]
       G --> G8["unfold_docplex"]
       G --> G11["unfold_gurobi (license)"]
       G --> G12["unfold_mosek (license)"]
       G --> G13["unfold_cplex (license)"]
       G --> G14["unfold_copt (license)"]
       G --> G15["unfold_xpress (license)"]
        G --> G9["unfold_epic"]
        G --> G10["unfold_qubo"]
        G --> G16["unfold_uno"]
        G --> G17["unfold_interpret"]
        G --> G18["unfold_louhi"]
        G --> G22["unfold_vasin"]
        G --> G23["unfold_fisher_information"]
        G --> G19["unfold_gnowee"]
        G --> G20["unfold_nnqp"]
        G --> G21["unfold_qpmad"]

        P --> P1["unfold_cs"]
        P --> P2["unfold_nnksvd"]

        H --> H1["unfold_combined"]
        H --> H2["unfold_cascade"]
        H --> H3["unfold_composite"]
        H --> H4["unfold_ensemble"]
        H --> H5["unfold_iterative_refinement"]
        H --> H6["unfold_binned"]

       I --> I1["unfold_parametric"]
       I --> I2["unfold_parametric_cvxpy"]
       I --> I3["unfold_parametric_qpsolvers"]
       I --> I4["unfold_parametric_combined"]
       I --> I5["unfold_parametric2"]
       I --> I6["unfold_fruit_like"]
       I --> I7["unfold_hybrid_parametric"]
        I --> I8["unfold_bayesian_parametric"]
        I --> I9["unfold_express"]
        I --> I10["unfold_fission_ga"]
        I --> I11["unfold_nspline"]
        I --> I12["unfold_nonextensive"]
        M --> M1["unfold_odl_pdhg"]
        M --> M2["unfold_odl_douglas_rachford"]
         N --> N1["unfold_maeo"]
         O --> O1["unfold_crystal_ball"]
         O --> O2["unfold_rfsp_jul"]
         O --> O3["unfold_staysl"]
         Q --> Q1["unfold_pgd"]
         Q --> Q2["unfold_frank_wolfe"]
         Q --> Q3["unfold_mirror_descent"]
         Q --> Q4["unfold_admm"]
         Q --> Q5["unfold_lbfgsb"]
         Q --> Q6["unfold_coordinate_descent"]
         Q --> Q7["unfold_subgradient"]
         Q --> Q8["unfold_extragradient"]

       R --> R1["unfold_interval"]
       R --> R2["unfold_interval_tol"]
       R --> R3["unfold_interval_posterior"]
       R --> R4["unfold_interval_intvalpy (intvalpy)"]
       R --> R5["unfold_interval_center"]
       R --> R6["unfold_interval_pia"]
       R --> R7["unfold_interval_matrix"]
       R --> R8["unfold_interval_regularization"]

       style A fill:#4a90d9,color:#fff
       style B fill:#e8f0fe
       style C fill:#e8f0fe
       style D fill:#e8f0fe
       style E fill:#e8f0fe
       style F fill:#e8f0fe
       style G fill:#e8f0fe
       style H fill:#e8f0fe
        style I fill:#e8f0fe
        style J fill:#e8f0fe
         style M fill:#e8f0fe
         style N fill:#e8f0fe
         style O fill:#e8f0fe
         style P fill:#e8f0fe
         style Q fill:#e8f0fe
         style R fill:#e8f0fe

Initial Spectrum / Prior Selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For underdetermined BSS unfolding, ``Detector`` can rank reference spectra and
fit a MAXIET-style parametric prior before passing it as ``initial_spectrum``:

.. code-block:: python

    ranked = detector.rank_initial_spectra(readings, top_k=5)
    prior = detector.suggest_initial_spectrum(readings)
    maxiet = detector.fit_maxiet_spectrum(readings)

    result = detector.unfold_maxed(readings, initial_spectrum=prior.spectrum)

The core helpers ``list_reference_spectra``, ``load_reference_spectrum``,
``rank_initial_spectra``, ``suggest_initial_spectrum``, ``fit_maxiet_spectrum``,
``maxiet_basis``, ``maxiet_spectrum`` and ``MaxietFit`` are exported from
``bssunfold.core``.

Method Reference
~~~~~~~~~~~~~~~~

.. list-table:: Complete method reference
   :header-rows: 1
   :widths: 5 4 4 15 8 12

   * - #
     - Method
     - Category
     - Unique Parameters
     - Dependencies
     - Description
   * - 1
     - ``unfold_cvxpy``
     - Tikhonov
     - `regularization`, `norm` (1/2), `solver`, `regularization_method`
     - cvxpy
     - Convex optimization with Tikhonov regularization. See :ref:`math-tikhonov`.
   * - 2
     - ``unfold_qpsolvers``
     - Tikhonov
     - `regularization`, `norm` (1/2), `solver`, `smoothness_order`, `smoothness_weight`, `regularization_method`
     - qpsolvers
     - QP-based unfolding with L1/L2/smoothness norms. See :ref:`math-tikhonov`.
   * - 3
     - ``unfold_tsvd``
     - Tikhonov
     - `method` (l_curve/gcv/discrepancy/energy/median/donoho), `k`, `threshold`, `noise_level`
     - —
     - Truncated SVD with automatic k-selection
   * - 4
     - ``unfold_lanczos``
     - Krylov/hybrid
     - `regularization_method` (gcv), `max_iterations`, `regularization`, `noise_level`
     - —
     - Lanczos-hybrid (Golub-Kahan bidiagonalization) with automatic per-iteration GCV regularization; no a-priori spectrum required
   * - 5
     - ``unfold_tikhonov_legendre``
     - Tikhonov
     - `delta`, `n_polynomials`
     - —
     - Tikhonov regularization in Legendre polynomial basis. See :ref:`math-tikhonov`.
   * - 6
     - ``unfold_landweber``
     - Iterative
     - `max_iterations`, `tolerance`
     - —
     - Landweber fixed-point iteration. See :ref:`math-iterative`.
   * - 7
     - ``unfold_mlem``
     - Iterative
     - `max_iterations`, `tolerance`
     - —
     - Pure-NumPy MLEM (expectation maximization)
   * - 8
     - ``unfold_mlem_stop``
     - Iterative
     - `max_iterations`, `cps_crossover`, `j_threshold`
     - —
     - MLEM with J-factor early stopping criterion (Montgomery et al. 2020). See :ref:`math-em`.
   * - 9
     - ``unfold_mlem_odl``
     - Iterative
     - `max_iterations`, `tolerance`
     - odl
     - MLEM via ODL operator framework
   * - 10
     - ``unfold_gravel``
     - Iterative
     - `max_iterations`, `tolerance`, `regularization`
     - —
     - GRAVEL algorithm with relative entropy weighting
   * - 11
     - ``unfold_doroshenko``
     - Iterative
     - `max_iterations`, `tolerance`, `regularization`
     - —
     - Coordinate-update iterative method
   * - 12
     - ``unfold_kaczmarz``
     - Iterative
     - `max_iterations`, `omega`, `tolerance`
     - —
     - ART (Algebraic Reconstruction Technique)
   * - 13
     - ``unfold_bayes``
     - Bayesian
     - `max_iterations`, `tolerance`
     - —
     - D'Agostini Bayesian iterative unfolding
   * - 14
     - ``unfold_bayes_spline_regularization``
     - Bayesian
     - `max_iterations`, `tolerance`, `spline_degree`, `spline_smooth`
     - —
     - Bayes iteration with spline smoothing
   * - 15
     - ``unfold_maxed``
     - MaxEnt
     - `sigma_factor`, `max_iterations`, `tolerance`
     - —
     - Maximum entropy deconvolution (Reginatto & Goldhagen). See :ref:`math-maxent`.
   * - 16
     - ``unfold_statreg``
     - Statistical Reg.
     - `unfoldermethod` (EmpiricalBayes/...), `regularization`, `basis_name`, `boundary`, `derivative_degree`
     - —
     - Turchin's statistical regularization. See :ref:`math-tikhonov`.
   * - 17
     - ``unfold_reconst``
     - Statistical Reg.
     - `alpha`, `beta`, `max_iter_alpha`, `max_iter_beta`, `tol_alpha`, `tol_beta`
     - —
     - Fortran STREG1 port: auto α/β with discrepancy principle & ω-criterion
   * - 18
     - ``unfold_lmfit``
     - Optimization
     - `method` (lbfgsb/leastsq/...), `model_name` (elastic/lasso/ridge), `regularization`, `regularization2`, `l1_weight`, `regularization_method` (manual/aic/aicc/bic), `lambda_range`, `n_lambda`
     - lmfit
     - L1/L2/Elastic Net via lmfit, with optional AIC/AICc/BIC-based regularization selection
   * - 19
     - ``unfold_scipy_direct_method``
     - Optimization
     - `method` (cg/gmres/lsqr/lsmr/minres), `tolerance`, `max_iterations`
     - —
     - Direct SciPy linear solvers
   * - 20
     - ``unfold_combined``
     - Pipeline
     - `pipeline` (list of `{method, params}` dicts)
     - —
     - Sequential multi-method pipeline
   * - 21
     - ``unfold_parametric``
     - Parametric
     - `parametric_method`, `optimizer`, `solver_backend`, `initial_params`
     - lmfit, cvxpy, qpsolvers
     - FRUIT-style thermal/epithermal/fast model. See :ref:`math-parametric`.
   * - 22
     - ``unfold_parametric_cvxpy``
     - Parametric
     - `parametric_method`, `initial_params`, `solver_backend`
     - cvxpy
     - SQP solver using cvxpy for parametric fitting
   * - 23
     - ``unfold_parametric_qpsolvers``
     - Parametric
     - `parametric_method`, `initial_params`, `solver_backend`
     - qpsolvers
     - SQP solver using qpsolvers backends
   * - 24
     - ``unfold_parametric_combined``
     - Parametric
     - `parametric_method`, `initial_params`, `solver_backend`
     - lmfit, cvxpy, qpsolvers
     - lmfit first-pass + QP refinement
   * - 25
     - ``unfold_parametric2``
     - Parametric
     - `b_range`, `Tf_range`, `c_range`, `noise_level`, `max_iter`, `tol_chi2`, `optimizer`, `solver_backend`
     - grid, cvxpy, qpsolvers, combined
     - BON95 4-component model + directed-divergence iterations
   * - 26
     - ``unfold_fruit_like``
     - Parametric
     - `initial_params`, `max_iterations`, `tolerance`
     - —
     - FRUIT-like model: Maxwellian thermal + 1/E epithermal + evaporation fast
   * - 27
     - ``unfold_hybrid_parametric``
     - Parametric
     - `refinement_method` (landweber/mlem), `max_iterations`, `tolerance`
     - —
     - Parametric initial guess refined by Landweber or MLEM
   * - 28
     - ``unfold_bayesian_parametric``
     - Parametric
     - `n_samples`, `burn_in`, `proposal_scale`, `prior_mean`, `prior_std`
     - —
     - Metropolis-Hastings MCMC for spectral parameter estimation
   * - 28b
     - ``unfold_bayesian_foils``
     - Bayesian
     - `prior_model`, `relative_uncertainty`, `response_uncertainty`, `response_covariance`, `n_walkers`, `n_steps`, `burn_in`, `n_response_samples`
     - —
     - Parametric Bayesian foil unfolding (Butt et al. 2026): Gaussian peaks + Maxwellian/Weisskopf continuum, affine-invariant ensemble MCMC, response-matrix uncertainty propagation, chi2_reduced/sigma_phi_ave and prior×group sensitivity sweep. See :ref:`math-bayesian`.
   * - 29
     - ``unfold_mystic``
     - Optimization
     - `regularization`, `norm` (1/2), `solver` (fmin/fmin_powell/diffev/diffev2), `maxiter`, `maxfun`, `smoothness_order`, `smoothness_weight`, `regularization_method`
     - mystic
     - Direct-search minimization of the penalized least-squares objective. See :ref:`math-tikhonov`.
   * - 30
     - ``unfold_smt``
     - Optimization
     - `nonneg`, `timeout_ms`
     - z3-solver
     - Exact SMT solving of `A·x = b` (integer/rational) with fluence minimization
   * - 31
     - ``unfold_genetic``
     - Optimization
     - `solver` (pso/ga/de/es/ep/abc/gwo/cmaes/nsga2), `epoch`, `pop_size`, `regularization`, `norm` (1/2), `smoothness_order`, `smoothness_weight`, `entropy_weight`, `n_runs`, `early_stop`, `half_range`, `two_step`, `n_coarse`, `smoother`, `sigma_smooth`, `crossover` (single/arithmetic), `mutation` (random/iterative), `pareto_select` (knee/min_residual/max_entropy)
     - mealpy
     - Population-based meta-heuristic unfolding (PSO/GA/DE/ES/EP/ABC/GWO/CMA-ES/NSGA-II), with an optional TGASU-style two-step coarse-to-fine scheme, NSGA-II Pareto selection, arithmetic crossover/iterative mutation and post-processing smoothers
   * - 32
     - ``unfold_cs``
     - Optimization
     - `n_atoms`, `sparsity`, `dictionary`, `n_dictionary_iterations`, `sigma_min`, `sigma_decrease_factor`, `mu_0`, `L`, `max_iterations`, `tolerance`
     - —
     - Compressive sensing: K-SVD dictionary + OMP sparse coding + SL0 reconstruction
   * - 33
     - ``unfold_scip``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - pyscipopt
     - Tikhonov QP solved by the SCIP Optimization Suite (global NLP/QP optimizer)
   * - 34
     - ``unfold_docplex``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - docplex, cplex
     - Tikhonov QP solved by IBM CPLEX via docplex.mp (CPLEX Community Edition)
   * - 35
     - ``unfold_gurobi``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - gurobipy (**license required**)
     - Tikhonov QP solved by Gurobi via its cvxpy interface; **license required**, no open-source fallback
   * - 36
     - ``unfold_mosek``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - mosek (**license required**)
     - Tikhonov QP solved by MOSEK via its cvxpy interface; **license required**, no open-source fallback
   * - 37
     - ``unfold_cplex``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - cplex (**license required**)
     - Tikhonov QP solved by IBM CPLEX via its cvxpy interface (docplex path: ``unfold_docplex``); **license required**, no open-source fallback
   * - 38
     - ``unfold_copt``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - coptpy (**license required**)
     - Tikhonov QP solved by Cardinal Optimizer (COPT, package coptpy) via its cvxpy interface; **license required**, no open-source fallback
   * - 39
     - ``unfold_xpress``
     - Optimization
     - `regularization`, `norm` (1/2), `timeout`, `smoothness_order`, `smoothness_weight`, `nonneg`, `regularization_method`
     - xpress (**license required**)
     - Tikhonov QP solved by FICO Xpress via its cvxpy interface; **license required**, no open-source fallback
   * - 40
     - ``unfold_epic``
     - Regularization
     - `target_sigmas`, `sigma_frac`, `regularization_order` (0/1/2), `non_neg`, `noise_var`, `homogeneous_step`, `regularize`, `beta_shift_k`, `beta_distance`, `EPIC_bool`, `V`, `LSQpar`
     - —
     - EPIC Tikhonov regularization (Ortega-Culaciati et al. 2021): prior variances chosen so a posteriori variances match target sigmas
   * - 41
     - ``unfold_interpret``
     - Interpretation
     - `regularization`, `norm` (1/2), `smoothness_order`, `smoothness_weight`, `enforce_norm`, `norm_value`, `regularization_method`, `interpret_options`
     - pyoptexplain (optional)
     - Unfolding QP solved via pyoptexplain plus an interpretation report (robustness, shadow prices, detector sensitivity, regularization sweep, scenarios). Also `Detector.interpret_result` for interpretation-only runs
   * - 42
     - ``unfold_cgls``
     - Krylov/iterative
     - `max_iterations`, `tolerance`, `regularization`, `smoothness_order`, `noise_level`
     - —
     - CGLS (conjugate gradient for least squares) with optional ``||L x||^2`` Tikhonov term and discrepancy-principle stopping; nonnegative spectrum via clamping. See :ref:`math-krylov`.
   * - 43
     - ``unfold_gks``
     - Krylov/hybrid
     - `regularization_method` (gcv/dp/lcurve/manual), `max_iterations`, `smoothness_order`, `regularization`, `noise_level`
     - —
     - Generalized Krylov Subspace (Golub-Kahan bidiagonalization + projected regularization selection); no a-priori spectrum required
   * - 44
     - ``unfold_tikhonov_tv``
     - Regularization
     - `epsilon`, `mu`, `max_iterations`, `type_` (TT/TV/T), `beta` (float or ``'adapt'``), `zthr`, `tolerance`, `noise_level`
     - —
     - Noise-constrained Tikhonov+TV via ADMM (Gazzola & Gholami); adaptive balancing of the TV and Tikhonov terms. See :ref:`math-tikhonov`.
   * - 45
     - ``unfold_sandii``
     - Multi-sphere ratio
     - `max_iterations`, `tolerance`, `chi_fac` (0/1), `relative_uncertainty`, `noise_level`, `starting_spectrum` (``'hybrid8'``/None)
     - —
     - SAND-II geometric-mean ratio method (McElroy et al. 1967): chi-square or max-relative-deviation stopping; optional Hybrid8 cosmic-ray start spectrum via ``starting_spectrum="hybrid8"``. See :ref:`math-ratio` and :doc:`hybrid8`.
   * - 46
     - ``unfold_bunki``
     - Multi-sphere ratio
     - `smoothing`, `max_iterations`, `tolerance`, `noise_level`
     - —
     - BUNKI (SPUNIT) iterative unfolding with three-point smoothing (RSICC PSR-266)
   * - 47
     - ``unfold_bunkiut``
     - Multi-sphere ratio
     - `smoothing`, `max_iterations`, `tolerance`, `noise_level`
     - —
     - BUNKI-UT (BON31G) modernised unfolding (University of Texas)
   * - 48
     - ``unfold_osem``
     - EM family
     - `max_iterations`, `n_subsets`, `tolerance`, `noise_level`
     - —
     - Ordered-subset expectation maximisation (Hudson & Larkin 1994); ``n_subsets=1`` reduces to standard MLEM
   * - 49
     - ``unfold_mapem``
     - EM family
     - `prior` (none/quadratic/logcosh/relative_difference), `beta`, `prior_delta`, `gamma`, `max_iterations`, `tolerance`, `noise_level`
     - —
     - MAP-EM (OSMAPOSL one-step-late penalised EM) with nearest-neighbour priors over the energy axis
   * - 50
     - ``unfold_bsrem``
     - EM family
     - `prior` (none/quadratic/logcosh/relative_difference), `beta`, `prior_delta`, `gamma`, `max_iterations`, `n_subsets`, `tolerance`, `relaxation`, `addition_after_iteration`, `noise_level`
     - —
     - Block-sequential regularised EM with relaxation sequence and floor clamping (guaranteed convergence for non-convex priors)
   * - 51
     - ``unfold_sart``
     - Iterative
     - `max_iterations`, `tolerance`, `relaxation`, `noise_level`
     - —
     - Simultaneous algebraic reconstruction technique: relaxed, residual-normalised additive correction
   * - 52
     - ``unfold_ferdor``
     - Multi-sphere deconvolution
     - `max_iterations`, `tolerance`, `smoothing`, `chi_squared_target`, `relative_uncertainty`
     - —
     - FERDOR few-channel unfolding: constrained least squares with an automatically adjusted smoothing weight chosen by the discrepancy principle
   * - 47a
     - ``unfold_directed_divergence``
     - Multi-sphere ratio
     - `max_iterations`, `tol_chi2`, `tol_rel`, `smoothness_order`, `smoothness_weight`
     - —
     - Directed-divergence I-divergence unfolding on Bonner-sphere response matrices with optional smoothness regularisation
   * - 53
     - ``unfold_rebunki``
     - Multi-sphere ratio
     - `smoothing`, `max_iterations`, `tolerance`
     - —
     - ReBUNKI (SPUNIT) few-iteration spectral stripping with three-point smoothing and ~1% convergence tolerance
   * - 54
     - ``unfold_nsduaz``
     - Multi-sphere ratio
     - `initial_spectrum`, `catalogue`, `use_catalogue`, `reference_name`, `smoothing`, `max_iterations`, `tolerance`
     - —
     - NSDUAZ unfolding: catalogue-selected initial spectrum (nuclear-data reference fluxes) refined by the SPUNIT iteration, with a flat-spectrum mode
   * - 50a
     - ``unfold_express``
     - Parametric
     - `n_groups`, `interval_boundaries`, `max_iterations`, `tol_iteration`, `relative_uncertainty`
     - scipy
     - Piecewise-exponential Express fit adapted to Bonner-sphere response functions using direct least-squares on the measured readings
   * - 55
     - ``unfold_fista``
     - Krylov/hybrid
     - `max_iterations`, `tolerance`, `regularization`, `l1_penalty`, `tv_penalty`, `nonnegativity`, `x_min`, `x_max`, `noise_level`, `eta`
     - —
     - FISTA (Fast Iterative Shrinkage-Thresholding Algorithm): accelerated proximal gradient method for L1/L2/TV regularized problems with box constraints; O(1/k²) convergence. See :ref:`math-iterative`.
   * - 56
     - ``unfold_hybrid_gmres``
     - Krylov/hybrid
     - `max_iterations`, `regularization_method`, `regularization`, `noise_level`, `eta`, `reorthogonalization`
     - —
     - Hybrid GMRES: combines GMRES iteration with Tikhonov regularization on projected problem; automatic regularization selection via GCV/discrepancy principle
   * - 57
     - ``unfold_imaxed``
     - MaxEnt
     - `sigma_factor`, `max_iterations`, `tolerance`
     - —
     - Improved MAXED with gradient-based log-space optimization and cross-entropy regularization (Wong 2024)
   * - 58
     - ``unfold_amaxed``
     - MaxEnt
     - `sigma_factor`, `target_chi2`, `max_iterations`, `tolerance`
     - —
     - Alternative MAXED with reversed cross-entropy definition using Lagrangian multipliers (Wong 2024)
   * - 59
     - ``unfold_amaxed_regularization``
     - MaxEnt
     - `sigma_factor`, `tau`, `max_iterations`, `tolerance`
     - —
     - AMAXED with Tikhonov-style simultaneous minimization of chi-squared and cross-entropy (Wong 2024)
   * - 60
     - ``unfold_maeo``
     - Evolutionary
     - `n_cycles`, `n_gen_per_cycle`, `pop_size`, `algorithms` (nsga3/ctaea/agemoea2/spea2), `lambda_smooth`, `prior_spectrum`, `convergence_assist_ratio`
     - pymoo
     - MAEO multi-island ensemble of NSGA-III/C-TAEA/AGE-MOEA-II/SPEA2 with hypervolume-based migration, convergence-assist phase and knee-point selection from the combined Pareto front
   * - 61
     - ``unfold_mcmc``
     - Bayesian
     - `sigma_prior`, `lambda_prior`, `n_samples`, `tune`, `chains`, `target_accept`, `use_hierarchical`, `progressbar`
     - pymc, arviz
     - Full Bayesian unfolding with the NUTS (Hamiltonian Monte Carlo) sampler: mean posterior spectrum, 95% HPD credible intervals, per-bin posterior std and R-hat / ESS convergence diagnostics under `mcmc_stats`. See :ref:`math-bayesian`.
   * - 62
     - ``unfold_zfit``
     - Bayesian
     - `use_mcmc`, `n_samples`, `regularization`, `smoothness_weight`
     - zfit, tensorflow
     - Poisson-likelihood spectrum inference with smoothness/L2 priors via zfit (Minuit) and a SciPy fallback
   * - 63
     - ``unfold_qubo``
     - Optimization
     - `n_bits`, `max_value`, `regularization`, `annealing_time`, `num_reads`
     - pyqubo, dwave-neal
     - Quantum-inspired QUBO formulation: binary-encoded spectrum amplitudes minimized by classical simulated annealing
   * - 64
     - ``unfold_odl_pdhg``
     - Advanced proximal
     - `tau`, `sigma`, `use_tv`, `tv_weight`, `nonnegativity`, `tolerance`
     - —
     - Primal-Dual Hybrid Gradient (Chambolle-Pock) for L2+TV / L2+L2 problems; TV preserves sharp spectral features (pure-NumPy, ODL-independent)
   * - 65
     - ``unfold_odl_douglas_rachford``
     - Advanced proximal
     - `use_tv`, `tv_weight`, `nonnegativity`, `tolerance`
     - —
     - Douglas-Rachford splitting for composite objectives (data fidelity + TV/L2 + non-negativity indicator); pure-NumPy, ODL-independent
   * - 66
     - ``unfold_cascade``
     - Pipeline/Ensemble
     - `cascade_stages`, `multi_resolution`, `coarse_bins`
     - —
     - Sequential multi-method cascade; each stage may use the previous result as an initial guess/prior; with `multi_resolution=True` the first stage runs on a coarse energy grid and its prolongated solution seeds the fine-grid stages
   * - 67
     - ``unfold_composite``
     - Ensemble
     - `n_methods`, `timeout_per_method`, `method_names`, `ensemble_weights`, `spectrum`, `energy`
     - —
     - Adaptive ensemble (stacked generalization): classifies the spectrum by hardness, runs a pool of individual methods and combines their results with confidence-weighted averaging
   * - 68
     - ``unfold_crystal_ball``
     - Classic RSICC codes
     - `regularization`, `noise_level`
     - —
     - CRYSTAL BALL direct (non-iterative) method: approximates the spectrum as a linear combination of the detector response functions; independent reimplementation from the published delta-operator description (the original code is proprietary/RSICC)
   * - 69
     - ``unfold_rfsp_jul``
     - Classic RSICC codes
     - `max_iterations`, `tolerance`, `weights`, `noise_level`
     - —
     - RFSP-JUL iterative damped least squares: minimises a weighted residual functional with a Marquardt-style damping term tying each iterate to the previous one; independent reimplementation (original code proprietary/RSICC)
   * - 70
     - ``unfold_staysl``
     - Classic RSICC codes
     - `relative_uncertainty`, `prior_uncertainty`, `noise_level`
     - —
     - STAY'SL single-step linear Bayesian least-squares update refining a prior spectrum with full measurement/prior covariance information; independent reimplementation from the published mathematical formalism (original code proprietary/RSICC)
   * - 71
     - ``unfold_mystic_hybrid``
     - Optimization
     - `global_solver` (diffev2), `local_solver` (fmin_powell), `global_maxiter`, `global_maxfun`, `local_maxiter`, `local_maxfun`, `npop`, `regularization`, `norm` (1/2), `smoothness_order`, `smoothness_weight`, `regularization_method`
     - mystic
     - Two-stage hybrid solver: `diffev2` performs global exploration of the penalized least-squares objective, then `fmin_powell` refines the result for precise local convergence; registered in `unfold_combined` / `unfold_composite` pipelines as `'mystic_hybrid'`
   * - 72
     - ``unfold_ensemble``
     - Ensemble
     - `methods`, `weights`, `combination` (weighted_average/median/trimmed_mean/best_residual), `trim_fraction`
     - —
     - Robust ensemble combining several base solvers (default MLEM/Bayes/Landweber/CGLS/GRAVEL) via inverse-residual weighting or robust statistics to reduce method-specific bias
   * - 73
     - ``unfold_iterative_refinement``
     - Ensemble/Refinement
     - `first_pass_kwargs`, `second_pass_kwargs`, `alpha`, `max_alpha_search`
     - —
     - Two-pass refinement: an initial unfold is refined by a second pass with an automatically selected blending factor α between the two spectra
   * - 74
     - ``unfold_randomized_kaczmarz``
     - Iterative
     - `max_iterations`, `omega`, `tolerance`, `random_state`
     - —
     - Randomized Kaczmarz (Strohmer & Vershynin 2009): probabilistic row selection with probability ∝ ‖A_i‖², achieving faster convergence than the cyclic variant for ill-conditioned systems
   * - 75
     - ``unfold_eki``
     - Bayesian
     - `n_ensemble`, `n_iterations`, `regularization`, `inflation`, `noise_std`, `random_state`
     - —
     - Ensemble Kalman Inversion (Iglesias et al. 2013): Bayesian posterior approximation without MCMC by propagating an ensemble through the forward model and updating via the Kalman gain equation with regularized covariance. See :ref:`math-bayesian`.
   * - 76
     - ``unfold_binned``
     - Ensemble/Adaptive
     - `bin_lookup`, `lookup_path`, `timeout_per_method`
     - —
     - Bin-wise adaptive unfolding: for each energy bin, selects the best method from a pre-computed benchmark lookup (67 methods x 271 spectra) and assembles the final spectrum by direct bin-picking; the lookup ships as ``data/bin_lookup.json``
   * - 77
     - ``unfold_nnksvd``
     - Dictionary / Sparse
     - `n_atoms`, `sparsity`, `E_MeV`, `dictionary`, `training_signals`, `n_dictionary_iterations`, `lambda_tik`, `prior_wt`, `sparse_coder` (nnls_topk/omp/nn_omp), `tolerance`, `n_nnls_iter`
     - —
     - Non-negative K-SVD unfolding (Xu et al. NIMA 2026, https://doi.org/10.1016/j.nima.2026.172070): non-negative dictionary learning + Tikhonov-regularized NNLS via augmented form (Eq. 2.5/2.6) with three sparse coders — ``nnls_topk`` (proposed), ``omp``, ``nn_omp``; default training signals are log-spaced Gaussian bumps on the energy grid; training-sample prior via ``prior_wt``
   * - 78
     - ``unfold_nspline``
     - Maximum entropy / parametric
     - `knots` (preset name / explicit / None), `continuity` (C0C1/C0/none), `relative_uncertainty`, `max_iterations`, `tol`, `step_theta`, `smoothing`, `n_segments`
     - —
     - N-spline unfolding (Islamgulov & Lartsev, Atomic Energy 104(5), 2008): spectrum parameterised by exp(a + q lnE + rE) splines with C0/C1 knot continuity; directed-divergence (MIRD) minimisation loop with per-iteration N-spline smoothing; paper's stopping criteria and ``nev <= 1 + 2/sqrt(N)`` acceptability; BARS-5/IGRIK/YAGUAR knot presets from the paper. See :ref:`math-parametric`.
   * - 79
     - ``unfold_mlem_bs``
     - Iterative / Spline
     - `n_basis`, `spline_order`, `beta`, `beta_relative`, `knot_spacing` (auto/uniform/log), `auto_params`, `bootstrap_ci`, `n_bootstrap`, `ci_alpha`, `max_iterations`, `tolerance`
     - —
     - B-spline MLEM (MLEM-BS, Mazankova et al., CNDGS'2026, https://doi.org/10.47459/cndcgs.2026.61): the spectrum is represented in a B-spline basis (effective matrix RB = R B) and the coefficients are found with the regularized MLEM iteration (Eq. 4) with the second-derivative penalty ``P(b) = ||D^(2) b||^2`` (Eq. 5) and the Szkutnik (2005) sieve restriction to non-negative coefficients; iterations, N_s and beta are selected by minimizing the K_S statistic (Eq. 6) with ``auto_params=True``; optional Poisson-bootstrap confidence intervals (Eqs. 7-9). See :doc:`mlem_bs`.
   * - 80
     - ``unfold_gnowee``
     - Optimization
     - `population`, `max_gens`, `max_fevals`, `stall_limit`, `conv_tol`, `opt_conv_tol`, `frac_elite`, `frac_levy`, `frac_mutation`, `alpha_levy`, `gamma_levy`, `n_levy`, `scaling_factor`, `init_sampling` (lhc/random), `regularization`, `norm` (1/2), `smoothness_order`, `smoothness_weight`, `entropy_weight`, `half_range`
     - —
     - Gnowee hybrid metaheuristic optimizer (Bevins & Parsons, UC Berkeley / Slaybaugh Lab, https://github.com/SlaybaughLab/Gnowee). Combines Lévy flights (Cuckoo Search via the Mantegna algorithm), golden-ratio crossover (Modified Cuckoo Search / Differential Evolution), scatter search (Egea 2009) and DE-style mutation in an elitist population with Metropolis-Hastings acceptance and stall-driven restarts. Searches in log space, seeded with a Landweber warm-start solution, with a scale-consistent objective combining the relative L2 residual, Tikhonov regularisation, second-difference smoothness and (optionally) negative Shannon entropy. Pure-Python 3 port (no external optimisation library required).
   * - 81
     - ``unfold_nnqp``
     - Optimization / QP
     - `regularization`, `smoothness_order` (0/1/2), `smoothness_weight`, `tol`, `max_iterations`, `floor`
     - —
     - Non-Negative Quadratic Programming solver (Giovannucci & Pehlevan, https://github.com/simonsfoundation/NNQP). Coordinate-descent algorithm for ``min 0.5 x^T Q x + f^T x  s.t.  x >= 0``, applied to the regularised BSS least-squares problem ``Q = A^T A + α L^T L + α0 I, f = -A^T b``. Pure-NumPy port of the original `nnqp.py` (which used ``numba``); drops the ``numba`` hard-dependency in favour of a vectorised inner loop. See :ref:`math-tikhonov`.
   * - 82
     - ``unfold_qpmad``
     - Optimization / QP
     - `regularization`, `smoothness_order` (0/1/2), `smoothness_weight`, `floor`, `lb`, `ub`, `backend` (python/qpmad), `tol`, `max_iterations`
     - qpmad (optional, for the C++ backend)
     - qpmad-style strictly-convex QP solver (Sherikov, https://github.com/asherikov/qpmad). Solves ``min 0.5 ||A x - b||^2 + α/2 ||L x||^2 + α0/2 ||x||^2  s.t.  lb <= x <= ub`` (default: ``x >= 0``) by recasting it as ``min 0.5 x^T H x + g^T x`` with ``H = A^T A + α L^T L + α0 I`` (symmetric PD). The default ``backend='python'`` uses a self-contained NumPy port of an active-set QP solver (Nocedal & Wright, Numerical Optimization ch. 16.4). When the upstream qpmad C++ library with Python bindings is installed, ``backend='qpmad'`` calls it directly. See :ref:`math-tikhonov`.
   * - 83
     - ``unfold_pgd``
     - Optimization course
     - `max_iterations`, `tolerance`, `regularization`, `constraint` (nonnegative/box/simplex), `total_fluence`, `x_max`, `backtracking`, `variance_reduction`
     - —
     - Projected gradient descent (MIPT optimization course, lecture 9 / homework 14): gradient step followed by the Euclidean projection onto the nonnegative orthant, a box or the fluence simplex; optional Armijo backtracking; reports a Lagrange-duality-gap optimality certificate (``duality_gap``).
   * - 84
     - ``unfold_frank_wolfe``
     - Optimization course
     - `total_fluence`, `max_iterations`, `tolerance`, `away_steps`, `line_search` (exact/backtracking), `variance_reduction`
     - —
     - Frank-Wolfe conditional gradient (lecture 9): linear minimization oracle over the fluence simplex with Wolfe away-steps and Frank-Wolfe-gap stopping; total fluence preserved exactly at every iterate.
   * - 85
     - ``unfold_mirror_descent``
     - Optimization course
     - `mirror_map` (entropy/log/l2/pnorm), `step_size`, `total_fluence`, `regularization`, `p`, `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - Mirror descent in Bregman geometries (lecture 10 / homework 16): the entropy map yields multiplicative updates generalizing MLEM/GRAVEL/SAND-II while preserving total fluence; log-barrier, L2 and p-norm maps; per-iteration golden-section line search.
   * - 86
     - ``unfold_admm``
     - Optimization course
     - `l1_penalty`, `tv_penalty`, `rho`, `adaptive_rho`, `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - Consensus ADMM (lecture 11 / homework 18; Boyd et al. 2011): exact NNLS x-update on the augmented system enforces non-negativity at every iteration; soft-thresholding z-updates handle L1/TV penalties; Boyd primal/dual-residual stopping with adaptive rho.
   * - 87
     - ``unfold_lbfgsb``
     - Optimization course
     - `regularization`, `smoothness`, `x_min`, `x_max`, `lbfgs_history`, `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - L-BFGS-B quasi-Newton with box bounds (lecture 7 / homework 10): smooth Tikhonov objective with analytic gradients and a second-difference curvature penalty; O(n·history) memory.
   * - 88
     - ``unfold_coordinate_descent``
     - Optimization course
     - `l1_penalty`, `l2_penalty`, `selection` (cyclic/random), `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - Coordinate descent for NNLS with L1/L2 penalties (lecture 15): exact closed-form coordinate minimization with O(m) per-coordinate residual updates; cyclic or seeded random order.
   * - 89
     - ``unfold_subgradient``
     - Optimization course
     - `l1_penalty`, `tv_penalty`, `step_policy` (polyak/diminishing/fixed), `step_size`, `decay`, `polyak_margin`, `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - Projected subgradient descent for nonsmooth L1/TV objectives (lecture 8 / homework 12): Polyak, diminishing or fixed steps; best iterate by objective value is returned.
   * - 90
     - ``unfold_extragradient``
     - Optimization course
     - `noise_level`, `step_size`, `max_iterations`, `tolerance`, `variance_reduction`
     - —
     - Korpelevich extragradient (lecture 13 / homework 20) on the robust saddle formulation ``min_{x>=0} max_{||y||<=1} 1/2||Ax-b||^2 + delta y^T(Ax-b)`` — least squares made robust against measurement noise of L2 norm up to ``delta``.
   * - 91
     - ``unfold_osem_anlm``
     - EM family
     - `max_iterations`, `n_subsets`, `tolerance`, `h` (noise level; `None` = automatic MAD estimate), `search_window` (N), `similarity_window` (nu), `alpha`, `anlm_mode` (subset/post), `log_space`, `noise_level`
     - —
     - OSEM-ANLM (Jamaati et al. 2026, Sci. Rep.): ordered-subset EM with the two-stage asymptotic non-local means filter (stage 1 ``h1 = 0.5 sigma``; stage 2 point-wise ``h2(i) = sqrt(sum_j w(i,j)^2 sigma^2)``, article eq. 6) applied after every subset update or once post-reconstruction; log-space filtering by default.
   * - 92
     - ``unfold_louhi``
     - Quadratic programming
     - `smoothness`, `smooth_order` (0/1/2), `auto_smooth`, `chi2_target`, `max_iterations`, `tolerance`, `relative_uncertainty`, `variance_reduction`
     - —
     - LOUHI78 (Routti & Sandberg 1980, Comput. Phys. Commun. 21): constrained weighted least squares ``min ||(b-Aphi)/sigma||^2 + lambda^2 ||L(phi-phi0)||^2`` s.t. ``phi >= 0`` via Hildreth's iterative coordinate QP; identity/first/second-difference smoothing operators anchored to the a-priori spectrum; ``auto_smooth=True`` adjusts lambda by golden-section regression so the data chi-square reaches its expected value; ``louhi_covariance`` propagates uncertainties on the active set.
   * - 93
     - ``unfold_amg``
     - Krylov / preconditioned
     - `method` (cg/bicgstab/gmres), `preconditioner` (amg/jacobi/gs/sor/ssor/none), `omega`, `max_iterations`, `tolerance`, `outer_iterations`, `nonnegativity`, `regularization`
     - pyamg (optional)
     - AMG/stationary-preconditioned Krylov unfolding (Rlinsolve/pyamg analogue): damped normal equations solved with cg/bicgstab/gmres accelerated by algebraic multigrid (smoothed aggregation) or one sweep of a classical stationary iteration (Jacobi/GS/SOR/SSOR); projected outer restarts enforce non-negativity; auto Tikhonov damping stabilises rank-deficient systems
   * - 94
     - ``unfold_pspline_reml``
     - Tikhonov / mixed-model
     - `n_basis`, `spline_order`, `diff_order`, `knot_spacing` (auto/uniform/log), `weights` (uniform/poisson/array), `lam_relative`
     - —
     - P-spline mixed-model unfolding with REML smoothing selection (LMMsolver analogue): spectrum represented as a P-spline, coefficients split into fixed (polynomial trend, null space of the difference penalty) and random (wiggly) parts; smoothing parameter = variance ratio estimated by maximising the REML profile likelihood; Henderson mixed-model equations solved for the final spectrum; reports lambda, effective dimension (ed) and REML diagnostics. See :doc:`pspline_reml`.
   * - 95
     - ``unfold_ssr``
     - Robust / sign-based
     - `fn` (``"auto"``/int), `max_iterations`, `tolerance`, `smooth_every`, `inner_sweeps`, `fn_ladder_cap`
     - —
     - SSR Sign-Simplicity-Regression unfolding (Python port of the R package ``sisireg`` 1.2.1, Metzner 2020/2021): alternates MLEM data-fidelity updates with non-equidistant SSR QSOR sweeps over the energy grid; each sweep replaces interior bins by the simplicitic neighbour interpolation and reverts updates violating the partial sum criterion (``fn``), suppressing sign-inadequate wiggles; ``fn="auto"`` runs Metzner's minimum-statistic ladder; pure NumPy, non-negativity preserved by construction. See :doc:`ssr`.
   * - 96
     - ``unfold_gee``
     - Statistical reg. / robust inference
     - `family` (gaussian/poisson/gamma), `corstr` (independence/exchangeable/ar1), `regularization`, `max_iterations`, `tolerance`
     - —
     - Generalized Estimating Equations unfolding (R ``gee``-analogue, Liang & Zeger 1986): the spheres form a correlated cluster with a working correlation matrix ``R(alpha)`` (moment-estimated from the Pearson residuals); penalised GLS score solved by the IRLS loop; robust Liang-Zeger sandwich uncertainties for the spectrum plus ``alpha``, ``phi``, ``pearson_chi2``, ``gee_converged``. See :doc:`gee`.
   * - 97
     - ``unfold_uno``
     - Optimization / NLP
     - `preset` (filter_sqp/ipopt_like), `weights` (uniform/poisson/array), `regularization`, `hessian` (exact/bfgs), `max_iterations`, `tolerance`
     - —
     - Uno-style Lagrange-Newton constrained unfolding (R ``Uno`` analogue, Vanaret & Leyffer 2024): solves ``min 1/2||W(Ax-b)||^2 + lam/2||D2 x||^2 s.t. x >= 0`` either by the ``filterSQP`` preset (exact Hessian, Fletcher-Leyffer filter) or the IPOPT-like primal-dual interior-point method (exact or BFGS Hessian); reports SolveStatistics-style quality (``objective``, ``constraint_violation``, ``dual_infeasibility``, ``n_iterations``, ``uno_converged``). See :doc:`uno`.
   * - 98
     - ``unfold_fission_ga``
     - Parametric / stochastic
     - `initial_params`, `fit_scale`, `ga_popsize`, `ga_maxiter`, `ga_tol`, `lm_method` (trf/lm), `lm_max_nfev`, `eps_threshold`
     - —
     - Fission-model GA+LM unfolding (port of Ogorodnikov 2024 sections 4-5, ``BonnerFinder()``): three-fraction model (thermal Maxwellian + epithermal tail + Watt-type fast peak, article eq. 4.29) with 7 free parameters; stage 1 — differential-evolution global search minimizing the L1 discrepancy of the folded readings, stage 2 — bounded nonlinear least-squares refinement; optional free scale ``phi_scale``; reports the article's validation criteria and fitted ``model_params`` with ``weight_fractions``; deterministic under ``random_state``
   * - 99
     - ``unfold_tikhonov_sobolev_dp``
     - Regularization
     - `noise_level`, `delta`, `penalty` (sobolev/curvature/identity), `alpha_range`, `max_iter`
     - —
     - Tikhonov + generalized discrepancy principle (port of Ogorodnikov 2024 sections 3/5, ``alfaFinder()``): discrete Sobolev ``W_2^1`` penalty with ``alpha*`` selected as the root of ``rho(alpha) = ||Az-b||^2 - delta^2`` (article eq. 3.8); the monotone discrepancy is bracketed on a log10 grid and refined by Brent's method; status codes mirror ``FFinder`` IERR (0/1/2); reports ``alpha``, ``discrepancy_status``, ``dp_converged``; standalone ``alpha_finder_generalized_discrepancy`` exported for reuse
   * - 100
     - ``unfold_cuqi``
     - Bayesian / MCMC
     - `sampler` (pcn/cwmh/ula/mala/nuts/gibbs/gibbs_nuts), `prior` (gmrf/ou), `gmrf_order`, `lengthscale`, `noise_level`, `hierarchical`, `delta_alpha`, `delta_beta`, `n_samples`, `n_burnin`, `thin`, `chains`, `scale`, `max_depth`, `step_size`, `credible_level`
     - cuqipy (optional)
     - Full Bayesian unfolding with CUQIpy (DTU, uncertainty quantification for inverse problems): log-spectrum model with GMRF (order 1/2) or Ornstein-Uhlenbeck Gaussian prior anchored on an NNLS data-driven center; posterior explored by pCN, component-wise MH, (M)ALA, NUTS or hierarchical HybridGibbs with a conjugate Gamma hyperprior; returns posterior mean spectrum, per-bin std, configurable HPD credible intervals and ESS / Gelman-Rubin R-hat / acceptance-rate diagnostics under ``cuqi_stats``. See :doc:`cuqi_bayes`.
   * - 101
     - ``unfold_interval``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`
     - —
     - Guaranteed spectrum bounds via interval linear programming: for each energy bin solves the min/max LP subject to ``b_lo <= Ax <= b_hi``, ``x >= 0`` and an optional total-variation bound; returns ``spectrum_lower`` / ``spectrum_upper``
   * - 102
     - ``unfold_interval_tol``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`, `max_iter`, `tol`, `drop_infeasible`, `functional` (tol/uss), `variativity`, `weights`
     - —
     - Shary's recognizing functional maximized exactly by one LP (``tolprog``): ``max tau`` s.t. ``|Ax - mid(b)| + tau <= rad(b)``, ``x >= 0``; the pseudo-solution ``x_pseudo`` and ``tol_max`` come with ``generators`` (active rows — an outlier detector), the sorted ``generators_profile`` of all generator values (ascending, tolsolvty-style) and optional ``drop_infeasible`` removal of the least-covering readings; positive ``weights`` set the value of each reading in the functional; ``functional="uss"`` switches the quantifier to the united set; ``variativity=True`` adds the SEV X-variativity scalar
   * - 103
     - ``unfold_interval_posterior``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`, `n_samples`, `normalize`, `random_state`
     - —
     - Posterior interval analysis: guaranteed componentwise LP bounds over the information set plus a Monte-Carlo cloud of extreme points (``n_samples`` random non-negative objectives maximized over the set) giving the empirical inner envelope ``spectrum_mc_lower`` / ``spectrum_mc_upper`` and per-bin mean/std; envelope and spread tighten the practical picture (the MC envelope is an inner approximation, marked ``posterior_mc_inner``)
   * - 104
     - ``unfold_interval_intvalpy``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`, `method` (rohn/shary), `normalize`, `regularization`
     - intvalpy (optional, ``bssunfold[intvalpy]``)
     - Interval analysis via the ``intvalpy`` package: pseudo-solution from ``Tol.maximize`` plus LP bounds per variable; falls back to the pseudo-solution as best approximation when the tolerance set is empty (``tol_max < 0``); reports ``tol_max``, ``x_pseudo``, ``n_iter``, ``n_calls``, ``exit_code``, ``method``
   * - 105
     - ``unfold_interval_center``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`, `weights`
     - —
     - Center of uncertainty (Askerkin & Sukhanov): guaranteed 2n-LP bounds and their center; when the readings are incompatible (empty information set) a second LP minimizes the weighted total widening ``sum(gamma_i * eps_i)`` of the corridors — quantifying incompatibility per reading (``epsilon``, ``incompatibility``) — and the bounds are rebuilt from the repaired intervals
   * - 106
     - ``unfold_interval_pia``
     - Interval analysis
     - `tv_bound`, `reading_uncertainties`, `noise_level`, `norm` (inf/one), `weights`, `compute_bounds`
     - —
     - Simple interval approximation (PIA, Rutkowski): one LP minimizing the Chebyshev or weighted-L1 distance of the folded readings to the interval corridors — a robust point estimate also for incompatible data; reports per-reading ``distances``, ``max_distance``, ``total_distance`` (zero for compatible readings); ``compute_bounds=True`` adds the componentwise hull
   * - 107
     - ``unfold_interval_matrix``
     - Interval analysis
     - `reading_uncertainties`, `noise_level`, `sensitivity_uncertainties`, `A_lo`, `A_hi`, `tv_bound`, `functional` (tol/uss), `inner_box`, `variativity`
     - —
     - Interval response matrix: propagates uncertainty of the response functions themselves (``sensitivity_uncertainties`` per sphere or explicit ``A_lo``/``A_hi``) through Rohn's componentwise external estimate of the tolerable solution set (system 4.36 in split variables), with the united-set variant, the Khlebnikov inner box for small systems (``inner_box``, n <= 10) and SEV X-variativity
   * - 108
     - ``unfold_interval_regularization``
     - Interval analysis
     - `reading_uncertainties`, `noise_level`, `tau`, `inflation` (shift/relative), `tv_bound`, `functional` (tol/uss), `inner_box`, `tau_grid`, `smoothing` (none/variation/curvature), `face_slack`
     - —
     - Interval regularization of the point response matrix (Shary 2017 — a Lavrentiev shift in all directions at once): embeds ``A`` into the family ``A +- tau I`` (``inflation="shift"``) or ``A +- tau |a_ij|`` (``"relative"``) and takes the exact LP maximizer of Tol as the regularized spectrum (``spectrum`` is the pseudo-solution); ``tau = 0`` recovers the Chebyshev solution of the point system; widening shrinks the tolerable set and expands the united one; ``tau_grid`` sweeps the reserve/fit trade-off; the argmax is an LP vertex (spiky), so ``smoothing="variation"``/``"curvature"`` replace it by a smooth representative of the same max-Tol face (one extra LP, ``tol_max`` unchanged, ``face_slack`` relaxes the face)
   * - 109
     - ``unfold_vasin``
     - Regularization
     - `alpha`, `mu` (Holder exponent), `data_norm` (linf/l2), `weights` (relative/None/array), `solver`
     - —
     - Holder-space regularization (Vasin & Serazhitnikova 2010): Tikhonov functional with the non-differentiable stabilizer ``1/2 sum_j h_j x_j^2 + ||x||_inf + max_ij |x_i-x_j|/d_ij^mu`` and a Chebyshev discrepancy, minimized exactly through its epigraph (SOC) form; the non-smooth penalty is cheap for jumps, so steep spectral flanks survive where a quadratic penalty smears them; ``mu`` is the shape knob (``mu -> 0`` = oscillation penalty, ``mu = 1`` = Lipschitz) and ``alpha`` is inert while a non-negative exact fit exists
   * - 110
     - ``unfold_fisher_information``
     - Regularization
     - `alpha`, `derivative_order`, `w_max`, `max_iterations`, `tolerance`, `damping`
     - —
     - Minimum Fisher Information (MFI, Miksuta-Michalik et al. 2026, JT-60SA activation study): Tikhonov-form penalty whose operator is the solution-dependent Fisher information matrix ``B^T W B`` with weights ``1/f_i`` capped at ``w_max``; iterated to a fixed point from a positive initial guess (flat default), reporting ``iterations``/``converged``; the ``1/f`` weighting suppresses spurious structure in low-flux bins; ``alpha = 0`` reduces to clipped least squares
   * - 111
     - ``unfold_nonextensive``
     - Parametric
     - `initial_params`, `initial_spectrum`, `search` (global/local), `ga_popsize`, `ga_maxiter`, `ga_tol`, `ga_polish`, `lm_max_nfev`, `relative`
     - —
     - Non-extensive (Tsallis) parametric unfolding (ZhangSun et al. 2026): a three-component q-exponential spectrum ``C exp_q(-(beta E^{-1/2} + g E)) E^{-n}`` (thermal/intermediate/fast, fifteen parameters, ``E`` in eV) fitted to the readings by minimizing the sum of squared relative deviations; ``search="global"`` runs a differential-evolution search plus a bounded least-squares refinement (the paper's 1stOpt analogue), ``search="local"`` refines only from the start; an ``initial_spectrum`` is first fitted to eq. (8) to provide an informed start; ``q -> 1`` recovers the Boltzmann-Gibbs exponential



.. note::

   **Common parameters** shared by most methods:
   ``readings``, ``initial_spectrum``, ``calculate_errors``, ``noise_level``,
   ``n_montecarlo``, ``variance_reduction`` (``none``/``antithetic``/``control``/``both``
   — variance-reduced Monte-Carlo uncertainty), ``save_result``,
   ``random_state``.

   See the :ref:`genindex` or :doc:`detector` for complete API signatures.

Regularization Parameter Selection
-----------------------------------

Nine automatic regularization parameter selection methods are available via
:func:`bssunfold.core.regularization.select_regularization_parameter`:

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Method key
     - Reference
     - Description
   * - ``'lcurve'``
     - Hansen 1992
     - L-curve corner heuristic (max distance from chord in log-log)
   * - ``'gcv'``
     - Golub et al. 1979
     - Generalized Cross Validation (minimises GCV function)
   * - ``'dp'``
     - Morozov 1966
     - Discrepancy principle (residual ≈ noise level)
   * - ``'cosine'``
     - —
     - Maximises cosine similarity to a reference spectrum
   * - ``'quasi_optimality'``
     - Hochstenbach & Reichel 2015
     - Minimises the noise component in the SVD basis
   * - ``'ncp'``
     - —
     - Normalized Cumulative Periodogram: KS-test on residual whiteness
   * - ``'snr'``
     - —
     - Maximises signal-to-noise ratio in the Tikhonov solution
   * - ``'weighted_gcv_poisson'``
     - —
     - GCV with Poisson variance weights for heteroscedastic noise
   * - ``'kfold_cv'``
     - —
     - K-fold cross-validation; noise-independent alternative to GCV

Built-in Response Functions
---------------------------

7 response function datasets are included as Python dicts, importable from the
package root:

.. list-table:: Built-in RF datasets
   :header-rows: 1
   :widths: 12 20 12 15 30

   * - Dataset
     - Source
     - Detectors
     - Energy Range
     - Notes
   * - ``RF_GSF``
     - GSF (Germany)
     - 10 (0in–18in)
     - 1e-9 – 631 MeV
     - Standard range
   * - ``RF_PTB``
     - PTB (Germany)
     - 15 (0in–18in)
     - 1e-9 – 631 MeV
     - Standard range
   * - ``RF_LANL``
     - LANL (USA)
     - 11 (3in–18in)
     - 1e-9 – 631 MeV
     - Includes Pb-shielded (9inPb, 12inPb, 18inPb)
   * - ``RF_JINR``
     - JINR (Dubna)
     - 9 (0in–12in)
     - 1e-9 – 631 MeV
     - Includes Cd-covered (Cd0in) and Pb-shielded (10inPb)
   * - ``RF_FERMILAB``
     - Fermilab (USA)
     - 8 (0in–18in)
     - 1e-9 – 631 MeV
     - Standard range
   * - ``RF_EURADOS``
     - EURADOS round-robin
     - 13 (0in–12in)
     - 1e-9 – 20 MeV
     - Narrower range; includes Cd2in, 3.5in, 4.5in
   * - ``RF_IHEP``
     - IHEP (Protvino)
     - 12 (0in–18in)
     - 1e-9 – 2000 MeV
     - Wider range; includes 15in

.. warning::

   ``RF_EURADOS`` max energy is 20 MeV and ``RF_IHEP`` max energy is 2000 MeV,
   compared to 631 MeV for the other datasets. Use caution when comparing
   results across datasets with different energy ranges.

.. code-block:: python

   from bssunfold import Detector, RF_JINR

   detector = Detector(RF_JINR)
   result = detector.unfold_cvxpy(readings, regularization=1e-4)


Dose Conversion Coefficients
----------------------------

4 dose conversion coefficient datasets are included for flexible dose rate
calculations. The default is ICRP-116 effective dose.

.. list-table:: Dose conversion coefficient datasets
   :header-rows: 1
   :widths: 20 15 25 20 20

   * - Dataset
     - Standard
     - Quantities
     - Energy Range
     - Notes
   * - ``ICRP116`` (default)
     - ICRP-116
     - AP, PA, LLAT, RLAT, ISO, ROT
     - 1e-9 – 631 MeV
     - Standard range
   * - ``ICRP74_effective``
     - ICRP-74
     - AP, PA, RLAT, ROT, ISO
     - 1e-9 – 398 MeV
     - Effective dose
   * - ``NRB99_2009_effective``
     - NRB99-2009
     - AP, ISO
     - 25 eV – 20 MeV
     - Limited range
   * - ``ICRP74_operational``
     - ICRP-74
     - ADE, PDE0, PDE45, PDE60, PDE75
     - 1e-9 – 398 MeV
     - Operational quantities

.. warning::

   ``NRB99_2009_effective`` covers a limited energy range (25 eV – 20 MeV).
   Values outside this range are set to zero during interpolation.

.. code-block:: python

   from bssunfold import Detector, get_coefficients, interpolate_coefficients

   # Set on Detector (affects all subsequent unfolds)
   detector = Detector(cc_type="ICRP74_effective")

   # Change after creation
   detector.set_dose_coefficients("ICRP74_operational")

   # Get coefficients directly for custom use
   cc = get_coefficients("NRB99_2009_effective")
   cc_interp = interpolate_coefficients(cc, detector.E_MeV)


Spectrum Comparison Metrics
---------------------------

41 metrics organised into 9 categories: 27 simple pairwise metrics
(entropy, distribution, correlation, error, similarity, chi-squared,
statistical) implemented with pure NumPy/SciPy, plus EURADOS-style
integral quantities and spectral diagnostics that are computed
automatically when an energy grid is available (Gomez-Ros et al. 2022).

.. mermaid::

   graph TD
       A["Comparison Metrics"] --> B["Entropy"]
       A --> C["Distribution"]
       A --> D["Correlation"]
       A --> E["Error"]
       A --> F["Similarity"]
       A --> G["Chi-squared"]
       A --> H["Statistical"]
       A --> I["Integral"]
       A --> J["Spectral Diagnostics"]

       B --> B1["kl_divergence"]
       B --> B2["cross_entropy"]
       B --> B3["entropy_difference_percent"]

       C --> C1["wasserstein_dist"]
       C --> C2["energy_dist"]
       C --> C3["kolmogorov_smirnov_stat"]

       D --> D1["pearson_r"]
       D --> D2["spearman_r"]

       E --> E1["mean_squared_error"]
       E --> E2["root_mean_squared_error"]
       E --> E3["mean_absolute_error"]
       E --> E4["mape"]
       E --> E5["r2_score"]
       E --> E6["max_error"]
       E --> E7["median_absolute_error"]

       F --> F1["cosine_similarity"]
       F --> F2["mmd_rbf"]
       F --> F3["total_flux_ratio"]
       F --> F4["spectral_shape_similarity"]

       G --> G1["chi_squared"]
       G --> G2["g_test"]
       G --> G3["freeman_tukey"]
       G --> G4["cressie_read"]

       H --> H1["anderson_darling"]
       H --> H2["wilcoxon_test"]
       H --> H3["mannwhitneyu_test"]
       H --> H4["standardized_mean_difference"]

       I --> I1["fluence_averaged_energy"]
       I --> I2["energy_group_fluence"]
       I --> I3["dose_averaged_energy"]
       I --> I4["ambient_dose_equivalent_rate"]

       J --> J1["fluence_difference_percent"]
       J --> J2["energy_group_fluence_diff"]
       J --> J3["dose_difference_percent"]
       J --> J4["fluence_averaged_energy_diff"]
       J --> J5["dose_averaged_energy_diff"]
       J --> J6["log_lethargy_correlation"]
       J --> J7["peak_location_error"]
       J --> J8["peak_width_error"]
       J --> J9["dose_weighted_error"]
       J --> J10["response_matrix_consistency"]

       style A fill:#4a90d9,color:#fff

Metrics Reference
~~~~~~~~~~~~~~~~~

.. list-table:: Complete metrics reference
   :header-rows: 1
   :widths: 5 6 12 5

   * - Category
     - Metric Key
     - Description
     - Range
   * - Entropy
     - ``kl_divergence``
     - Kullback-Leibler divergence D_KL(p‖q)
     - [0, ∞)
   * -
     - ``cross_entropy``
     - Cross-entropy H(p,q) = -∑p·log(q)
     - [0, ∞)
   * -
     - ``entropy_difference_percent``
     - Relative cross-entropy excess (%)
     - [0, ∞)
   * - Distribution
     - ``wasserstein_dist``
     - Earth mover's / Wasserstein distance
     - [0, ∞)
   * -
     - ``energy_dist``
     - Energy distance between distributions
     - [0, ∞)
   * -
     - ``kolmogorov_smirnov_stat``
     - Kolmogorov-Smirnov D-statistic
     - [0, 1]
   * - Correlation
     - ``pearson_r``
     - Pearson correlation coefficient
     - [-1, 1]
   * -
     - ``spearman_r``
     - Spearman rank correlation
     - [-1, 1]
   * - Error
     - ``mean_squared_error``
     - Mean squared error
     - [0, ∞)
   * -
     - ``root_mean_squared_error``
     - Root mean squared error
     - [0, ∞)
   * -
     - ``mean_absolute_error``
     - Mean absolute error
     - [0, ∞)
   * -
     - ``mape``
     - Mean absolute percentage error (%)
     - [0, 100]
   * -
     - ``r2_score``
     - R² (coefficient of determination)
     - (-∞, 1]
   * -
     - ``max_error``
     - Maximum residual error
     - [0, ∞)
   * -
     - ``median_absolute_error``
     - Median absolute error
     - [0, ∞)
   * - Similarity
     - ``cosine_similarity``
     - Cosine similarity cos(θ)
     - [0, 1]
   * -
     - ``mmd_rbf``
     - Maximum Mean Discrepancy (RBF kernel)
     - [0, ∞)
   * -
     - ``total_flux_ratio``
     - Ratio of total fluxes sum(p)/sum(q)
     - (0, ∞)
   * -
     - ``spectral_shape_similarity``
     - Similarity of normalized spectral shapes
     - [0, 1]
   * - Chi-squared
     - ``chi_squared``
     - Pearson's chi-squared statistic
     - [0, ∞)
   * -
     - ``g_test``
     - G-test (log-likelihood ratio)
     - [0, ∞)
   * -
     - ``freeman_tukey``
     - Freeman-Tukey statistic
     - [0, ∞)
   * -
     - ``cressie_read``
     - Cressie-Read power divergence
     - [0, ∞)
   * - Statistical
     - ``anderson_darling``
     - Anderson-Darling k-sample statistic
     - [0, ∞)
   * -
     - ``wilcoxon_test``
     - Wilcoxon signed-rank test statistic
     - [0, ∞)
   * -
     - ``mannwhitneyu_test``
     - Mann-Whitney U test statistic
     - [0, ∞)
   * -
     - ``standardized_mean_difference``
     - Cohen's d (standardized mean difference)
     - (-∞, ∞)
   * - EURADOS Integral
     - ``fluence_averaged_energy``
     - Fluence-averaged energy ⟨E⟩, single spectrum (MeV)
     - [0, ∞)
   * -
     - ``energy_group_fluence``
     - Fluence rate per energy group (thermal/epithermal/fast), single spectrum
     - [0, ∞)
   * -
     - ``dose_averaged_energy``
     - H*(10)-averaged energy ⟨E⟩_H, single spectrum (MeV)
     - [0, ∞)
   * -
     - ``ambient_dose_equivalent_rate``
     - Ambient dose equivalent rate H*(10), single spectrum
     - [0, ∞)
   * - Spectral Diagnostics
     - ``fluence_difference_percent``
     - Relative difference in total fluence (%)
     - [0, ∞)
   * -
     - ``energy_group_fluence_diff``
     - Fluence rate difference per energy group (%)
     - [0, ∞)
   * -
     - ``dose_difference_percent``
     - Relative difference in ambient dose equivalent H*(10) (%)
     - [0, ∞)
   * -
     - ``fluence_averaged_energy_diff``
     - Difference in fluence-averaged energy (%)
     - [0, ∞)
   * -
     - ``dose_averaged_energy_diff``
     - Difference in H*(10)-averaged energy (%)
     - [0, ∞)
   * -
     - ``log_lethargy_correlation``
     - Pearson correlation in log(E)·Φ(E) coordinates
     - [-1, 1]
   * -
     - ``peak_location_error``
     - Relative error in peak location (%)
     - [0, ∞)
   * -
     - ``peak_width_error``
     - Relative error in FWHM (%)
     - [0, ∞)
   * -
     - ``dose_weighted_error``
     - Dose-weighted mean squared error
     - [0, ∞)
   * -
     - ``response_matrix_consistency``
     - Consistency of unfolded spectrum with measured readings (χ²)
     - [0, ∞)

The 27 simple metrics are always available. The EURADOS integral quantities
and spectral diagnostics additionally require an energy grid and, for the
dose-related entries, the packaged ICRP-116 conversion coefficients.


Performance
-----------

All iterative solvers use Numba JIT-compiled inner loops when numba is installed
(including Landweber and D'Agostini Bayes), with automatic fallback to pure Python.

.. list-table:: Benchmark results (60-bin grid, 500 iterations, macOS arm64)
   :header-rows: 1
   :widths: 20 15 15 15

   * - Solver
     - Before
     - After
     - Speedup
   * - Doroshenko
     - 40.6 ms
     - 0.8 ms
     - **50x**
   * - Kaczmarz
     - 1.4 ms
     - 0.1 ms
     - **14x**
   * - MLEM
     - 2.7 ms
     - 0.4 ms
     - **7x**
   * - GRAVEL
     - ~2 ms
     - 0.6 ms
     - **3x**
   * - Landweber
     - 2.8 ms
     - 0.23 ms
     - **12x**
   * - Bayes (D'Agostini)
     - 7.9 ms
     - 0.36 ms
     - **22x**
   * - cvxpy
     - 84 ms
     - 78 ms
     - ~1x (external solver)
   * - qpsolvers
     - 1.7 ms
     - 1.6 ms
     - ~1x (external solver)

Install numba for the best performance:

.. code-block:: bash

   pip install bssunfold[numba]

The JIT functions are defined in :mod:`bssunfold.core._numba_jit` and use
``@njit(cache=True)`` for automatic disk caching of compiled code.
