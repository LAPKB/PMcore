//! PMcore is a framework for developing and running population pharmacokinetic algorithms.
//!
//! # Algorithm Types
//!
//! ## Non-Parametric Algorithms
//! Represent the population distribution as a discrete set of support points with associated weights.
//! - NPAG (Non-Parametric Adaptive Grid)
//! - NPOD (Non-Parametric Optimal Design)
//! - NPMAP (Maximum a posteriori reweighting)
//!
//! ## Parametric algorithms
//! SAEM estimates population parameters and the distribution of individual
//! effects for deterministic analytical and ODE models.
//!
//! # Public Interface
//!
//! PMcore centers on the estimation interface in [estimation]. Models are defined in
//! [model], configured with [estimation::EstimationProblem], and then executed with the
//! selected algorithm.
//!
//! # Data format
//!
//! PMcore is heavily linked to [pharmsol], which provides the data structures and routines for handling
//! pharmacokinetic data. The data is stored in a [pharmsol::Data] structure, and can either be read
//! from a CSV file, using `pharmsol::data::parse_pmetrics::read_pmetrics`, or created dynamically
//! using the [pharmsol::data::builder::SubjectBuilder].
//!

/// Provides the various algorithms used within the framework
pub mod algorithms;

/// Estimation problems and the non-parametric and parametric fitting families.
pub mod estimation;

/// Model-domain types: parameters, parameter spaces, and metadata.
pub mod model;

/// Result and summary types shared across algorithms.
pub mod results;

/// Logging utilities.
pub mod logs;

// Re-export commonly used items
pub use anyhow::Result;
pub use std::collections::HashMap;

#[allow(deprecated)]
pub use estimation::{
    AssayErrorModel, AssayErrorModels, ConditionalCurvatureDiagnostics,
    ConditionalCurvatureRegularization, ConditionalCurvatureStatus,
    ConditionalCurvatureUnavailableReason, ConditionalModeMetadata, CovariateEffect,
    CovariateEffectFamily, CovariateEstimate, CovariateGlsProblem, CovariateModel,
    CovariateMstepError, CovariateValidationError, ErrorPoly, EtaMapShrinkage,
    EtaPosteriorMeanShrinkage, JointLatentCoordinate, JointLatentCoordinateKind, KappaMapShrinkage,
    KappaPosteriorMeanShrinkage, MarginalLikelihoodConfig, MarginalLikelihoodDiagnostics,
    MarginalLikelihoodFailureReason, MarginalLikelihoodMethod, MarginalLikelihoodProposal,
    MarginalLikelihoodStatus, MarginalLikelihoodSubjectFailure, NormalDistributionError,
    ParametricConstraint, ProposalScaleSource, ResidualErrorModel, ResidualErrorModels,
    ShrinkageDiagnostics, ShrinkageUnavailableReason, ShrinkageValue, SubjectCovariateDesign,
    SubjectCovariateValue, SubjectPopulationParameters,
};

/// Dose optimization and forecasting (BestDose).
pub mod bestdose;

/// SDE-based Inter-Occasion Variability optimization.
pub mod iov;

/// A collection of commonly used items to simplify imports.
pub mod prelude {
    pub use super::logs::Logger;
    pub use super::HashMap;
    pub use super::Result;
    pub use crate::algorithms;
    pub use crate::algorithms::Algorithm;

    pub use crate::estimation::NonParametric;
    pub use crate::estimation::Parametric;
    #[allow(deprecated)]
    pub use crate::estimation::{
        AssayErrorModel, AssayErrorModels, ConditionalCurvatureDiagnostics,
        ConditionalCurvatureRegularization, ConditionalCurvatureStatus,
        ConditionalCurvatureUnavailableReason, ConditionalModeMetadata, CovarianceStabilityConfig,
        CovariateEffect, CovariateEffectFamily, CovariateEstimate, CovariateGlsProblem,
        CovariateModel, CovariateMstepError, CovariateValidationError, ErrorModels, ErrorPoly,
        EstimationProblem, EtaMapShrinkage, EtaPosteriorMeanShrinkage, FitProgress, Iov,
        JointLatentCoordinate, JointLatentCoordinateKind, KappaMapShrinkage,
        KappaPosteriorMeanShrinkage, LugsailConfig, MarginalLikelihoodConfig,
        MarginalLikelihoodDiagnostics, MarginalLikelihoodFailureReason, MarginalLikelihoodMethod,
        MarginalLikelihoodProposal, MarginalLikelihoodStatus, MarginalLikelihoodSubjectFailure,
        MarkovSimulationVarianceConfig, NcnpagConfig, NonParametricAlgorithm,
        NonparametricCycleProgress, NormalDistributionError, NpagConfig, NpmapConfig, NpodConfig,
        Omega, OperationalConvergenceConfig, ParametricAlgorithm, ParametricConstraint,
        ParametricErrorModel, ParametricErrorModels, ParametricPrior, ProposalScaleSource,
        ResidualErrorModel, ResidualErrorModels, SaemConfig, SaemEstimatorPolicy, SaemixMcmcConfig,
        ShrinkageDiagnostics, ShrinkageUnavailableReason, ShrinkageValue, SubjectCovariateDesign,
        SubjectCovariateValue, SubjectMarginalLikelihoodDiagnostics, SubjectPopulationParameters,
    };

    pub use crate::model::parameter_space::{
        BoundedParameter, Parameter, ParameterScale, ParameterSpace, UnboundedParameter,
    };

    pub use crate::algorithms::nonparametric::{CycleFlow, FitController, FitObserver};
    pub use crate::algorithms::parametric::{
        CycleFlow as ParametricCycleFlow, FitController as ParametricFitController,
        FitObserver as ParametricFitObserver, NumericalFailure, NumericalFailurePhase,
        ParametricFitSnapshot,
    };
    pub use crate::estimation::nonparametric::{
        CycleLog, NPCycle, NPPredictions, NonParametricResult, Posterior, Psi, Theta, Weights,
    };
    pub use crate::iov::{DiffusionConfig, DiffusionOptimize, DiffusionResult};
    pub use crate::model::{EquationMetadataSource, ModelMetadata};
    pub use crate::results::{
        CovarianceCycleUpdateDiagnostics, CovarianceCycleUpdateOutcome,
        CovarianceTrialRejectionReason, CovarianceUpdateNotAttemptedReason,
        CovarianceUpdateRejectionReason, DiagnosticTraceCoordinate, FitResult, FitSummary,
        IndividualEffectRow, IndividualParameterRow, IndividualSummary,
        InformationCriteriaDiagnostics, InformationCriteriaParameterCount, InformationCriteriaRow,
        InformationCriteriaSampleSizeConvention, InformationCriteriaStatus,
        InformationCriteriaUnavailableReason, IterationRow, MarginalLikelihoodRow,
        MarkovSimulationVarianceChainDiagnostics, MarkovSimulationVarianceDiagnostics,
        MarkovSimulationVarianceStatus, OccasionKappaEstimate, OmegaRow,
        OperationalConvergenceCheck, OperationalConvergenceCriterion,
        OperationalConvergenceCriterionStatus, OperationalConvergenceDiagnostics,
        OperationalConvergenceOutcome, ParameterSummary, ParametricResult, ParametricResultRecord,
        ParametricResultTables, ParametricSourceCovariance, ParametricSourceEffect,
        ParametricSourceMetadata, ParametricSourceParameter, ParametricSourceResidual,
        ParametricWarning, ParametricWarningRecord, PopulationParameterRow, PopulationSummary,
        PopulationUncertaintyDiagnostics, PopulationUncertaintyRegularization,
        PopulationUncertaintyStatus, PopulationUncertaintyUnavailableReason, PredictionRow,
        RankDiagnosticStatus, RankMixingDiagnostic, RankMixingDiagnostics,
        ResidualCycleDiagnostics, ResidualErrorEstimate, ResidualErrorRow, SaemCycleDiagnostics,
        SaemEstimatorMetadata, SaemMcmcKernel, SaemMcmcKernelDiagnostics, SaemPhase, StatisticRow,
        SubjectConditionalMode, SubjectEtaEstimate,
    };

    // pharmsol: re-export the crate itself and its curated prelude.
    pub use pharmsol;
    pub use pharmsol::prelude::*;

    // Items required by downstream code that are not part of `pharmsol::prelude`.
    pub use pharmsol::equation::Predictions;
    pub use pharmsol::optimize::effect::{estimate_effect_2, estimate_effect_3};
    pub use pharmsol::{ODE, SDE};

    // Organized submodules mirroring pharmsol's grouping.
    pub mod simulator {
        pub use pharmsol::prelude::simulator::*;
    }
    pub mod data {
        pub use pharmsol::prelude::data::*;
    }
    pub mod models {
        pub use pharmsol::prelude::models::*;
    }

    // macros
    pub use pharmsol::{fa, fetch_cov, fetch_params, lag};
}
