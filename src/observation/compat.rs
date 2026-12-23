//! Import existing inputs and preserve assay-only fit archives and fingerprints.
use super::{Coefficient, ObservationError, ObservationModel, ObservationModels};
use crate::observation::{
    AssayErrorModel, AssayErrorModels, Factor, ResidualErrorModel, ResidualErrorModels,
};

impl From<Factor> for Coefficient {
    fn from(value: Factor) -> Self {
        match value {
            Factor::Fixed(x) => Self::Fixed(x),
            Factor::Variable(x) => Self::Estimate(x),
        }
    }
}

impl From<AssayErrorModel> for ObservationModel {
    fn from(model: AssayErrorModel) -> Self {
        match model {
            AssayErrorModel::Additive { poly, lambda } => ObservationModel::AssayAdditive {
                poly,
                lambda: lambda.into(),
            },
            AssayErrorModel::Proportional { poly, gamma } => ObservationModel::AssayProportional {
                poly,
                gamma: gamma.into(),
            },
            AssayErrorModel::None => ObservationModel::PredictOnly,
        }
    }
}

impl From<AssayErrorModels> for ObservationModels {
    fn from(models: AssayErrorModels) -> Self {
        // The legacy container is also used to construct historical cycle
        // records. Transfer it losslessly. Estimation validates before use.
        let mut out = Self::new();
        for (label, model) in models.iter() {
            let model = ObservationModel::from(model.clone());
            out.models.insert(label.clone(), model);
        }
        out.refresh();
        out
    }
}

impl TryFrom<&AssayErrorModels> for ObservationModels {
    type Error = ObservationError;

    fn try_from(models: &AssayErrorModels) -> Result<Self, Self::Error> {
        let out = Self::from(models.clone());
        out.check()?;
        Ok(out)
    }
}

impl ObservationModels {
    // This subset exists solely for callers that still consume assay models.
    // Code that needs to score data must use the full declaration.
    pub(crate) fn assays(&self) -> &AssayErrorModels {
        self.assays.get_or_init(|| {
            let factor = |c| match c {
                Coefficient::Fixed(x) => Factor::Fixed(x),
                Coefficient::Estimate(x) => Factor::Variable(x),
            };
            let mut out = AssayErrorModels::new();
            for (label, model) in self.iter() {
                let assay = match *model {
                    ObservationModel::AssayAdditive { poly, lambda } => AssayErrorModel::Additive {
                        poly,
                        lambda: factor(lambda),
                    },
                    ObservationModel::AssayProportional { poly, gamma } => {
                        AssayErrorModel::Proportional {
                            poly,
                            gamma: factor(gamma),
                        }
                    }
                    ObservationModel::PredictOnly => AssayErrorModel::None,
                    _ => continue,
                };
                out = out.add(label, assay).expect("unique output labels");
            }
            out
        })
    }

    #[cfg(feature = "npbb")]
    pub(crate) fn require_assays(&self) -> anyhow::Result<&AssayErrorModels> {
        let assays = self.assays();
        anyhow::ensure!(
            assays.len() == self.models.len(),
            "NPBB and likelihood bounds require fixed assay models for all fitted outputs"
        );
        Ok(assays)
    }

    pub(crate) fn serialize_fit<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::Serialize;
        let assays = self.assays();
        if assays.len() == self.models.len() {
            assays.serialize(serializer)
        } else {
            self.serialize(serializer)
        }
    }
}

/// Import the current residual coefficients as fixed values. The legacy
/// exponential model expects already log-transformed data and predictions.
/// For measurements on the original scale, declare a lognormal model explicitly.
impl TryFrom<&ResidualErrorModels> for ObservationModels {
    type Error = ObservationError;

    fn try_from(models: &ResidualErrorModels) -> Result<Self, Self::Error> {
        models.iter().try_fold(Self::new(), |out, (label, model)| {
            out.add(label, ObservationModel::from(*model))
        })
    }
}

impl From<ResidualErrorModel> for ObservationModel {
    fn from(model: ResidualErrorModel) -> Self {
        use Coefficient::Fixed;
        match model {
            ResidualErrorModel::Constant { a } | ResidualErrorModel::Exponential { sigma: a } => {
                ObservationModel::Constant { sd: Fixed(a) }
            }
            ResidualErrorModel::Proportional { b } => {
                ObservationModel::Proportional { fraction: Fixed(b) }
            }
            ResidualErrorModel::Combined { a, b } => ObservationModel::Combined {
                additive: Fixed(a),
                proportional: Fixed(b),
            },
        }
    }
}
