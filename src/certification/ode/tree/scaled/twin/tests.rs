use super::*;
use crate::prelude::{Coefficient, Data, ErrorPoly, ObservationModel, ObservationModels, Subject};
use pharmsol::SubjectBuilderExt;
#[test]
fn scale_split_respects_zero_and_honors_relative_width() {
    let pick = super::super::scale_axis;
    let mut bounds = vec![(0., 2.), (1., 16.)];
    assert_eq!(pick(&bounds, [0, 1]), Some((0, 1.)));
    bounds[0] = (1., 1_f64.next_up());
    assert_eq!(pick(&bounds, [0, 1]), Some((1, 4.)));
    bounds[1] = (0., 0.);
    assert_eq!(pick(&bounds, [0, 1]), None);
}

#[test]
fn charge_an_unresolved_scale_root() -> Result<()> {
    let source = r#"
name = explosive_scale
kind = ode
params = v, r, k
states = x
outputs = lead, second
dx(x) = bolus(iv)-k*x
out(lead) = 1.0e150*x/v
out(second) = 1.0e150*x/(v*r)
"#;
    let mut err = ObservationModels::new();
    for label in ["lead", "second"] {
        err = err.add(
            label,
            ObservationModel::AssayAdditive {
                poly: ErrorPoly::new(1., 0., 0., 0.),
                lambda: Coefficient::Fixed(0.),
            },
        )?;
    }
    let data = Data::new(vec![Subject::builder("p")
        .bolus(0.0, 1.0, "iv")
        .observation(1., 1., "lead")
        .observation(1., 1., "second")
        .build()]);
    let model = crate::regions::RegionalModel::new(source, &data, &err, Default::default())?;
    let circuit = model.ode_circuit()?.unwrap();
    let physical = [(1e-170, 1.), (0.5, 2.), (0.125, 0.25)];
    let scale = OdeScaling {
        pivot: 0,
        partners: vec![],
    };
    let domain = scale.transform(&physical)?;
    let group = Group::detect(&circuit, &domain, 0, &[]).unwrap();
    let coords = Coordinates::new(&physical, &scale, &domain, 1, None, None).unwrap();
    let root = Task {
        cached: (),
        cell: coords.domain.clone(),
        upper: f64::INFINITY,
        windows: None,
        hint: None,
        depth: 0,
        serial: 0,
    };
    let work = Search {
        original: &circuit,
        circuit: &circuit,
        companion: None,
        coords,
        group: &group,
        q: &[I::ZERO],
        goal: 0.,
        weights: &[1.; 3],
        linear: scale.clone(),
    };
    let result = work.step(root, 1, false)?;
    assert_eq!(result.work.screens, 1);
    assert_eq!(result.task.upper, f64::INFINITY);
    assert!(matches!(result.cut, Some((0 | 1, _))));
    assert_eq!(result.work.checks, 1);
    Ok(())
}
