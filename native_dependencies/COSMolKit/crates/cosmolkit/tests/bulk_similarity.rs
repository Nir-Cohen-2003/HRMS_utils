use cosmolkit::{
    BulkSimilarityParams, Fingerprint, FingerprintBatch, FingerprintBatchOrigin, FingerprintConfig,
    FingerprintFamily, FingerprintInputCause, FingerprintInputStage, Molecule,
    MorganFingerprintParams, MorganGeneratorParams, SmilesParseParams,
    TopologicalFingerprintParams,
};
use std::error::Error;

#[test]
fn ordered_morgan_batches_forward_configuration_and_preserve_errors() {
    let config = FingerprintConfig::morgan(MorganFingerprintParams {
        generator: MorganGeneratorParams {
            radius: 1,
            fp_size: 128,
            include_chirality: true,
            ..Default::default()
        },
        from_atoms: Some(vec![0]),
        ignore_atoms: Some(vec![]),
        ..Default::default()
    });
    let smiles: Vec<String> = ["CCO", "C>>O", "C[C@H](O)F"]
        .iter()
        .map(|v| (*v).into())
        .collect();
    for jobs in [None, Some(1), Some(2)] {
        let execution = BulkSimilarityParams {
            batch_size: 1,
            n_jobs: jobs,
            ..Default::default()
        };
        let batch = FingerprintBatch::from_smiles(
            &smiles,
            &config,
            &SmilesParseParams::default(),
            &execution,
        )
        .unwrap();
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.valid_mask(), vec![true, false, true]);
        assert_eq!(batch.errors().len(), 1);
        let error = &batch.errors()[0];
        assert_eq!(
            (error.index(), error.stage(), error.input(), error.family()),
            (
                1,
                FingerprintInputStage::Parse,
                Some("C>>O"),
                FingerprintFamily::Morgan
            )
        );
        assert!(matches!(error.cause(), FingerprintInputCause::Parse(_)));
        assert!(error.source().is_some());
        assert_eq!(
            batch.metadata().unwrap().origin(),
            FingerprintBatchOrigin::Generated
        );
        assert_eq!(
            batch.metadata().unwrap().actual_widths(),
            &[Some(128), None, Some(128)]
        );
        let FingerprintConfig::Morgan(params) = &config else {
            unreachable!()
        };
        for index in [0, 2] {
            let scalar = Molecule::from_smiles(&smiles[index])
                .unwrap()
                .fingerprint_morgan_with_params(params, None)
                .unwrap();
            assert_eq!(batch.fingerprints()[index].as_ref(), Some(&scalar));
        }
    }
}

#[test]
fn ordinary_topological_forwarding_precomputed_provenance_and_validation() {
    let params = TopologicalFingerprintParams {
        min_path: 1,
        max_path: 3,
        fp_size: 128,
        num_bits_per_feature: 3,
        from_atoms: Some(vec![0]),
        atom_invariants: Some(vec![11, 22, 33]),
        use_bond_order: false,
        branched_paths: false,
        ..Default::default()
    };
    let config = FingerprintConfig::topological(params.clone());
    let batch = FingerprintBatch::from_smiles(
        &["CCO".into(), "C>>O".into()],
        &config,
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    let scalar = Molecule::from_smiles("CCO")
        .unwrap()
        .fingerprint_topological_with_params(&params)
        .unwrap();
    assert_eq!(batch.fingerprints()[0].as_ref(), Some(&scalar));
    assert_eq!(batch.errors()[0].stage(), FingerprintInputStage::Parse);
    let declared = FingerprintBatch::from_fingerprints(
        &[Some(scalar), None, Some(Fingerprint::new(128))],
        &config,
    )
    .unwrap();
    assert_eq!(
        declared.metadata().unwrap().origin(),
        FingerprintBatchOrigin::CallerDeclared
    );
    assert_eq!(declared.valid_mask(), [true, false, true]);
    assert_eq!(declared.errors()[0].index(), 1);
    assert_eq!(
        declared.errors()[0].stage(),
        FingerprintInputStage::MissingFingerprint
    );
    assert!(declared.errors()[0].source().is_none());
    assert!(declared.metadata().unwrap().parser().is_none());
    let bad = FingerprintConfig::topological(TopologicalFingerprintParams {
        min_path: 0,
        ..Default::default()
    });
    assert!(
        FingerprintBatch::from_smiles(&[], &bad, &Default::default(), &Default::default()).is_err()
    );
    assert!(FingerprintBatch::from_fingerprints(&[], &bad).is_err());
    let bad_morgan = FingerprintConfig::morgan(MorganFingerprintParams {
        generator: MorganGeneratorParams {
            count_simulation: true,
            count_bounds: vec![],
            ..Default::default()
        },
        ..Default::default()
    });
    assert!(
        FingerprintBatch::from_smiles(&[], &bad_morgan, &Default::default(), &Default::default())
            .is_err()
    );
    let invalid_execution = BulkSimilarityParams {
        batch_size: 0,
        ..Default::default()
    };
    assert!(
        FingerprintBatch::from_smiles(&[], &config, &Default::default(), &invalid_execution)
            .is_err()
    );
}

#[test]
fn per_molecule_generator_errors_retain_original_cause_and_slot() {
    let config = FingerprintConfig::morgan(MorganFingerprintParams {
        custom_atom_invariants: Some(vec![42]),
        ..Default::default()
    });
    let result = FingerprintBatch::from_smiles(
        &["C".into(), "CCO".into()],
        &config,
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(result.valid_mask(), [true, false]);
    assert_eq!(
        result.errors()[0].stage(),
        FingerprintInputStage::Fingerprint
    );
    assert!(matches!(
        result.errors()[0].cause(),
        FingerprintInputCause::Morgan(_)
    ));
    assert!(result.errors()[0].source().is_some());
}

#[test]
fn nondefault_morgan_calls_and_parser_settings_reach_scalar_owner() {
    use cosmolkit::MorganInvariants;
    let text = "[H]OC";
    let parser = SmilesParseParams {
        remove_hs: false,
        parse_name: false,
        ..Default::default()
    };
    let molecule = Molecule::from_smiles_with_params(text, &parser).unwrap();
    for params in [
        MorganFingerprintParams {
            invariants: MorganInvariants::Features,
            generator: MorganGeneratorParams {
                radius: 2,
                fp_size: 512,
                include_ring_membership: false,
                use_bond_types: false,
                only_nonzero_invariants: true,
                include_redundant_environments: true,
                ..Default::default()
            },
            ..Default::default()
        },
        MorganFingerprintParams {
            from_atoms: Some(vec![1]),
            ignore_atoms: Some(vec![0]),
            custom_atom_invariants: Some(vec![2, 3, 4]),
            custom_bond_invariants: Some(vec![5, 6]),
            conformer_id: 7,
            generator: MorganGeneratorParams {
                radius: 0,
                fp_size: 128,
                ..Default::default()
            },
            ..Default::default()
        },
    ] {
        let config = FingerprintConfig::morgan(params.clone());
        let batch =
            FingerprintBatch::from_smiles(&[text.into()], &config, &parser, &Default::default())
                .unwrap();
        let expected = molecule
            .fingerprint_morgan_with_params(&params, None)
            .unwrap();
        assert_eq!(batch.fingerprints()[0].as_ref(), Some(&expected));
        assert_eq!(
            batch.metadata().unwrap().family(),
            FingerprintFamily::Morgan
        );
        assert_eq!(
            batch.metadata().unwrap().to_dict()["parameters"]["generator"]["fp_size"],
            params.generator.fp_size
        );
        assert_eq!(batch.metadata().unwrap().parser(), Some(&parser));
    }
}

#[test]
fn topological_density_folding_reports_actual_owner_widths() {
    let params = TopologicalFingerprintParams {
        fp_size: 1024,
        target_density: 0.2,
        min_size: 128,
        ..Default::default()
    };
    let config = FingerprintConfig::topological(params.clone());
    let texts = ["CCO", "c1ccccc1C(=O)NCCN", "C>>O"];
    let inputs = texts
        .iter()
        .map(|text| (*text).to_string())
        .collect::<Vec<_>>();
    let batch =
        FingerprintBatch::from_smiles(&inputs, &config, &Default::default(), &Default::default())
            .unwrap();
    for index in 0..2 {
        let expected = Molecule::from_smiles(texts[index])
            .unwrap()
            .fingerprint_topological_with_params(&params)
            .unwrap();
        assert_eq!(batch.fingerprints()[index].as_ref(), Some(&expected));
        assert_eq!(
            batch.metadata().unwrap().actual_widths()[index],
            Some(expected.n_bits())
        );
    }
    assert_eq!(batch.metadata().unwrap().actual_widths()[2], None);
}

#[cfg(feature = "cap-search")]
#[test]
fn explicit_feature_pattern_invariants_reach_native_scalar_owner() {
    let patterns = vec![
        cosmolkit::parse_smarts("[#6]").unwrap(),
        cosmolkit::parse_smarts("[#8]").unwrap(),
    ];
    let params = MorganFingerprintParams {
        invariants: cosmolkit::MorganInvariants::FeaturePatterns(patterns),
        ..Default::default()
    };
    let config = FingerprintConfig::morgan(params.clone());
    let molecule = Molecule::from_smiles("CCO").unwrap();
    let expected = molecule
        .fingerprint_morgan_with_params(&params, None)
        .unwrap();
    let batch = FingerprintBatch::from_smiles(
        &["CCO".into()],
        &config,
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(batch.fingerprints()[0].as_ref(), Some(&expected));
    assert_eq!(
        batch.metadata().unwrap().to_dict()["parameters"]["invariants"]["kind"],
        "feature_patterns"
    );
}

#[test]
fn feature_pattern_metadata_is_captured_before_source_defined_clone() {
    use cosmolkit::{
        Atom, AtomId, AtomQueryPredicate, AtomSpec, Element, PropertyValue, QueryAtom, QueryGraph,
        QueryNode, RecursiveStructureQuery,
    };
    let inner_atom = QueryAtom::from_parts(
        Atom::from_spec(AtomId::new(0), AtomSpec::new(Element::C)),
        QueryNode::Predicate(AtomQueryPredicate::Any),
    );
    let inner = QueryGraph::from_parts(
        vec![inner_atom],
        vec![],
        vec![("retained".into(), PropertyValue::Int(23))],
        vec![],
        vec![],
        vec![],
    )
    .unwrap();
    let recursive = RecursiveStructureQuery::from_query_graph(inner, 42);
    let outer_atom = QueryAtom::from_parts(
        Atom::from_spec(AtomId::new(0), AtomSpec::new(Element::C)),
        QueryNode::Predicate(AtomQueryPredicate::RecursiveSmarts(recursive)),
    );
    let outer =
        QueryGraph::from_parts(vec![outer_atom], vec![], Vec::new(), vec![], vec![], vec![])
            .unwrap();
    let config = FingerprintConfig::morgan(MorganFingerprintParams {
        invariants: cosmolkit::MorganInvariants::FeaturePatterns(vec![outer]),
        ..Default::default()
    });
    let batch = FingerprintBatch::from_fingerprints(&[], &config).unwrap();
    let descriptor = batch.metadata().unwrap().to_dict();
    let properties = &descriptor["parameters"]["invariants"]["patterns"][0]["graph"]["atoms"][0]["predicate"]
        ["predicate"]["value"]["graph"]["properties"];
    assert!(
        properties
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["key"]["bytes"]
                == serde_json::json!([114, 101, 116, 97, 105, 110, 101, 100])
                && row["value"]["value"] == 23)
    );
    assert_eq!(batch.clone().metadata().unwrap().to_dict(), descriptor);
    assert_eq!(batch.metadata().unwrap().to_dict(), descriptor);
    let cloned_config = config.clone();
    let copied = FingerprintBatch::from_fingerprints(&[], &cloned_config).unwrap();
    assert_eq!(copied.metadata().unwrap().to_dict(), descriptor);
    let FingerprintConfig::Morgan(parameters) = &config else {
        unreachable!()
    };
    let cloned_params = parameters.clone();
    let copied =
        FingerprintBatch::from_fingerprints(&[], &FingerprintConfig::morgan(cloned_params))
            .unwrap();
    assert_eq!(copied.metadata().unwrap().to_dict(), descriptor);
    let cloned_invariants = parameters.invariants.clone();
    let copied = FingerprintBatch::from_fingerprints(
        &[],
        &FingerprintConfig::morgan(MorganFingerprintParams {
            invariants: cloned_invariants,
            ..parameters.clone()
        }),
    )
    .unwrap();
    assert_eq!(copied.metadata().unwrap().to_dict(), descriptor);
    let serialized = serde_json::to_string(&descriptor).unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&serialized).unwrap(),
        descriptor
    );
}

#[test]
fn rectangular_native_sink_matches_scalar_and_convenience_path() {
    use cosmolkit::{cross_similarity, cross_similarity_smiles};
    let config = FingerprintConfig::morgan(MorganFingerprintParams {
        generator: MorganGeneratorParams {
            fp_size: 256,
            radius: 2,
            ..Default::default()
        },
        ..Default::default()
    });
    let left: Vec<String> = ["CCO", "C>>O", "CCC"].iter().map(|v| (*v).into()).collect();
    let right: Vec<String> = ["C", "CCO", "O", "C>>O"]
        .iter()
        .map(|v| (*v).into())
        .collect();
    let parser = SmilesParseParams::default();
    let params = BulkSimilarityParams {
        batch_size: 2,
        tile_rows: 2,
        tile_cols: 3,
        n_jobs: Some(2),
        ..Default::default()
    };
    let l = FingerprintBatch::from_smiles(&left, &config, &parser, &params).unwrap();
    let r = FingerprintBatch::from_smiles(&right, &config, &parser, &params).unwrap();
    let mut scores = vec![f32::INFINITY; left.len() * right.len()];
    let summary = cross_similarity(&l, &r, &params, &mut |tile| {
        for i in 0..tile.rows() {
            for j in 0..tile.columns() {
                scores[(tile.row_offset() + i) * right.len() + tile.column_offset() + j] =
                    tile.values()[i * tile.columns() + j];
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(summary.shape(), (3, 4));
    assert_eq!(summary.row_mask(), &[true, false, true]);
    assert_eq!(summary.column_mask(), &[true, true, true, false]);
    assert_eq!(summary.completed_tiles(), 4);
    for i in 0..left.len() {
        for j in 0..right.len() {
            match (&l.fingerprints()[i], &r.fingerprints()[j]) {
                (Some(a), Some(b)) => {
                    assert_eq!(scores[i * right.len() + j], a.tanimoto(b).unwrap() as f32)
                }
                _ => assert!(scores[i * right.len() + j].is_nan()),
            }
        }
    }
    let mut direct = vec![f32::INFINITY; scores.len()];
    let direct_summary =
        cross_similarity_smiles(&left, &right, &config, &parser, &params, &mut |tile| {
            for i in 0..tile.rows() {
                for j in 0..tile.columns() {
                    direct[(tile.row_offset() + i) * right.len() + tile.column_offset() + j] =
                        tile.values()[i * tile.columns() + j];
                }
            }
            Ok(())
        })
        .unwrap();
    for (a, b) in scores.iter().zip(&direct) {
        assert!((a.is_nan() && b.is_nan()) || a == b);
    }
    assert_eq!(
        summary.left_metadata().to_dict(),
        direct_summary.left_metadata().to_dict()
    );
    assert_eq!(
        summary.right_metadata().to_dict(),
        direct_summary.right_metadata().to_dict()
    );
}

#[test]
fn heterogeneous_density_folding_rejects_even_empty_other_axis_before_sink() {
    use cosmolkit::{BulkSimilarityError, cross_similarity};
    let config = FingerprintConfig::topological(TopologicalFingerprintParams {
        fp_size: 1024,
        target_density: 0.2,
        min_size: 128,
        ..Default::default()
    });
    let mixed = FingerprintBatch::from_smiles(
        &["CCO".into(), "c1ccccc1C(=O)NCCN".into()],
        &config,
        &Default::default(),
        &Default::default(),
    )
    .unwrap();
    assert_eq!(
        mixed.metadata().unwrap().actual_widths(),
        &[Some(128), Some(512)]
    );
    let empty =
        FingerprintBatch::from_smiles(&[], &config, &Default::default(), &Default::default())
            .unwrap();
    let mut calls = 0;
    let error = cross_similarity(&empty, &mixed, &Default::default(), &mut |_| {
        calls += 1;
        Ok(())
    })
    .unwrap_err();
    assert!(matches!(
        error,
        BulkSimilarityError::IncompatibleWidths {
            side: "right",
            index: 1,
            expected: 128,
            actual: 512
        }
    ));
    assert_eq!(calls, 0);
}

#[test]
fn dense_morgan_count_bounds_reject_globally_before_any_sink() {
    use cosmolkit::{BulkSimilarityError, cross_similarity_smiles};
    let generator = MorganGeneratorParams {
        fp_size: 4,
        count_simulation: true,
        ..Default::default()
    };
    assert!(cosmolkit::MorganFingerprintGenerator::new(Some(&generator), None, None).is_ok());
    let config = FingerprintConfig::morgan(MorganFingerprintParams {
        generator,
        ..Default::default()
    });
    for inputs in [vec![], vec!["CCO".to_string()]] {
        let error = FingerprintBatch::from_smiles(
            &inputs,
            &config,
            &Default::default(),
            &Default::default(),
        )
        .unwrap_err();
        assert!(matches!(error, BulkSimilarityError::MorganConfig(_)));
        assert!(
            error
                .to_string()
                .contains("Count bounds size is >= fingerprint size")
        );
    }
    assert!(matches!(
        FingerprintBatch::from_fingerprints(&[], &config),
        Err(BulkSimilarityError::MorganConfig(_))
    ));
    let mut calls = 0;
    let error = cross_similarity_smiles(
        &["CCO".into()],
        &["CCN".into()],
        &config,
        &Default::default(),
        &Default::default(),
        &mut |_| {
            calls += 1;
            Ok(())
        },
    )
    .unwrap_err();
    assert!(matches!(error, BulkSimilarityError::MorganConfig(_)));
    assert_eq!(calls, 0);
}

#[test]
fn prepared_selection_remaps_metadata_and_rejects_unprepared_batches() {
    let config = FingerprintConfig::Morgan(MorganFingerprintParams::default());
    let prepared =
        FingerprintBatch::from_fingerprints(&[Some(Fingerprint::new(64)), None], &config).unwrap();
    let selected = prepared.select(&[1, 0, 1]).unwrap();
    assert_eq!(
        selected.metadata().unwrap().actual_widths(),
        &[None, Some(64), None]
    );
    assert_eq!(
        selected
            .errors()
            .iter()
            .map(|e| e.index())
            .collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(selected.select(&[]).unwrap().n_bits(), prepared.n_bits());
    let plain = FingerprintBatch::new(vec![Some(Fingerprint::new(64))]);
    assert!(plain.metadata().is_none());
    let mut sink = |_: &cosmolkit::SimilarityTile| Ok(());
    assert!(matches!(
        cosmolkit::cross_similarity(
            &plain,
            &prepared,
            &BulkSimilarityParams::default(),
            &mut sink
        ),
        Err(cosmolkit::BulkSimilarityError::MissingConfiguration { side: "left" })
    ));
}

#[test]
fn topological_ignored_atoms_are_part_of_configuration_before_output() {
    let base = TopologicalFingerprintParams::default();
    let changed = TopologicalFingerprintParams {
        ignore_atoms: Some(vec![0]),
        ..base.clone()
    };
    let left = FingerprintBatch::from_smiles(
        &["CC".into()],
        &FingerprintConfig::Topological(base),
        &SmilesParseParams::default(),
        &BulkSimilarityParams::default(),
    )
    .unwrap();
    let right = FingerprintBatch::from_smiles(
        &["CC".into()],
        &FingerprintConfig::Topological(changed),
        &SmilesParseParams::default(),
        &BulkSimilarityParams::default(),
    )
    .unwrap();
    let mut called = false;
    let mut sink = |_: &cosmolkit::SimilarityTile| {
        called = true;
        Ok(())
    };
    assert!(matches!(
        cosmolkit::cross_similarity(&left, &right, &BulkSimilarityParams::default(), &mut sink),
        Err(cosmolkit::BulkSimilarityError::IncompatibleConfigurations)
    ));
    assert!(!called);
}
