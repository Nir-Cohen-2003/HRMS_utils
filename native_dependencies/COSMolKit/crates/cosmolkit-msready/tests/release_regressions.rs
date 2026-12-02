use cosmolkit_msready::*;

#[test]
fn selected_native_release_records_have_explicit_native_outcomes_not_historical_parity() {
    let selected: serde_json::Value = serde_json::from_str(include_str!(
        "../../../testdata/msready/fixtures/native_sample_selection.json"
    ))
    .unwrap();
    let records = selected["selected_records"].as_array().unwrap();
    assert_eq!(records.len(), 8);
    for (index, row) in records.iter().enumerate() {
        let text = row["smiles"].as_str().unwrap();
        let record_id = row["record_id"].as_str().unwrap();
        let params = MsReadyParams {
            record_id: Some(record_id.into()),
            ..Default::default()
        };
        let result = standardize_smiles(text, &params);
        if matches!(index, 3 | 4 | 5 | 7) {
            // Ge, Zr, Mg organometallic and Sm graphs are outside the frozen
            // retained-metal tuples (search-owner M includes Ge, excludes Si).
            // Native refuses them structurally, never omits them as success.
            let failure = result.unwrap_err();
            assert_eq!(
                failure.kind,
                MsReadyFailureKind::UnsupportedChemistry,
                "record {record_id}: {failure:?}"
            );
            assert_eq!(
                failure.evidence.input_link.record_id.as_deref(),
                Some(record_id)
            );
            assert_eq!(
                failure.evidence.input_link.source_smiles.as_deref(),
                Some(text)
            );
            assert!(failure.original.is_some());
            if index == 4 {
                assert!(!failure.evidence.exclusions.is_empty());
            }
        } else {
            let result = result.unwrap_or_else(|e| panic!("record {record_id}: {e:?}"));
            assert_eq!(result.input_link.record_id.as_deref(), Some(record_id));
            let MsReadyStatus::Products(products) = &result.status else {
                panic!("record {record_id} was silently omitted")
            };
            assert_eq!(products.len(), 1);
            let product = &products[0];
            assert_eq!(product.inchi_key.len(), 27);
            assert!(product.inchi.starts_with("InChI=1S/"));
            assert!(!product.canonical_smiles.contains(['@', '/', '\\']));
            if index == 0 {
                // Explicit Native difference: no carbon-presence filter. The
                // two eligible silicate anions remain one identity/count two;
                // archived Na+/Al3+ exclusions retain their own atom origins.
                assert_eq!(product.formula, "O3Si-2");
                assert_eq!(product.formal_charge, -2);
                assert_eq!(product.multiplicity, 2);
                assert_eq!(product.topology.atoms.len(), 4);
                assert_eq!(product.topology.bonds.len(), 3);
                assert!(
                    product
                        .isotope_composition
                        .iter()
                        .all(|e| e.atomic_number != 6)
                );
                assert!(!result.exclusions.is_empty());
            } else {
                // These pinned ordinary organic records have no adopted local
                // rewrite. Aromatic canonicalization is representational; no
                // CSV-derived identifier or historical string oracle is used.
                assert!(result.events.is_empty());
                assert_eq!(product.multiplicity, 1);
                assert_eq!(
                    product.topology.atoms.len(),
                    result.original.topology.atoms.len()
                );
                assert_eq!(
                    product.topology.bonds.len(),
                    result.original.topology.bonds.len()
                );
                assert!(result.exclusions.is_empty());
            }
            let again =
                standardize(&product.topology, &Default::default(), &Default::default()).unwrap();
            let MsReadyStatus::Products(again) = again.status else {
                panic!("non-idempotent release record")
            };
            assert_eq!(again[0].inchi_key, product.inchi_key);
            assert_eq!(again[0].canonical_smiles, product.canonical_smiles);
            assert_eq!(
                result.atom_dispositions.len(),
                result.original.topology.atoms.len()
            );
        }
    }
}

#[test]
fn stored_sample_identity_fields_are_not_the_oracle_and_fixture_records_are_not_refreshed() {
    let lines = include_str!("../../../testdata/msready/fixtures/native_sample_selection.smi");
    let selection: serde_json::Value = serde_json::from_str(include_str!(
        "../../../testdata/msready/fixtures/native_sample_selection.json"
    ))
    .unwrap();
    let rows = selection["selected_records"].as_array().unwrap();
    assert_eq!(lines.lines().count(), rows.len());
    for (line, row) in lines.lines().zip(rows) {
        let mut fields = line.split_whitespace();
        assert_eq!(fields.next(), row["smiles"].as_str());
        assert_eq!(fields.next(), row["record_id"].as_str());
        assert_eq!(row["line_sha256"].as_str().unwrap().len(), 64);
    }
    assert_eq!(selection["source_path"], "sample_input/Sample_input.smi");
    assert_eq!(
        selection["source_sha256"],
        "8ed7c503e7dfcf315e75a9d05300a4a9c6801ba5e50280cab2b8c52a37101f73"
    );
}

// The DSSTox workbook rows are local evidence only; these small molecules and
// Standard InChIKeys are independently reproducible with RDKit 2026.09.2.
fn dsstox_single_key(result: &MsReadyResult) -> &str {
    let MsReadyStatus::Products(products) = &result.status else {
        panic!("expected one product")
    };
    assert_eq!(products.len(), 1);
    &products[0].inchi_key
}

fn dsstox_aromatic_pair(kekule: &str, aromatic: &str, expected: &str) {
    // The sanitized graph already carries the aromatic guard state. Both text
    // spellings must have the same Native result at the rule boundary.
    let parsed = cosmolkit_smiles::parse_smiles(kekule, &Default::default()).unwrap();
    let graph = standardize(&parsed.topology, &parsed.properties, &Default::default()).unwrap();
    let lower = standardize_smiles(aromatic, &Default::default()).unwrap();
    for result in [&graph, &lower] {
        assert_eq!(dsstox_single_key(result), expected);
        assert!(!result.events.iter().any(|event| matches!(
            event.rule_id.as_str(),
            "enamine_to_imine" | "enol_to_carbonyl"
        )));
    }
    let upper = standardize_smiles(kekule, &Default::default()).unwrap();
    assert_eq!(dsstox_single_key(&upper), expected, "{kekule}");
    assert!(!upper.events.iter().any(|event| matches!(
        event.rule_id.as_str(),
        "enamine_to_imine" | "enol_to_carbonyl"
    )));
}

#[test]
fn dsstox_aromatic_guard_aniline_text_and_graph() {
    dsstox_aromatic_pair("NC1=CC=CC=C1", "Nc1ccccc1", "PAYRUJLWNCNPSJ-UHFFFAOYSA-N");
}

#[test]
fn dsstox_aromatic_guard_paracetamol_text_and_graph() {
    dsstox_aromatic_pair(
        "CC(=O)NC1=CC=C(O)C=C1",
        "CC(=O)Nc1ccc(O)cc1",
        "RZVAJINKPMORJF-UHFFFAOYSA-N",
    );
}

#[test]
fn dsstox_aromatic_guard_nonaromatic_text_controls_still_rewrite() {
    for (input, rule, key) in [
        ("C=C(N)C", "enamine_to_imine", "XDAGXZXKTKRFMT-UHFFFAOYSA-N"),
        ("C=C(O)C", "enol_to_carbonyl", "CSCPPACGZOOCGX-UHFFFAOYSA-N"),
    ] {
        let result = standardize_smiles(input, &Default::default()).unwrap();
        assert_eq!(dsstox_single_key(&result), key, "{input}");
        assert!(
            result.events.iter().any(|event| event.rule_id == rule),
            "{input}"
        );
    }
}

#[test]
fn dsstox_aromatic_guard_catalogue_salts_and_organic_component() {
    // The pinned source catalogue and adaptation rows 30 and 100 define these
    // exact chloride and sulfate variants, not a generic counterion filter.
    for (input, key) in [
        ("CC[NH3+].[Cl-]", "QUSNBJAOOMFDIB-UHFFFAOYSA-N"),
        ("CCO.O=S(=O)([O-])[O-]", "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"),
    ] {
        let result = standardize_smiles(input, &Default::default()).unwrap();
        assert_eq!(dsstox_single_key(&result), key);
        assert!(!result.exclusions.is_empty());
    }
    let result = standardize_smiles("CCO.CC(=O)O", &Default::default()).unwrap();
    let MsReadyStatus::Products(products) = result.status else {
        panic!("missing organic products")
    };
    let mut keys: Vec<_> = products.iter().map(|p| p.inchi_key.as_str()).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        ["LFQSCWFLJHTTHZ-UHFFFAOYSA-N", "QTBSBXVTEAMEQO-UHFFFAOYSA-N"]
    );
}

#[test]
fn dsstox_aromatic_guard_pyrrole_and_explicit_isotope_hydrogens() {
    for (input, key, formula) in [
        ("C1=CNC=C1", "KAESVJOAVNADME-UHFFFAOYSA-N", "C4H5N"),
        ("c1cc[nH]c1", "KAESVJOAVNADME-UHFFFAOYSA-N", "C4H5N"),
        ("[H]OC1=CC=CC=C1", "ISWSIDIOOBJBQZ-UHFFFAOYSA-N", "C6H6O"),
        (
            "[2H]OC1=CC=CC=C1",
            "ISWSIDIOOBJBQZ-DYCDLGHISA-N",
            "C6H5[2H]O",
        ),
    ] {
        let result = standardize_smiles(input, &Default::default()).unwrap();
        assert_eq!(dsstox_single_key(&result), key, "{input}");
        let MsReadyStatus::Products(products) = &result.status else {
            unreachable!()
        };
        assert_eq!(products[0].formula, formula, "{input}");
        assert!(
            !result.events.iter().any(|event| matches!(
                event.rule_id.as_str(),
                "enamine_to_imine" | "enol_to_carbonyl"
            )),
            "{input}"
        );
    }
}

fn dsstox_computed_graph(input: &str, key: &str, rule: &str, explicit_h: bool) {
    let params = cosmolkit_smiles::SmilesParseParams {
        remove_hs: false,
        ..Default::default()
    };
    let mut parsed = cosmolkit_smiles::parse_smiles(input, &params).unwrap();
    let last = parsed.topology.atoms.len() - 1;
    parsed.topology.atoms[0]
        .set_computed_prop("dsstox-computed", 7_i32)
        .unwrap();
    parsed.topology.atoms[last]
        .set_prop("dsstox-ordinary", 17_i32)
        .unwrap();
    let original = parsed.topology.clone();
    let result = standardize(&parsed.topology, &parsed.properties, &Default::default()).unwrap();
    assert_eq!(parsed.topology, original);
    assert_eq!(result.original.topology, original);
    assert_eq!(dsstox_single_key(&result), key);
    let event = result
        .events
        .iter()
        .find(|event| event.rule_id == rule)
        .expect("expected rewrite");
    if explicit_h {
        assert!(matches!(
            event.carrier,
            MsReadyProtonCarrier::ExplicitAtom {
                input_atom_row: 0,
                ..
            }
        ));
    }
    let MsReadyStatus::Products(products) = &result.status else {
        unreachable!()
    };
    assert!(
        products[0]
            .topology
            .atoms
            .iter()
            .any(|atom| atom.prop("dsstox-ordinary").is_some())
    );
}

#[test]
fn dsstox_graph_computed_enamine_endpoint() {
    dsstox_computed_graph(
        "C=C(N)C",
        "XDAGXZXKTKRFMT-UHFFFAOYSA-N",
        "enamine_to_imine",
        false,
    );
}

#[test]
fn dsstox_graph_computed_enol_endpoint() {
    dsstox_computed_graph(
        "C=C(O)C",
        "CSCPPACGZOOCGX-UHFFFAOYSA-N",
        "enol_to_carbonyl",
        false,
    );
}

#[test]
fn dsstox_graph_computed_explicit_hydrogen_carrier() {
    dsstox_computed_graph(
        "[H]OC(=C)C",
        "CSCPPACGZOOCGX-UHFFFAOYSA-N",
        "enol_to_carbonyl",
        true,
    );
}

fn dsstox_bond_computed_graph(input: &str, explicit_h: bool) {
    let params = cosmolkit_smiles::SmilesParseParams {
        remove_hs: false,
        ..Default::default()
    };
    let mut parsed = cosmolkit_smiles::parse_smiles(input, &params).unwrap();
    parsed.topology.bonds[0]
        .set_computed_prop("dsstox-bond-computed", 7_i32)
        .unwrap();
    let ordinary_row = if explicit_h {
        parsed.topology.bonds.len() - 1
    } else {
        0
    };
    parsed.topology.bonds[ordinary_row]
        .set_prop("dsstox-bond-ordinary", 17_i32)
        .unwrap();
    let original = parsed.topology.clone();
    let result = standardize(&parsed.topology, &parsed.properties, &Default::default()).unwrap();
    assert_eq!(parsed.topology, original);
    assert_eq!(result.original.topology, original);
    assert_eq!(dsstox_single_key(&result), "CSCPPACGZOOCGX-UHFFFAOYSA-N");
    let event = result
        .events
        .iter()
        .find(|event| event.rule_id == "enol_to_carbonyl")
        .unwrap();
    if explicit_h {
        assert!(matches!(
            event.carrier,
            MsReadyProtonCarrier::ExplicitAtom {
                input_atom_row: 0,
                ..
            }
        ));
    }
    let MsReadyStatus::Products(products) = &result.status else {
        unreachable!()
    };
    assert!(
        products[0]
            .topology
            .bonds
            .iter()
            .any(|bond| bond.prop("dsstox-bond-ordinary").is_some())
    );
}

#[test]
fn dsstox_bond_computed_changed_bond() {
    dsstox_bond_computed_graph("C=C(O)C", false);
}

#[test]
fn dsstox_bond_computed_explicit_hydrogen_bond() {
    dsstox_bond_computed_graph("[H]OC(=C)C", true);
}

fn dsstox_postedit_aromatic_result(result: &MsReadyResult) {
    assert_eq!(dsstox_single_key(result), "XGIBNGPDRONHBB-UHFFFAOYSA-N");
    let groups: Vec<_> = result
        .events
        .iter()
        .filter(|event| event.kind == MsReadyEventKind::GroupRewrite)
        .map(|event| event.rule_id.as_str())
        .collect();
    assert_eq!(groups, ["enamine_to_imine"]);
}

#[test]
fn dsstox_postedit_aromatic_guard_text() {
    // The first valid enamine edit makes the six-membered ring aromatic.
    // The later enol appearance must see that new owner-perceived state.
    let result = standardize_smiles("C=C1NN=CC(O)=C1", &Default::default()).unwrap();
    dsstox_postedit_aromatic_result(&result);
}

#[test]
fn dsstox_postedit_aromatic_guard_graph() {
    let parsed = cosmolkit_smiles::parse_smiles("C=C1NN=CC(O)=C1", &Default::default()).unwrap();
    let result = standardize(&parsed.topology, &parsed.properties, &Default::default()).unwrap();
    dsstox_postedit_aromatic_result(&result);
}

#[test]
fn dsstox_postedit_aromatic_guard_without_hydroxyl_control() {
    let result = standardize_smiles("C=C1NN=CC=C1", &Default::default()).unwrap();
    assert_eq!(dsstox_single_key(&result), "MXDRPNGTQDRKQM-UHFFFAOYSA-N");
    let groups: Vec<_> = result
        .events
        .iter()
        .filter(|event| event.kind == MsReadyEventKind::GroupRewrite)
        .map(|event| event.rule_id.as_str())
        .collect();
    assert_eq!(groups, ["enamine_to_imine"]);
}

fn dsstox_demoted_aromatic_result(result: &MsReadyResult) {
    assert_eq!(dsstox_single_key(result), "UTYRGBLUHREFBT-UHFFFAOYSA-N");
    let MsReadyStatus::Products(products) = &result.status else {
        unreachable!()
    };
    assert_eq!(products[0].formula, "C12H10AsNO2");
    assert!(
        !result
            .events
            .iter()
            .any(|event| event.kind == MsReadyEventKind::GroupRewrite)
    );
    for atom in products[0]
        .topology
        .atoms
        .iter()
        .filter(|atom| atom.atomic_number() == 8)
    {
        assert!(!atom.is_aromatic());
        for neighbor in products[0]
            .topology
            .adjacency
            .neighbors_of(atom.id().index())
        {
            let bond = &products[0].topology.bonds[neighbor.bond.index()];
            assert!(!bond.is_aromatic());
            assert_eq!(bond.order(), cosmolkit_model::BondOrder::Single);
        }
    }
}

#[test]
fn dsstox_demoted_aromatic_order_text() {
    let input = "N[as]1oc2ccccc2c2ccccc2o1";
    let result = standardize_smiles(input, &Default::default()).unwrap();
    assert!(result.original.topology.atoms[2].is_aromatic());
    assert_eq!(
        result.original.topology.bonds[1].order(),
        cosmolkit_model::BondOrder::Aromatic
    );
    dsstox_demoted_aromatic_result(&result);
}

#[test]
fn dsstox_demoted_aromatic_order_raw_graph() {
    let input = "N[as]1oc2ccccc2c2ccccc2o1";
    let params = cosmolkit_smiles::SmilesParseParams {
        sanitize: false,
        remove_hs: false,
        skip_cleanup: true,
        parse_name: false,
        ..Default::default()
    };
    let parsed = cosmolkit_smiles::parse_smiles(input, &params).unwrap();
    let original = parsed.topology.clone();
    let result = standardize(&parsed.topology, &parsed.properties, &Default::default()).unwrap();
    assert_eq!(parsed.topology, original);
    assert_eq!(result.original.topology, original);
    dsstox_demoted_aromatic_result(&result);
}
