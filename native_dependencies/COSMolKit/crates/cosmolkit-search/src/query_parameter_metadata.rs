//! One-way exact stored-state descriptors for query-valued parameters.
//! This is not a canonical query, SMARTS representation or interchange decoder.
use cosmolkit_model::*;
use serde_json::{Value, json};

fn float_bits(value: f64) -> String {
    format!("0x{:016x}", value.to_bits())
}
fn usize_value(value: usize) -> String {
    value.to_string()
}
fn text(value: &PropertyText) -> Value {
    json!({"bytes": value.as_bytes()})
}
fn properties<'a>(values: impl Iterator<Item = (&'a PropertyText, &'a PropertyValue)>) -> Value {
    Value::Array(
        values
            .map(|(key, value)| json!({"key": text(key), "value": property(value)}))
            .collect(),
    )
}
fn property(value: &PropertyValue) -> Value {
    match value {
        PropertyValue::String(value) => json!({"kind": "String", "value": text(value)}),
        PropertyValue::Int(value) => json!({"kind": "Int", "value": value}),
        PropertyValue::UInt(value) => json!({"kind": "UInt", "value": value}),
        PropertyValue::IntVector(value) => json!({"kind": "IntVector", "value": value}),
        PropertyValue::StringVector(value) => {
            json!({"kind": "StringVector", "value": value.iter().map(text).collect::<Vec<_>>() })
        }
        PropertyValue::Double(value) => json!({"kind": "Double", "bits": float_bits(*value)}),
        PropertyValue::Bool(value) => json!({"kind": "Bool", "value": value}),
    }
}
fn tree<T>(node: &QueryNode<T>, leaf: fn(&T) -> Value) -> Value {
    match node {
        QueryNode::Predicate(value) => json!({"kind": "Predicate", "predicate": leaf(value)}),
        QueryNode::And(children) => {
            json!({"kind": "And", "children": children.iter().map(|n| tree(n, leaf)).collect::<Vec<_>>()})
        }
        QueryNode::Or(children) => {
            json!({"kind": "Or", "children": children.iter().map(|n| tree(n, leaf)).collect::<Vec<_>>()})
        }
        QueryNode::Xor(children) => {
            json!({"kind": "Xor", "children": children.iter().map(|n| tree(n, leaf)).collect::<Vec<_>>()})
        }
        QueryNode::Not(child) => json!({"kind": "Not", "child": tree(child, leaf)}),
    }
}
fn range(value: &AtomRangeQuery) -> Value {
    let bounds = match value.bounds() {
        AtomRangeBounds::LessEqual(value) => json!({"kind":"LessEqual", "value":value}),
        AtomRangeBounds::GreaterEqual(value) => json!({"kind":"GreaterEqual", "value":value}),
        AtomRangeBounds::Inclusive {
            lower,
            upper,
            lower_open,
            upper_open,
        } => {
            json!({"kind":"Inclusive", "lower":lower, "upper":upper, "lower_open":lower_open, "upper_open":upper_open})
        }
    };
    let function = match value.data_function() {
        AtomRangeDataFunction::ExplicitDegree => json!({"kind":"ExplicitDegree"}),
        AtomRangeDataFunction::NonHydrogenDegree => json!({"kind":"NonHydrogenDegree"}),
        AtomRangeDataFunction::TotalDegree => json!({"kind":"TotalDegree"}),
        AtomRangeDataFunction::TotalValence => json!({"kind":"TotalValence"}),
        AtomRangeDataFunction::NumAtomRings => json!({"kind":"NumAtomRings"}),
        AtomRangeDataFunction::NumHeteroatomNeighbors => json!({"kind":"NumHeteroatomNeighbors"}),
        AtomRangeDataFunction::NumAliphaticHeteroatomNeighbors => {
            json!({"kind":"NumAliphaticHeteroatomNeighbors"})
        }
        AtomRangeDataFunction::MinRingSize => json!({"kind":"MinRingSize"}),
        AtomRangeDataFunction::RingBondCount => json!({"kind":"RingBondCount"}),
        AtomRangeDataFunction::ImplicitHydrogenCount => json!({"kind":"ImplicitHydrogenCount"}),
        AtomRangeDataFunction::FormalCharge => json!({"kind":"FormalCharge"}),
        AtomRangeDataFunction::NegativeFormalCharge => json!({"kind":"NegativeFormalCharge"}),
        AtomRangeDataFunction::AtomRingSize {
            lower,
            upper,
            lower_open,
            upper_open,
        } => {
            json!({"kind":"AtomRingSize", "lower":lower, "upper":upper, "lower_open":lower_open, "upper_open":upper_open})
        }
    };
    json!({"bounds":bounds, "data_function":function})
}
fn recursive(value: &RecursiveStructureQuery) -> Value {
    json!({"graph":value.query_graph().map(graph), "source_smarts":value.source_smarts().map(text),
           "serial_number":value.serial_number(), "initialized":value.is_initialized(), "atom_indices":value.atom_indices().iter().copied().collect::<Vec<_>>()})
}
fn atom_predicate(value: &AtomQueryPredicate) -> Value {
    match value {
        AtomQueryPredicate::Any => json!({"kind":"Any"}),
        AtomQueryPredicate::AtomicNumber(value) => json!({"kind":"AtomicNumber", "value":value}),
        AtomQueryPredicate::AtomType {
            atomic_number,
            aromatic,
        } => json!({"kind":"AtomType", "atomic_number":atomic_number, "aromatic":aromatic}),
        AtomQueryPredicate::AtomicNumberIn(value) => {
            json!({"kind":"AtomicNumberIn", "value":value})
        }
        AtomQueryPredicate::AtomicNumberNotIn(value) => {
            json!({"kind":"AtomicNumberNotIn", "value":value})
        }
        AtomQueryPredicate::FormalCharge(value) => json!({"kind":"FormalCharge", "value":value}),
        AtomQueryPredicate::NegativeFormalCharge(value) => {
            json!({"kind":"NegativeFormalCharge", "value":value})
        }
        AtomQueryPredicate::NumRadicalElectrons(value) => {
            json!({"kind":"NumRadicalElectrons", "value":value})
        }
        AtomQueryPredicate::HasChiralTag => json!({"kind":"HasChiralTag"}),
        AtomQueryPredicate::MissingChiralTag => json!({"kind":"MissingChiralTag"}),
        AtomQueryPredicate::Isotope(value) => json!({"kind":"Isotope", "value":value}),
        AtomQueryPredicate::HydrogenCount(value) => json!({"kind":"HydrogenCount", "value":value}),
        AtomQueryPredicate::HasImplicitHydrogen => json!({"kind":"HasImplicitHydrogen"}),
        AtomQueryPredicate::ImplicitHydrogenCount(value) => {
            json!({"kind":"ImplicitHydrogenCount", "value":value})
        }
        AtomQueryPredicate::ImplicitHydrogenCountLessEqual(value) => {
            json!({"kind":"ImplicitHydrogenCountLessEqual", "value":value})
        }
        AtomQueryPredicate::ImplicitValence(value) => {
            json!({"kind":"ImplicitValence", "value":value})
        }
        AtomQueryPredicate::ExplicitValence(value) => {
            json!({"kind":"ExplicitValence", "value":value})
        }
        AtomQueryPredicate::ExplicitDegree(value) => {
            json!({"kind":"ExplicitDegree", "value":value})
        }
        AtomQueryPredicate::ExplicitDegreeLessEqual(value) => {
            json!({"kind":"ExplicitDegreeLessEqual", "value":value})
        }
        AtomQueryPredicate::NonHydrogenDegree(value) => {
            json!({"kind":"NonHydrogenDegree", "value":value})
        }
        AtomQueryPredicate::NonHydrogenDegreeLessEqual(value) => {
            json!({"kind":"NonHydrogenDegreeLessEqual", "value":value})
        }
        AtomQueryPredicate::NonHydrogenDegreeGreaterEqual(value) => {
            json!({"kind":"NonHydrogenDegreeGreaterEqual", "value":value})
        }
        AtomQueryPredicate::HeavyAtomDegree(value) => {
            json!({"kind":"HeavyAtomDegree", "value":value})
        }
        AtomQueryPredicate::NumHeteroatomNeighbors(value) => {
            json!({"kind":"NumHeteroatomNeighbors", "value":value})
        }
        AtomQueryPredicate::HasHeteroatomNeighbors => json!({"kind":"HasHeteroatomNeighbors"}),
        AtomQueryPredicate::NumAliphaticHeteroatomNeighbors(value) => {
            json!({"kind":"NumAliphaticHeteroatomNeighbors", "value":value})
        }
        AtomQueryPredicate::HasAliphaticHeteroatomNeighbors => {
            json!({"kind":"HasAliphaticHeteroatomNeighbors"})
        }
        AtomQueryPredicate::RingBondCount(value) => json!({"kind":"RingBondCount", "value":value}),
        AtomQueryPredicate::RingBondCountLessEqual(value) => {
            json!({"kind":"RingBondCountLessEqual", "value":value})
        }
        AtomQueryPredicate::HasRingBond => json!({"kind":"HasRingBond"}),
        AtomQueryPredicate::IsBridgehead => json!({"kind":"IsBridgehead"}),
        AtomQueryPredicate::IsAromatic(value) => json!({"kind":"IsAromatic", "value":value}),
        AtomQueryPredicate::IsUnsaturated => json!({"kind":"IsUnsaturated"}),
        AtomQueryPredicate::RecursiveSmarts(value) => {
            json!({"kind":"RecursiveSmarts", "value":recursive(value)})
        }
        AtomQueryPredicate::HasProperty(value) => json!({"kind":"HasProperty", "value":value}),
        AtomQueryPredicate::PropertyValue { name, value } => {
            json!({"kind":"PropertyValue", "name":name, "value":value})
        }
        AtomQueryPredicate::RGroupLabel(value) => json!({"kind":"RGroupLabel", "value":value}),
        AtomQueryPredicate::MolFileAlias(value) => json!({"kind":"MolFileAlias", "value":value}),
        AtomQueryPredicate::HybridizationMatch(value) => {
            json!({"kind":"HybridizationMatch", "value":value.rdkit_code()})
        }
        AtomQueryPredicate::TotalDegree(value) => json!({"kind":"TotalDegree", "value":value}),
        AtomQueryPredicate::TotalDegreeLessEqual(value) => {
            json!({"kind":"TotalDegreeLessEqual", "value":value})
        }
        AtomQueryPredicate::TotalDegreeGreaterEqual(value) => {
            json!({"kind":"TotalDegreeGreaterEqual", "value":value})
        }
        AtomQueryPredicate::TotalValence(value) => json!({"kind":"TotalValence", "value":value}),
        AtomQueryPredicate::TotalValenceLessEqual(value) => {
            json!({"kind":"TotalValenceLessEqual", "value":value})
        }
        AtomQueryPredicate::TotalValenceGreaterEqual(value) => {
            json!({"kind":"TotalValenceGreaterEqual", "value":value})
        }
        AtomQueryPredicate::InRing => json!({"kind":"InRing"}),
        AtomQueryPredicate::NumAtomRings(value) => json!({"kind":"NumAtomRings", "value":value}),
        AtomQueryPredicate::InRingOfSize(value) => json!({"kind":"InRingOfSize", "value":value}),
        AtomQueryPredicate::InRingOfSizeLessEqual(value) => {
            json!({"kind":"InRingOfSizeLessEqual", "value":value})
        }
        AtomQueryPredicate::InRingOfSizeGreaterEqual(value) => {
            json!({"kind":"InRingOfSizeGreaterEqual", "value":value})
        }
        AtomQueryPredicate::SmallestRingSize(value) => {
            json!({"kind":"SmallestRingSize", "value":value})
        }
        AtomQueryPredicate::SmallestRingSizeLessEqual(value) => {
            json!({"kind":"SmallestRingSizeLessEqual", "value":value})
        }
        AtomQueryPredicate::SmallestRingSizeGreaterEqual(value) => {
            json!({"kind":"SmallestRingSizeGreaterEqual", "value":value})
        }
        AtomQueryPredicate::Mass(value) => json!({"kind":"Mass", "value":value}),
        AtomQueryPredicate::ChiralTagMatch(value) => {
            json!({"kind":"ChiralTagMatch", "value":value.rdkit_code()})
        }
        AtomQueryPredicate::ChiralPermutationMatch(value) => {
            json!({"kind":"ChiralPermutationMatch", "value":value})
        }
        AtomQueryPredicate::DegreeLessEqual(value) => {
            json!({"kind":"DegreeLessEqual", "value":value})
        }
        AtomQueryPredicate::DegreeGreaterEqual(value) => {
            json!({"kind":"DegreeGreaterEqual", "value":value})
        }
        AtomQueryPredicate::Range(value) => json!({"kind":"Range", "value":range(value)}),
        AtomQueryPredicate::UnsupportedFeature(value) => {
            json!({"kind":"UnsupportedFeature", "value":value})
        }
    }
}
fn bond_predicate(value: &BondQueryPredicate) -> Value {
    match value {
        BondQueryPredicate::Any => json!({"kind":"Any"}),
        BondQueryPredicate::Order(value) => json!({"kind":"Order", "value":value.rdkit_code()}),
        BondQueryPredicate::OrderIn(value) => {
            json!({"kind":"OrderIn", "value":value.iter().map(|v| v.rdkit_code()).collect::<Vec<_>>()})
        }
        BondQueryPredicate::IsAromatic(value) => json!({"kind":"IsAromatic", "value":value}),
        BondQueryPredicate::IsInRing(value) => json!({"kind":"IsInRing", "value":value}),
        BondQueryPredicate::Direction(value) => {
            json!({"kind":"Direction", "value":value.rdkit_code()})
        }
        BondQueryPredicate::Stereo(value) => json!({"kind":"Stereo", "value":value.rdkit_code()}),
        BondQueryPredicate::HasStereo => json!({"kind":"HasStereo"}),
        BondQueryPredicate::IsConjugated => json!({"kind":"IsConjugated"}),
        BondQueryPredicate::NumRingBonds(value) => json!({"kind":"NumRingBonds", "value":value}),
        BondQueryPredicate::NumRingBondsRange(bounds) => {
            let bounds = match bounds {
                AtomRangeBounds::LessEqual(value) => json!({"kind":"LessEqual", "value":value}),
                AtomRangeBounds::GreaterEqual(value) => {
                    json!({"kind":"GreaterEqual", "value":value})
                }
                AtomRangeBounds::Inclusive {
                    lower,
                    upper,
                    lower_open,
                    upper_open,
                } => {
                    json!({"kind":"Inclusive", "lower":lower, "upper":upper, "lower_open":lower_open, "upper_open":upper_open})
                }
            };
            json!({"kind":"NumRingBondsRange", "bounds":bounds})
        }
        BondQueryPredicate::InRingOfSize(value) => json!({"kind":"InRingOfSize", "value":value}),
        BondQueryPredicate::MinRingSize(value) => json!({"kind":"MinRingSize", "value":value}),
        BondQueryPredicate::NumRingBondsGreaterEqual(value) => {
            json!({"kind":"NumRingBondsGreaterEqual", "value":value})
        }
        BondQueryPredicate::NumRingBondsLessEqual(value) => {
            json!({"kind":"NumRingBondsLessEqual", "value":value})
        }
        BondQueryPredicate::MolFileQueryCode(value) => {
            json!({"kind":"MolFileQueryCode", "value":value})
        }
        BondQueryPredicate::HasProperty(value) => json!({"kind":"HasProperty", "value":value}),
        BondQueryPredicate::PropertyValue { name, value } => {
            json!({"kind":"PropertyValue", "name":name, "value":value})
        }
        BondQueryPredicate::UnsupportedFeature(value) => {
            json!({"kind":"UnsupportedFeature", "value":value})
        }
    }
}
fn pdb(value: &AtomPdbResidueInfo) -> Value {
    json!({"atom_name":text(value.atom_name()), "serial_number":value.serial_number(),
        "alt_loc":text(value.alt_loc()), "residue_name":text(value.residue_name()),
        "residue_number":value.residue_number(), "chain_id":text(value.chain_id()),
        "insertion_code":text(value.insertion_code()), "occupancy_bits":float_bits(value.occupancy()),
        "temp_factor_bits":float_bits(value.temp_factor()), "is_hetero_atom":value.is_hetero_atom(),
        "secondary_structure":value.secondary_structure(), "segment_number":value.segment_number(),
        "monomer_class":text(value.monomer_class())})
}
fn atom(value: &QueryAtom) -> Value {
    let identity = match value.identity() {
        QueryAtomIdentity::Element(element) => {
            json!({"kind":"Element", "atomic_number":element.atomic_number()})
        }
        QueryAtomIdentity::AtomicNumber(number) => {
            json!({"kind":"AtomicNumber", "atomic_number":number})
        }
    };
    let facts = value.source_valence_facts();
    json!({"id":usize_value(value.id().index()), "identity":identity,
        "predicate_origin":if value.predicate_is_carrier_derived() {"carrier_derived"} else {"explicit"},
        "predicate":tree(value.predicate(), atom_predicate),
        "formal_charge":value.formal_charge(), "explicit_hydrogens":value.explicit_hydrogens(),
        "chiral_tag":value.chiral_tag().rdkit_code(), "chiral_permutation":value.chiral_permutation(),
        "unknown_stereo":value.unknown_stereo(), "mol_parity":value.mol_parity(),
        "mol_inversion_flag":value.mol_inversion_flag(), "implicit_hydrogen":value.implicit_hydrogen(),
        "tracked_isotopic_hydrogens":value.tracked_isotopic_hydrogens(), "is_aromatic":value.is_aromatic(),
        "isotope":value.isotope(), "atom_map":value.atom_map(), "no_implicit":value.no_implicit(),
        "radical_electrons":value.radical_electrons(), "hybridization":value.hybridization().rdkit_code(),
        "source_valence_facts":{"explicit_valence":facts.explicit_valence, "implicit_valence":facts.implicit_valence},
        "temporary_flags":value.temporary_flags().to_string(), "properties":properties(ordered_query_atom_properties(value)),
        "pdb_residue_info":value.pdb_residue_info().map(pdb),
        "template_attachment_order":value.template_attachment_order().map(|order| order.entries().iter().map(|entry| json!({"target":usize_value(entry.target().index()), "label":entry.label()})).collect::<Vec<_>>())})
}
fn bond(value: &QueryBond) -> Value {
    let bond = value.bond();
    json!({"id":usize_value(bond.id().index()), "begin":usize_value(bond.begin().index()),
        "end":usize_value(bond.end().index()), "order":bond.order().rdkit_code(),
        "is_aromatic":bond.is_aromatic(), "is_conjugated":bond.is_conjugated(),
        "direction":bond.direction().rdkit_code(), "stereo":bond.stereo().rdkit_code(),
        "stereo_atom_references":bond.stereo_atom_references().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "unknown_stereo":bond.unknown_stereo(), "temporary_flags":bond.temporary_flags().to_string(),
        "properties":properties(ordered_bond_properties(bond)),
        "carrier_query":bond.query().map(|query| tree(query, bond_predicate)),
        "predicate_origin":if value.predicate_is_carrier_derived() {"carrier_derived"} else {"explicit"},
        "predicate":tree(value.predicate(), bond_predicate)})
}
fn stereo_group(value: &StereoGroup) -> Value {
    let kind = match value.kind() {
        StereoGroupKind::Absolute => "Absolute",
        StereoGroupKind::Or => "Or",
        StereoGroupKind::And => "And",
    };
    json!({"id":value.id(), "write_id":value.write_id(), "kind":kind,
        "atoms":value.atoms().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "bonds":value.bonds().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>()})
}
fn substance_group(value: &SubstanceGroup) -> Value {
    let kind = match value.kind() {
        SubstanceGroupKind::Data => json!({"kind":"Data"}),
        SubstanceGroupKind::Superatom => json!({"kind":"Superatom"}),
        SubstanceGroupKind::MultipleGroup => json!({"kind":"MultipleGroup"}),
        SubstanceGroupKind::StructuralRepeatUnit => json!({"kind":"StructuralRepeatUnit"}),
        SubstanceGroupKind::Monomer => json!({"kind":"Monomer"}),
        SubstanceGroupKind::Copolymer => json!({"kind":"Copolymer"}),
        SubstanceGroupKind::Crosslink => json!({"kind":"Crosslink"}),
        SubstanceGroupKind::Graft => json!({"kind":"Graft"}),
        SubstanceGroupKind::Modification => json!({"kind":"Modification"}),
        SubstanceGroupKind::Mer => json!({"kind":"Mer"}),
        SubstanceGroupKind::AnyPolymer => json!({"kind":"AnyPolymer"}),
        SubstanceGroupKind::MixtureComponent => json!({"kind":"MixtureComponent"}),
        SubstanceGroupKind::Mixture => json!({"kind":"Mixture"}),
        SubstanceGroupKind::Formulation => json!({"kind":"Formulation"}),
        SubstanceGroupKind::Generic(value) => json!({"kind":"Generic", "value":text(value)}),
    };
    let connection = value.connection().map(|item| match item {
        SGroupConnection::HeadToHead => json!({"kind":"HeadToHead"}),
        SGroupConnection::HeadToTail => json!({"kind":"HeadToTail"}),
        SGroupConnection::Either => json!({"kind":"Either"}),
        SGroupConnection::Unknown(value) => json!({"kind":"Unknown", "value":text(value)}),
    });
    let bracket_style = value.bracket_style().map(|item| match item {
        SGroupBracketStyle::Bracket => json!({"kind":"Bracket"}),
        SGroupBracketStyle::Parenthesis => json!({"kind":"Parenthesis"}),
        SGroupBracketStyle::None => json!({"kind":"None"}),
        SGroupBracketStyle::Unknown(value) => json!({"kind":"Unknown", "value":text(value)}),
    });
    let display = value.display().map(|item| json!({
        "brackets":item.brackets.iter().map(|bracket| bracket.points.iter().map(|row| row.iter().map(|x| float_bits(*x)).collect::<Vec<_>>()).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "field_position":item.field_position.map(|row| row.iter().map(|x| float_bits(*x)).collect::<Vec<_>>()),
        "display_tag":item.display_tag.as_ref().map(text)}));
    let data = value.data().map(|item| json!({"field_name":item.field_name.as_ref().map(text), "field_type":item.field_type.as_ref().map(text), "field_info":item.field_info.as_ref().map(text), "field_display":item.field_display.as_ref().map(text), "units":item.units.as_ref().map(text), "query_type":item.query_type.as_ref().map(text), "query_op":item.query_op.as_ref().map(text), "values":item.values.iter().map(text).collect::<Vec<_>>() }));
    json!({"id":usize_value(value.id().index()), "rdkit_sequence_id":value.rdkit_sequence_id(), "external_id":value.external_id(), "kind":kind,
        "atoms":value.atoms().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "bonds":value.bonds().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "bond_roles":value.stored_bond_roles().iter().map(|(bond, role)| json!({"bond":usize_value(bond.index()), "role":match role {SGroupBondRole::Crossing=>"Crossing", SGroupBondRole::Contained=>"Contained"}})).collect::<Vec<_>>(),
        "head_crossing_bonds":value.head_crossing_bonds().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "crossing_bond_correspondence":value.crossing_bond_correspondence().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "parent_atoms":value.parent_atoms().iter().map(|id| usize_value(id.index())).collect::<Vec<_>>(),
        "parent":value.parent().map(|id| usize_value(id.index())), "label":value.label().map(text),
        "connection":connection, "subtype":value.subtype().map(text), "bracket_style":bracket_style,
        "expansion_state":value.expansion_state().map(text), "class":value.class().map(text),
        "component_number":value.component_number(), "display":display, "data":data,
        "attach_points":value.attach_points().iter().map(|item| json!({"atom":usize_value(item.atom.index()), "leaving_atom":item.leaving_atom.map(|id| usize_value(id.index())), "label":item.label.as_ref().map(text), "order":item.order})).collect::<Vec<_>>(),
        "cstates":value.cstates().iter().map(|item| json!({"bond":usize_value(item.bond.index()), "vector_bits":item.vector.iter().map(|x| float_bits(*x)).collect::<Vec<_>>()})).collect::<Vec<_>>(),
        "properties":properties(value.property_records()), "data_fields":value.data_fields().iter().map(text).collect::<Vec<_>>()})
}
fn text_map(map: &std::collections::BTreeMap<PropertyText, PropertyText>) -> Value {
    Value::Array(
        map.iter()
            .map(|(key, value)| json!({"key":text(key), "value":text(value)}))
            .collect(),
    )
}
fn ring_graph(value: &cosmolkit_model::ring_decomposition::RingGraph) -> Value {
    let cosmolkit_model::ring_decomposition::RingGraph {
        node_count,
        adjacency,
        edges,
        edge_ids_by_endpoints,
    } = value;
    json!({"node_count":usize_value(*node_count),
        "adjacency":adjacency.iter().map(|row| row.iter().map(|(node, edge)| [usize_value(*node), usize_value(*edge)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "edges":edges.iter().map(|edge| json!({"id":usize_value(edge.id), "from":usize_value(edge.from), "to":usize_value(edge.to)})).collect::<Vec<_>>(),
        "edge_ids_by_endpoints":edge_ids_by_endpoints.iter().map(|(&(a,b), &id)| [usize_value(a),usize_value(b),usize_value(id)]).collect::<Vec<_>>()})
}
fn ring_decomposition(value: &cosmolkit_model::ring_decomposition::RingDecomposition) -> Value {
    // Exact stored state only; no ring reconstruction. O(size of the stored decomposition).
    let families = |values: &[cosmolkit_model::ring_decomposition::RingFamily]| {
        values.iter().map(|family| json!({"nodes":family.nodes.iter().copied().map(usize_value).collect::<Vec<_>>(), "edges":family.edges.iter().copied().map(usize_value).collect::<Vec<_>>()})).collect::<Vec<_>>()
    };
    let components = value.components.iter().map(|component| {
        let cosmolkit_model::ring_decomposition::RingComponent { graph, original_nodes, original_edges, predecessor, distance, reachable, directed_paths, cycle_families, prototype_counts, relations, urfs } = component;
        json!({"graph":ring_graph(graph), "original_nodes":original_nodes, "original_edges":original_edges,
            "predecessor":predecessor, "distance":distance, "reachable":reachable, "directed_paths":directed_paths,
            "cycle_families":cycle_families.iter().map(|family| {
                let cosmolkit_model::ring_decomposition::RingCycleFamily { weight, root, p, q, x, prototype, relevant } = family;
                json!({"weight":usize_value(*weight), "root":usize_value(*root), "p":usize_value(*p), "q":usize_value(*q), "x":x.map(usize_value), "prototype":prototype, "relevant":relevant})
            }).collect::<Vec<_>>(), "prototype_counts":prototype_counts, "relations":relations, "urfs":urfs})
    }).collect::<Vec<_>>();
    json!({"graph":ring_graph(&value.graph), "urfs":families(&value.urfs), "relevant_cycle_count_bits":float_bits(value.relevant_cycle_count()), "components":components})
}
fn ring_info(value: &SourceRingInfo) -> Value {
    let atom_lists = |rows: &[Vec<AtomId>]| {
        rows.iter()
            .map(|row| {
                row.iter()
                    .map(|id| usize_value(id.index()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let bond_lists = |rows: &[Vec<BondId>]| {
        rows.iter()
            .map(|row| {
                row.iter()
                    .map(|id| usize_value(id.index()))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>()
    };
    let usize_lists = |rows: &[Vec<usize>]| {
        rows.iter()
            .map(|row| row.iter().map(|id| usize_value(*id)).collect::<Vec<_>>())
            .collect::<Vec<_>>()
    };
    json!({"initialized":value.initialized, "find_type":value.find_type,
        "atom_members":usize_lists(&value.atom_members), "bond_members":usize_lists(&value.bond_members),
        "atom_rings":atom_lists(&value.atom_rings), "bond_rings":bond_lists(&value.bond_rings),
        "atom_ring_families":atom_lists(&value.atom_ring_families), "bond_ring_families":bond_lists(&value.bond_ring_families),
        "relevant_cycle_count":value.relevant_cycle_count.map(usize_value), "decomposition":value.decomposition.as_deref().map(ring_decomposition), "fused_rings":value.fused_rings,
        "num_fused_bonds":value.num_fused_bonds.iter().copied().map(usize_value).collect::<Vec<_>>()})
}
fn graph(value: &QueryGraph) -> Value {
    json!({"atoms":value.atoms().iter().map(atom).collect::<Vec<_>>(),
        "bonds":value.bonds().iter().map(bond).collect::<Vec<_>>(),
        "adjacency":value.adjacency().iter().map(|row| row.iter().map(|(atom,bond)| [usize_value(*atom),usize_value(*bond)]).collect::<Vec<_>>()).collect::<Vec<_>>(),
        "properties":properties(value.ordered_props()),
        "conformers_2d":value.conformers_2d().iter().map(|item| json!({"id":usize_value(item.id()), "coordinates_bits":item.coordinates().iter().map(|row| row.iter().map(|x| float_bits(*x)).collect::<Vec<_>>()).collect::<Vec<_>>(), "properties":text_map(item.props())})).collect::<Vec<_>>(),
        "conformers_3d":value.conformers_3d().iter().map(|item| json!({"id":usize_value(item.id()), "is_3d":item.is_3d(), "coordinates_bits":item.coordinates().iter().map(|row| row.iter().map(|x| float_bits(*x)).collect::<Vec<_>>()).collect::<Vec<_>>(), "properties":text_map(item.props())})).collect::<Vec<_>>(),
        "source_conformer_order":value.source_conformer_order().map(|order| order.iter().map(|item| match item {CoordinateDimension::TwoD => "TwoD", CoordinateDimension::ThreeD => "ThreeD"}).collect::<Vec<_>>()),
        "stereo_groups":value.stereo_groups().iter().map(stereo_group).collect::<Vec<_>>(),
        "substance_groups":query_substance_groups(value).iter().map(substance_group).collect::<Vec<_>>(),
        "source_ring_info":ring_info(value.source_ring_info())})
}

/// Describe stored query state without cloning, normalization, or decoding.
#[doc(hidden)]
pub fn query_graph_parameter_metadata(value: &QueryGraph) -> Value {
    // Native parameter descriptor: every modeled field is read exactly once,
    // preserving source order and tags. O(stored graph, recursive trees and
    // metadata); nested descriptors allocate their JSON representation.
    json!({"schema":"cosmolkit-query-graph-parameters", "schema_version":1, "graph":graph(value)})
}

#[cfg(test)]
mod tests {
    use super::*;
    fn graph_with_atom(predicate: QueryNode<AtomQueryPredicate>) -> QueryGraph {
        let atom = QueryAtom::from_parts(
            Atom::from_spec(AtomId::new(0), AtomSpec::new(Element::C)),
            predicate,
        );
        QueryGraph::from_parts(
            vec![atom],
            vec![],
            Vec::<(PropertyText, PropertyValue)>::new(),
            vec![],
            vec![],
            vec![],
        )
        .unwrap()
    }
    #[test]
    fn every_predicate_variant_is_tagged_without_fallback() {
        let cases = vec![
            (AtomQueryPredicate::Any, "Any"),
            (AtomQueryPredicate::AtomicNumber(7), "AtomicNumber"),
            (
                AtomQueryPredicate::AtomType {
                    atomic_number: 6,
                    aromatic: true,
                },
                "AtomType",
            ),
            (
                AtomQueryPredicate::AtomicNumberIn(vec![6, 8]),
                "AtomicNumberIn",
            ),
            (
                AtomQueryPredicate::AtomicNumberNotIn(vec![6, 8]),
                "AtomicNumberNotIn",
            ),
            (AtomQueryPredicate::FormalCharge(-7), "FormalCharge"),
            (
                AtomQueryPredicate::NegativeFormalCharge(-7),
                "NegativeFormalCharge",
            ),
            (
                AtomQueryPredicate::NumRadicalElectrons(7),
                "NumRadicalElectrons",
            ),
            (AtomQueryPredicate::HasChiralTag, "HasChiralTag"),
            (AtomQueryPredicate::MissingChiralTag, "MissingChiralTag"),
            (AtomQueryPredicate::Isotope(-7), "Isotope"),
            (AtomQueryPredicate::HydrogenCount(-7), "HydrogenCount"),
            (
                AtomQueryPredicate::HasImplicitHydrogen,
                "HasImplicitHydrogen",
            ),
            (
                AtomQueryPredicate::ImplicitHydrogenCount(-7),
                "ImplicitHydrogenCount",
            ),
            (
                AtomQueryPredicate::ImplicitHydrogenCountLessEqual(7),
                "ImplicitHydrogenCountLessEqual",
            ),
            (AtomQueryPredicate::ImplicitValence(-7), "ImplicitValence"),
            (AtomQueryPredicate::ExplicitValence(-7), "ExplicitValence"),
            (AtomQueryPredicate::ExplicitDegree(-7), "ExplicitDegree"),
            (
                AtomQueryPredicate::ExplicitDegreeLessEqual(7),
                "ExplicitDegreeLessEqual",
            ),
            (
                AtomQueryPredicate::NonHydrogenDegree(7),
                "NonHydrogenDegree",
            ),
            (
                AtomQueryPredicate::NonHydrogenDegreeLessEqual(7),
                "NonHydrogenDegreeLessEqual",
            ),
            (
                AtomQueryPredicate::NonHydrogenDegreeGreaterEqual(7),
                "NonHydrogenDegreeGreaterEqual",
            ),
            (AtomQueryPredicate::HeavyAtomDegree(7), "HeavyAtomDegree"),
            (
                AtomQueryPredicate::NumHeteroatomNeighbors(-7),
                "NumHeteroatomNeighbors",
            ),
            (
                AtomQueryPredicate::HasHeteroatomNeighbors,
                "HasHeteroatomNeighbors",
            ),
            (
                AtomQueryPredicate::NumAliphaticHeteroatomNeighbors(-7),
                "NumAliphaticHeteroatomNeighbors",
            ),
            (
                AtomQueryPredicate::HasAliphaticHeteroatomNeighbors,
                "HasAliphaticHeteroatomNeighbors",
            ),
            (AtomQueryPredicate::RingBondCount(-7), "RingBondCount"),
            (
                AtomQueryPredicate::RingBondCountLessEqual(7),
                "RingBondCountLessEqual",
            ),
            (AtomQueryPredicate::HasRingBond, "HasRingBond"),
            (AtomQueryPredicate::IsBridgehead, "IsBridgehead"),
            (AtomQueryPredicate::IsAromatic(true), "IsAromatic"),
            (AtomQueryPredicate::IsUnsaturated, "IsUnsaturated"),
            (
                AtomQueryPredicate::RecursiveSmarts(RecursiveStructureQuery::new()),
                "RecursiveSmarts",
            ),
            (
                AtomQueryPredicate::HasProperty("test".into()),
                "HasProperty",
            ),
            (
                AtomQueryPredicate::PropertyValue {
                    name: "name".into(),
                    value: "value".into(),
                },
                "PropertyValue",
            ),
            (AtomQueryPredicate::RGroupLabel(7), "RGroupLabel"),
            (
                AtomQueryPredicate::MolFileAlias("test".into()),
                "MolFileAlias",
            ),
            (
                AtomQueryPredicate::HybridizationMatch(Hybridization::Sp),
                "HybridizationMatch",
            ),
            (AtomQueryPredicate::TotalDegree(-7), "TotalDegree"),
            (
                AtomQueryPredicate::TotalDegreeLessEqual(7),
                "TotalDegreeLessEqual",
            ),
            (
                AtomQueryPredicate::TotalDegreeGreaterEqual(7),
                "TotalDegreeGreaterEqual",
            ),
            (AtomQueryPredicate::TotalValence(-7), "TotalValence"),
            (
                AtomQueryPredicate::TotalValenceLessEqual(7),
                "TotalValenceLessEqual",
            ),
            (
                AtomQueryPredicate::TotalValenceGreaterEqual(7),
                "TotalValenceGreaterEqual",
            ),
            (AtomQueryPredicate::InRing, "InRing"),
            (AtomQueryPredicate::NumAtomRings(-7), "NumAtomRings"),
            (AtomQueryPredicate::InRingOfSize(-7), "InRingOfSize"),
            (
                AtomQueryPredicate::InRingOfSizeLessEqual(7),
                "InRingOfSizeLessEqual",
            ),
            (
                AtomQueryPredicate::InRingOfSizeGreaterEqual(7),
                "InRingOfSizeGreaterEqual",
            ),
            (AtomQueryPredicate::SmallestRingSize(-7), "SmallestRingSize"),
            (
                AtomQueryPredicate::SmallestRingSizeLessEqual(7),
                "SmallestRingSizeLessEqual",
            ),
            (
                AtomQueryPredicate::SmallestRingSizeGreaterEqual(7),
                "SmallestRingSizeGreaterEqual",
            ),
            (AtomQueryPredicate::Mass(7), "Mass"),
            (
                AtomQueryPredicate::ChiralTagMatch(ChiralTag::Unspecified),
                "ChiralTagMatch",
            ),
            (
                AtomQueryPredicate::ChiralPermutationMatch(7),
                "ChiralPermutationMatch",
            ),
            (AtomQueryPredicate::DegreeLessEqual(7), "DegreeLessEqual"),
            (
                AtomQueryPredicate::DegreeGreaterEqual(7),
                "DegreeGreaterEqual",
            ),
            (
                AtomQueryPredicate::Range(AtomRangeQuery::new(
                    AtomRangeBounds::LessEqual(1),
                    AtomRangeDataFunction::ExplicitDegree,
                )),
                "Range",
            ),
            (
                AtomQueryPredicate::UnsupportedFeature("opaque"),
                "UnsupportedFeature",
            ),
        ];
        for (value, name) in cases {
            assert_eq!(atom_predicate(&value)["kind"], name);
        }
        let cases = vec![
            (BondQueryPredicate::Any, "Any"),
            (BondQueryPredicate::Order(BondOrder::Single), "Order"),
            (
                BondQueryPredicate::OrderIn(vec![BondOrder::Single, BondOrder::Double]),
                "OrderIn",
            ),
            (BondQueryPredicate::IsAromatic(true), "IsAromatic"),
            (BondQueryPredicate::IsInRing(true), "IsInRing"),
            (
                BondQueryPredicate::Direction(BondDirection::None),
                "Direction",
            ),
            (BondQueryPredicate::Stereo(BondStereo::None), "Stereo"),
            (BondQueryPredicate::HasStereo, "HasStereo"),
            (BondQueryPredicate::IsConjugated, "IsConjugated"),
            (BondQueryPredicate::NumRingBonds(-7), "NumRingBonds"),
            (BondQueryPredicate::InRingOfSize(-7), "InRingOfSize"),
            (BondQueryPredicate::MinRingSize(-7), "MinRingSize"),
            (
                BondQueryPredicate::NumRingBondsGreaterEqual(7),
                "NumRingBondsGreaterEqual",
            ),
            (
                BondQueryPredicate::NumRingBondsLessEqual(7),
                "NumRingBondsLessEqual",
            ),
            (BondQueryPredicate::MolFileQueryCode(7), "MolFileQueryCode"),
            (
                BondQueryPredicate::HasProperty("test".into()),
                "HasProperty",
            ),
            (
                BondQueryPredicate::PropertyValue {
                    name: "name".into(),
                    value: "value".into(),
                },
                "PropertyValue",
            ),
            (
                BondQueryPredicate::UnsupportedFeature("opaque"),
                "UnsupportedFeature",
            ),
        ];
        for (value, name) in cases {
            assert_eq!(bond_predicate(&value)["kind"], name);
        }
    }
    #[test]
    fn nested_order_range_recursion_and_absence_remain_distinct() {
        let first = QueryNode::And(vec![
            QueryNode::Predicate(AtomQueryPredicate::AtomicNumber(6)),
            QueryNode::Not(Box::new(QueryNode::Predicate(AtomQueryPredicate::Any))),
        ]);
        let second = QueryNode::And(vec![
            QueryNode::Not(Box::new(QueryNode::Predicate(AtomQueryPredicate::Any))),
            QueryNode::Predicate(AtomQueryPredicate::AtomicNumber(6)),
        ]);
        assert_ne!(tree(&first, atom_predicate), tree(&second, atom_predicate));
        let range_a = AtomRangeQuery::new(
            AtomRangeBounds::Inclusive {
                lower: -2,
                upper: 5,
                lower_open: true,
                upper_open: false,
            },
            AtomRangeDataFunction::AtomRingSize {
                lower: 3,
                upper: 8,
                lower_open: false,
                upper_open: true,
            },
        );
        let encoded = range(&range_a);
        assert_eq!(encoded["bounds"]["lower_open"], true);
        assert_eq!(encoded["data_function"]["upper"], 8);
        let bond_range = bond_predicate(&BondQueryPredicate::NumRingBondsRange(
            AtomRangeBounds::LessEqual(2),
        ));
        assert_eq!(bond_range["bounds"]["value"], 2);
        let none = RecursiveStructureQuery::new();
        let some = RecursiveStructureQuery::from_query_graph(
            graph_with_atom(QueryNode::Predicate(AtomQueryPredicate::Any)),
            7,
        )
        .with_source_smarts(PropertyText::from_bytes(b"\xff\0"));
        assert_ne!(recursive(&none), recursive(&some));
        assert!(recursive(&none)["graph"].is_null());
        assert!(recursive(&none)["source_smarts"].is_null());
        assert_eq!(recursive(&some)["source_smarts"]["bytes"], json!([255, 0]));
        assert_eq!(recursive(&some)["serial_number"], 7);
        let empty_smarts =
            RecursiveStructureQuery::new().with_source_smarts(PropertyText::from_bytes(b""));
        assert_ne!(recursive(&none), recursive(&empty_smarts));
    }
    #[test]
    fn all_range_data_functions_and_property_kinds_remain_distinct() {
        let functions = [
            AtomRangeDataFunction::ExplicitDegree,
            AtomRangeDataFunction::NonHydrogenDegree,
            AtomRangeDataFunction::TotalDegree,
            AtomRangeDataFunction::TotalValence,
            AtomRangeDataFunction::NumAtomRings,
            AtomRangeDataFunction::NumHeteroatomNeighbors,
            AtomRangeDataFunction::NumAliphaticHeteroatomNeighbors,
            AtomRangeDataFunction::MinRingSize,
            AtomRangeDataFunction::RingBondCount,
            AtomRangeDataFunction::ImplicitHydrogenCount,
            AtomRangeDataFunction::FormalCharge,
            AtomRangeDataFunction::NegativeFormalCharge,
            AtomRangeDataFunction::AtomRingSize {
                lower: 1,
                upper: 7,
                lower_open: true,
                upper_open: false,
            },
        ];
        let mut kinds = std::collections::BTreeSet::new();
        for function in functions {
            let descriptor = range(&AtomRangeQuery::new(
                AtomRangeBounds::GreaterEqual(-4),
                function,
            ));
            assert_eq!(descriptor["bounds"]["kind"], "GreaterEqual");
            kinds.insert(
                descriptor["data_function"]["kind"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
            );
        }
        assert_eq!(kinds.len(), functions.len());
        let values = [
            PropertyValue::String(PropertyText::from_bytes(b"\xff")),
            PropertyValue::Int(-1),
            PropertyValue::UInt(u32::MAX),
            PropertyValue::IntVector(vec![1, -2]),
            PropertyValue::StringVector(vec![PropertyText::from_bytes(b"\0")]),
            PropertyValue::Double(f64::from_bits(0xfff8000000000007)),
            PropertyValue::Bool(true),
        ];
        let kinds: Vec<_> = values
            .iter()
            .map(|value| property(value)["kind"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(
            kinds,
            [
                "String",
                "Int",
                "UInt",
                "IntVector",
                "StringVector",
                "Double",
                "Bool"
            ]
        );
        assert_eq!(property(&values[5])["bits"], "0xfff8000000000007");
        let mut recursive = RecursiveStructureQuery::new();
        recursive.insert_atom_index(-9);
        recursive.insert_atom_index(2);
        assert_eq!(super::recursive(&recursive)["atom_indices"], json!([-9, 2]));
    }
    #[test]
    fn group_conformer_ring_and_optional_collections_are_distinct() {
        let mut first = graph_with_atom(QueryNode::Predicate(AtomQueryPredicate::Any));
        let mut second = graph_with_atom(QueryNode::Predicate(AtomQueryPredicate::Any));
        second.set_source_conformer_order(Some(vec![])).unwrap();
        assert_ne!(
            query_graph_parameter_metadata(&first),
            query_graph_parameter_metadata(&second)
        );
        first
            .add_conformer_3d(Conformer3D::new(5, vec![[1.0, 2.0, 3.0]], false))
            .unwrap();
        let desc = query_graph_parameter_metadata(&first);
        assert_eq!(desc["graph"]["conformers_3d"][0]["is_3d"], false);
        let mut group = SubstanceGroup::new(SubstanceGroupId::new(0), SubstanceGroupKind::Data)
            .with_atoms(vec![AtomId::new(0)])
            .with_connection(SGroupConnection::Unknown(PropertyText::from_bytes(b"\xff")))
            .with_data(SGroupData {
                field_name: Some(PropertyText::from_bytes(b"\0")),
                values: vec![PropertyText::from_bytes(b"\xff")],
                ..Default::default()
            });
        group.set_prop("z", PropertyValue::Int(1)).unwrap();
        group.set_prop("a", PropertyValue::Int(2)).unwrap();
        replace_query_substance_groups(&mut first, vec![group]).unwrap();
        let mut rings = SourceRingInfo {
            initialized: true,
            find_type: 3,
            atom_ring_families: vec![vec![AtomId::new(0)]],
            fused_rings: vec![vec![true, false]],
            num_fused_bonds: vec![4],
            ..Default::default()
        };
        first.replace_source_ring_info(rings.clone());
        let encoded = query_graph_parameter_metadata(&first);
        assert_eq!(
            encoded["graph"]["substance_groups"][0]["connection"]["value"]["bytes"],
            json!([255])
        );
        assert_eq!(
            encoded["graph"]["substance_groups"][0]["data"]["values"][0]["bytes"],
            json!([255])
        );
        assert_eq!(
            encoded["graph"]["substance_groups"][0]["properties"][0]["key"]["bytes"],
            json!([122])
        );
        assert_eq!(
            encoded["graph"]["source_ring_info"]["atom_ring_families"],
            json!([["0"]])
        );
        assert_eq!(
            encoded["graph"]["source_ring_info"]["fused_rings"],
            json!([[true, false]])
        );
        rings.num_fused_bonds[0] = 5;
        first.replace_source_ring_info(rings);
        assert_ne!(query_graph_parameter_metadata(&first), encoded);
    }
    #[test]
    fn stored_ring_decompositions_remain_distinct() {
        use cosmolkit_model::ring_decomposition::{RingDecomposition, RingGraph};
        use std::{collections::BTreeMap, sync::Arc};
        let graph = RingGraph {
            node_count: 0,
            adjacency: vec![],
            edges: vec![],
            edge_ids_by_endpoints: BTreeMap::new(),
        };
        let mut first = graph_with_atom(QueryNode::Predicate(AtomQueryPredicate::Any));
        let mut rings = SourceRingInfo::default();
        rings.decomposition = Some(Arc::new(
            RingDecomposition::new(graph.clone(), vec![], 0.0, vec![]).unwrap(),
        ));
        first.replace_source_ring_info(rings.clone());
        let encoded = query_graph_parameter_metadata(&first);
        rings.decomposition = Some(Arc::new(
            RingDecomposition::new(graph, vec![], 1.0, vec![]).unwrap(),
        ));
        first.replace_source_ring_info(rings);
        assert_ne!(query_graph_parameter_metadata(&first), encoded);
        assert_eq!(
            query_graph_parameter_metadata(&first.copy_stored_state()),
            query_graph_parameter_metadata(&first)
        );
    }
    #[test]
    fn exact_snapshot_matches_original_nested_descriptor_but_source_clone_remains_distinct() {
        let mut inner = graph_with_atom(QueryNode::Predicate(AtomQueryPredicate::AtomicNumber(6)));
        inner
            .set_prop(
                PropertyText::from_bytes(b"raw\xff"),
                PropertyValue::String(PropertyText::from_bytes(b"\xff\0")),
            )
            .unwrap();
        inner
            .add_conformer_3d(Conformer3D::new(7, vec![[1.0, -0.0, 3.0]], true))
            .unwrap();
        inner.replace_source_ring_info(SourceRingInfo {
            initialized: true,
            atom_members: vec![vec![0]],
            ..Default::default()
        });
        let mut recursive = RecursiveStructureQuery::from_query_graph(inner, 19)
            .with_source_smarts(PropertyText::from_bytes(b"\xff"));
        recursive.insert_atom_index(-3);
        recursive.set_initialized(true);
        let outer = graph_with_atom(QueryNode::And(vec![
            QueryNode::Predicate(AtomQueryPredicate::RecursiveSmarts(recursive)),
            QueryNode::Or(vec![]),
        ]));
        let before = query_graph_parameter_metadata(&outer);
        let exact = outer.copy_stored_state();
        assert_eq!(query_graph_parameter_metadata(&exact), before);
        assert_eq!(query_graph_parameter_metadata(&outer), before);
        assert_ne!(query_graph_parameter_metadata(&outer.clone()), before);
    }
    #[test]
    fn full_graph_descriptor_preserves_bytes_bits_origins_and_order() {
        let mut carrier = Atom::from_spec(AtomId::new(0), AtomSpec::new(Element::C));
        carrier.set_temporary_flags(u64::MAX);
        carrier.set_pdb_residue_info(Some(
            AtomPdbResidueInfo::new(PropertyText::from_bytes(b"\xff"), 7, "RES", 2, "A", false)
                .with_occupancy(-0.0)
                .with_temp_factor(f64::from_bits(0x7ff8000000000042)),
        ));
        let mut atom =
            QueryAtom::from_parts(carrier, QueryNode::Predicate(AtomQueryPredicate::Any));
        atom.set_prop(
            PropertyText::from_bytes(b"z\xff"),
            PropertyValue::String(PropertyText::from_bytes(b"\0\xff")),
        )
        .unwrap();
        atom.set_prop("a", PropertyValue::Double(-0.0)).unwrap();
        let other = QueryAtom::from_carrier_parts(
            Atom::from_spec(AtomId::new(1), AtomSpec::new(Element::O)),
            QueryNode::Predicate(AtomQueryPredicate::Any),
        );
        let mut bond = Bond::from_spec(
            BondId::new(0),
            BondSpec::new(AtomId::new(0), AtomId::new(1), BondOrder::Single),
        );
        bond.set_temporary_flags(19);
        bond.set_source_stereo_atom_references(vec![
            AtomId::new(1),
            AtomId::new(0),
            AtomId::new(1),
        ]);
        let bond =
            QueryBond::from_carrier_parts(bond, QueryNode::Predicate(BondQueryPredicate::Any));
        let conf = Conformer3D::new(
            4,
            vec![
                [0.0, -0.0, f64::from_bits(0x7ff8000000000042)],
                [1.0, 2.0, 3.0],
            ],
            true,
        )
        .with_prop(
            PropertyText::from_bytes(b"k\xff"),
            PropertyText::from_bytes(b"v\0"),
        );
        let stereo = StereoGroup::new(
            StereoGroupKind::Or,
            vec![AtomId::new(1)],
            vec![BondId::new(0)],
        )
        .unwrap()
        .with_id(9)
        .with_write_id(11);
        let mut graph = QueryGraph::from_parts(
            vec![atom, other],
            vec![bond],
            vec![
                (
                    PropertyText::from_bytes(b"z\xff"),
                    PropertyValue::Bool(true),
                ),
                (PropertyText::from("a"), PropertyValue::Int(3)),
            ],
            vec![],
            vec![conf],
            vec![stereo],
        )
        .unwrap();
        graph
            .set_source_conformer_order(Some(vec![CoordinateDimension::ThreeD]))
            .unwrap();
        let group = SubstanceGroup::new(
            SubstanceGroupId::new(0),
            SubstanceGroupKind::Generic(PropertyText::from_bytes(b"\xff")),
        )
        .with_atoms(vec![AtomId::new(0)])
        .with_bonds(vec![BondId::new(0)])
        .with_display(SGroupDisplay {
            brackets: vec![SGroupBracket::new([[0.0, -0.0, f64::INFINITY]; 3])],
            field_position: Some([-0.0, 2.0]),
            display_tag: Some(PropertyText::from_bytes(b"\xff")),
        });
        replace_query_substance_groups(&mut graph, vec![group]).unwrap();
        graph.replace_source_ring_info(SourceRingInfo {
            initialized: true,
            find_type: 2,
            atom_members: vec![vec![3, 1]],
            atom_rings: vec![vec![AtomId::new(1), AtomId::new(0)]],
            relevant_cycle_count: Some(5),
            ..Default::default()
        });
        let encoded = query_graph_parameter_metadata(&graph);
        assert_eq!(encoded, query_graph_parameter_metadata(&graph));
        assert_eq!(encoded["schema_version"], 1);
        let g = &encoded["graph"];
        assert_eq!(g["atoms"][0]["temporary_flags"], u64::MAX.to_string());
        assert_eq!(g["atoms"][0]["predicate_origin"], "explicit");
        assert_eq!(g["atoms"][1]["predicate_origin"], "carrier_derived");
        assert_eq!(
            g["atoms"][0]["properties"][0]["key"]["bytes"],
            json!([122, 255])
        );
        assert_eq!(
            g["atoms"][0]["properties"][1]["value"]["bits"],
            "0x8000000000000000"
        );
        assert_eq!(
            g["atoms"][0]["pdb_residue_info"]["temp_factor_bits"],
            "0x7ff8000000000042"
        );
        assert_eq!(
            g["bonds"][0]["stereo_atom_references"],
            json!(["1", "0", "1"])
        );
        assert_eq!(
            g["conformers_3d"][0]["coordinates_bits"][0][2],
            "0x7ff8000000000042"
        );
        assert_eq!(g["source_conformer_order"], json!(["ThreeD"]));
        assert_eq!(g["stereo_groups"][0]["write_id"], 11);
        assert_eq!(
            g["substance_groups"][0]["kind"]["value"]["bytes"],
            json!([255])
        );
        assert_eq!(g["source_ring_info"]["atom_members"], json!([["3", "1"]]));
        let json = serde_json::to_string(&encoded).unwrap();
        assert_eq!(serde_json::from_str::<Value>(&json).unwrap(), encoded);
        let mut changed = graph.clone();
        changed.replace_source_ring_info(SourceRingInfo::default());
        assert_ne!(query_graph_parameter_metadata(&changed), encoded);
    }
}
