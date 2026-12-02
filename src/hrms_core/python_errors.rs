use polars::prelude::PolarsError;

pub(crate) fn polars_error(error: PolarsError) -> pyo3::PyErr {
    use pyo3::prelude::*;
    let class_name = match &error {
        PolarsError::AssertionError(_) => {
            return pyo3::exceptions::PyAssertionError::new_err(error.to_string());
        }
        PolarsError::IO { .. } => return pyo3::exceptions::PyIOError::new_err(error.to_string()),
        PolarsError::OutOfBounds(_) => {
            return pyo3::exceptions::PyIndexError::new_err(error.to_string());
        }
        PolarsError::Context { .. } | PolarsError::ExprContext { .. } | PolarsError::Attached { .. } => {
            return polars_error(error.context_trace());
        }
        PolarsError::Python { .. } => {
            if let PolarsError::Python { error } = error {
                return error.0;
            } else {
                unreachable!()
            }
        }
        PolarsError::ComputeError(_) => "ComputeError",
        PolarsError::NoData(_) => "NoDataError",
        PolarsError::ShapeMismatch(_) => "ShapeError",
        PolarsError::SchemaMismatch(_) => "SchemaError",
        PolarsError::InvalidOperation(_) => "InvalidOperationError",
        PolarsError::Duplicate(_) => "DuplicateError",
        PolarsError::ColumnNotFound(_) => "ColumnNotFoundError",
        PolarsError::SchemaFieldNotFound(_) => "SchemaFieldNotFoundError",
        PolarsError::StructFieldNotFound(_) => "StructFieldNotFoundError",
        PolarsError::StringCacheMismatch(_) => "StringCacheMismatchError",
        PolarsError::SQLInterface(_) => "SQLInterfaceError",
        PolarsError::SQLSyntax(_) => "SQLSyntaxError",
    };
    Python::attach(|py| {
        let exception = py
            .import("polars.exceptions")
            .and_then(|module| module.getattr(class_name))
            .and_then(|class| class.call1((error.to_string(),)));
        match exception {
            Ok(exception) => PyErr::from_value(exception),
            Err(error) => error,
        }
    })
}
