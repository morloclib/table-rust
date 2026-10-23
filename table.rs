// Rust implementations for the table stdlib module. A Table is an arrow-rs
// RecordBatch, the form it crosses pools in (Arrow C Data Interface). Row
// operations use arrow's own kernels, so every column type a table can hold
// is supported without a per-type dispatch here.

use std::collections::HashSet;
use std::sync::Arc;

use rustmorloc::arrow_array::cast::AsArray;
use rustmorloc::arrow_array::types::{
    Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use rustmorloc::arrow_array::{
    Array, ArrayRef, BooleanArray, PrimitiveArray, RecordBatch, StringArray, UInt64Array,
};
use rustmorloc::arrow_schema::{DataType, Field, Schema as ArrowSchema, SortOptions};

// A Vector element type and its Arrow column type.
pub trait MorlocTableElem: Sized {
    fn morloc_tbl_dtype() -> DataType;
    fn morloc_tbl_to_array(xs: &[Self]) -> ArrayRef;
    fn morloc_tbl_from_array(name: &str, a: &ArrayRef) -> Vec<Self>;
}

fn morloc_tbl_no_nulls(name: &str, a: &ArrayRef) {
    if a.null_count() > 0 {
        rustmorloc::morloc_throw(format!("table-rust: column '{}' holds {} null value(s)", name, a.null_count()));
    }
}

fn morloc_tbl_wrong_type(name: &str, a: &ArrayRef, want: &DataType) -> ! {
    rustmorloc::morloc_throw(format!(
        "table-rust: column '{}' has type {}, expected {}",
        name,
        a.data_type(),
        want
    ))
}

macro_rules! morloc_tbl_primitive {
    ($($t:ty => $arrow:ty, $dt:expr);* $(;)?) => {
        $(impl MorlocTableElem for $t {
            fn morloc_tbl_dtype() -> DataType { $dt }
            fn morloc_tbl_to_array(xs: &[$t]) -> ArrayRef {
                Arc::new(PrimitiveArray::<$arrow>::from(xs.to_vec()))
            }
            fn morloc_tbl_from_array(name: &str, a: &ArrayRef) -> Vec<$t> {
                match a.as_primitive_opt::<$arrow>() {
                    Some(p) => {
                        morloc_tbl_no_nulls(name, a);
                        p.values().to_vec()
                    }
                    None => morloc_tbl_wrong_type(name, a, &$dt),
                }
            }
        })*
    };
}

morloc_tbl_primitive! {
    i8 => Int8Type, DataType::Int8;
    i16 => Int16Type, DataType::Int16;
    i32 => Int32Type, DataType::Int32;
    i64 => Int64Type, DataType::Int64;
    u8 => UInt8Type, DataType::UInt8;
    u16 => UInt16Type, DataType::UInt16;
    u32 => UInt32Type, DataType::UInt32;
    u64 => UInt64Type, DataType::UInt64;
    f32 => Float32Type, DataType::Float32;
    f64 => Float64Type, DataType::Float64;
}

impl MorlocTableElem for bool {
    fn morloc_tbl_dtype() -> DataType {
        DataType::Boolean
    }
    fn morloc_tbl_to_array(xs: &[bool]) -> ArrayRef {
        Arc::new(BooleanArray::from(xs.to_vec()))
    }
    fn morloc_tbl_from_array(name: &str, a: &ArrayRef) -> Vec<bool> {
        match a.as_boolean_opt() {
            Some(b) => {
                morloc_tbl_no_nulls(name, a);
                b.values().iter().collect()
            }
            None => morloc_tbl_wrong_type(name, a, &DataType::Boolean),
        }
    }
}

impl MorlocTableElem for String {
    fn morloc_tbl_dtype() -> DataType {
        DataType::Utf8
    }
    fn morloc_tbl_to_array(xs: &[String]) -> ArrayRef {
        Arc::new(StringArray::from(xs.to_vec()))
    }
    fn morloc_tbl_from_array(name: &str, a: &ArrayRef) -> Vec<String> {
        morloc_tbl_no_nulls(name, a);
        match a.data_type() {
            DataType::Utf8 => a.as_string::<i32>().iter().map(|s| s.unwrap_or("").to_string()).collect(),
            DataType::LargeUtf8 => a.as_string::<i64>().iter().map(|s| s.unwrap_or("").to_string()).collect(),
            DataType::Utf8View => a.as_string_view().iter().map(|s| s.unwrap_or("").to_string()).collect(),
            _ => morloc_tbl_wrong_type(name, a, &DataType::Utf8),
        }
    }
}

fn morloc_tbl_ok<T>(r: Result<T, rustmorloc::arrow_schema::ArrowError>, what: &str) -> T {
    match r {
        Ok(x) => x,
        Err(e) => rustmorloc::morloc_throw(format!("table-rust: {}: {}", what, e)),
    }
}

fn morloc_tbl_column(t: &RecordBatch, name: &str) -> usize {
    match t.schema().index_of(name) {
        Ok(i) => i,
        Err(_) => rustmorloc::morloc_throw(format!("table-rust: column '{}' not found", name)),
    }
}

fn morloc_tbl_build(fields: Vec<Field>, columns: Vec<ArrayRef>, rows: usize, what: &str) -> RecordBatch {
    let schema = Arc::new(ArrowSchema::new(fields));
    let opts = rustmorloc::arrow_array::RecordBatchOptions::new().with_row_count(Some(rows));
    morloc_tbl_ok(RecordBatch::try_new_with_options(schema, columns, &opts), what)
}

fn morloc_tbl_take(t: &RecordBatch, idx: Vec<u64>) -> RecordBatch {
    let indices = UInt64Array::from(idx);
    morloc_tbl_ok(arrow_select::take::take_record_batch(t, &indices), "gathering rows")
}

pub fn morloc_tbl_asCol<A: MorlocTableElem>(f: &String, xs: &[A]) -> RecordBatch {
    morloc_tbl_build(
        vec![Field::new(f.as_str(), A::morloc_tbl_dtype(), true)],
        vec![A::morloc_tbl_to_array(xs)],
        xs.len(),
        "building a column",
    )
}

pub fn morloc_tbl_nrow(t: &RecordBatch) -> i64 {
    t.num_rows() as i64
}

pub fn morloc_tbl_ncol(t: &RecordBatch) -> i64 {
    t.num_columns() as i64
}

pub fn morloc_tbl_names(t: &RecordBatch) -> Vec<String> {
    t.schema().fields().iter().map(|f| f.name().clone()).collect()
}

pub fn morloc_tbl_sliceRows(start: i64, end: i64, t: &RecordBatch) -> RecordBatch {
    let n = t.num_rows() as i64;
    let s = start.clamp(0, n);
    let e = end.clamp(s, n);
    t.slice(s as usize, (e - s) as usize)
}

pub fn morloc_tbl_filterRows(mask: &[bool], t: &RecordBatch) -> RecordBatch {
    if mask.len() != t.num_rows() {
        rustmorloc::morloc_throw(format!(
            "table-rust: filterRows mask has {} entries for a table of {} rows",
            mask.len(),
            t.num_rows()
        ));
    }
    let m = BooleanArray::from(mask.to_vec());
    morloc_tbl_ok(arrow_select::filter::filter_record_batch(t, &m), "filtering rows")
}

pub fn morloc_tbl_pickRows(idx: &[i64], t: &RecordBatch) -> RecordBatch {
    let n = t.num_rows() as i64;
    let checked = idx
        .iter()
        .map(|&i| {
            if i < 0 || i >= n {
                rustmorloc::morloc_throw(format!("table-rust: pickRows index {} out of range for {} rows", i, n));
            }
            i as u64
        })
        .collect();
    morloc_tbl_take(t, checked)
}

fn morloc_tbl_rows(t: &RecordBatch, cols: &[(usize, bool)]) -> arrow_row::Rows {
    let fields = cols
        .iter()
        .map(|&(i, asc)| {
            let opts = SortOptions { descending: !asc, nulls_first: asc };
            arrow_row::SortField::new_with_options(t.column(i).data_type().clone(), opts)
        })
        .collect();
    let converter = morloc_tbl_ok(arrow_row::RowConverter::new(fields), "comparing rows");
    let arrays: Vec<ArrayRef> = cols.iter().map(|&(i, _)| t.column(i).clone()).collect();
    morloc_tbl_ok(converter.convert_columns(&arrays), "comparing rows")
}

pub fn morloc_tbl_distinctRows(t: &RecordBatch) -> RecordBatch {
    if t.num_columns() == 0 {
        return t.slice(0, t.num_rows().min(1));
    }
    let cols: Vec<(usize, bool)> = (0..t.num_columns()).map(|i| (i, true)).collect();
    let rows = morloc_tbl_rows(t, &cols);
    let mut seen = HashSet::new();
    let keep = (0..t.num_rows()).filter(|&i| seen.insert(rows.row(i).owned())).map(|i| i as u64).collect();
    morloc_tbl_take(t, keep)
}

pub fn morloc_tbl_sortRows(spec: &[(String, bool)], t: &RecordBatch) -> RecordBatch {
    if spec.is_empty() {
        return t.clone();
    }
    let cols: Vec<(usize, bool)> = spec.iter().map(|(name, asc)| (morloc_tbl_column(t, name), *asc)).collect();
    let rows = morloc_tbl_rows(t, &cols);
    let mut idx: Vec<usize> = (0..t.num_rows()).collect();
    idx.sort_by(|&a, &b| rows.row(a).cmp(&rows.row(b)));
    morloc_tbl_take(t, idx.into_iter().map(|i| i as u64).collect())
}

pub fn morloc_tbl_getCol<A: MorlocTableElem>(f: &String, t: &RecordBatch) -> Vec<A> {
    let i = morloc_tbl_column(t, f);
    A::morloc_tbl_from_array(f, t.column(i))
}

pub fn morloc_tbl_setCol<A: MorlocTableElem>(f: &String, xs: &[A], t: &RecordBatch) -> RecordBatch {
    if t.num_columns() > 0 && xs.len() != t.num_rows() {
        rustmorloc::morloc_throw(format!(
            "table-rust: column '{}' has {} values for a table of {} rows",
            f,
            xs.len(),
            t.num_rows()
        ));
    }
    let field = Field::new(f.as_str(), A::morloc_tbl_dtype(), true);
    let column = A::morloc_tbl_to_array(xs);
    let mut fields: Vec<Field> = t.schema().fields().iter().map(|g| g.as_ref().clone()).collect();
    let mut columns: Vec<ArrayRef> = t.columns().to_vec();
    match t.schema().index_of(f) {
        Ok(i) => {
            fields[i] = field;
            columns[i] = column;
        }
        Err(_) => {
            fields.push(field);
            columns.push(column);
        }
    }
    morloc_tbl_build(fields, columns, xs.len(), "setting a column")
}

pub fn morloc_tbl_dropCols(drop: &[String], t: &RecordBatch) -> RecordBatch {
    let keep: Vec<usize> = t
        .schema()
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| !drop.iter().any(|d| d == f.name()))
        .map(|(i, _)| i)
        .collect();
    morloc_tbl_ok(t.project(&keep), "dropping columns")
}

pub fn morloc_tbl_selectCols(select: &[String], t: &RecordBatch) -> RecordBatch {
    let idx: Vec<usize> = select.iter().map(|name| morloc_tbl_column(t, name)).collect();
    morloc_tbl_ok(t.project(&idx), "selecting columns")
}

pub fn morloc_tbl_renameCol(f: &String, g: &String, t: &RecordBatch) -> RecordBatch {
    let i = morloc_tbl_column(t, f);
    let mut fields: Vec<Field> = t.schema().fields().iter().map(|h| h.as_ref().clone()).collect();
    fields[i] = fields[i].clone().with_name(g.as_str());
    morloc_tbl_build(fields, t.columns().to_vec(), t.num_rows(), "renaming a column")
}

pub fn morloc_tbl_rbind(a: &RecordBatch, b: &RecordBatch) -> RecordBatch {
    let sa = a.schema();
    let sb = b.schema();
    let same = sa.fields().len() == sb.fields().len()
        && sa.fields().iter().zip(sb.fields().iter()).all(|(x, y)| x.name() == y.name() && x.data_type() == y.data_type());
    if !same {
        rustmorloc::morloc_throw("table-rust: rbind needs two tables with the same columns");
    }
    let b2 = morloc_tbl_build(
        sa.fields().iter().map(|f| f.as_ref().clone()).collect(),
        b.columns().to_vec(),
        b.num_rows(),
        "binding rows",
    );
    morloc_tbl_ok(arrow_select::concat::concat_batches(&sa, [a, &b2]), "binding rows")
}

pub fn morloc_tbl_cbind(a: &RecordBatch, b: &RecordBatch) -> RecordBatch {
    if a.num_rows() != b.num_rows() {
        rustmorloc::morloc_throw(format!(
            "table-rust: cbind needs equal row counts, got {} and {}",
            a.num_rows(),
            b.num_rows()
        ));
    }
    let mut fields: Vec<Field> = a.schema().fields().iter().map(|f| f.as_ref().clone()).collect();
    for f in b.schema().fields().iter() {
        if fields.iter().any(|g| g.name() == f.name()) {
            rustmorloc::morloc_throw(format!("table-rust: cbind found column '{}' in both tables", f.name()));
        }
        fields.push(f.as_ref().clone());
    }
    let mut columns = a.columns().to_vec();
    columns.extend(b.columns().iter().cloned());
    morloc_tbl_build(fields, columns, a.num_rows(), "binding columns")
}
