/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-10
 *  @Filename: binary_copy.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Encoding of data frames in the PostgreSQL binary `COPY` format.
//!
//! The binary format avoids formatting and parsing every value as text, but the values must
//! match the types of the table columns exactly. [`binary_casts`] returns the casts needed
//! to send a frame to a table, or the reason why it cannot be sent in binary format, in which
//! case the caller falls back to CSV.

use std::collections::HashMap;
use std::io::Write;

use anyhow::{Result, bail};
use polars::prelude::*;
use postgres::GenericClient;

use super::quote_ident;

/// Signature, flags, and header extension length of the binary `COPY` format.
const HEADER: &[u8] = b"PGCOPY\n\xff\r\n\0\0\0\0\0\0\0\0\0";

/// Microseconds between the Unix epoch and the PostgreSQL epoch (2000-01-01).
const PG_EPOCH_US: i64 = 946_684_800_000_000;

/// Days between the Unix epoch and the PostgreSQL epoch (2000-01-01).
const PG_EPOCH_DAYS: i32 = 10_957;

/// Size of the buffer written to the `COPY` stream at once.
const BUFFER_SIZE: usize = 4 << 20;

const BOOL_OID: u32 = 16;
const INT8_OID: u32 = 20;
const INT2_OID: u32 = 21;
const INT4_OID: u32 = 23;
const TEXT_OID: u32 = 25;
const FLOAT4_OID: u32 = 700;
const FLOAT8_OID: u32 = 701;
const BPCHAR_OID: u32 = 1042;
const VARCHAR_OID: u32 = 1043;
const DATE_OID: u32 = 1082;
const TIMESTAMP_OID: u32 = 1114;
const TIMESTAMPTZ_OID: u32 = 1184;

/// The type of a table column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PgType {
    /// OID of the column type.
    pub oid: u32,
    /// OID of the element type for arrays, otherwise zero.
    pub elem: u32,
}

/// Returns the types of the columns of a table.
pub(crate) fn get_column_types<C: GenericClient>(
    client: &mut C,
    schema: &str,
    table: &str,
) -> Result<HashMap<String, PgType>> {
    let rows = client.query(
        "SELECT a.attname::text, a.atttypid, \
                CASE WHEN t.typcategory = 'A' THEN t.typelem ELSE 0::oid END \
         FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid \
         WHERE a.attrelid = $1::text::regclass AND a.attnum > 0 AND NOT a.attisdropped",
        &[&format!("{}.{}", quote_ident(schema), quote_ident(table))],
    )?;

    Ok(rows
        .iter()
        .map(|row| {
            (
                row.get(0),
                PgType {
                    oid: row.get(1),
                    elem: row.get(2),
                },
            )
        })
        .collect())
}

/// Returns the Polars type to which a column of type `dtype` must be cast to be sent as a
/// scalar of type `oid`, or `None` if it cannot be sent in binary format.
///
/// Only conversions that give the same result as sending the value as text are accepted
/// (e.g., floats are not sent to integer columns, and naive datetimes are not sent to
/// `TIMESTAMP WITH TIME ZONE` columns, since PostgreSQL interprets them in the session time
/// zone).
fn scalar_target(dtype: &DataType, oid: u32) -> Option<DataType> {
    let null = matches!(dtype, DataType::Null);
    let int = null || dtype.is_integer();
    let numeric = int || dtype.is_float();

    match oid {
        BOOL_OID if null || matches!(dtype, DataType::Boolean) => Some(DataType::Boolean),
        INT2_OID if int => Some(DataType::Int16),
        INT4_OID if int => Some(DataType::Int32),
        INT8_OID if int => Some(DataType::Int64),
        FLOAT4_OID if numeric => Some(DataType::Float32),
        FLOAT8_OID if numeric => Some(DataType::Float64),
        TEXT_OID | VARCHAR_OID | BPCHAR_OID if null || matches!(dtype, DataType::String) => {
            Some(DataType::String)
        }
        DATE_OID if null || matches!(dtype, DataType::Date) => Some(DataType::Date),
        TIMESTAMP_OID => match dtype {
            DataType::Null | DataType::Datetime(_, None) => {
                Some(DataType::Datetime(TimeUnit::Microseconds, None))
            }
            _ => None,
        },
        TIMESTAMPTZ_OID => match dtype {
            DataType::Null => Some(DataType::Datetime(
                TimeUnit::Microseconds,
                Some(TimeZone::UTC),
            )),
            DataType::Datetime(_, Some(tz)) => {
                Some(DataType::Datetime(TimeUnit::Microseconds, Some(tz.clone())))
            }
            _ => None,
        },
        _ => None,
    }
}

/// Returns the Polars type to which a column of type `dtype` must be cast to be sent to a
/// column of type `pg_type`, or `None` if it cannot be sent in binary format.
fn target_dtype(dtype: &DataType, pg_type: PgType) -> Option<DataType> {
    if pg_type.elem == 0 {
        return scalar_target(dtype, pg_type.oid);
    }

    let inner = match dtype {
        DataType::List(inner) | DataType::Array(inner, _) => inner.as_ref(),
        DataType::Null => &DataType::Null,
        _ => return None,
    };

    if matches!(inner, DataType::List(_) | DataType::Array(_, _)) {
        return None;
    }

    Some(DataType::List(Box::new(scalar_target(
        inner,
        pg_type.elem,
    )?)))
}

/// Returns the expressions that cast the columns of a frame to the types in which they are
/// sent in binary format to a table with columns `pg_types`, and the types of the columns.
///
/// Returns an error with the reason if a column cannot be sent in binary format.
pub(crate) fn binary_casts(
    schema: &Schema,
    pg_types: &HashMap<String, PgType>,
) -> std::result::Result<(Vec<Expr>, Vec<PgType>), String> {
    let mut exprs: Vec<Expr> = Vec::new();
    let mut types: Vec<PgType> = Vec::new();

    for (name, dtype) in schema.iter() {
        let Some(pg_type) = pg_types.get(name.as_str()) else {
            return Err(format!("column {name:?} is not in the table"));
        };

        let Some(target) = target_dtype(dtype, *pg_type) else {
            return Err(format!(
                "column {name:?} of type {dtype} cannot be sent to a column with type OID {}",
                pg_type.oid
            ));
        };

        exprs.push(col(name.as_str()).strict_cast(target));
        types.push(*pg_type);
    }

    Ok((exprs, types))
}

/// Encodes the values of a column.
enum Encoder {
    Bool(BooleanChunked),
    Int16(Int16Chunked),
    Int32(Int32Chunked),
    Int64(Int64Chunked),
    Float32(Float32Chunked),
    Float64(Float64Chunked),
    Text(StringChunked),
    /// Days since the Unix epoch.
    Date(Int32Chunked),
    /// Microseconds since the Unix epoch.
    Timestamp(Int64Chunked),
    List {
        valid: BooleanChunked,
        offsets: Vec<i64>,
        elem_oid: u32,
        inner: Box<Encoder>,
    },
}

/// Writes a value of fixed size, or a `NULL`.
#[inline]
fn write_fixed<const N: usize>(buf: &mut Vec<u8>, value: Option<[u8; N]>) {
    match value {
        Some(bytes) => {
            buf.extend_from_slice(&(N as i32).to_be_bytes());
            buf.extend_from_slice(&bytes);
        }
        None => buf.extend_from_slice(&(-1_i32).to_be_bytes()),
    }
}

impl Encoder {
    /// Creates the encoder of a column cast with [`binary_casts`].
    fn new(series: &Series, pg_type: PgType) -> Result<Self> {
        // A single chunk makes the access by index cheap and the list offsets contiguous.
        let series = series.rechunk();

        Ok(match series.dtype() {
            DataType::Boolean => Self::Bool(series.bool()?.clone()),
            DataType::Int16 => Self::Int16(series.i16()?.clone()),
            DataType::Int32 => Self::Int32(series.i32()?.clone()),
            DataType::Int64 => Self::Int64(series.i64()?.clone()),
            DataType::Float32 => Self::Float32(series.f32()?.clone()),
            DataType::Float64 => Self::Float64(series.f64()?.clone()),
            DataType::String => Self::Text(series.str()?.clone()),
            DataType::Date => Self::Date(series.date()?.physical().clone()),
            DataType::Datetime(TimeUnit::Microseconds, _) => {
                Self::Timestamp(series.datetime()?.physical().clone())
            }
            DataType::List(_) => {
                let ca = series.list()?;
                let offsets = ca
                    .downcast_iter()
                    .next()
                    .map(|array| array.offsets().as_slice().to_vec())
                    .unwrap_or_else(|| vec![0]);
                let inner = Self::new(
                    &ca.get_inner(),
                    PgType {
                        oid: pg_type.elem,
                        elem: 0,
                    },
                )?;
                Self::List {
                    valid: ca.is_not_null(),
                    offsets,
                    elem_oid: pg_type.elem,
                    inner: Box::new(inner),
                }
            }
            other => bail!("Cannot encode data type {other} in binary format."),
        })
    }

    fn is_null(&self, index: usize) -> bool {
        match self {
            Self::Bool(ca) => ca.get(index).is_none(),
            Self::Int16(ca) => ca.get(index).is_none(),
            Self::Int32(ca) | Self::Date(ca) => ca.get(index).is_none(),
            Self::Int64(ca) | Self::Timestamp(ca) => ca.get(index).is_none(),
            Self::Float32(ca) => ca.get(index).is_none(),
            Self::Float64(ca) => ca.get(index).is_none(),
            Self::Text(ca) => ca.get(index).is_none(),
            Self::List { valid, .. } => valid.get(index) != Some(true),
        }
    }

    /// Writes the value at `index`, preceded by its length.
    fn write(&self, index: usize, buf: &mut Vec<u8>) {
        match self {
            Self::Bool(ca) => write_fixed(buf, ca.get(index).map(|v| [v as u8])),
            Self::Int16(ca) => write_fixed(buf, ca.get(index).map(i16::to_be_bytes)),
            Self::Int32(ca) => write_fixed(buf, ca.get(index).map(i32::to_be_bytes)),
            Self::Int64(ca) => write_fixed(buf, ca.get(index).map(i64::to_be_bytes)),
            Self::Float32(ca) => write_fixed(buf, ca.get(index).map(f32::to_be_bytes)),
            Self::Float64(ca) => write_fixed(buf, ca.get(index).map(f64::to_be_bytes)),
            Self::Date(ca) => write_fixed(
                buf,
                ca.get(index)
                    .map(|v| v.wrapping_sub(PG_EPOCH_DAYS).to_be_bytes()),
            ),
            Self::Timestamp(ca) => write_fixed(
                buf,
                ca.get(index)
                    .map(|v| v.wrapping_sub(PG_EPOCH_US).to_be_bytes()),
            ),
            Self::Text(ca) => match ca.get(index) {
                Some(value) => {
                    buf.extend_from_slice(&(value.len() as i32).to_be_bytes());
                    buf.extend_from_slice(value.as_bytes());
                }
                None => buf.extend_from_slice(&(-1_i32).to_be_bytes()),
            },
            Self::List {
                valid,
                offsets,
                elem_oid,
                inner,
            } => {
                if valid.get(index) != Some(true) {
                    buf.extend_from_slice(&(-1_i32).to_be_bytes());
                    return;
                }

                let start = offsets[index] as usize;
                let end = offsets[index + 1] as usize;
                let n_elements = end - start;
                let has_null = (start..end).any(|i| inner.is_null(i));

                // The length is written once the array has been encoded.
                let length_pos = buf.len();
                buf.extend_from_slice(&[0; 4]);

                // Empty arrays have no dimensions.
                let n_dims: i32 = if n_elements > 0 { 1 } else { 0 };
                buf.extend_from_slice(&n_dims.to_be_bytes());
                buf.extend_from_slice(&(has_null as i32).to_be_bytes());
                buf.extend_from_slice(&elem_oid.to_be_bytes());

                if n_elements > 0 {
                    buf.extend_from_slice(&(n_elements as i32).to_be_bytes());
                    buf.extend_from_slice(&1_i32.to_be_bytes()); // Lower bound.
                    for i in start..end {
                        inner.write(i, buf);
                    }
                }

                let length = (buf.len() - length_pos - 4) as i32;
                buf[length_pos..length_pos + 4].copy_from_slice(&length.to_be_bytes());
            }
        }
    }
}

/// Writes a frame in the binary `COPY` format. The columns must have been cast with the
/// expressions returned by [`binary_casts`], and `types` are the types it returned.
pub(crate) fn write_binary<W: Write>(
    writer: &mut W,
    df: &DataFrame,
    types: &[PgType],
) -> Result<()> {
    if df.width() != types.len() {
        bail!(
            "The frame has {} columns but {} types were provided.",
            df.width(),
            types.len()
        );
    }

    let encoders = df
        .columns()
        .iter()
        .zip(types)
        .map(|(column, pg_type)| Encoder::new(column.as_materialized_series(), *pg_type))
        .collect::<Result<Vec<_>>>()?;

    let n_fields = i16::try_from(encoders.len())?.to_be_bytes();

    let mut buf: Vec<u8> = Vec::with_capacity(BUFFER_SIZE + (64 << 10));
    buf.extend_from_slice(HEADER);

    for index in 0..df.height() {
        buf.extend_from_slice(&n_fields);
        for encoder in &encoders {
            encoder.write(index, &mut buf);
        }

        if buf.len() >= BUFFER_SIZE {
            writer.write_all(&buf)?;
            buf.clear();
        }
    }

    // File trailer.
    buf.extend_from_slice(&(-1_i16).to_be_bytes());
    writer.write_all(&buf)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pg(oid: u32) -> PgType {
        PgType { oid, elem: 0 }
    }

    #[test]
    fn test_target_dtype() {
        assert_eq!(
            target_dtype(&DataType::UInt64, pg(INT8_OID)),
            Some(DataType::Int64)
        );
        assert_eq!(
            target_dtype(&DataType::Int32, pg(FLOAT8_OID)),
            Some(DataType::Float64)
        );
        assert_eq!(target_dtype(&DataType::Float64, pg(INT8_OID)), None);
        assert_eq!(target_dtype(&DataType::String, pg(INT4_OID)), None);
        assert_eq!(target_dtype(&DataType::Int32, pg(1700)), None); // numeric
        assert_eq!(
            target_dtype(
                &DataType::Datetime(TimeUnit::Nanoseconds, None),
                pg(TIMESTAMP_OID)
            ),
            Some(DataType::Datetime(TimeUnit::Microseconds, None))
        );
        assert_eq!(
            target_dtype(
                &DataType::Datetime(TimeUnit::Nanoseconds, None),
                pg(TIMESTAMPTZ_OID)
            ),
            None
        );

        let int_array = PgType {
            oid: 1016,
            elem: INT8_OID,
        };
        assert_eq!(
            target_dtype(&DataType::List(Box::new(DataType::Int32)), int_array),
            Some(DataType::List(Box::new(DataType::Int64)))
        );
        assert_eq!(
            target_dtype(&DataType::Array(Box::new(DataType::Int16), 3), int_array),
            Some(DataType::List(Box::new(DataType::Int64)))
        );
        assert_eq!(target_dtype(&DataType::Int64, int_array), None);
        assert_eq!(
            target_dtype(
                &DataType::List(Box::new(DataType::List(Box::new(DataType::Int64)))),
                int_array
            ),
            None
        );
    }

    #[test]
    fn test_write_binary() {
        let df = df!(
            "id" => [1_i64, 2],
            "flag" => [Some(true), None],
            "name" => [Some("ab"), None],
            "values" => [
                Series::new("".into(), [Some(1_i32), None]),
                Series::new("".into(), Vec::<i32>::new()),
            ],
        )
        .unwrap();

        let types = [
            pg(INT8_OID),
            pg(BOOL_OID),
            pg(TEXT_OID),
            PgType {
                oid: 1007,
                elem: INT4_OID,
            },
        ];

        let mut out: Vec<u8> = Vec::new();
        write_binary(&mut out, &df, &types).unwrap();

        let mut expected: Vec<u8> = HEADER.to_vec();

        // First row.
        expected.extend(4_i16.to_be_bytes());
        expected.extend(8_i32.to_be_bytes());
        expected.extend(1_i64.to_be_bytes());
        expected.extend(1_i32.to_be_bytes());
        expected.push(1);
        expected.extend(2_i32.to_be_bytes());
        expected.extend(b"ab");
        expected.extend(32_i32.to_be_bytes());
        expected.extend(1_i32.to_be_bytes()); // ndim
        expected.extend(1_i32.to_be_bytes()); // has_null
        expected.extend(INT4_OID.to_be_bytes());
        expected.extend(2_i32.to_be_bytes()); // dim
        expected.extend(1_i32.to_be_bytes()); // lower bound
        expected.extend(4_i32.to_be_bytes());
        expected.extend(1_i32.to_be_bytes());
        expected.extend((-1_i32).to_be_bytes());

        // Second row.
        expected.extend(4_i16.to_be_bytes());
        expected.extend(8_i32.to_be_bytes());
        expected.extend(2_i64.to_be_bytes());
        expected.extend((-1_i32).to_be_bytes());
        expected.extend((-1_i32).to_be_bytes());
        expected.extend(12_i32.to_be_bytes());
        expected.extend(0_i32.to_be_bytes()); // ndim
        expected.extend(0_i32.to_be_bytes()); // has_null
        expected.extend(INT4_OID.to_be_bytes());

        expected.extend((-1_i16).to_be_bytes());

        assert_eq!(out, expected);
    }

    #[test]
    fn test_write_binary_sliced_list() {
        // The offsets of a sliced list do not start at zero.
        let df = df!(
            "values" => [
                Series::new("".into(), [1_i64, 2]),
                Series::new("".into(), [3_i64]),
            ],
        )
        .unwrap()
        .slice(1, 1);

        let types = [PgType {
            oid: 1016,
            elem: INT8_OID,
        }];

        let mut out: Vec<u8> = Vec::new();
        write_binary(&mut out, &df, &types).unwrap();

        let row = &out[HEADER.len()..out.len() - 2];
        let value = i64::from_be_bytes(row[row.len() - 8..].try_into().unwrap());
        assert_eq!(value, 3);
    }
}
