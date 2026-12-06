/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-05-18
 *  @Filename: margin.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Geometry of the margin around a HEALPix cell. Used to read pixels with a buffer.

use std::f64::consts::PI;

use cdshealpix::compass_point::Cardinal;
use cdshealpix::nested::bmoc::BMOC;
use cdshealpix::nested::get;

use crate::healpix::healpix_pixel_area;

/// Strategy for determining the number of points to calculate along the edge.
pub enum PointsStrategy {
    /// Estimate the number of points dynamically based on the length of the edge.
    Dynamic,
    /// Use a fixed number of points along each side.
    Fixed(u32),
}

/// The side of a HEALPix cell.
#[derive(Clone, Copy)]
pub enum CellSide {
    NW,
    NE,
    SE,
    SW,
}

/// Returns the path along the edge of a HEALPix cell, optionally growing it.
///
/// # Arguments
/// * `norder` - The HEALPix order of the cell.
/// * `npix` - The HEALPix pixel index of the cell.
/// * `side` - The side of the cell to calculate.
/// * `grow` - The amount to grow the path in arcseconds (if `arcsec` is `true`) or radians.
/// * `arcsec` - Whether the `grow` parameter is in arcseconds (if `true`) or radians.
/// * `points` - The strategy to determine the number of points to calculate along the edge.
/// * `wrap` - Whether to wrap the points to ensure they are within the valid range of RA and Dec.
///
/// # Returns
/// A vector with the points along the edge of the cell. All values are given in radians.
///
pub fn path_along_edge(
    norder: u8,
    npix: u64,
    side: CellSide,
    grow: Option<f32>,
    arcsec: bool,
    points: PointsStrategy,
    wrap: bool,
) -> Vec<(f64, f64)> {
    const ARCMIN_TO_RAD: f64 = PI / (180.0 * 60.0);
    const ARCSEC_TO_RAD: f64 = PI / (180.0 * 3600.0);

    let points = match points {
        PointsStrategy::Dynamic => {
            // We approximate the length of the side as the square root of the are of the pixel,
            // which is correct for thr equator. Multiply by 2 to be safe in polar regions.
            // Then ensure we have one point for each 1 arcmin along the path.
            let pixel_area = 4.0 * PI / (12.0 * 2f64.powi(2 * norder as i32));
            let side_length = pixel_area.sqrt();

            let n_points = (2.0 * side_length / ARCMIN_TO_RAD).ceil() as u32;
            if n_points < 100 { 100 } else { n_points }
        }
        PointsStrategy::Fixed(n) => n,
    };

    // Calculate grow amount.
    let do_grow = grow.is_some();
    let grow = grow.unwrap_or(0.0) as f64;
    let grow = if arcsec { grow * ARCSEC_TO_RAD } else { grow };

    // Get the layer
    let layer = get(norder);

    // Get the cardinal points and the direction of growth for the specified side.
    let (card1, card2) = match side {
        CellSide::NW => (Cardinal::W, Cardinal::N),
        CellSide::NE => (Cardinal::N, Cardinal::E),
        CellSide::SE => (Cardinal::E, Cardinal::S),
        CellSide::SW => (Cardinal::S, Cardinal::W),
    };

    // Direction (x, y) to grow the path for each side.
    let dd = match side {
        CellSide::NW => (-1.0, 1.0),
        CellSide::NE => (1.0, 1.0),
        CellSide::SE => (1.0, -1.0),
        CellSide::SW => (-1.0, -1.0),
    };

    // Get the points along the edge of the cell.
    let side_points = layer.path_along_cell_side(npix, &card1, &card2, true, points);

    // Modify the points to grow the path if needed.
    if do_grow {
        let mut grow_points: Vec<(f64, f64)> = vec![];

        // We want the grown path to reach to the original vertices so that when we stitch
        // all the grown sides to create a polygon the result is correct. For now we just add
        // an additional first and last point which are grown in the direction of the side.
        // This is probably not correct and a better solution would be to interpolate the point
        // in which the sides intercept, but for now it may be good enough.

        let first_point = side_points[0];
        let last_point = side_points[side_points.len() - 1];

        // Add the additional first point.
        const FACTOR: f64 = 1.5;
        grow_points.push(match side {
            CellSide::NW => (
                first_point.0 - FACTOR * grow / f64::cos(first_point.1),
                first_point.1,
            ),
            CellSide::NE => (first_point.0, first_point.1 + FACTOR * grow),
            CellSide::SE => (
                first_point.0 + FACTOR * grow / f64::cos(first_point.1),
                first_point.1,
            ),
            CellSide::SW => (first_point.0, first_point.1 - FACTOR * grow),
        });

        // For each point in the original path, grow it by the specified amount. Note
        // that the amount is grow/sqrt(2) and that we need to take into account the
        // declination when growing in RA.
        for point in &side_points {
            let gpoint_0 = point.0 + (grow / 2.0f64.powf(0.5)) * dd.0 / f64::cos(point.1);
            let gpoint_1 = point.1 + (grow / 2.0f64.powf(0.5)) * dd.1;

            grow_points.push((gpoint_0, gpoint_1));
        }

        // Add the additional last point.
        grow_points.push(match side {
            CellSide::NW => (last_point.0, last_point.1 + FACTOR * grow),
            CellSide::NE => (
                last_point.0 + FACTOR * grow / f64::cos(last_point.1),
                last_point.1,
            ),
            CellSide::SE => (last_point.0, last_point.1 - FACTOR * grow),
            CellSide::SW => (
                last_point.0 - FACTOR * grow / f64::cos(last_point.1),
                last_point.1,
            ),
        });

        // If wrap is true, we need to wrap the points to ensure they are
        // within the valid range of RA and Dec.
        if wrap {
            for gpoint in &mut grow_points {
                if gpoint.0 < 0.0 {
                    gpoint.0 += 2.0 * PI;
                } else if gpoint.0 >= (2.0 * PI) {
                    gpoint.0 -= 2.0 * PI;
                }

                if gpoint.1 < -PI / 2.0 {
                    gpoint.1 += PI;
                } else if gpoint.1 > PI / 2.0 {
                    gpoint.1 -= PI;
                }
            }
        }

        return grow_points.into();
    } else {
        return side_points.into();
    }
}

/// Returns a BMOC covering the margin around a HEALPix cell defined by the specified parameters.
///
/// # Arguments
/// * `norder` - The HEALPix order of the original cell.
/// * `npix` - The HEALPix pixel number.
/// * `buffer` - The buffer value to use for the margin cache, in arcseconds.
/// * `moc_order` - The order of the MOC. If `None`, it will be determined automatically
///   based on the buffer.
///
pub fn get_margin_bmoc(norder: u8, npix: u64, buffer: f32, moc_order: Option<u8>) -> BMOC {
    let mut vertices = Vec::new();

    // Get the polygon vertices along the sides of the cell.
    for side in &[CellSide::NW, CellSide::NE, CellSide::SE, CellSide::SW] {
        let side_points = path_along_edge(
            norder,
            npix,
            *side,
            Some(buffer),
            true,
            PointsStrategy::Dynamic,
            false,
        );
        vertices.extend(side_points);
    }

    // Get the MOC layer. If moc_order is provided, use it. Otherwise, determine
    // it based on the buffer. We iterate over the orders until we find the one that gives a
    // pixel size smaller than the buffer.
    let layer = if let Some(moc_order) = moc_order {
        get(moc_order)
    } else {
        let order = (1u8..=29).find_map(|order| {
            let area = healpix_pixel_area(order, true);
            let res = area.sqrt() * 3600.0; // This is approximate since the pixels are not square, but it is good enough for our purposes.
            if res <= buffer as f64 {
                // Return order - 1. This should speed things up a bit while not adding too
                // many extra targets.
                Some(order - 1)
            } else {
                None
            }
        });

        get(order.unwrap_or(29))
    };

    // Build the BMOC polygon.
    let polygon = layer.polygon_coverage(&vertices, true);

    polygon
}
