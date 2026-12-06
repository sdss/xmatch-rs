/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-02
 *  @Filename: bounded.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Row-bounded parallel processing of partitions.
//!
//! The memory used to process a partition grows with its number of rows, and partition
//! sizes are very skewed (a few dense pixels near the Galactic centre hold ~100 times the
//! rows of a median pixel). Bounding only the number of workers lets several large
//! partitions be processed at the same time. Here each partition takes a share of a row
//! budget while it is processed, so the rows in flight never exceed the budget (a single
//! partition larger than the budget runs alone).
//!
//! The work runs on plain threads rather than on a rayon pool. Each item runs Polars
//! queries, which execute on the Polars thread pool. A rayon worker that waits for another
//! pool keeps executing jobs of its own pool, so a worker waiting for Polars would start
//! another item on top of its stack: items nest without limit, overflowing the stack and
//! defeating any bound on the number of items in flight. A plain thread just blocks.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

use anyhow::{Result, anyhow};

/// Stack size of the worker threads.
const WORKER_STACK_SIZE: usize = 16 * 1024 * 1024;

/// A weighted semaphore of rows.
struct RowBudget {
    capacity: u64,
    in_flight: Mutex<u64>,
    released: Condvar,
}

/// Rows held from a `RowBudget`, returned when dropped.
struct RowPermit<'a> {
    budget: &'a RowBudget,
    rows: u64,
}

impl RowBudget {
    fn new(capacity: u64) -> Self {
        Self {
            capacity: capacity.max(1),
            in_flight: Mutex::new(0),
            released: Condvar::new(),
        }
    }

    /// Blocks until `rows` fit in the budget. A request larger than the budget waits until
    /// nothing else is in flight and then takes the whole budget.
    fn acquire(&self, rows: u64) -> RowPermit<'_> {
        let rows = rows.min(self.capacity);
        let mut in_flight = self.in_flight.lock().unwrap();
        while in_flight.saturating_add(rows) > self.capacity {
            in_flight = self.released.wait(in_flight).unwrap();
        }
        *in_flight += rows;
        RowPermit { budget: self, rows }
    }
}

impl Drop for RowPermit<'_> {
    fn drop(&mut self) {
        let mut in_flight = self.budget.in_flight.lock().unwrap();
        *in_flight -= self.rows;
        self.budget.released.notify_all();
    }
}

/// Processes `items`, given as `(item, rows)`, with `n_workers` threads, holding at most
/// `max_rows` rows in flight. Items are started from the largest to the smallest, so that
/// the large ones do not all end up at the end of the run.
///
/// Returns the results in no particular order. On error, no new items are started and the
/// first error is returned once the items in flight finish.
pub(super) fn for_each_bounded<I, T, F>(
    n_workers: usize,
    mut items: Vec<(I, u64)>,
    max_rows: u64,
    f: F,
) -> Result<Vec<T>>
where
    I: Send + Sync,
    T: Send,
    F: Fn(&I) -> Result<T> + Sync,
{
    items.sort_by_key(|item| std::cmp::Reverse(item.1));

    let budget = RowBudget::new(max_rows);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<T>> = Mutex::new(Vec::with_capacity(items.len()));
    let error: Mutex<Option<anyhow::Error>> = Mutex::new(None);

    let n_workers = n_workers.min(items.len()).max(1);

    std::thread::scope(|scope| -> Result<()> {
        for _ in 0..n_workers {
            std::thread::Builder::new()
                .stack_size(WORKER_STACK_SIZE)
                .spawn_scoped(scope, || {
                    loop {
                        if failed.load(Ordering::SeqCst) {
                            return;
                        }

                        let index = next.fetch_add(1, Ordering::SeqCst);
                        let Some((item, rows)) = items.get(index) else {
                            return;
                        };

                        let permit = budget.acquire(*rows);
                        if failed.load(Ordering::SeqCst) {
                            return;
                        }

                        // Flag a failure before releasing the rows, so that a worker waiting
                        // for them sees it and does not start another item.
                        match f(item) {
                            Ok(value) => {
                                drop(permit);
                                results.lock().unwrap().push(value);
                            }
                            Err(err) => {
                                failed.store(true, Ordering::SeqCst);
                                error.lock().unwrap().get_or_insert(err);
                                drop(permit);
                                return;
                            }
                        }
                    }
                })?;
        }
        Ok(())
    })?;

    if let Some(err) = error
        .into_inner()
        .map_err(|_| anyhow!("Poisoned error lock."))?
    {
        return Err(err);
    }

    results
        .into_inner()
        .map_err(|_| anyhow!("Poisoned results lock."))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::AtomicU64;
    use std::time::Duration;

    use anyhow::bail;

    /// Runs items through `for_each_bounded` and returns the results and the peak number of
    /// rows in flight.
    fn run(items: Vec<(u64, u64)>, max_rows: u64, n_workers: usize) -> (Vec<u64>, u64) {
        let in_flight = AtomicU64::new(0);
        let peak = AtomicU64::new(0);

        let mut results = for_each_bounded(n_workers, items, max_rows, |rows: &u64| {
            let now = in_flight.fetch_add(*rows, Ordering::SeqCst) + *rows;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(5));
            in_flight.fetch_sub(*rows, Ordering::SeqCst);
            Ok(*rows)
        })
        .unwrap();

        results.sort();
        (results, peak.load(Ordering::SeqCst))
    }

    #[test]
    fn test_bounded_respects_budget() {
        let items: Vec<(u64, u64)> = (1..=40).map(|ii| (ii * 10, ii * 10)).collect();
        let (results, peak) = run(items, 500, 16);

        assert_eq!(results, (1..=40).map(|ii| ii * 10).collect::<Vec<_>>());
        assert!(peak <= 500, "peak {peak} exceeds the budget");
    }

    #[test]
    fn test_bounded_item_larger_than_budget_runs_alone() {
        let items = vec![(1000, 1000), (10, 10), (20, 20), (30, 30)];
        let (results, _) = run(items, 100, 4);
        assert_eq!(results, vec![10, 20, 30, 1000]);
    }

    #[test]
    fn test_bounded_empty() {
        let (results, peak) = run(vec![], 100, 4);
        assert!(results.is_empty());
        assert_eq!(peak, 0);
    }

    #[test]
    fn test_bounded_error_stops() {
        let started = AtomicU64::new(0);
        let items: Vec<(u64, u64)> = (0..100).map(|ii| (ii, 1)).collect();

        // Fail the first item that runs, whichever it is: which worker gets the budget first
        // depends on the thread scheduling.
        let result = for_each_bounded(4, items, 1, |item: &u64| {
            if started.fetch_add(1, Ordering::SeqCst) == 0 {
                bail!("failed on item {item}");
            }
            Ok(())
        });

        assert!(result.unwrap_err().to_string().contains("failed on item"));
        // With a budget of one row, items run one at a time. The failure is flagged before
        // the budget is released, so the workers waiting for it do not run their items.
        assert_eq!(started.load(Ordering::SeqCst), 1);
    }
}
