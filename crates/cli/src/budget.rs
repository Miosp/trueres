//! Bounded file-level parallelism: workers share a budget of in-flight pixels.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;

use trures_media::probe_dimensions;

/// Pixels held by in-flight files at once. A file peaks at roughly 30 bytes per pixel
/// (several full-size f32 planes plus spectra), so 48 Mpx bounds peak memory near 1.5 GB
/// while still letting small images keep every core busy.
pub const PIXEL_BUDGET: u64 = 48_000_000;

/// Cost charged for a file whose header cannot be read: roughly one 4K frame, so the
/// following load runs with a conservative reservation and reports the real error.
const UNKNOWN_DIMENSIONS_COST: u64 = 8_000_000;

/// Pixel count of the image at `path`, read from its header only.
pub fn pixel_cost(path: &Path) -> u64 {
    probe_dimensions(path).map_or(UNKNOWN_DIMENSIONS_COST, |(width, height)| {
        u64::from(width) * u64::from(height)
    })
}

/// Counting budget shared by workers. Items larger than the whole budget are admitted
/// only when nothing else is in flight, so they run alone instead of deadlocking.
struct Budget {
    capacity: u64,
    in_use: Mutex<u64>,
    released: Condvar,
}

/// Holds a reservation and returns it on drop, so panics and early exits release it.
struct Reservation<'a> {
    budget: &'a Budget,
    cost: u64,
}

impl Budget {
    fn new(capacity: u64) -> Self {
        Self {
            capacity,
            in_use: Mutex::new(0),
            released: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, u64> {
        self.in_use.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn acquire(&self, cost: u64) -> Reservation<'_> {
        let fits = |in_use: u64| in_use == 0 || in_use.saturating_add(cost) <= self.capacity;
        let mut in_use = self.lock();
        while !fits(*in_use) {
            in_use = self
                .released
                .wait(in_use)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *in_use = in_use.saturating_add(cost);
        Reservation { budget: self, cost }
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        *self.budget.lock() -= self.cost;
        self.budget.released.notify_all();
    }
}

/// Maps `items` in parallel, keeping the summed `cost` of in-flight items within `budget`
/// (see [`Budget`] for oversize items). Output order matches input order.
///
/// Workers are plain OS threads rather than a dedicated rayon pool: rayon calls made by
/// `map` (the core's per-line parallelism) then run on the global pool instead of being
/// confined to the few file-level threads.
pub fn map_budgeted<T: Sync, R: Send>(
    items: &[T],
    budget: u64,
    cost: impl Fn(&T) -> u64 + Sync,
    map: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let workers = thread::available_parallelism()
        .map_or(1, usize::from)
        .min(items.len().max(1));
    let budget = Budget::new(budget);
    let next = AtomicUsize::new(0);
    let mut indexed: Vec<(usize, R)> = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(item) = items.get(index) else {
                            break done;
                        };
                        let _reservation = budget.acquire(cost(item));
                        done.push((index, map(item)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("file worker panicked"))
            .collect()
    });
    indexed.sort_by_key(|&(index, _)| index);
    indexed.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;

    const TEST_BUDGET: u64 = 10;

    /// Runs `costs` through `map_budgeted`, returning the outputs and the peak in-flight cost.
    fn run_tracking_peak(costs: &[u64]) -> (Vec<u64>, u64) {
        let in_flight = AtomicU64::new(0);
        let peak = AtomicU64::new(0);
        let outputs = map_budgeted(
            costs,
            TEST_BUDGET,
            |&cost| cost,
            |&cost| {
                let now = in_flight.fetch_add(cost, Ordering::SeqCst) + cost;
                peak.fetch_max(now, Ordering::SeqCst);
                thread::sleep(std::time::Duration::from_millis(2));
                in_flight.fetch_sub(cost, Ordering::SeqCst);
                cost * 2
            },
        );
        (outputs, peak.load(Ordering::SeqCst))
    }

    #[test]
    fn map_budgeted_preserves_order() {
        let costs: Vec<u64> = (0..64).map(|i| 1 + i % 4).collect();
        let (outputs, _) = run_tracking_peak(&costs);
        assert_eq!(outputs, costs.iter().map(|c| c * 2).collect::<Vec<_>>());
    }

    #[test]
    fn map_budgeted_keeps_in_flight_cost_within_budget() {
        let costs: Vec<u64> = (0..64).map(|i| 1 + i % 4).collect();
        let (_, peak) = run_tracking_peak(&costs);
        assert!(peak <= TEST_BUDGET, "peak {peak} exceeded budget");
    }

    #[test]
    fn map_budgeted_runs_oversize_item_alone() {
        let oversize = TEST_BUDGET * 3;
        let mut costs = vec![2; 16];
        costs.insert(8, oversize);
        let (outputs, peak) = run_tracking_peak(&costs);
        assert_eq!(outputs.len(), costs.len());
        assert_eq!(peak, oversize, "oversize item must run, and run alone");
    }

    #[test]
    fn map_budgeted_oversize_items_alone_do_not_deadlock() {
        let (outputs, peak) = run_tracking_peak(&[TEST_BUDGET + 1; 5]);
        assert_eq!(outputs.len(), 5);
        assert_eq!(peak, TEST_BUDGET + 1);
    }

    #[test]
    fn map_budgeted_handles_empty_input() {
        assert!(map_budgeted(&[] as &[u8], TEST_BUDGET, |_| 1, |_| 0).is_empty());
    }

    #[test]
    fn reservation_is_released_when_map_panics() {
        let budget = Budget::new(TEST_BUDGET);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _reservation = budget.acquire(TEST_BUDGET);
            panic!("simulated failure");
        }));
        assert!(outcome.is_err());
        assert_eq!(*budget.lock(), 0);
    }
}
