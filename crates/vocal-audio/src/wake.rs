//! Allocation-free producer/consumer notification primitives.
//!
//! The audio callback must never take a mutex or wait for the worker.  Windows
//! provides address-based waiting for exactly this hand-off: the producer
//! increments a generation and wakes one waiter, while the worker re-checks
//! the ring before sleeping.  Non-Windows builds retain a bounded polling
//! fallback so the core remains portable.

#[cfg(windows)]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

#[derive(Debug)]
pub(crate) struct AudioWake {
    generation: AtomicU32,
    #[cfg(windows)]
    waiting: AtomicBool,
}

impl AudioWake {
    pub(crate) const fn new() -> Self {
        Self {
            generation: AtomicU32::new(0),
            #[cfg(windows)]
            waiting: AtomicBool::new(false),
        }
    }

    pub(crate) fn generation(&self) -> u32 {
        self.generation.load(Ordering::SeqCst)
    }

    /// Publish a new generation and wake one waiting worker.
    pub(crate) fn notify(&self) {
        // The generation update and waiter check share one total order with
        // wait() registering and comparing. Release/acquire on separate
        // atomics would allow both threads to miss the other thread's store.
        self.generation.fetch_add(1, Ordering::SeqCst);
        #[cfg(windows)]
        if self.waiting.load(Ordering::SeqCst) {
            unsafe {
                windows_sys::Win32::System::Threading::WakeByAddressSingle(
                    (&self.generation as *const AtomicU32).cast(),
                );
            }
        }
    }

    /// Wait until the generation differs from `observed`.
    ///
    /// The caller must check the queue before and after taking the observed
    /// value.  `WaitOnAddress` performs the final compare atomically with the
    /// sleep transition, so a producer notification cannot be lost between
    /// those checks.
    pub(crate) fn wait(&self, observed: u32, timeout: Option<Duration>) -> bool {
        if self.generation() != observed {
            return true;
        }
        #[cfg(windows)]
        self.waiting.store(true, Ordering::SeqCst);

        let started = std::time::Instant::now();
        let changed = loop {
            if self.generation() != observed {
                break true;
            }
            let remaining = timeout.map(|limit| limit.saturating_sub(started.elapsed()));
            if remaining == Some(Duration::ZERO) {
                break false;
            }
            #[cfg(windows)]
            {
                let millis = remaining.map_or(u32::MAX, |duration| {
                    duration
                        .as_nanos()
                        .div_ceil(1_000_000)
                        .min(u128::from(u32::MAX - 1)) as u32
                });
                // Windows permits spurious returns: retry against the original
                // deadline, checking the generation before each OS wait.
                unsafe {
                    windows_sys::Win32::System::Threading::WaitOnAddress(
                        (&self.generation as *const AtomicU32).cast(),
                        (&observed as *const u32).cast(),
                        std::mem::size_of::<u32>(),
                        millis,
                    );
                }
            }
            #[cfg(not(windows))]
            {
                const POLL: Duration = Duration::from_millis(1);
                std::thread::sleep(remaining.map_or(POLL, |duration| duration.min(POLL)));
            }
        };
        #[cfg(windows)]
        self.waiting.store(false, Ordering::SeqCst);
        changed
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn repeated_racing_notifications_wake_the_waiter() {
        let wake = AudioWake::new();
        let barrier = std::sync::Barrier::new(2);
        // A changed generation after WaitOnAddress times out is also reported
        // as true. Set the OS timeout well past the entire stress run's budget
        // so a missed OS wake cannot pass merely by observing the new value.
        let timeout = Duration::from_secs(60);
        let budget = Duration::from_secs(30);
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                loop {
                    barrier.wait();
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    wake.notify();
                    barrier.wait();
                }
            });
            let start = std::time::Instant::now();
            let mut success = true;
            for _ in 0..512 {
                let observed = wake.generation();
                barrier.wait();
                let changed = wake.wait(observed, Some(timeout));
                barrier.wait();
                if !changed || start.elapsed() >= budget {
                    success = false;
                    break;
                }
            }
            stop.store(true, Ordering::Release);
            barrier.wait();
            assert!(
                success,
                "notification timed out or exceeded stress-run budget"
            );
        });
    }
}

#[cfg(all(test, not(windows)))]
mod polling_tests {
    use super::*;

    #[test]
    fn finite_and_infinite_waits_poll_until_notification() {
        let wake = AudioWake::new();
        for timeout in [None, Some(Duration::from_secs(30))] {
            let observed = wake.generation();
            let start = std::time::Instant::now();
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(20));
                    wake.notify();
                });
                assert!(wake.wait(observed, timeout));
            });
            assert!(start.elapsed() < Duration::from_secs(10));
        }
    }
}
