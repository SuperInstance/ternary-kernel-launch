use std::time::Duration;
use ternary_kernel_launch::*;

#[test]
fn grids_cover_the_data_or_the_request_is_refused() {
    let mut x = 9u64;
    for _ in 0..5000 {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let elements = x >> (x % 64);
        let preferred = 1 + (x >> 40) as u32 % 3000;
        let block = u128::from(preferred.min(1024));
        let need = u128::from(elements).div_ceil(block).max(1);
        match LaunchParams::compute_1d(elements, preferred) {
            Ok((g, b)) => assert_eq!((u128::from(g), u128::from(b)), (need, block)),
            Err(_) => assert!(need > u128::from(u32::MAX)),
        }
    }
    assert!(LaunchParams::compute_1d(1 << 40, 256).is_err());
    assert!(LaunchParams::compute_1d(10, 0).is_err());
    assert!(LaunchParams::compute_2d(u64::MAX, 1, 256).is_err());
    assert!(LaunchParams::compute_ternary_1d(u64::MAX, 256).is_err());
}

#[test]
fn huge_payloads_do_not_overflow() {
    let q = StreamQueue::new(0);
    let seq = q.enqueue(KernelConfig::new(1, 1), u64::MAX);
    assert_eq!(q.step(0), None);
    assert_eq!(q.step(1_000_000_000), Some(seq));
    assert_eq!(q.duration_of(seq), Some(Duration::from_nanos(u64::MAX)));
    assert!(LaunchBuilder::new(&q).elements(u64::MAX).launch().is_err());
}

#[test]
fn events_follow_the_stream() {
    let q = StreamQueue::new(0);
    let pool = EventPool::new(q.completed_counter());
    let first = q.enqueue(KernelConfig::new(1, 1), 4);
    let ev = pool.record(first, None);
    let never = pool.record(u64::MAX, None);
    assert_eq!(pool.is_completed(ev), Some(false));
    q.flush(1000);
    assert_eq!(pool.is_completed(ev), Some(true));
    assert_eq!(pool.is_completed(never), Some(false));
    assert!(!pool.wait_until(99, Duration::MAX));
    assert!(pool.wait_until(ev, Duration::MAX));
}
