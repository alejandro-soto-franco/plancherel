//! VkFFT's glslang lifecycle is process-global, not per-device.
#![cfg(feature = "vulkan")]

use num_complex::Complex32;
use plancherel::{
    BufferOps, C2cPlanOps, C2rPlanOps, Device, Direction, PlanDesc, R2cPlanOps, Shape,
    vulkan::{VulkanBackend, VulkanError},
};
use std::sync::{Arc, Barrier};

#[test]
fn independent_contexts_plan_and_execute_concurrently() {
    // Device creation is sequential; the barrier exposes concurrent *planning*
    // without conflating the regression with simultaneous device construction.
    let mut devices = Vec::new();
    for _ in 0..2 {
        match VulkanBackend::new_device(Default::default()) {
            Ok(d) => devices.push(d),
            Err(VulkanError::NoDevice | VulkanError::LoaderLoad(_)) => {
                assert!(
                    std::env::var_os("PLANCHEREL_REQUIRE_VULKAN").is_none(),
                    "qualification requires an actual Vulkan adapter"
                );
                return;
            }
            Err(e) => panic!("Vulkan device admission failed: {e}"),
        }
    }
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for dev in devices {
            let barrier = barrier.clone();
            scope.spawn(move || {
                barrier.wait();
                for i in 0..4 {
                    let desc = PlanDesc {
                        shape: Shape::D3([4, 4, 4]),
                        batch: 1,
                        normalize: true,
                    };
                    let mut plan = dev.plan_c2c::<Complex32>(&desc).unwrap();
                    let mut buffer = dev.alloc::<Complex32>(64).unwrap();
                    let value = (i + 1) as f32;
                    buffer.write(&[Complex32::new(value, 0.); 64]).unwrap();
                    plan.execute(&mut buffer, Direction::Forward).unwrap();
                    let mut output = [Complex32::default(); 64];
                    buffer.read(&mut output).unwrap();
                    assert!((output[0].re - 64.0 * value).abs() < 1e-4);
                    assert!(output[1..].iter().all(|x| x.norm() < 1e-4));
                    drop(plan);
                    let desc = PlanDesc {
                        shape: Shape::D1(16),
                        batch: 1,
                        normalize: true,
                    };
                    let mut r2c = dev.plan_r2c::<f32>(&desc).unwrap();
                    let mut c2r = dev.plan_c2r::<f32>(&desc).unwrap();
                    let mut input = dev.alloc::<f32>(16).unwrap();
                    let mut spectrum = dev.alloc::<Complex32>(9).unwrap();
                    let mut output = dev.alloc::<f32>(16).unwrap();
                    input.write(&[value; 16]).unwrap();
                    r2c.execute(&input, &mut spectrum).unwrap();
                    c2r.execute(&spectrum, &mut output).unwrap();
                    let mut recovered = [0.0_f32; 16];
                    output.read(&mut recovered).unwrap();
                    assert!(recovered.iter().all(|v| (*v - value).abs() < 1e-4));
                }
            });
        }
    });
}

/// Contention plus short-lived buffers exposes opaque VkBuffer handle reuse.
/// A raw-handle equality check cannot identify the lifetime of an allocation.
#[test]
fn short_lived_buffers_and_device_contexts() {
    let barrier = Arc::new(Barrier::new(2));
    std::thread::scope(|scope| {
        for lane in 0..2 {
            let barrier = barrier.clone();
            scope.spawn(move || {
                barrier.wait();
                for n in [4_u32, 5, 8] {
                    let dev = match VulkanBackend::new_device(Default::default()) {
                        Ok(d) => d,
                        Err(VulkanError::NoDevice | VulkanError::LoaderLoad(_)) => {
                            assert!(std::env::var_os("PLANCHEREL_REQUIRE_VULKAN").is_none());
                            return;
                        }
                        Err(e) => panic!("Vulkan device admission failed: {e}"),
                    };
                    let count = (n * n * n) as usize;
                    let mut plan = dev
                        .plan_c2c::<Complex32>(&PlanDesc {
                            shape: Shape::D3([n, n, n]),
                            batch: 1,
                            normalize: true,
                        })
                        .unwrap();
                    let mut previous_handle = None;
                    let mut recycled_handles = 0;
                    for i in 0..24 {
                        let value = (1 + lane * 24 + i) as f32;
                        let mut buf = dev.alloc::<Complex32>(count).unwrap();
                        if previous_handle == Some(buf.raw()) {
                            recycled_handles += 1;
                        }
                        previous_handle = Some(buf.raw());
                        let mut out = vec![Complex32::default(); count];
                        buf.write(&vec![Complex32::new(value, 0.); count]).unwrap();
                        plan.execute(&mut buf, Direction::Forward).unwrap();
                        buf.read(&mut out).unwrap();
                        assert!((out[0].re - count as f32 * value).abs() < 1e-2);
                        assert!(out[1..].iter().all(|x| x.norm() < 1e-2));
                        plan.execute(&mut buf, Direction::Inverse).unwrap();
                        buf.read(&mut out).unwrap();
                        assert!(
                            out.iter()
                                .all(|x| (x.re - value).abs() < 1e-3 && x.im.abs() < 1e-3)
                        );
                    }
                    eprintln!("lane {lane}, n={n}: {recycled_handles} consecutive handle reuses");
                }
            });
        }
    });
}
