//! Check the CLI guardrails without a checkpoint, Vulkan loader or inference.
#![cfg(any(feature = "gpu", feature = "polaris"))]
use std::process::Command;

fn reject(args: &[&str], expected: &str) {
    let result = Command::new(env!("CARGO_BIN_EXE_burn-fast-minicpm")).args(args).output().unwrap();
    assert!(!result.status.success());
    let err = String::from_utf8_lossy(&result.stderr);
    assert!(err.contains(expected), "unexpected diagnostic: {err}");
    assert!(!err.contains("BURN_READY") && !err.contains("Burn Vulkan selected"));
}

#[test]
fn missing_target_does_not_auto_select() {
    let expected = if cfg!(feature = "polaris") { "expected auto or" } else { "expected discrete GPU index" };
    reject(&["absent.bpk", "chat"], expected);
}

#[test]
fn incomplete_pin_does_not_select_another_card() {
    reject(&["absent.bpk", "chat", "1"], "UUID");
}

#[test]
fn explicit_auto_rejects_overflow_and_extra_args_before_open() {
    reject(&["absent.bpk", "chat", "auto", "18446744073709551615"], "overflow");
    reject(&["absent.bpk", "chat", "auto", "128", "extra"], "unexpected arguments");
    reject(&["devices", "extra"], "unexpected arguments");
}

#[cfg(feature = "polaris")]
#[test]
fn original_native_cli_still_requires_explicit_cache_ceiling() {
    reject(&["absent.bpk", "chat", "1", "1234567890abcdef1234567890abcdef"], "cache limit");
}
