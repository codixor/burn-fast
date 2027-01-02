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

#[cfg(feature = "polaris")]
#[test]
fn dual_never_discovers_a_substitute_or_opens_a_pack_for_invalid_pins() {
    let a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    reject(&["absent.bpk", "dual-chat", "1", a], "main GPU index");
    reject(&["absent.bpk", "dual-chat", "1", a, "0", a, "0"], "distinct Vulkan");
    reject(&["absent.bpk", "dual-chat", "1", a, "1", b, "0"], "distinct Vulkan");
    reject(&["absent.bpk", "dual-chat", "1", a, "0", b], "cache limit");
    reject(&["absent.bpk", "dual-chat", "1", a, "0", b, "18446744073709551615"], "overflow");
}

#[cfg(feature = "polaris")]
#[test]
fn bounded_dual_output_rejects_out_of_range_limits_before_loading() {
    let a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    for limit in ["0", "129"] {
        reject(&["absent.bpk", "dual-chat", "1", a, "0", b, "5120", limit], "output limit");
    }
    reject(&["absent.bpk", "dual-chat", "1", a, "0", b, "5120", "4", "extra"], "unexpected arguments");
}

#[cfg(feature = "polaris")]
#[test]
fn dual_auto_is_explicit_and_validates_before_discovery() {
    reject(&["absent.bpk", "dual-chat"], "expected auto or");
    for mode in [&["dual-plan"][..], &["dual-chat", "auto"], &["dual-chat", "auto", "0", "1"]] {
        reject(&[&["absent.bpk"][..], mode].concat(), "resolve BPK file");
    }
    reject(&["absent.bpk", "dual-plan", "0", "extra"], "unexpected arguments");
    reject(&["absent.bpk", "dual-chat", "auto", "18446744073709551615"], "overflow");
    reject(&["absent.bpk", "dual-chat", "auto", "5120", "129"], "output limit");
    reject(&["absent.bpk", "dual-chat", "auto", "0", "4", "extra"], "unexpected arguments");
}

#[cfg(not(feature = "polaris"))]
#[test]
fn dual_commands_never_fall_back_to_portable() {
    for mode in ["dual-chat", "dual-plan"] {
        reject(&["absent.bpk", mode, "auto"], "requires the native");
    }
}
