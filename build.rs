// Links Apple Accelerate (cblas_sgemm / cblas_sgemv) when the `accelerate` feature is on for an Apple target.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    if vendor == "apple" && std::env::var("CARGO_FEATURE_ACCELERATE").is_ok() {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
