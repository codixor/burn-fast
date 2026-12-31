// Native Vulkan shader build. No network access, opaque prebuilt modules or adjacent repositories.
use std::{env, fs, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=src/polaris/shaders");
    println!("cargo:rerun-if-env-changed=GLSLC");
    if env::var_os("CARGO_FEATURE_POLARIS").is_none() {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut files = fs::read_dir("src/polaris/shaders")
        .unwrap()
        .map(|v| v.unwrap().path())
        .filter(|p| p.extension().is_some_and(|s| s == "comp"))
        .collect::<Vec<_>>();
    files.sort();
    let mut registry = String::from("fn bytecode(name:&str,fp64:bool)->Option<&'static [u8]>{match (name,fp64) {\n");
    for p in files {
        let key = p.file_stem().unwrap().to_str().unwrap();
        for fp64 in [true, false] {
            let variant = if fp64 { key.to_owned() } else { format!("{key}_df") };
            let target = out.join(format!("{variant}.spv"));
            let r = Command::new(env::var_os("GLSLC").unwrap_or_else(|| "glslc".into()))
                .args(["--target-env=vulkan1.3", "-O", "-DNO_FP16"])
                .args((!fp64).then_some("-DNO_FP64"))
                .arg(&p)
                .arg("-o")
                .arg(&target)
                .status()
                .expect("install the Vulkan SDK and put glslc on PATH");
            assert!(r.success(), "shader {key}");
            assert!(
                Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3"])
                    .arg(&target)
                    .status()
                    .expect("spirv-val is required")
                    .success(),
                "invalid SPIR-V {key}"
            );
            registry.push_str(&format!(
                "(\"{key}\",{fp64})=>Some(include_bytes!(concat!(env!(\"OUT_DIR\"),\"/{variant}.spv\"))),\n"
            ));
        }
    }
    registry.push_str("_=>None}}\n");
    fs::write(out.join("registry.rs"), registry).unwrap();
}
