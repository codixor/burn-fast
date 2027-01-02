// Native Vulkan shader build. No network access, opaque prebuilt modules or adjacent repositories.
use std::{env, fs, path::PathBuf, process::Command};
// Optional target-specific PTX. No driver context or target GPU is needed
// at build time. A different GPU still uses the normal runtime compiler.
#[cfg(feature = "cuda")]
fn cuda_image() {
    use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
    println!("cargo:rerun-if-env-changed=BURN_FAST_CUDA_ARCH");
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("minicpm.ptx");
    let Ok(arch) = env::var("BURN_FAST_CUDA_ARCH") else {
        fs::write(out, "").unwrap();
        return;
    };
    assert!((2..=3).contains(&arch.len()) && arch.bytes().all(|b| b.is_ascii_digit()), "expected e.g. 120");
    let options = vec![format!("--gpu-architecture=compute_{arch}"), "--std=c++17".into()];
    let image =
        compile_ptx_with_opts(include_str!("src/cuda/kernels.cu"), CompileOptions { options, ..Default::default() })
            .expect("cannot compile the requested CUDA target");
    fs::write(out, image.to_src()).unwrap();
    println!("cargo:rustc-env=BURN_FAST_PTX_ARCH={arch}");
}

fn main() {
    #[cfg(feature = "cuda")]
    cuda_image();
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
