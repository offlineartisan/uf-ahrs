use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RATTLE");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/BUILD.bazel");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/base/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/base/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/base/proofs/AhrsTheorems.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/base/proofs/Invariants.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/opt/src/lib.rt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/opt/specs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/opt/proofs/Lib.antt");
    println!("cargo:rerun-if-changed=../../../prototypes/uf_ahrs/opt/proofs/Invariants.antt");

    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("expected dsp_flow/uf_ahrs/gedk_app under repo root");
    let prototypes_dir = repo_root.join("prototypes");

    let status = Command::new("bazel")
        .current_dir(&prototypes_dir)
        .args(["build", "//uf_ahrs:uf_ahrs_bridge", "//uf_ahrs:libuf_ahrs_rattle.so"])
        .status()
        .expect("failed to invoke bazel");
    assert!(
        status.success(),
        "bazel build //uf_ahrs:uf_ahrs_bridge //uf_ahrs:libuf_ahrs_rattle.so failed"
    );

    let built_so = prototypes_dir.join("bazel-bin/uf_ahrs/libuf_ahrs_rattle.so");
    assert!(
        built_so.exists(),
        "expected built shared library at {}",
        built_so.display()
    );

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let staged_so = out_dir.join("libuf_ahrs_rattle.so");
    let _ = fs::remove_file(&staged_so);
    fs::copy(&built_so, &staged_so).expect("failed to copy libuf_ahrs_rattle.so to OUT_DIR");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=dylib=uf_ahrs_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out_dir.display());
}
