use std::env;

fn main() {
    println!("cargo:rerun-if-env-changed=DRAGON_BUILD_VERSION");
    println!("cargo:rerun-if-env-changed=DRAGON_UPDATE_PUBLIC_KEY_HEX");
    let package_version = env::var("CARGO_PKG_VERSION").expect("Cargo provides package version");
    let build_version = env::var("DRAGON_BUILD_VERSION").unwrap_or(package_version);
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target = format!("{os}-{arch}");
    let manifest_url = format!(
        "https://github.com/dontditchmitch/Dragon/releases/download/main-latest/manifest-{target}.json"
    );
    let public_key = env::var("DRAGON_UPDATE_PUBLIC_KEY_HEX").unwrap_or_default();
    println!("cargo:rustc-env=DRAGON_BUILD_VERSION={build_version}");
    println!("cargo:rustc-env=DRAGON_UPDATE_MANIFEST_URL={manifest_url}");
    println!("cargo:rustc-env=DRAGON_UPDATE_PUBLIC_KEY_HEX={public_key}");
}
