//! Forward the legacy Cargo bundle metadata from the Plancherel core.
fn main() {
    println!("cargo:rerun-if-env-changed=DEP_PLANCHEREL_BUNDLE_DIR");
    if let Ok(dir) = std::env::var("DEP_PLANCHEREL_BUNDLE_DIR") {
        println!("cargo:bundle_dir={dir}");
    }
}
