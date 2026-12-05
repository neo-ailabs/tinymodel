fn main() {
    if std::env::var_os("CARGO_FEATURE_EXTENSION_MODULE").is_some() {
        pyo3_build_config::add_extension_module_link_args();
    } else if cfg!(target_os = "linux") || cfg!(target_os = "macos") {
        let cfg = pyo3_build_config::get();
        if let Some(lib_dir) = cfg.lib_dir() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
