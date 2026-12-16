//! Compiles the WGSL shaders to SPIR-V with naga (no Vulkan SDK needed).
use std::path::PathBuf;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for name in ["viewport", "pathtrace"] {
        let path = format!("shaders/{name}.wgsl");
        println!("cargo:rerun-if-changed={path}");
        let src = std::fs::read_to_string(&path).unwrap();
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("{}", e.emit_to_string_with_path(&src, &path)),
        };
        let info = match naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
        {
            Ok(i) => i,
            Err(e) => panic!("{}", e.emit_to_string_with_path(&src, &path)),
        };
        let mut opts = naga::back::spv::Options::default();
        opts.lang_version = (1, 3);
        opts.flags.remove(naga::back::spv::WriterFlags::DEBUG);
        let words = naga::back::spv::write_vec(&module, &info, &opts, None).expect("spv write");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(out.join(format!("{name}.spv")), bytes).unwrap();
    }
}
