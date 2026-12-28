// SPDX-License-Identifier: Apache-2.0
fn main() {
    println!("cargo:rerun-if-changed=csrc/xflare_rest_abi.h");
    println!("cargo:rerun-if-changed=csrc/rest_dual_corpus.cpp");
    cc::Build::new()
        .cpp(true)
        .file("csrc/rest_dual_corpus.cpp")
        .include("csrc")
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-O3")
        .flag_if_supported("-fPIC")
        .compile("xflare_rest_corpus");
}
