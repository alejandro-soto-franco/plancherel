//! Generate a typed dynamic dispatch table from the exact SDK bindgen output.
//! No hand-transcribed function prototypes and no linked vendor symbols.
use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use std::path::Path;
use syn::{ForeignItem, Item, Pat, ReturnType, Type};

struct Function {
    name: syn::Ident,
    args: Vec<syn::Ident>,
    types: Vec<Type>,
    ret: ReturnType,
    attrs: Vec<syn::Attribute>,
}

pub(crate) fn generate(input: &str, output: &Path) {
    let parsed = syn::parse_file(input).expect("parse bindgen output");
    assert!(
        parsed.attrs.is_empty(),
        "unexpected inner binding attributes"
    );
    let mut rest = Vec::new();
    let mut runtime = Vec::new();
    let mut fft = Vec::new();
    for item in parsed.items {
        let Item::ForeignMod(m) = item else {
            rest.push(item);
            continue;
        };
        assert_eq!(m.abi.name.as_ref().expect("named ABI").value(), "C");
        for f in m.items {
            let ForeignItem::Fn(f) = f else {
                panic!("unexpected foreign item in CUDA bindings")
            };
            assert!(f.sig.variadic.is_none() && f.sig.generics.params.is_empty());
            // Refuse aliases/alternate ABI names rather than guessing.
            assert!(!f.attrs.iter().any(|a| a.path().is_ident("link_name")));
            let name = f.sig.ident;
            let mut args = Vec::new();
            let mut types = Vec::new();
            for arg in f.sig.inputs {
                let syn::FnArg::Typed(a) = arg else {
                    panic!("foreign self")
                };
                let Pat::Ident(id) = *a.pat else {
                    panic!("non-identifier argument")
                };
                args.push(id.ident);
                types.push(*a.ty);
            }
            let group = if name.to_string().starts_with("cuda") {
                &mut runtime
            } else if name.to_string().starts_with("cufft") {
                &mut fft
            } else {
                panic!("unexpected foreign function: {name}")
            };
            group.push(Function {
                name,
                args,
                types,
                ret: f.sig.output,
                attrs: f.attrs,
            });
        }
    }
    assert!(!runtime.is_empty() && !fft.is_empty());
    let rt = library(&runtime, "CudartApi", "CUDART_API", "libcudart.so.13", true);
    let cf = library(&fft, "CufftApi", "CUFFT_API", "libcufft.so.12", false);
    let code = quote! {
        #(#rest)*
        #rt
        #cf
        /// Resolve all required ABI symbols, without opening a GPU device.
        pub fn runtime_ready() -> Result<(), String> {
            cudart_api().map_err(Clone::clone)?;
            cufft_api().map_err(Clone::clone)?;
            Ok(())
        }
    };
    std::fs::write(output, code.to_string()).expect("write dynamic bindings");
}

fn library(
    functions: &[Function],
    struct_name: &str,
    static_name: &str,
    soname: &str,
    runtime: bool,
) -> TokenStream {
    let name = format_ident!("{}", struct_name);
    let state = format_ident!("{}", static_name);
    let getter = format_ident!("{}", if runtime { "cudart_api" } else { "cufft_api" });
    let fields = functions.iter().map(|f| {
        let field = &f.name;
        let types = &f.types;
        let ret = &f.ret;
        quote! { #field: unsafe extern "C" fn(#(#types),*) #ret }
    });
    let resolves = functions.iter().map(|f| {
        let field = &f.name;
        let symbol = syn::LitByteStr::new(format!("{field}\0").as_bytes(), proc_macro2::Span::call_site());
        quote! { #field: *unsafe { lib.get(#symbol) }.map_err(|e| format!("{}: {}: {e}", #soname, stringify!(#field)))? }
    });
    let wrappers = functions.iter().map(|f| {
        let fn_name = &f.name;
        let args = &f.args;
        let types = &f.types;
        let ret = &f.ret;
        let attrs = &f.attrs;
        let fallback = if fn_name == "cudaGetErrorString" {
            quote! { b"CUDA runtime unavailable\0".as_ptr().cast() }
        } else if runtime {
            quote! { cudaError_cudaErrorNotSupported }
        } else {
            quote! { cufftResult_t_CUFFT_NOT_SUPPORTED }
        };
        quote! {
            #(#attrs)*
            pub unsafe extern "C" fn #fn_name(#(#args: #types),*) #ret {
                match #getter() {
                    Ok(api) => unsafe { (api.#fn_name)(#(#args),*) },
                    Err(_) => #fallback,
                }
            }
        }
    });
    quote! {
        struct #name {
            #(#fields,)*
            _lib: libloading::Library,
        }
        static #state: std::sync::OnceLock<Result<#name, String>> = std::sync::OnceLock::new();
        fn #getter() -> Result<&'static #name, &'static String> {
            #state.get_or_init(|| {
                // Resolve relocations eagerly and keep symbols local. A late
                // unresolved PLT call must not terminate the process.
                let lib: libloading::Library = unsafe {
                    libloading::os::unix::Library::open(
                        Some(#soname),
                        libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_LOCAL,
                    )
                }.map_err(|e| format!("{}: {e}", #soname))?.into();
                Ok(#name { #(#resolves,)* _lib: lib })
            }).as_ref()
        }
        #(#wrappers)*
    }
}
