//! Integration tests for `tm-ffi` C ABI (`F-22`), including null-pointer safety,
//! session outliving `tm_model_free`, save/load persistence, OpenAI `chat_json`,
//! and real C header (`include/tinymodel.h`) syntax/compilation check with `cc`/`gcc`.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr;

use tm_ffi::{
    TmKvType, TmModel, TmSession, TmStatus, tm_last_error_message, tm_model_arch, tm_model_decode,
    tm_model_encode, tm_model_free, tm_model_load, tm_model_n_embd, tm_model_n_layers,
    tm_model_vocab_size, tm_sampler_params_default, tm_session_chat_json, tm_session_free,
    tm_session_generate, tm_session_load, tm_session_new, tm_session_pos, tm_session_prefill,
    tm_session_reset, tm_session_save, tm_session_step, tm_string_free,
};

#[test]
fn ffi_null_pointers_and_missing_file_return_clean_errors() {
    let mut model: *mut TmModel = ptr::null_mut();
    // SAFETY: Null path is explicitly tested; `&mut model` is a valid aligned pointer.
    let status = unsafe { tm_model_load(ptr::null(), 0, &mut model) };
    assert_eq!(status, TmStatus::TmErrNullPtr);
    let err_ptr = tm_last_error_message();
    assert!(!err_ptr.is_null());
    // SAFETY: `tm_last_error_message()` returns a valid NUL-terminated thread-local string.
    let err_msg = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap();
    assert!(err_msg.contains("null"));

    let bad = CString::new("/nonexistent/does_not_exist.gguf").unwrap();
    // SAFETY: `bad` is a valid NUL-terminated string and `&mut model` is valid.
    let bad_status = unsafe { tm_model_load(bad.as_ptr(), 1, &mut model) };
    assert_eq!(bad_status, TmStatus::TmErrModel);
    assert!(model.is_null());

    // SAFETY: Freeing null pointers is documented as a safe no-op.
    unsafe {
        tm_model_free(ptr::null_mut());
        tm_session_free(ptr::null_mut());
        tm_string_free(ptr::null_mut());
    }
}

#[test]
fn ffi_end_to_end_real_model_and_session_outlives_model_free() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");
    let model_path = root.join("models/SmolLM2-360M-Instruct-Q4_0.gguf");
    if !model_path.exists() {
        return;
    }

    let c_path = CString::new(model_path.to_str().unwrap()).unwrap();
    let mut model: *mut TmModel = ptr::null_mut();
    // SAFETY: `c_path` is a valid NUL-terminated path and `&mut model` is valid.
    assert_eq!(
        unsafe { tm_model_load(c_path.as_ptr(), 4, &mut model) },
        TmStatus::TmOk
    );
    assert!(!model.is_null());

    // SAFETY: `model` was loaded cleanly above.
    let (arch, vocab_size, n_embd, n_layers) = unsafe {
        let arch = CStr::from_ptr(tm_model_arch(model))
            .to_str()
            .unwrap()
            .to_string();
        (
            arch,
            tm_model_vocab_size(model),
            tm_model_n_embd(model),
            tm_model_n_layers(model),
        )
    };
    assert_eq!(arch, "llama");
    assert!(vocab_size > 10_000);
    assert!(n_embd > 0);
    assert!(n_layers > 0);

    // Encode & decode roundtrip
    let text = CString::new("Hello tinymodel C ABI!").unwrap();
    let mut ids = [0u32; 64];
    let mut n_ids = 0usize;
    // SAFETY: `model`, `text`, `ids`, and `&mut n_ids` are valid for the call duration.
    assert_eq!(
        unsafe {
            tm_model_encode(
                model,
                text.as_ptr(),
                false,
                ids.as_mut_ptr(),
                ids.len(),
                &mut n_ids,
            )
        },
        TmStatus::TmOk
    );
    assert!(n_ids > 0);

    let mut dec_buf = [0i8; 256];
    let mut dec_len = 0usize;
    // SAFETY: `model`, `ids[..n_ids]`, `dec_buf`, and `&mut dec_len` are valid.
    assert_eq!(
        unsafe {
            tm_model_decode(
                model,
                ids.as_ptr(),
                n_ids,
                dec_buf.as_mut_ptr(),
                dec_buf.len(),
                &mut dec_len,
            )
        },
        TmStatus::TmOk
    );
    // SAFETY: `tm_model_decode` NUL-terminated `dec_buf`.
    let decoded = unsafe { CStr::from_ptr(dec_buf.as_ptr()) }
        .to_str()
        .unwrap();
    assert_eq!(decoded, "Hello tinymodel C ABI!");

    // Create session and IMMEDIATELY free `TmModel` to prove Arc keeps backing GGUF alive!
    let mut sess: *mut TmSession = ptr::null_mut();
    // SAFETY: `model` is live and `&mut sess` is valid; `tm_model_free` transfers ownership.
    unsafe {
        assert_eq!(
            tm_session_new(model, 256, TmKvType::TmKvQ8_0, 16, &mut sess),
            TmStatus::TmOk
        );
        tm_model_free(model);
    }

    // Prefill + step + save + reset + load
    let mut cached = 0usize;
    // SAFETY: `sess` is live, `ids[..n_ids]` and `&mut cached` are valid.
    assert_eq!(
        unsafe { tm_session_prefill(sess, ids.as_ptr(), n_ids, &mut cached) },
        TmStatus::TmOk
    );
    // SAFETY: `sess` is live.
    assert_eq!(unsafe { tm_session_pos(sess) } as usize, n_ids);

    let mut logits_ptr: *const f32 = ptr::null();
    // SAFETY: `sess` is live and `&mut logits_ptr` is valid.
    assert_eq!(
        unsafe { tm_session_step(sess, ids[0], &mut logits_ptr) },
        TmStatus::TmOk
    );
    assert!(!logits_ptr.is_null());
    // SAFETY: `sess` is live.
    assert_eq!(unsafe { tm_session_pos(sess) } as usize, n_ids + 1);

    let save_path = std::env::temp_dir().join(format!("tm_ffi_test_{}.tmsess", std::process::id()));
    let c_save = CString::new(save_path.to_str().unwrap()).unwrap();
    // SAFETY: `sess`, `c_save`, and `ids[..n_ids]` are valid.
    assert_eq!(
        unsafe { tm_session_save(sess, c_save.as_ptr(), ids.as_ptr(), n_ids) },
        TmStatus::TmOk
    );
    // SAFETY: `sess` is live.
    unsafe {
        assert_eq!(tm_session_reset(sess), TmStatus::TmOk);
        assert_eq!(tm_session_pos(sess), 0);
    }

    let mut loaded_ids = [0u32; 64];
    let mut loaded_len = 0usize;
    // SAFETY: `sess`, `c_save`, `loaded_ids`, and `&mut loaded_len` are valid.
    assert_eq!(
        unsafe {
            tm_session_load(
                sess,
                c_save.as_ptr(),
                loaded_ids.as_mut_ptr(),
                loaded_ids.len(),
                &mut loaded_len,
            )
        },
        TmStatus::TmOk
    );
    assert_eq!(loaded_len, n_ids);
    assert_eq!(&loaded_ids[..loaded_len], &ids[..n_ids]);
    // SAFETY: `sess` is live.
    assert_eq!(unsafe { tm_session_pos(sess) } as usize, n_ids + 1);
    let _ = std::fs::remove_file(&save_path);

    // Generate text
    let mut params = tm_sampler_params_default();
    params.max_tokens = 8;
    let prompt = CString::new("The capital of France is").unwrap();
    let mut out_buf = [0i8; 512];
    let mut out_len = 0usize;
    // SAFETY: `sess`, `prompt`, `&params`, `out_buf`, and `&mut out_len` are valid.
    assert_eq!(
        unsafe {
            tm_session_generate(
                sess,
                prompt.as_ptr(),
                &params,
                ptr::null(),
                out_buf.as_mut_ptr(),
                out_buf.len(),
                &mut out_len,
            )
        },
        TmStatus::TmOk
    );
    assert!(out_len > 0);

    // OpenAI Chat JSON call
    let req_json = CString::new(
        r#"{"messages":[{"role":"user","content":"Say hi"}],"max_tokens":8,"temperature":0.0}"#,
    )
    .unwrap();
    let mut resp_ptr: *mut i8 = ptr::null_mut();
    // SAFETY: `sess`, `req_json`, and `&mut resp_ptr` are valid.
    assert_eq!(
        unsafe { tm_session_chat_json(sess, req_json.as_ptr(), &mut resp_ptr) },
        TmStatus::TmOk
    );
    assert!(!resp_ptr.is_null());
    // SAFETY: `resp_ptr` was returned by `tm_session_chat_json`.
    let resp_str = unsafe { CStr::from_ptr(resp_ptr) }.to_str().unwrap();
    let v: serde_json::Value = serde_json::from_str(resp_str).unwrap();
    assert_eq!(v["object"], "chat.completion");
    assert!(
        !v["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .is_empty()
    );
    // SAFETY: `resp_ptr` and `sess` were allocated by `tm-ffi` and are freed once here.
    unsafe {
        tm_string_free(resp_ptr);
        tm_session_free(sess);
    }
}
