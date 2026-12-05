//! Stable panic-safe C ABI for `tinymodel` (`F-22`, `AGENTS.md` Rule #2).
//!
//! All `extern "C"` entrypoints wrap execution in `std::panic::catch_unwind`, record detailed
//! thread-local error messages retrievable via [`tm_last_error_message`], and document every
//! `unsafe` block with a `// SAFETY:` proof.

pub mod safe;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::ptr;

use tm_core::KvType;
use tm_models::SamplerConfig;

pub use safe::{GenerateResult, SafeError, SafeModel, SafeSession};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl Into<String>) {
    let sanitized = msg.into().replace('\0', " ");
    if let Ok(cs) = CString::new(sanitized) {
        LAST_ERROR.with(|slot| {
            *slot.borrow_mut() = Some(cs);
        });
    }
}

fn map_safe_error(err: SafeError) -> TmStatus {
    let status = match &err {
        SafeError::Gguf(_) | SafeError::Model(_) | SafeError::Lora(_) => TmStatus::TmErrModel,
        SafeError::Tokenizer(_) => TmStatus::TmErrTokenizer,
        SafeError::Template(_) => TmStatus::TmErrTemplate,
        SafeError::Persist(_) => TmStatus::TmErrIo,
        SafeError::Json(_) | SafeError::InvalidArg(_) => TmStatus::TmErrInvalidArg,
        SafeError::NonFiniteLogits => TmStatus::TmErrNonFinite,
    };
    set_last_error(err.to_string());
    status
}

fn run_ffi<F>(f: F) -> TmStatus
where
    F: FnOnce() -> TmStatus,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(st) => st,
        Err(_) => {
            set_last_error("internal Rust panic across C FFI boundary");
            TmStatus::TmErrPanic
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmStatus {
    TmOk = 0,
    TmErrNullPtr = 1,
    TmErrInvalidUtf8 = 2,
    TmErrInvalidArg = 3,
    TmErrIo = 4,
    TmErrModel = 5,
    TmErrTokenizer = 6,
    TmErrTemplate = 7,
    TmErrBufferTooSmall = 8,
    TmErrNonFinite = 9,
    TmErrPanic = 10,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TmKvType {
    TmKvF16 = 0,
    TmKvQ8_0 = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct TmSamplerParams {
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u64,
    pub max_tokens: u32,
}

impl From<TmSamplerParams> for SamplerConfig {
    fn from(p: TmSamplerParams) -> Self {
        Self {
            temperature: p.temperature.max(0.0),
            top_k: p.top_k as usize,
            top_p: p.top_p.clamp(0.0, 1.0),
            min_p: p.min_p.clamp(0.0, 1.0),
            repeat_penalty: if p.repeat_penalty > 0.0 {
                p.repeat_penalty
            } else {
                1.0
            },
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            seed: p.seed,
        }
    }
}

/// Opaque C handle to a loaded model (`SafeModel`).
pub struct TmModel {
    inner: SafeModel,
}

/// Opaque C handle to an inference session (`SafeSession`).
pub struct TmSession {
    inner: SafeSession,
}

/// Returns the last thread-local error message (`NULL` if no error).
#[unsafe(no_mangle)]
pub extern "C" fn tm_last_error_message() -> *const c_char {
    LAST_ERROR.with(|slot| match *slot.borrow() {
        Some(ref cs) => cs.as_ptr(),
        None => ptr::null(),
    })
}

/// Frees a heap C string allocated by `tm_session_chat_json`.
///
/// # Safety
/// `ptr` must be NULL or a pointer previously returned by `tm_session_chat_json` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_string_free(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `ptr` was allocated via `CString::into_raw` in this library and has not been freed.
        let _ = unsafe { CString::from_raw(ptr) };
    }));
}

#[unsafe(no_mangle)]
pub extern "C" fn tm_sampler_params_default() -> TmSamplerParams {
    TmSamplerParams {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.95,
        min_p: 0.0,
        repeat_penalty: 1.0,
        frequency_penalty: 0.0,
        presence_penalty: 0.0,
        seed: 42,
        max_tokens: 128,
    }
}

unsafe fn read_c_str<'a>(ptr: *const c_char, name: &str) -> Result<&'a str, TmStatus> {
    if ptr.is_null() {
        set_last_error(format!("null pointer argument '{name}'"));
        return Err(TmStatus::TmErrNullPtr);
    }
    // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string for the call duration.
    let cs = unsafe { CStr::from_ptr(ptr) };
    cs.to_str().map_err(|_| {
        set_last_error(format!("invalid UTF-8 in argument '{name}'"));
        TmStatus::TmErrInvalidUtf8
    })
}

/// # Safety
/// `path` must be a valid NUL-terminated UTF-8 string and `out_model` a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_load(
    path: *const c_char,
    n_threads: u32,
    out_model: *mut *mut TmModel,
) -> TmStatus {
    run_ffi(|| {
        if out_model.is_null() {
            set_last_error("null out_model pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Caller passed a valid C string pointer (null checked inside `read_c_str`).
        let path_str = match unsafe { read_c_str(path, "path") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        match SafeModel::load(Path::new(path_str), n_threads as usize, &[]) {
            Ok(m) => {
                let boxed = Box::new(TmModel { inner: m });
                // SAFETY: `out_model` was checked non-null and points to caller-owned storage.
                unsafe {
                    *out_model = Box::into_raw(boxed);
                }
                TmStatus::TmOk
            }
            Err(e) => map_safe_error(e),
        }
    })
}

/// # Safety
/// `model` must be NULL or a handle previously returned by `tm_model_load` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_free(model: *mut TmModel) {
    if model.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `model` was returned by `tm_model_load` via `Box::into_raw` and freed once.
        let _ = unsafe { Box::from_raw(model) };
    }));
}

/// # Safety
/// `model` must be NULL or a live handle returned by `tm_model_load`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_arch(model: *const TmModel) -> *const c_char {
    if model.is_null() {
        return ptr::null();
    }
    // SAFETY: `model` is non-null and valid for the duration of the call; `arch_cstr` lives inside `Arc`.
    unsafe { (*model).inner.arch_cstr().as_ptr() }
}

/// # Safety
/// `model` must be NULL or a live handle returned by `tm_model_load`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_vocab_size(model: *const TmModel) -> u32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: `model` is non-null and valid for the duration of the call.
    unsafe { (*model).inner.vocab_size() as u32 }
}

/// # Safety
/// `model` must be NULL or a live handle returned by `tm_model_load`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_n_embd(model: *const TmModel) -> u32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: `model` is non-null and valid for the duration of the call.
    unsafe { (*model).inner.n_embd() as u32 }
}

/// # Safety
/// `model` must be NULL or a live handle returned by `tm_model_load`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_n_layers(model: *const TmModel) -> u32 {
    if model.is_null() {
        return 0;
    }
    // SAFETY: `model` is non-null and valid for the duration of the call.
    unsafe { (*model).inner.n_layers() as u32 }
}

/// # Safety
/// `model`, `text`, `out_len`, and (when `cap > 0`) `out_ids[0..cap]` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_encode(
    model: *const TmModel,
    text: *const c_char,
    add_bos: bool,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> TmStatus {
    run_ffi(|| {
        if model.is_null() || out_len.is_null() {
            set_last_error("null model or out_len pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Valid C string pointer checked by `read_c_str`.
        let text_str = match unsafe { read_c_str(text, "text") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        // SAFETY: `model` is checked non-null and immutable during this call.
        let ids = unsafe { (*model).inner.encode(text_str, add_bos) };
        // SAFETY: `out_len` is checked non-null.
        unsafe {
            *out_len = ids.len();
        }
        if ids.is_empty() {
            return TmStatus::TmOk;
        }
        if out_ids.is_null() || cap < ids.len() {
            set_last_error(format!(
                "encode buffer too small: need {} ids, cap={cap}",
                ids.len()
            ));
            return TmStatus::TmErrBufferTooSmall;
        }
        // SAFETY: `out_ids` is non-null and caller guarantees capacity >= `ids.len()`.
        unsafe {
            ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, ids.len());
        }
        TmStatus::TmOk
    })
}

/// # Safety
/// `model`, `out_len`, `ids[0..len]`, and (when `cap > 0`) `out_buf[0..cap]` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_model_decode(
    model: *const TmModel,
    ids: *const u32,
    len: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> TmStatus {
    run_ffi(|| {
        if model.is_null() || out_len.is_null() || (len > 0 && ids.is_null()) {
            set_last_error("null pointer passed to tm_model_decode");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: `ids` is valid for `len` elements when `len > 0`.
        let id_slice = if len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(ids, len) }
        };
        // SAFETY: `model` is checked non-null.
        let decoded = unsafe { (*model).inner.decode(id_slice) };
        let bytes = decoded.as_bytes();
        // SAFETY: `out_len` is checked non-null.
        unsafe {
            *out_len = bytes.len();
        }
        if out_buf.is_null() || cap < bytes.len() + 1 {
            set_last_error(format!(
                "decode buffer too small: need {} bytes (+NUL), cap={cap}",
                bytes.len()
            ));
            return TmStatus::TmErrBufferTooSmall;
        }
        // SAFETY: `out_buf` has at least `bytes.len() + 1` bytes available.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
            *(out_buf as *mut u8).add(bytes.len()) = 0;
        }
        TmStatus::TmOk
    })
}

/// # Safety
/// `model` must be a valid handle and `out_session` a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_new(
    model: *const TmModel,
    max_ctx: u32,
    kv_type: TmKvType,
    prefix_cache_mib: u32,
    out_session: *mut *mut TmSession,
) -> TmStatus {
    run_ffi(|| {
        if model.is_null() || out_session.is_null() {
            set_last_error("null model or out_session pointer");
            return TmStatus::TmErrNullPtr;
        }
        if max_ctx == 0 {
            set_last_error("max_ctx must be > 0");
            return TmStatus::TmErrInvalidArg;
        }
        let kv = match kv_type {
            TmKvType::TmKvF16 => KvType::F16,
            TmKvType::TmKvQ8_0 => KvType::Q8_0,
        };
        // SAFETY: `model` is checked non-null and valid.
        let sess = unsafe {
            (*model)
                .inner
                .new_session(max_ctx as usize, kv, prefix_cache_mib as usize)
        };
        // SAFETY: `out_session` is checked non-null.
        unsafe {
            *out_session = Box::into_raw(Box::new(TmSession { inner: sess }));
        }
        TmStatus::TmOk
    })
}

/// # Safety
/// `session` must be NULL or a handle previously returned by `tm_session_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_free(session: *mut TmSession) {
    if session.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: `session` was allocated by `tm_session_new` via `Box::into_raw`.
        let _ = unsafe { Box::from_raw(session) };
    }));
}

/// # Safety
/// `session` must be a valid exclusively-accessed handle returned by `tm_session_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_reset(session: *mut TmSession) -> TmStatus {
    run_ffi(|| {
        if session.is_null() {
            set_last_error("null session pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        unsafe {
            (*session).inner.reset();
        }
        TmStatus::TmOk
    })
}

/// # Safety
/// `session` must be NULL or a valid handle returned by `tm_session_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_pos(session: *const TmSession) -> u32 {
    if session.is_null() {
        return 0;
    }
    // SAFETY: `session` is checked non-null.
    unsafe { (*session).inner.pos() as u32 }
}

/// # Safety
/// `session`, `token_ids[0..len]`, and optional `out_cached` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_prefill(
    session: *mut TmSession,
    token_ids: *const u32,
    len: usize,
    out_cached: *mut usize,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() || (len > 0 && token_ids.is_null()) {
            set_last_error("null pointer passed to tm_session_prefill");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: `token_ids` is valid for `len` elements when `len > 0`.
        let ids = if len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(token_ids, len) }
        };
        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        match unsafe { (*session).inner.prefill(ids) } {
            Ok(rep) => {
                if !out_cached.is_null() {
                    // SAFETY: `out_cached` is checked non-null.
                    unsafe {
                        *out_cached = rep.cached_tokens;
                    }
                }
                TmStatus::TmOk
            }
            Err(e) => map_safe_error(e),
        }
    })
}

/// # Safety
/// `session` and optional `out_logits` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_step(
    session: *mut TmSession,
    token_id: u32,
    out_logits: *mut *const f32,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() {
            set_last_error("null session pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        match unsafe { (*session).inner.step(token_id) } {
            Ok(logits) => {
                if !out_logits.is_null() {
                    // SAFETY: `out_logits` is non-null; returned pointer stays valid until next session mutation.
                    unsafe {
                        *out_logits = logits.as_ptr();
                    }
                }
                TmStatus::TmOk
            }
            Err(e) => map_safe_error(e),
        }
    })
}

/// # Safety
/// `session`, `prompt`, `out_len`, optional `params`/`stop_str`, and `out_buf[0..cap]` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_generate(
    session: *mut TmSession,
    prompt: *const c_char,
    params: *const TmSamplerParams,
    stop_str: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() || out_len.is_null() {
            set_last_error("null session or out_len pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Checked inside `read_c_str`.
        let prompt_str = match unsafe { read_c_str(prompt, "prompt") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        let p = if params.is_null() {
            tm_sampler_params_default()
        } else {
            // SAFETY: `params` is non-null and points to a valid `TmSamplerParams`.
            unsafe { *params }
        };
        let stops: Vec<String> = if stop_str.is_null() {
            Vec::new()
        } else {
            // SAFETY: `stop_str` is non-null.
            match unsafe { read_c_str(stop_str, "stop_str") } {
                Ok(s) if !s.is_empty() => vec![s.to_string()],
                Ok(_) => Vec::new(),
                Err(st) => return st,
            }
        };

        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        let res = match unsafe {
            (*session)
                .inner
                .generate(prompt_str, p.into(), p.max_tokens as usize, &stops)
        } {
            Ok(r) => r,
            Err(e) => return map_safe_error(e),
        };
        let bytes = res.text.as_bytes();
        // SAFETY: `out_len` is checked non-null.
        unsafe {
            *out_len = bytes.len();
        }
        if out_buf.is_null() || cap < bytes.len() + 1 {
            set_last_error(format!(
                "generate output buffer too small: need {} bytes (+NUL), cap={cap}",
                bytes.len()
            ));
            return TmStatus::TmErrBufferTooSmall;
        }
        // SAFETY: `out_buf` has at least `bytes.len() + 1` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf as *mut u8, bytes.len());
            *(out_buf as *mut u8).add(bytes.len()) = 0;
        }
        TmStatus::TmOk
    })
}

/// # Safety
/// `session`, `request_json`, and `out_response_json` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_chat_json(
    session: *mut TmSession,
    request_json: *const c_char,
    out_response_json: *mut *mut c_char,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() || out_response_json.is_null() {
            set_last_error("null session or out_response_json pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Checked inside `read_c_str`.
        let req_str = match unsafe { read_c_str(request_json, "request_json") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        match unsafe { (*session).inner.chat_json(req_str) } {
            Ok(resp) => {
                let cs = match CString::new(resp.replace('\0', "")) {
                    Ok(c) => c,
                    Err(_) => {
                        set_last_error("response JSON contained NUL byte");
                        return TmStatus::TmErrInvalidArg;
                    }
                };
                // SAFETY: `out_response_json` is checked non-null.
                unsafe {
                    *out_response_json = cs.into_raw();
                }
                TmStatus::TmOk
            }
            Err(e) => map_safe_error(e),
        }
    })
}

/// # Safety
/// `session`, `path`, and `history_ids[0..history_len]` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_save(
    session: *const TmSession,
    path: *const c_char,
    history_ids: *const u32,
    history_len: usize,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() || (history_len > 0 && history_ids.is_null()) {
            set_last_error("null pointer passed to tm_session_save");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Checked inside `read_c_str`.
        let path_str = match unsafe { read_c_str(path, "path") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        // SAFETY: `history_ids` is valid for `history_len` elements when `history_len > 0`.
        let hist = if history_len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(history_ids, history_len) }
        };
        // SAFETY: `session` is checked non-null.
        match unsafe { (*session).inner.save_state_file(Path::new(path_str), hist) } {
            Ok(()) => TmStatus::TmOk,
            Err(e) => map_safe_error(e),
        }
    })
}

/// # Safety
/// `session`, `path`, `out_history_len`, and `out_history_ids[0..cap]` must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tm_session_load(
    session: *mut TmSession,
    path: *const c_char,
    out_history_ids: *mut u32,
    cap: usize,
    out_history_len: *mut usize,
) -> TmStatus {
    run_ffi(|| {
        if session.is_null() || out_history_len.is_null() {
            set_last_error("null session or out_history_len pointer");
            return TmStatus::TmErrNullPtr;
        }
        // SAFETY: Checked inside `read_c_str`.
        let path_str = match unsafe { read_c_str(path, "path") } {
            Ok(s) => s,
            Err(st) => return st,
        };
        // SAFETY: `session` is checked non-null and exclusively borrowed for this call.
        let hist = match unsafe { (*session).inner.load_state_file(Path::new(path_str)) } {
            Ok(h) => h,
            Err(e) => return map_safe_error(e),
        };
        // SAFETY: `out_history_len` is checked non-null.
        unsafe {
            *out_history_len = hist.len();
        }
        if hist.is_empty() {
            return TmStatus::TmOk;
        }
        if out_history_ids.is_null() || cap < hist.len() {
            set_last_error(format!(
                "history buffer too small: need {} ids, cap={cap}",
                hist.len()
            ));
            return TmStatus::TmErrBufferTooSmall;
        }
        // SAFETY: `out_history_ids` is non-null with capacity >= `hist.len()`.
        unsafe {
            ptr::copy_nonoverlapping(hist.as_ptr(), out_history_ids, hist.len());
        }
        TmStatus::TmOk
    })
}
