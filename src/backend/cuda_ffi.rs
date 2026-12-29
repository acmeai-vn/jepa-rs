#![allow(non_camel_case_types, non_snake_case, dead_code)]

//! Minimal 0-dependency `extern "C"` bindings for CUDA 12.x Driver API (`libcuda.so`)
//! and `cuBLASLt` (`libcublasLt.so`).
//!
//! Link flags (`cuda`, `cublasLt`) are emitted by `build.rs` when `CARGO_FEATURE_CUDA`
//! is enabled and `JEPA_CUDA_CHECK_ONLY != "1"`.

use std::ffi::{CStr, c_char, c_void};

use crate::error::{AppError, Result};

// ---------------------------------------------------------------------------
// Opaque driver & cuBLASLt handle types
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct CUctx_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUstream_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUmod_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUfunc_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtContext {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatmulDescOpaque_t {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatrixLayoutOpaque_t {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatmulPreferenceOpaque_t {
    _private: [u8; 0],
}

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut CUctx_st;
pub type CUstream = *mut CUstream_st;
pub type CUmodule = *mut CUmod_st;
pub type CUfunction = *mut CUfunc_st;

pub type CublasStatus = i32;
pub type CublasLtHandle = *mut cublasLtContext;
pub type CublasLtMatmulDesc = *mut cublasLtMatmulDescOpaque_t;
pub type CublasLtMatrixLayout = *mut cublasLtMatrixLayoutOpaque_t;
pub type CublasLtMatmulPreference = *mut cublasLtMatmulPreferenceOpaque_t;

// ---------------------------------------------------------------------------
// CUDA Driver API constants (CUDA 12.x `cuda.h`)
// ---------------------------------------------------------------------------

pub const CUDA_SUCCESS: CUresult = 0;

/// Non-blocking stream flag (`CUstream_flags::CU_STREAM_NON_BLOCKING`).
pub const CU_STREAM_NON_BLOCKING: u32 = 1;

/// `CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

/// `CUdevice_attribute` entries queried during backend initialization.
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;

// ---------------------------------------------------------------------------
// cuBLAS / cuBLASLt constants & ABI structs (CUDA 12.x `library_types.h`, `cublasLt.h`)
// ---------------------------------------------------------------------------

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

/// `cudaDataType_t`
pub const CUDA_R_32F: i32 = 0;
pub const CUDA_R_16F: i32 = 2;
pub const CUDA_R_16BF: i32 = 14;

/// `cublasComputeType_t`
pub const CUBLAS_COMPUTE_32F: i32 = 68;

/// `cublasOperation_t`
pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;

/// `cublasLtOrder_t`
pub const CUBLASLT_ORDER_COL: i32 = 0;
pub const CUBLASLT_ORDER_ROW: i32 = 1;

/// `cublasLtMatmulDescAttributes_t`
pub const CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: i32 = 0;
pub const CUBLASLT_MATMUL_DESC_SCALE_TYPE: i32 = 1;
pub const CUBLASLT_MATMUL_DESC_POINTER_MODE: i32 = 2;
pub const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;

/// `cublasLtMatrixLayoutAttribute_t`
pub const CUBLASLT_MATRIX_LAYOUT_TYPE: i32 = 0;
pub const CUBLASLT_MATRIX_LAYOUT_ORDER: i32 = 1;

/// `cublasLtMatmulPreferenceAttributes_t`
pub const CUBLASLT_MATMUL_PREF_SEARCH_MODE: i32 = 0;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

/// `cublasLtMatmulAlgo_t`: 8 x u64 = 64 bytes, 8-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

/// `cublasLtMatmulHeuristicResult_t` (CUDA 12.x 64-bit ABI):
/// `algo` (64B) + `workspaceSize` (8B) + `state` (4B) + `wavesCount` (4B) + `reserved[4]` (16B) = 96B.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [i32; 4],
}

const _: () = assert!(std::mem::size_of::<CublasLtMatmulAlgo>() == 64);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96);

// ---------------------------------------------------------------------------
// extern "C" declarations: CUDA Driver API (`libcuda.so`)
// ---------------------------------------------------------------------------

unsafe extern "C" {
    pub fn cuInit(flags: u32) -> CUresult;
    pub fn cuDeviceGetCount(count: *mut i32) -> CUresult;
    pub fn cuDeviceGet(device: *mut CUdevice, ordinal: i32) -> CUresult;
    pub fn cuDeviceGetAttribute(pi: *mut i32, attrib: i32, dev: CUdevice) -> CUresult;

    pub fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult;
    pub fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;

    pub fn cuStreamCreate(ph_stream: *mut CUstream, flags: u32) -> CUresult;
    pub fn cuStreamSynchronize(h_stream: CUstream) -> CUresult;
    pub fn cuStreamDestroy_v2(h_stream: CUstream) -> CUresult;

    pub fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    pub fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;

    pub fn cuMemcpyHtoDAsync_v2(
        dst_device: CUdeviceptr,
        src_host: *const c_void,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemcpyDtoHAsync_v2(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemcpyDtoDAsync_v2(
        dst_device: CUdeviceptr,
        src_device: CUdeviceptr,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemsetD8Async(
        dst_device: CUdeviceptr,
        uc: u8,
        n: usize,
        h_stream: CUstream,
    ) -> CUresult;

    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(hmod: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    pub fn cuFuncSetAttribute(hfunc: CUfunction, attrib: i32, value: i32) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        h_stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;

    pub fn cuGetErrorName(error: CUresult, p_str: *mut *const c_char) -> CUresult;
    pub fn cuGetErrorString(error: CUresult, p_str: *mut *const c_char) -> CUresult;
}

// ---------------------------------------------------------------------------
// extern "C" declarations: cuBLASLt API (`libcublasLt.so`)
// ---------------------------------------------------------------------------

unsafe extern "C" {
    pub fn cublasLtCreate(light_handle: *mut CublasLtHandle) -> CublasStatus;
    pub fn cublasLtDestroy(light_handle: CublasLtHandle) -> CublasStatus;

    pub fn cublasLtMatmulDescCreate(
        matmul_desc: *mut CublasLtMatmulDesc,
        compute_type: i32,
        scale_type: i32,
    ) -> CublasStatus;
    pub fn cublasLtMatmulDescDestroy(matmul_desc: CublasLtMatmulDesc) -> CublasStatus;
    pub fn cublasLtMatmulDescSetAttribute(
        matmul_desc: CublasLtMatmulDesc,
        attr: i32,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> CublasStatus;

    pub fn cublasLtMatrixLayoutCreate(
        mat_layout: *mut CublasLtMatrixLayout,
        data_type: i32,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> CublasStatus;
    pub fn cublasLtMatrixLayoutDestroy(mat_layout: CublasLtMatrixLayout) -> CublasStatus;
    pub fn cublasLtMatrixLayoutSetAttribute(
        mat_layout: CublasLtMatrixLayout,
        attr: i32,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> CublasStatus;

    pub fn cublasLtMatmulPreferenceCreate(pref: *mut CublasLtMatmulPreference) -> CublasStatus;
    pub fn cublasLtMatmulPreferenceDestroy(pref: CublasLtMatmulPreference) -> CublasStatus;
    pub fn cublasLtMatmulPreferenceSetAttribute(
        pref: CublasLtMatmulPreference,
        attr: i32,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> CublasStatus;

    pub fn cublasLtMatmulAlgoGetHeuristic(
        light_handle: CublasLtHandle,
        operation_desc: CublasLtMatmulDesc,
        a_desc: CublasLtMatrixLayout,
        b_desc: CublasLtMatrixLayout,
        c_desc: CublasLtMatrixLayout,
        d_desc: CublasLtMatrixLayout,
        preference: CublasLtMatmulPreference,
        requested_algo_count: i32,
        heuristic_results_array: *mut CublasLtMatmulHeuristicResult,
        return_algo_count: *mut i32,
    ) -> CublasStatus;

    pub fn cublasLtMatmul(
        light_handle: CublasLtHandle,
        compute_desc: CublasLtMatmulDesc,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: CublasLtMatrixLayout,
        b: *const c_void,
        b_desc: CublasLtMatrixLayout,
        beta: *const c_void,
        c: *const c_void,
        c_desc: CublasLtMatrixLayout,
        d: *mut c_void,
        d_desc: CublasLtMatrixLayout,
        algo: *const CublasLtMatmulAlgo,
        workspace: *mut c_void,
        workspace_size_in_bytes: usize,
        stream: CUstream,
    ) -> CublasStatus;
}

// ---------------------------------------------------------------------------
// Error translation helpers
// ---------------------------------------------------------------------------

pub fn check_cu(res: CUresult, op: &str) -> Result<()> {
    if res == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name_ptr: *const c_char = std::ptr::null();
    let mut msg_ptr: *const c_char = std::ptr::null();
    // SAFETY: `cuGetErrorName` and `cuGetErrorString` write pointers to static
    // NUL-terminated C strings when returning `CUDA_SUCCESS` (or leave null).
    let (name, msg) = unsafe {
        let name = if cuGetErrorName(res, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null() {
            CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
        } else {
            "CUDA_ERROR_UNKNOWN".to_string()
        };
        let msg = if cuGetErrorString(res, &mut msg_ptr) == CUDA_SUCCESS && !msg_ptr.is_null() {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        } else {
            "unknown CUDA driver error".to_string()
        };
        (name, msg)
    };
    Err(AppError::Cuda(format!(
        "{op} failed: {name} ({res}): {msg}"
    )))
}

pub fn check_cublas(status: CublasStatus, op: &str) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    let label = match status {
        1 => "CUBLAS_STATUS_NOT_INITIALIZED",
        3 => "CUBLAS_STATUS_ALLOC_FAILED",
        7 => "CUBLAS_STATUS_INVALID_VALUE",
        8 => "CUBLAS_STATUS_ARCH_MISMATCH",
        11 => "CUBLAS_STATUS_MAPPING_ERROR",
        13 => "CUBLAS_STATUS_EXECUTION_FAILED",
        14 => "CUBLAS_STATUS_INTERNAL_ERROR",
        15 => "CUBLAS_STATUS_NOT_SUPPORTED",
        16 => "CUBLAS_STATUS_LICENSE_ERROR",
        _ => "CUBLAS_STATUS_UNKNOWN",
    };
    Err(AppError::Cuda(format!("{op} failed: {label} ({status})")))
}
