//! CUDA `sm_80` runtime backend built on 0-dependency Driver + `cuBLASLt` FFI.
//!
//! All GPU allocations, cuBLASLt descriptors, modules, streams, and contexts are
//! wrapped in RAII types whose `Drop` order guarantees `cuStreamSynchronize` runs
//! before freeing buffers, unloading modules, destroying handles, or tearing down
//! the CUDA context.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::rc::Rc;

use crate::backend::cuda_ffi::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_STREAM_NON_BLOCKING, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS,
    CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F, CUcontext,
    CUdevice, CUdeviceptr, CUfunction, CUmodule, CUstream, CublasLtHandle, CublasLtMatmulAlgo,
    CublasLtMatmulDesc, CublasLtMatmulHeuristicResult, CublasLtMatmulPreference,
    CublasLtMatrixLayout, check_cu, check_cublas, cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSetCurrent,
    cuDeviceGet, cuDeviceGetAttribute, cuDeviceGetCount, cuFuncSetAttribute, cuInit,
    cuLaunchKernel, cuMemAlloc_v2, cuMemFree_v2, cuMemGetInfo_v2, cuMemcpyDtoDAsync_v2,
    cuMemcpyDtoHAsync_v2, cuMemcpyHtoDAsync_v2, cuMemsetD8Async, cuModuleGetFunction,
    cuModuleLoadData, cuModuleUnload, cuStreamCreate, cuStreamDestroy_v2, cuStreamSynchronize,
    cublasLtCreate, cublasLtDestroy, cublasLtMatmul, cublasLtMatmulAlgoGetHeuristic,
    cublasLtMatmulDescCreate, cublasLtMatmulDescDestroy, cublasLtMatmulDescSetAttribute,
    cublasLtMatmulPreferenceCreate, cublasLtMatmulPreferenceDestroy,
    cublasLtMatmulPreferenceSetAttribute, cublasLtMatrixLayoutCreate, cublasLtMatrixLayoutDestroy,
};
pub use crate::backend::{
    ActivationArenaLayout, CheckpointDecision, ColMajorGemmMapping,
    DEFAULT_CUBLASLT_WORKSPACE_BYTES, DynamicGradScaler, GemmPlanKey, GradCheckpointMode,
    HalfPrecision, StaticKvArenaLayout, VramEstimate, estimate_prefill_checkpointing,
    map_row_major_gemm_to_col_major, pad_to_multiple_of_32, plan_sigreg_smem, pool_bucket_bytes,
};
use crate::config::ModelConfig;
use crate::error::{AppError, Result};

// Embedded fatbins compiled by `build.rs` into `$OUT_DIR`.
// In `JEPA_CUDA_CHECK_ONLY=1` builds these are empty placeholder slices.
const NORM_ROPE_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/norm_rope.fatbin"));
const SWIGLU_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu.fatbin"));
const FLASH_ATTN_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flash_attn.fatbin"));
const CROSS_ATTN_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/cross_attn.fatbin"));
const LOSSES_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/losses.fatbin"));
const OPTIM_EMA_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/optim_ema.fatbin"));

const NORM_ROPE_FP16_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/norm_rope_fp16.fatbin"));
const SWIGLU_FP16_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/swiglu_fp16.fatbin"));
const FLASH_ATTN_FP16_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/flash_attn_fp16.fatbin"));
const CROSS_ATTN_FP16_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/cross_attn_fp16.fatbin"));
const LOSSES_FP16_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/losses_fp16.fatbin"));
const OPTIM_EMA_FP16_FATBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/optim_ema_fp16.fatbin"));

// ---------------------------------------------------------------------------
// Device & Stream RAII wrappers
// ---------------------------------------------------------------------------

/// Owns a primary-free explicit CUDA Driver context for a single GPU ordinal.
pub struct CudaContext {
    device: CUdevice,
    ordinal: i32,
    ctx: CUcontext,
    sm_count: i32,
    cc_major: i32,
    cc_minor: i32,
    half_precision: HalfPrecision,
    max_optin_smem_bytes: u32,
}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Rc<Self>> {
        // SAFETY: `cuInit(0)` initializes the CUDA driver and has no aliasing invariants.
        check_cu(unsafe { cuInit(0) }, "cuInit")?;

        let mut count: i32 = 0;
        // SAFETY: `count` is a valid writable stack pointer and driver is initialized.
        check_cu(unsafe { cuDeviceGetCount(&mut count) }, "cuDeviceGetCount")?;
        if count <= 0 {
            return Err(AppError::Cuda(
                "no CUDA devices reported by cuDeviceGetCount; pass --device cpu".to_string(),
            ));
        }
        if device_ordinal < 0 || device_ordinal >= count {
            return Err(AppError::Cuda(format!(
                "invalid CUDA device ordinal {device_ordinal}; available range is 0..{count}"
            )));
        }

        let mut device: CUdevice = 0;
        // SAFETY: `device` is a valid writable stack pointer and `device_ordinal` is in `0..count`.
        check_cu(
            unsafe { cuDeviceGet(&mut device, device_ordinal) },
            "cuDeviceGet",
        )?;

        let sm_count = query_device_attr(device, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let cc_major = query_device_attr(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let cc_minor = query_device_attr(device, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let half_precision = HalfPrecision::from_compute_capability(cc_major, cc_minor)?;
        let max_optin_raw = query_device_attr(
            device,
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        )?;
        if max_optin_raw <= 0 {
            return Err(AppError::Cuda(format!(
                "GPU cuda:{device_ordinal} reported invalid max opt-in shared memory: {max_optin_raw} bytes"
            )));
        }
        let max_optin_smem_bytes = max_optin_raw as u32;

        let mut ctx: CUcontext = ptr::null_mut();
        // SAFETY: `ctx` is a valid writable pointer and `device` came from `cuDeviceGet`.
        check_cu(
            unsafe { cuCtxCreate_v2(&mut ctx, 0, device) },
            "cuCtxCreate_v2",
        )?;
        if ctx.is_null() {
            return Err(AppError::Cuda(
                "cuCtxCreate_v2 returned null context".to_string(),
            ));
        }

        Ok(Rc::new(Self {
            device,
            ordinal: device_ordinal,
            ctx,
            sm_count,
            cc_major,
            cc_minor,
            half_precision,
            max_optin_smem_bytes,
        }))
    }

    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.ctx` is a live context owned by `self` until `Drop`.
        check_cu(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.make_current()?;
        let mut free_bytes: usize = 0;
        let mut total_bytes: usize = 0;
        // SAFETY: Both output pointers are valid writable stack locations and context is current.
        check_cu(
            unsafe { cuMemGetInfo_v2(&mut free_bytes, &mut total_bytes) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_bytes, total_bytes))
    }

    pub fn raw(&self) -> CUcontext {
        self.ctx
    }

    pub fn device(&self) -> CUdevice {
        self.device
    }

    pub fn ordinal(&self) -> i32 {
        self.ordinal
    }

    pub fn sm_count(&self) -> i32 {
        self.sm_count
    }

    pub fn compute_capability(&self) -> (i32, i32) {
        (self.cc_major, self.cc_minor)
    }

    pub fn half_precision(&self) -> HalfPrecision {
        self.half_precision
    }

    pub fn is_fp16(&self) -> bool {
        self.half_precision.is_fp16()
    }

    pub fn max_optin_smem_bytes(&self) -> u32 {
        self.max_optin_smem_bytes
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: All streams, buffers, modules, and cuBLASLt handles hold an
            // `Rc<CudaContext>`, so `self.ctx` has no live dependent CUDA objects here.
            unsafe {
                let _ = cuCtxDestroy_v2(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

fn query_device_attr(device: CUdevice, attrib: i32) -> Result<i32> {
    let mut val: i32 = 0;
    // SAFETY: `val` is a valid writable stack pointer and `device` is a valid handle.
    check_cu(
        unsafe { cuDeviceGetAttribute(&mut val, attrib, device) },
        "cuDeviceGetAttribute",
    )?;
    Ok(val)
}

/// Non-blocking CUDA stream keeping its owning `CudaContext` alive.
///
/// Owns a single-stream FIFO device allocation pool bucketed by 256-byte rounded size.
/// All pooled pointers are freed after synchronization inside `Drop` before stream destruction.
pub struct CudaStream {
    raw: CUstream,
    ctx: Rc<CudaContext>,
    pool: RefCell<HashMap<usize, Vec<CUdeviceptr>>>,
}

impl CudaStream {
    pub fn new_non_blocking(ctx: Rc<CudaContext>) -> Result<Rc<Self>> {
        ctx.make_current()?;
        let mut raw: CUstream = ptr::null_mut();
        // SAFETY: Context is current and `raw` is a valid writable stack pointer.
        check_cu(
            unsafe { cuStreamCreate(&mut raw, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate(NON_BLOCKING)",
        )?;
        if raw.is_null() {
            return Err(AppError::Cuda(
                "cuStreamCreate returned null stream".to_string(),
            ));
        }
        Ok(Rc::new(Self {
            raw,
            ctx,
            pool: RefCell::new(HashMap::new()),
        }))
    }

    fn pool_pop(&self, alloc_bytes: usize) -> Option<CUdeviceptr> {
        self.pool
            .borrow_mut()
            .get_mut(&alloc_bytes)
            .and_then(Vec::pop)
    }

    fn pool_push(&self, alloc_bytes: usize, ptr: CUdeviceptr) {
        if alloc_bytes == 0 || ptr == 0 {
            return;
        }
        self.pool
            .borrow_mut()
            .entry(alloc_bytes)
            .or_default()
            .push(ptr);
    }

    /// Synchronizes this stream and frees all cached pool pointers (OOM retry and `Drop`).
    fn pool_drain_free(&self) {
        let ptrs: Vec<CUdeviceptr> = {
            let mut map = self.pool.borrow_mut();
            let mut all = Vec::new();
            for (_, mut bucket) in map.drain() {
                all.append(&mut bucket);
            }
            all
        };
        if ptrs.is_empty() {
            return;
        }
        // SAFETY: `self.ctx` and `self.raw` are alive; synchronizing ensures no queued work
        // on this single stream references any pooled pointer before `cuMemFree_v2`.
        unsafe {
            let _ = cuCtxSetCurrent(self.ctx.raw());
            let _ = cuStreamSynchronize(self.raw);
            for ptr in ptrs {
                if ptr != 0 {
                    let _ = cuMemFree_v2(ptr);
                }
            }
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a live stream owned by `self` until `Drop`.
        check_cu(
            unsafe { cuStreamSynchronize(self.raw) },
            "cuStreamSynchronize",
        )
    }

    /// Queues an asynchronous device-to-device copy of `bytes` on this stream.
    ///
    /// # Safety
    /// `dst` and `src` must be valid device pointers in this stream's context covering at least
    /// `bytes` bytes (non-overlapping for standard memcpy semantics).
    pub unsafe fn memcpy_d2d_async(
        &self,
        dst: CUdeviceptr,
        src: CUdeviceptr,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees valid device ranges and stream is live.
        check_cu(
            unsafe { cuMemcpyDtoDAsync_v2(dst, src, bytes, self.raw) },
            "cuMemcpyDtoDAsync_v2",
        )
    }

    pub fn raw(&self) -> CUstream {
        self.raw
    }

    pub fn context(&self) -> &Rc<CudaContext> {
        &self.ctx
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // Free every cached pool block after synchronizing, before destroying the stream.
            self.pool_drain_free();
            // SAFETY: Context is still alive via `self.ctx`; synchronize before destroying
            // the stream so no queued work references freed objects.
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.raw());
                let _ = cuStreamSynchronize(self.raw);
                let _ = cuStreamDestroy_v2(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// RAII Device Buffer
// ---------------------------------------------------------------------------

/// Typed RAII buffer resident in GPU global memory.
///
/// Holds an `Rc<CudaStream>` (which keeps `CudaContext` and the single-stream pool alive).
/// Dropping returns the block to the stream's FIFO pool in O(1) without synchronizing;
/// `CudaStream::drop` synchronizes and frees all pooled blocks before destroying the stream.
pub struct DeviceBuf<T: Copy + 'static> {
    ptr: CUdeviceptr,
    len: usize,
    alloc_bytes: usize,
    stream: Rc<CudaStream>,
    _marker: PhantomData<T>,
}

impl<T: Copy + 'static> DeviceBuf<T> {
    pub fn alloc(stream: Rc<CudaStream>, len: usize) -> Result<Self> {
        let raw_bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| AppError::InvalidInput("DeviceBuf byte size overflow".to_string()))?;
        if raw_bytes == 0 {
            return Ok(Self {
                ptr: 0,
                len: 0,
                alloc_bytes: 0,
                stream,
                _marker: PhantomData,
            });
        }
        let alloc_bytes = pool_bucket_bytes(raw_bytes)?;
        if let Some(ptr) = stream.pool_pop(alloc_bytes) {
            return Ok(Self {
                ptr,
                len,
                alloc_bytes,
                stream,
                _marker: PhantomData,
            });
        }
        stream.context().make_current()?;
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: Context is current, `alloc_bytes > 0`, and `ptr` is a valid writable output.
        let first = check_cu(
            unsafe { cuMemAlloc_v2(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        );
        if first.is_err() {
            // Reclaim cached blocks on this single stream and retry allocation once.
            stream.pool_drain_free();
            stream.context().make_current()?;
            // SAFETY: Context is current, `alloc_bytes > 0`, and `ptr` is a valid writable output.
            check_cu(
                unsafe { cuMemAlloc_v2(&mut ptr, alloc_bytes) },
                "cuMemAlloc_v2",
            )?;
        }
        Ok(Self {
            ptr,
            len,
            alloc_bytes,
            stream,
            _marker: PhantomData,
        })
    }

    pub fn alloc_zeroed(stream: Rc<CudaStream>, len: usize) -> Result<Self> {
        let buf = Self::alloc(stream, len)?;
        buf.zero_async()?;
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn byte_len(&self) -> usize {
        self.len * size_of::<T>()
    }

    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn stream(&self) -> &Rc<CudaStream> {
        &self.stream
    }

    /// Asynchronously zeros the entire buffer on `self.stream`.
    pub fn zero_async(&self) -> Result<()> {
        let bytes = self.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        self.stream.context().make_current()?;
        // SAFETY: `self.ptr` owns `bytes` allocated device bytes and `self.stream` is live.
        check_cu(
            unsafe { cuMemsetD8Async(self.ptr, 0, bytes, self.stream.raw()) },
            "cuMemsetD8Async",
        )
    }

    /// Uploads `src` asynchronously into the start of this buffer on `self.stream`.
    /// Use [`Self::upload`] for transient host slices.
    ///
    /// # Safety
    /// The caller must guarantee `src` remains valid and unmodified until `self.stream`
    /// completes the queued copy (e.g. pinned host buffer or subsequent `synchronize()`).
    pub unsafe fn upload_async(&mut self, src: &[T]) -> Result<()> {
        if src.len() > self.len {
            return Err(AppError::ShapeMismatch {
                name: "DeviceBuf::upload_async".to_string(),
                expected: vec![self.len],
                got: vec![src.len()],
            });
        }
        let bytes = std::mem::size_of_val(src);
        if bytes == 0 {
            return Ok(());
        }
        self.stream.context().make_current()?;
        // SAFETY: Caller guarantees `src` stays alive until stream completion; `self.ptr`
        // holds at least `bytes` device bytes and `self.stream` is live.
        check_cu(
            unsafe {
                cuMemcpyHtoDAsync_v2(
                    self.ptr,
                    src.as_ptr().cast::<c_void>(),
                    bytes,
                    self.stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    /// Uploads `src` and synchronizes the stream before returning so `src` may be dropped safely.
    pub fn upload(&mut self, src: &[T]) -> Result<()> {
        // SAFETY: `self.stream.synchronize()` executes before returning, guaranteeing `src`
        // outlives the queued H2D DMA transfer.
        unsafe { self.upload_async(src)? };
        self.stream.synchronize()
    }

    /// Copies `dst.len()` elements from device memory into `dst` and synchronizes before returning.
    pub fn download(&self, dst: &mut [T]) -> Result<()> {
        if dst.len() > self.len {
            return Err(AppError::ShapeMismatch {
                name: "DeviceBuf::download".to_string(),
                expected: vec![self.len],
                got: vec![dst.len()],
            });
        }
        let bytes = std::mem::size_of_val(dst);
        if bytes == 0 {
            return Ok(());
        }
        self.stream.context().make_current()?;
        // SAFETY: `dst` is writable for `bytes` host bytes, `self.ptr` holds at least `bytes`
        // device bytes, and we synchronize before returning so `dst` stays valid for the transfer.
        check_cu(
            unsafe {
                cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr().cast::<c_void>(),
                    self.ptr,
                    bytes,
                    self.stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )?;
        self.stream.synchronize()
    }

    /// Queues a device-to-device copy from `src` into `self` on `self.stream`.
    pub fn copy_from_device_async(&mut self, src: &Self) -> Result<()> {
        if src.len != self.len {
            return Err(AppError::ShapeMismatch {
                name: "DeviceBuf::copy_from_device_async".to_string(),
                expected: vec![self.len],
                got: vec![src.len],
            });
        }
        let bytes = self.byte_len();
        if bytes == 0 {
            return Ok(());
        }
        self.stream.context().make_current()?;
        // SAFETY: Both `self.ptr` and `src.ptr` own `bytes` valid device bytes.
        check_cu(
            unsafe { cuMemcpyDtoDAsync_v2(self.ptr, src.ptr, bytes, self.stream.raw()) },
            "cuMemcpyDtoDAsync_v2",
        )
    }
}

impl<T: Copy + 'static> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if self.ptr != 0 && self.alloc_bytes != 0 {
            // All work on `CudaBackend` executes FIFO on this single stream, so returning
            // the block to the pool is safe with zero sync and zero `cuMemFree_v2`.
            self.stream.pool_push(self.alloc_bytes, self.ptr);
            self.ptr = 0;
            self.alloc_bytes = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Module Loader & Launch Helper
// ---------------------------------------------------------------------------

pub struct CudaModule {
    name: &'static str,
    raw: CUmodule,
    ctx: Rc<CudaContext>,
}

impl CudaModule {
    pub fn load_fatbin(ctx: Rc<CudaContext>, name: &'static str, image: &[u8]) -> Result<Self> {
        if image.is_empty() {
            return Err(AppError::Cuda(format!(
                "CUDA kernel module '{name}' is empty (built with JEPA_CUDA_CHECK_ONLY=1 or missing .cu source)"
            )));
        }
        ctx.make_current()?;
        let mut raw: CUmodule = ptr::null_mut();
        // SAFETY: Context is current, `image` is a non-empty fatbin byte slice valid for the call,
        // and `raw` is a valid writable output pointer.
        check_cu(
            unsafe { cuModuleLoadData(&mut raw, image.as_ptr().cast::<c_void>()) },
            &format!("cuModuleLoadData({name})"),
        )?;
        Ok(Self { name, raw, ctx })
    }

    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn get_function(&self, symbol: &str) -> Result<CUfunction> {
        let c_name = CString::new(symbol).map_err(|err| {
            AppError::InvalidInput(format!("kernel symbol '{symbol}' contains NUL byte: {err}"))
        })?;
        self.ctx.make_current()?;
        let mut func: CUfunction = ptr::null_mut();
        // SAFETY: `self.raw` is a live loaded module, `c_name` is NUL-terminated,
        // and `func` is a valid writable output pointer.
        check_cu(
            unsafe { cuModuleGetFunction(&mut func, self.raw, c_name.as_ptr()) },
            &format!("cuModuleGetFunction({}::{symbol})", self.name),
        )?;
        Ok(func)
    }

    /// Opts a kernel into dynamic shared memory beyond the 48 KB static default
    /// (up to device `max_optin_smem_bytes`, e.g., 99 KB on `sm_86` / 163 KB on `sm_80`).
    ///
    /// # Safety
    /// `func` must be a valid `CUfunction` handle loaded from this module in the owning context.
    pub unsafe fn set_max_dynamic_smem(&self, func: CUfunction, bytes: i32) -> Result<()> {
        if bytes < 0 {
            return Err(AppError::InvalidInput(format!(
                "dynamic shared memory bytes must be >= 0, got {bytes}"
            )));
        }
        self.ctx.make_current()?;
        // SAFETY: Caller guarantees `func` is a live handle loaded from this module.
        check_cu(
            unsafe {
                cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, bytes)
            },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Context is alive via `self.ctx`; caller ensures stream is synchronized
            // before unloading modules (guaranteed by `CudaBackend::drop` field ordering).
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.raw());
                let _ = cuModuleUnload(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// Collection of compiled multi-architecture `.fatbin` CUDA kernel modules.
pub struct CudaKernelModules {
    pub norm_rope: CudaModule,
    pub swiglu: CudaModule,
    pub flash_attn: CudaModule,
    pub cross_attn: CudaModule,
    pub losses: CudaModule,
    pub optim_ema: CudaModule,
}

/// Cached `CUfunction` handles for core Transformer kernels.
pub struct CoreKernelHandles {
    pub rmsnorm_fwd: CUfunction,
    pub rmsnorm_bwd: CUfunction,
    pub hybridnorm_fwd: CUfunction,
    pub hybridnorm_bwd: CUfunction,
    pub l2_norm_fwd: CUfunction,
    pub l2_norm_bwd: CUfunction,
    pub rope_inplace_fwd: CUfunction,
    pub rope_inplace_bwd: CUfunction,
    pub swiglu_fwd: CUfunction,
    pub swiglu_bwd: CUfunction,
    pub embedding_fwd: CUfunction,
    pub embedding_bwd: CUfunction,
    pub dropout_fwd: CUfunction,
    pub dropout_bwd: CUfunction,
    pub flash_attn_prefill_fwd: CUfunction,
    pub flash_attn_prefill_bwd: CUfunction,
    pub flash_attn_step_fwd: CUfunction,
    pub flash_attn_step_fwd_reduce: CUfunction,
    pub flash_attn_step_bwd: CUfunction,
    pub flash_attn_step_bwd_reduce: CUfunction,
    pub cross_attn_fwd: CUfunction,
    pub cross_attn_bwd: CUfunction,
}

/// Cached `CUfunction` handles for FP32 loss kernels (`losses.fatbin`).
pub struct LossKernelHandles {
    pub chunked_ce_fwd_bwd: CUfunction,
    pub cosine_sst_fwd_bwd: CUfunction,
    pub sigreg_epps_pulley_fwd_bwd: CUfunction,
    pub vicreg_prep_mask: CUfunction,
    pub vicreg_center_and_var: CUfunction,
    pub vicreg_cov_gram_tiled: CUfunction,
    pub vicreg_cov_loss_gate: CUfunction,
    pub vicreg_cov_bwd_tiled: CUfunction,
    pub vicreg_unif_norm_gather: CUfunction,
    pub vicreg_unif_dots_tiled: CUfunction,
    pub vicreg_unif_lse: CUfunction,
    pub vicreg_unif_bwd: CUfunction,
    pub adaptive_avg_pool1d_varlen_fwd: CUfunction,
    pub infonce_fwd_bwd: CUfunction,
    pub latent_anchor_fwd_bwd: CUfunction,
    pub weak_sigreg_normalize_dirs: CUfunction,
    pub weak_sigreg_project: CUfunction,
    pub weak_sigreg_center: CUfunction,
    pub weak_sigreg_cov_diff: CUfunction,
    pub weak_sigreg_bwd: CUfunction,
    pub polarreg_norm_gather: CUfunction,
    pub polarreg_pairwise_dots: CUfunction,
    pub bitonic_sort_f32_u32_step: CUfunction,
    pub polarreg_dir_mse_grad_scatter: CUfunction,
    pub polarreg_dir_l2_bwd: CUfunction,
    pub polarreg_radial_gather: CUfunction,
    pub polarreg_radial_mse_grad_scatter: CUfunction,
    pub step_emb_add_bf16: CUfunction,
    pub step_emb_grad_reduce_f32: CUfunction,
    pub inv_dyn_concat_f32: CUfunction,
    pub inv_dyn_split_grad_f32: CUfunction,
    pub silu_f32_fwd: CUfunction,
    pub silu_f32_bwd: CUfunction,
    pub rmsnorm_f32_fwd: CUfunction,
    pub rmsnorm_f32_bwd: CUfunction,
    pub linear_f32_fwd: CUfunction,
    pub linear_f32_bwd_dx: CUfunction,
    pub linear_f32_bwd_dw: CUfunction,
    pub halting_bce_fwd_bwd: CUfunction,
    pub small_ce_bias_fwd_bwd: CUfunction,
    pub metrics_add_scalar: CUfunction,
}

impl LossKernelHandles {
    pub fn load(modules: &CudaKernelModules) -> Result<Self> {
        Ok(Self {
            chunked_ce_fwd_bwd: modules.losses.get_function("chunked_ce_fwd_bwd_kernel")?,
            cosine_sst_fwd_bwd: modules.losses.get_function("cosine_sst_fwd_bwd_kernel")?,
            sigreg_epps_pulley_fwd_bwd: modules
                .losses
                .get_function("sigreg_epps_pulley_fwd_bwd_kernel")?,
            vicreg_prep_mask: modules.losses.get_function("vicreg_prep_mask_kernel")?,
            vicreg_center_and_var: modules
                .losses
                .get_function("vicreg_center_and_var_kernel")?,
            vicreg_cov_gram_tiled: modules
                .losses
                .get_function("vicreg_cov_gram_tiled_kernel")?,
            vicreg_cov_loss_gate: modules.losses.get_function("vicreg_cov_loss_gate_kernel")?,
            vicreg_cov_bwd_tiled: modules.losses.get_function("vicreg_cov_bwd_tiled_kernel")?,
            vicreg_unif_norm_gather: modules
                .losses
                .get_function("vicreg_unif_norm_gather_kernel")?,
            vicreg_unif_dots_tiled: modules
                .losses
                .get_function("vicreg_unif_dots_tiled_kernel")?,
            vicreg_unif_lse: modules.losses.get_function("vicreg_unif_lse_kernel")?,
            vicreg_unif_bwd: modules.losses.get_function("vicreg_unif_bwd_kernel")?,
            adaptive_avg_pool1d_varlen_fwd: modules
                .losses
                .get_function("adaptive_avg_pool1d_varlen_fwd_kernel")?,
            infonce_fwd_bwd: modules.losses.get_function("infonce_fwd_bwd_kernel")?,
            latent_anchor_fwd_bwd: modules
                .losses
                .get_function("latent_anchor_fwd_bwd_kernel")?,
            weak_sigreg_normalize_dirs: modules
                .losses
                .get_function("weak_sigreg_normalize_dirs_kernel")?,
            weak_sigreg_project: modules.losses.get_function("weak_sigreg_project_kernel")?,
            weak_sigreg_center: modules.losses.get_function("weak_sigreg_center_kernel")?,
            weak_sigreg_cov_diff: modules.losses.get_function("weak_sigreg_cov_diff_kernel")?,
            weak_sigreg_bwd: modules.losses.get_function("weak_sigreg_bwd_kernel")?,
            polarreg_norm_gather: modules.losses.get_function("polarreg_norm_gather_kernel")?,
            polarreg_pairwise_dots: modules
                .losses
                .get_function("polarreg_pairwise_dots_kernel")?,
            bitonic_sort_f32_u32_step: modules
                .losses
                .get_function("bitonic_sort_f32_u32_step_kernel")?,
            polarreg_dir_mse_grad_scatter: modules
                .losses
                .get_function("polarreg_dir_mse_grad_scatter_kernel")?,
            polarreg_dir_l2_bwd: modules.losses.get_function("polarreg_dir_l2_bwd_kernel")?,
            polarreg_radial_gather: modules
                .losses
                .get_function("polarreg_radial_gather_kernel")?,
            polarreg_radial_mse_grad_scatter: modules
                .losses
                .get_function("polarreg_radial_mse_grad_scatter_kernel")?,
            step_emb_add_bf16: modules.losses.get_function("step_emb_add_bf16_kernel")?,
            step_emb_grad_reduce_f32: modules
                .losses
                .get_function("step_emb_grad_reduce_f32_kernel")?,
            inv_dyn_concat_f32: modules.losses.get_function("inv_dyn_concat_f32_kernel")?,
            inv_dyn_split_grad_f32: modules
                .losses
                .get_function("inv_dyn_split_grad_f32_kernel")?,
            silu_f32_fwd: modules.losses.get_function("silu_f32_fwd_kernel")?,
            silu_f32_bwd: modules.losses.get_function("silu_f32_bwd_kernel")?,
            rmsnorm_f32_fwd: modules.losses.get_function("rmsnorm_f32_fwd_kernel")?,
            rmsnorm_f32_bwd: modules.losses.get_function("rmsnorm_f32_bwd_kernel")?,
            linear_f32_fwd: modules.losses.get_function("linear_f32_fwd_kernel")?,
            linear_f32_bwd_dx: modules.losses.get_function("linear_f32_bwd_dx_kernel")?,
            linear_f32_bwd_dw: modules.losses.get_function("linear_f32_bwd_dw_kernel")?,
            halting_bce_fwd_bwd: modules.losses.get_function("halting_bce_fwd_bwd_kernel")?,
            small_ce_bias_fwd_bwd: modules
                .losses
                .get_function("small_ce_bias_fwd_bwd_kernel")?,
            metrics_add_scalar: modules.losses.get_function("metrics_add_scalar_kernel")?,
        })
    }
}

/// Cached `CUfunction` handles for optimizer, EMA, and device glue kernels (`optim_ema.fatbin`).
pub struct OptimGlueKernelHandles {
    pub global_grad_norm_sq: CUfunction,
    pub grad_clip_scale: CUfunction,
    pub scale_f32_inplace: CUfunction,
    pub adamw_step_and_cast_bf16: CUfunction,
    pub ema_update: CUfunction,
    pub f32_to_bf16: CUfunction,
    pub bf16_to_f32: CUfunction,
    pub add_bf16: CUfunction,
    pub add_scaled_f32_to_bf16: CUfunction,
    pub add_scaled_f32: CUfunction,
    pub bshd_to_bhsd_bf16: CUfunction,
    pub bhsd_to_bshd_bf16: CUfunction,
    pub bhsd_f32_to_bshd_bf16: CUfunction,
    pub accumulate_kv_prefix_f32: CUfunction,
    pub gather_prefix_last_bf16: CUfunction,
    pub scatter_add_prefix_last_bf16: CUfunction,
    pub context_dropout_bf16: CUfunction,
    pub pack_multilayer_bf16: CUfunction,
    pub unpack_multilayer_grad: CUfunction,
    pub gather_kv_pos_f32_to_bf16: CUfunction,
    pub mask_prefix_rows_bf16: CUfunction,
    pub mask_active_rows_bf16: CUfunction,
    pub mask_active_rows_f32: CUfunction,
    pub scale_by_f32_ptr_bf16: CUfunction,
    pub dot_bf16_accum_f32: CUfunction,
    pub scatter_rollout_step_bf16: CUfunction,
    pub gather_add_rollout_step_f32_to_bf16: CUfunction,
    pub build_shifted_targets_f32: CUfunction,
    pub add_radial_grad_bf16: CUfunction,
    pub scatter_rollout_scalar_f32: CUfunction,
    pub muon_momentum_and_norm_sq: CUfunction,
    pub muon_scale_to_bf16: CUfunction,
    pub bf16_norm_sq: CUfunction,
    pub asm_muon_update_and_cast_bf16: CUfunction,
    pub af_muon_vocab_lmo_step_and_cast_bf16: CUfunction,
    pub af_muon_rms1d_update_and_cast_bf16: CUfunction,
}

impl OptimGlueKernelHandles {
    pub fn load(modules: &CudaKernelModules) -> Result<Self> {
        Ok(Self {
            global_grad_norm_sq: modules
                .optim_ema
                .get_function("global_grad_norm_sq_kernel")?,
            grad_clip_scale: modules.optim_ema.get_function("grad_clip_scale_kernel")?,
            scale_f32_inplace: modules.optim_ema.get_function("scale_f32_inplace_kernel")?,
            adamw_step_and_cast_bf16: modules
                .optim_ema
                .get_function("adamw_step_and_cast_bf16_kernel")?,
            ema_update: modules.optim_ema.get_function("ema_update_kernel")?,
            f32_to_bf16: modules.optim_ema.get_function("f32_to_bf16_kernel")?,
            bf16_to_f32: modules.optim_ema.get_function("bf16_to_f32_kernel")?,
            add_bf16: modules.optim_ema.get_function("add_bf16_kernel")?,
            add_scaled_f32_to_bf16: modules
                .optim_ema
                .get_function("add_scaled_f32_to_bf16_kernel")?,
            add_scaled_f32: modules.optim_ema.get_function("add_scaled_f32_kernel")?,
            bshd_to_bhsd_bf16: modules.optim_ema.get_function("bshd_to_bhsd_bf16_kernel")?,
            bhsd_to_bshd_bf16: modules.optim_ema.get_function("bhsd_to_bshd_bf16_kernel")?,
            bhsd_f32_to_bshd_bf16: modules
                .optim_ema
                .get_function("bhsd_f32_to_bshd_bf16_kernel")?,
            accumulate_kv_prefix_f32: modules
                .optim_ema
                .get_function("accumulate_kv_prefix_f32_kernel")?,
            gather_prefix_last_bf16: modules
                .optim_ema
                .get_function("gather_prefix_last_bf16_kernel")?,
            scatter_add_prefix_last_bf16: modules
                .optim_ema
                .get_function("scatter_add_prefix_last_bf16_kernel")?,
            context_dropout_bf16: modules
                .optim_ema
                .get_function("context_dropout_bf16_kernel")?,
            pack_multilayer_bf16: modules
                .optim_ema
                .get_function("pack_multilayer_bf16_kernel")?,
            unpack_multilayer_grad: modules
                .optim_ema
                .get_function("unpack_multilayer_grad_kernel")?,
            gather_kv_pos_f32_to_bf16: modules
                .optim_ema
                .get_function("gather_kv_pos_f32_to_bf16_kernel")?,
            mask_prefix_rows_bf16: modules
                .optim_ema
                .get_function("mask_prefix_rows_bf16_kernel")?,
            mask_active_rows_bf16: modules
                .optim_ema
                .get_function("mask_active_rows_bf16_kernel")?,
            mask_active_rows_f32: modules
                .optim_ema
                .get_function("mask_active_rows_f32_kernel")?,
            scale_by_f32_ptr_bf16: modules
                .optim_ema
                .get_function("scale_by_f32_ptr_bf16_kernel")?,
            dot_bf16_accum_f32: modules
                .optim_ema
                .get_function("dot_bf16_accum_f32_kernel")?,
            scatter_rollout_step_bf16: modules
                .optim_ema
                .get_function("scatter_rollout_step_bf16_kernel")?,
            gather_add_rollout_step_f32_to_bf16: modules
                .optim_ema
                .get_function("gather_add_rollout_step_f32_to_bf16_kernel")?,
            build_shifted_targets_f32: modules
                .optim_ema
                .get_function("build_shifted_targets_f32_kernel")?,
            add_radial_grad_bf16: modules
                .optim_ema
                .get_function("add_radial_grad_bf16_kernel")?,
            scatter_rollout_scalar_f32: modules
                .optim_ema
                .get_function("scatter_rollout_scalar_f32_kernel")?,
            muon_momentum_and_norm_sq: modules
                .optim_ema
                .get_function("muon_momentum_and_norm_sq_kernel")?,
            muon_scale_to_bf16: modules
                .optim_ema
                .get_function("muon_scale_to_bf16_kernel")?,
            bf16_norm_sq: modules.optim_ema.get_function("bf16_norm_sq_kernel")?,
            asm_muon_update_and_cast_bf16: modules
                .optim_ema
                .get_function("asm_muon_update_and_cast_bf16_kernel")?,
            af_muon_vocab_lmo_step_and_cast_bf16: modules
                .optim_ema
                .get_function("af_muon_vocab_lmo_step_and_cast_bf16_kernel")?,
            af_muon_rms1d_update_and_cast_bf16: modules
                .optim_ema
                .get_function("af_muon_rms1d_update_and_cast_bf16_kernel")?,
        })
    }
}

impl CoreKernelHandles {
    pub fn load(modules: &CudaKernelModules) -> Result<Self> {
        Ok(Self {
            rmsnorm_fwd: modules.norm_rope.get_function("rmsnorm_fwd_kernel")?,
            rmsnorm_bwd: modules.norm_rope.get_function("rmsnorm_bwd_kernel")?,
            hybridnorm_fwd: modules.norm_rope.get_function("hybridnorm_fwd_kernel")?,
            hybridnorm_bwd: modules.norm_rope.get_function("hybridnorm_bwd_kernel")?,
            l2_norm_fwd: modules.norm_rope.get_function("l2_norm_fwd_kernel")?,
            l2_norm_bwd: modules.norm_rope.get_function("l2_norm_bwd_kernel")?,
            rope_inplace_fwd: modules.norm_rope.get_function("rope_inplace_fwd_kernel")?,
            rope_inplace_bwd: modules.norm_rope.get_function("rope_inplace_bwd_kernel")?,
            swiglu_fwd: modules.swiglu.get_function("swiglu_fwd_kernel")?,
            swiglu_bwd: modules.swiglu.get_function("swiglu_bwd_kernel")?,
            embedding_fwd: modules.swiglu.get_function("embedding_fwd_kernel")?,
            embedding_bwd: modules.swiglu.get_function("embedding_bwd_kernel")?,
            dropout_fwd: modules.swiglu.get_function("dropout_fwd_kernel")?,
            dropout_bwd: modules.swiglu.get_function("dropout_bwd_kernel")?,
            flash_attn_prefill_fwd: modules
                .flash_attn
                .get_function("flash_attn_prefill_fwd_kernel")?,
            flash_attn_prefill_bwd: modules
                .flash_attn
                .get_function("flash_attn_prefill_bwd_kernel")?,
            flash_attn_step_fwd: modules
                .flash_attn
                .get_function("flash_attn_step_fwd_kernel")?,
            flash_attn_step_fwd_reduce: modules
                .flash_attn
                .get_function("flash_attn_step_fwd_reduce_kernel")?,
            flash_attn_step_bwd: modules
                .flash_attn
                .get_function("flash_attn_step_bwd_kernel")?,
            flash_attn_step_bwd_reduce: modules
                .flash_attn
                .get_function("flash_attn_step_bwd_reduce_kernel")?,
            cross_attn_fwd: modules.cross_attn.get_function("cross_attn_fwd_kernel")?,
            cross_attn_bwd: modules.cross_attn.get_function("cross_attn_bwd_kernel")?,
        })
    }
}

const DEFAULT_STATIC_SMEM_BYTES: u32 = 48 * 1024;
const NORM_SMEM_DW_MAX_DIM: usize = 4096;
const MAX_WARPS_PER_BLOCK: usize = 32;
const VICREG_UNIF_MAX_SAMPLES: usize = 512;
const FA_BLOCK_M: usize = 32;
const FA_BLOCK_THREADS: u32 = 256;
const FA_NUM_WARPS: usize = 8;
const MAX_GRID_YZ: usize = 65535;
const MAX_GRID_STRIDE_X: usize = 65535;

#[inline]
fn f64_red_smem_bytes() -> u32 {
    (MAX_WARPS_PER_BLOCK * size_of::<f64>()) as u32
}

#[inline]
fn infonce_smem_bytes(b: usize, d: usize, max_optin_smem_bytes: u32) -> Result<u32> {
    let doubles = MAX_WARPS_PER_BLOCK
        .checked_add(
            d.checked_mul(3)
                .ok_or_else(|| AppError::InvalidInput("infonce smem dim overflow".to_string()))?,
        )
        .and_then(|v| v.checked_add(b))
        .ok_or_else(|| AppError::InvalidInput("infonce smem overflow".to_string()))?;
    let bytes = doubles
        .checked_mul(size_of::<f64>())
        .ok_or_else(|| AppError::InvalidInput("infonce smem byte overflow".to_string()))?;
    if bytes > max_optin_smem_bytes as usize {
        return Err(AppError::InvalidInput(format!(
            "infonce requires {bytes} bytes of dynamic smem (> device opt-in cap {max_optin_smem_bytes})"
        )));
    }
    Ok(bytes as u32)
}

#[inline]
fn metric_slot_i32(slot: Option<MetricSlot>) -> i32 {
    match slot {
        Some(s) => s as i32,
        None => -1,
    }
}

#[inline]
fn param_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}

#[inline]
fn checked_i32(name: &str, val: usize) -> Result<i32> {
    i32::try_from(val).map_err(|_| AppError::InvalidInput(format!("{name}={val} exceeds i32::MAX")))
}

#[inline]
fn checked_grid_yz(name: &str, val: usize) -> Result<u32> {
    if val == 0 || val > MAX_GRID_YZ {
        return Err(AppError::InvalidInput(format!(
            "{name}={val} out of CUDA grid y/z range [1, {MAX_GRID_YZ}]"
        )));
    }
    Ok(val as u32)
}

#[inline]
fn norm_block_x(dim: usize) -> u32 {
    if dim <= 64 {
        64
    } else if dim <= 128 {
        128
    } else {
        256
    }
}

#[inline]
fn norm_bwd_grid_x(rows: usize, sm_count: i32) -> u32 {
    let cap = (sm_count.max(1) as usize).saturating_mul(2).max(128);
    rows.min(cap) as u32
}

#[inline]
fn norm_bwd_smem_bytes(dim: usize) -> Result<u32> {
    let floats = if dim <= NORM_SMEM_DW_MAX_DIM {
        MAX_WARPS_PER_BLOCK.checked_add(dim)
    } else {
        Some(MAX_WARPS_PER_BLOCK)
    }
    .ok_or_else(|| AppError::InvalidInput("norm backward smem overflow".to_string()))?;
    let bytes = floats
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| AppError::InvalidInput("norm backward smem byte overflow".to_string()))?;
    u32::try_from(bytes)
        .map_err(|_| AppError::InvalidInput(format!("norm backward smem bytes {bytes} exceed u32")))
}

#[inline]
fn attn_fwd_smem_bytes(hd: usize) -> u32 {
    if hd <= 64 {
        (2 * 32 * 64 * size_of::<f32>()) as u32
    } else if hd <= 128 {
        (2 * 32 * 128 * size_of::<f32>()) as u32
    } else {
        0
    }
}

#[inline]
fn attn_bwd_smem_bytes(hd: usize) -> u32 {
    if hd <= 128 {
        // hd <= 64 uses 4 * 32 * 64 floats; 65..=128 uses 4 * 16 * 128 floats (both 8192).
        (4 * 32 * 64 * size_of::<f32>()) as u32
    } else {
        0
    }
}

#[inline]
fn attn_step_smem_bytes(hd: usize, max_optin_smem_bytes: u32) -> Result<u32> {
    let floats = hd
        .checked_mul(FA_NUM_WARPS)
        .and_then(|v| v.checked_add(MAX_WARPS_PER_BLOCK))
        .ok_or_else(|| AppError::InvalidInput("step attention smem overflow".to_string()))?;
    let bytes = floats
        .checked_mul(size_of::<f32>())
        .ok_or_else(|| AppError::InvalidInput("step attention smem byte overflow".to_string()))?;
    if bytes > max_optin_smem_bytes as usize {
        return Err(AppError::InvalidInput(format!(
            "step attention requires {bytes} bytes of dynamic smem (> device opt-in cap {max_optin_smem_bytes})"
        )));
    }
    Ok(bytes as u32)
}

#[inline]
fn validate_eps(name: &str, eps: f32) -> Result<()> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err(AppError::InvalidInput(format!(
            "{name}: eps must be finite and > 0, got {eps}"
        )));
    }
    Ok(())
}

#[inline]
fn validate_scale(name: &str, scale: f32) -> Result<()> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(AppError::InvalidInput(format!(
            "{name}: scale must be finite and > 0, got {scale}"
        )));
    }
    Ok(())
}

#[inline]
fn grid_1d_stride(items: usize, block_x: u32) -> u32 {
    let blocks = items.div_ceil(block_x as usize);
    blocks.clamp(1, MAX_GRID_STRIDE_X) as u32
}

#[inline]
fn ensure_dynamic_smem(module: &CudaModule, func: CUfunction, smem_bytes: u32) -> Result<()> {
    if smem_bytes > DEFAULT_STATIC_SMEM_BYTES {
        let bytes_i32 = i32::try_from(smem_bytes).map_err(|_| {
            AppError::Cuda(format!(
                "dynamic shared memory size {smem_bytes} exceeds i32::MAX"
            ))
        })?;
        // SAFETY: `func` was loaded from `module` in the active context.
        unsafe { module.set_max_dynamic_smem(func, bytes_i32)? };
    }
    Ok(())
}

impl CudaKernelModules {
    pub fn load_all(ctx: Rc<CudaContext>) -> Result<Self> {
        let (norm_rope_img, swiglu_img, flash_attn_img, cross_attn_img, losses_img, optim_ema_img) =
            if ctx.is_fp16() {
                if NORM_ROPE_FP16_FATBIN.is_empty() {
                    let (maj, min) = ctx.compute_capability();
                    return Err(AppError::Cuda(format!(
                        "GPU sm_{maj}{min} requires FP16 Turing fatbins, but this binary was compiled without sm_75 (rebuild with JEPA_CUDA_ARCHS=75 or unset JEPA_CUDA_ARCHS)"
                    )));
                }
                (
                    NORM_ROPE_FP16_FATBIN,
                    SWIGLU_FP16_FATBIN,
                    FLASH_ATTN_FP16_FATBIN,
                    CROSS_ATTN_FP16_FATBIN,
                    LOSSES_FP16_FATBIN,
                    OPTIM_EMA_FP16_FATBIN,
                )
            } else {
                if NORM_ROPE_FATBIN.is_empty() {
                    let (maj, min) = ctx.compute_capability();
                    return Err(AppError::Cuda(format!(
                        "GPU sm_{maj}{min} requires BF16 Ampere+ fatbins, but this binary was compiled without sm_80+ (rebuild with JEPA_CUDA_ARCHS=80,86,89,90 or unset JEPA_CUDA_ARCHS)"
                    )));
                }
                (
                    NORM_ROPE_FATBIN,
                    SWIGLU_FATBIN,
                    FLASH_ATTN_FATBIN,
                    CROSS_ATTN_FATBIN,
                    LOSSES_FATBIN,
                    OPTIM_EMA_FATBIN,
                )
            };
        Ok(Self {
            norm_rope: CudaModule::load_fatbin(Rc::clone(&ctx), "norm_rope", norm_rope_img)?,
            swiglu: CudaModule::load_fatbin(Rc::clone(&ctx), "swiglu", swiglu_img)?,
            flash_attn: CudaModule::load_fatbin(Rc::clone(&ctx), "flash_attn", flash_attn_img)?,
            cross_attn: CudaModule::load_fatbin(Rc::clone(&ctx), "cross_attn", cross_attn_img)?,
            losses: CudaModule::load_fatbin(Rc::clone(&ctx), "losses", losses_img)?,
            optim_ema: CudaModule::load_fatbin(ctx, "optim_ema", optim_ema_img)?,
        })
    }
}

/// Launches a loaded CUDA kernel on `stream`.
///
/// # Safety
/// `func` must belong to the current context, `grid` and `block` must satisfy device
/// limits, and `params` must point to live values matching the kernel's exact parameter
/// ABI (types, order, alignment, and valid device pointers).
pub unsafe fn launch_kernel(
    stream: &CudaStream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    params: &mut [*mut c_void],
) -> Result<()> {
    stream.context().make_current()?;
    // SAFETY: Caller guarantees kernel handle, launch dims, and parameter ABI match.
    check_cu(
        unsafe {
            cuLaunchKernel(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem_bytes,
                stream.raw(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "cuLaunchKernel",
    )
}

// ---------------------------------------------------------------------------
// cuBLASLt BF16 -> FP32 accumulate engine with heuristic plan cache
// ---------------------------------------------------------------------------

struct CublasLtPlan {
    desc: CublasLtMatmulDesc,
    a_layout: CublasLtMatrixLayout,
    b_layout: CublasLtMatrixLayout,
    c_layout: CublasLtMatrixLayout,
    d_layout: CublasLtMatrixLayout,
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
}

impl Drop for CublasLtPlan {
    fn drop(&mut self) {
        // SAFETY: Each descriptor handle was created by `cuBLASLt` and is destroyed once.
        unsafe {
            if !self.d_layout.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.d_layout);
            }
            if !self.c_layout.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.c_layout);
            }
            if !self.b_layout.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.b_layout);
            }
            if !self.a_layout.is_null() {
                let _ = cublasLtMatrixLayoutDestroy(self.a_layout);
            }
            if !self.desc.is_null() {
                let _ = cublasLtMatmulDescDestroy(self.desc);
            }
        }
    }
}

/// Owns a `cublasLtHandle_t` and caches heuristic matmul plans keyed by
/// `(m, n, k, trans_a, trans_b)`.
///
/// Row-major `D[m, n] = alpha * op(A) * op(B) + beta * D` is mapped via the
/// exact column-major transpose identity `D^T[n, m] = op(B)^T * op(A)^T` so all
/// layouts use default `CUBLASLT_ORDER_COL`, maximizing Tensor Core heuristic coverage.
pub struct CublasLtEngine {
    handle: CublasLtHandle,
    cache: HashMap<GemmPlanKey, CublasLtPlan>,
    ctx: Rc<CudaContext>,
}

impl CublasLtEngine {
    pub fn new(ctx: Rc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let mut handle: CublasLtHandle = ptr::null_mut();
        // SAFETY: Context is current and `handle` is a valid writable output pointer.
        check_cublas(unsafe { cublasLtCreate(&mut handle) }, "cublasLtCreate")?;
        if handle.is_null() {
            return Err(AppError::Cuda(
                "cublasLtCreate returned null handle".to_string(),
            ));
        }
        Ok(Self {
            handle,
            cache: HashMap::new(),
            ctx,
        })
    }

    pub fn cached_plan_count(&self) -> usize {
        self.cache.len()
    }

    /// Executes row-major BF16 GEMM with FP32 Tensor Core accumulation:
    /// `D[m, n] = alpha * op(A) * op(B) + beta * D` where `A, B, D` are BF16 device buffers.
    ///
    /// # Safety
    /// `a_ptr`, `b_ptr`, and `d_ptr` must be valid device pointers to BF16 buffers in the
    /// owning context sized for the logical `(m, n, k, trans_a, trans_b)` dimensions (and
    /// 16-byte aligned for optimal Tensor Core dispatch). `workspace` must remain valid on
    /// `stream` until completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn matmul_bf16(
        &mut self,
        stream: &CudaStream,
        workspace: &mut DeviceBuf<u8>,
        a_ptr: CUdeviceptr,
        b_ptr: CUdeviceptr,
        d_ptr: CUdeviceptr,
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        let key = GemmPlanKey::new(m, n, k, trans_a, trans_b);
        let max_ws = workspace.byte_len();

        let plan = if let Some(existing) = self.cache.get(&key) {
            existing
        } else {
            let built = build_bf16_plan(self.handle, key, max_ws, self.ctx.half_precision())?;
            self.cache.entry(key).or_insert(built)
        };

        if plan.workspace_size > max_ws {
            return Err(AppError::Cuda(format!(
                "cuBLASLt plan for {key:?} requires {} workspace bytes, buffer has {max_ws}",
                plan.workspace_size
            )));
        }

        let ws_ptr = if plan.workspace_size == 0 {
            ptr::null_mut()
        } else {
            workspace.ptr() as usize as *mut c_void
        };

        // Note: under the column-major transpose identity, cuBLASLt operand A receives
        // our `b_ptr` and operand B receives our `a_ptr`.
        // SAFETY: Caller guarantees device pointers match shapes/dtypes in `key`; descriptors,
        // handle, workspace, and stream are live in the current context.
        check_cublas(
            unsafe {
                cublasLtMatmul(
                    self.handle,
                    plan.desc,
                    (&alpha as *const f32).cast::<c_void>(),
                    b_ptr as usize as *const c_void,
                    plan.a_layout,
                    a_ptr as usize as *const c_void,
                    plan.b_layout,
                    (&beta as *const f32).cast::<c_void>(),
                    d_ptr as usize as *const c_void,
                    plan.c_layout,
                    d_ptr as usize as *mut c_void,
                    plan.d_layout,
                    &plan.algo,
                    ws_ptr,
                    plan.workspace_size,
                    stream.raw(),
                )
            },
            "cublasLtMatmul(BF16->F32)",
        )
    }
}

impl Drop for CublasLtEngine {
    fn drop(&mut self) {
        // Destroy cached descriptors before destroying the cuBLASLt handle.
        self.cache.clear();
        if !self.handle.is_null() {
            // SAFETY: Context is alive via `self.ctx`; cached descriptors are already cleared.
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.raw());
                let _ = cublasLtDestroy(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

struct PrefGuard(CublasLtMatmulPreference);

impl Drop for PrefGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: Preference handle was created by `cublasLtMatmulPreferenceCreate`.
            unsafe {
                let _ = cublasLtMatmulPreferenceDestroy(self.0);
            }
        }
    }
}

fn build_bf16_plan(
    handle: CublasLtHandle,
    key: GemmPlanKey,
    max_workspace_bytes: usize,
    half_precision: HalfPrecision,
) -> Result<CublasLtPlan> {
    let mapping = map_row_major_gemm_to_col_major(key.m, key.n, key.k, key.trans_a, key.trans_b);
    let half_dtype = match half_precision {
        HalfPrecision::Bf16 => CUDA_R_16BF,
        HalfPrecision::Fp16 => CUDA_R_16F,
    };

    let mut desc: CublasLtMatmulDesc = ptr::null_mut();
    // SAFETY: `desc` is a valid writable output pointer; BF16/FP16 inputs accumulate in FP32.
    check_cublas(
        unsafe { cublasLtMatmulDescCreate(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) },
        "cublasLtMatmulDescCreate",
    )?;
    let mut plan = CublasLtPlan {
        desc,
        a_layout: ptr::null_mut(),
        b_layout: ptr::null_mut(),
        c_layout: ptr::null_mut(),
        d_layout: ptr::null_mut(),
        algo: CublasLtMatmulAlgo::default(),
        workspace_size: 0,
    };

    let op_a_cu: i32 = if mapping.op_first_transpose {
        CUBLAS_OP_T
    } else {
        CUBLAS_OP_N
    };
    let op_b_cu: i32 = if mapping.op_second_transpose {
        CUBLAS_OP_T
    } else {
        CUBLAS_OP_N
    };
    // SAFETY: `plan.desc` is live and `op_*_cu` are `i32` (`cublasOperation_t`) values.
    unsafe {
        check_cublas(
            cublasLtMatmulDescSetAttribute(
                plan.desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&op_a_cu as *const i32).cast::<c_void>(),
                size_of::<i32>(),
            ),
            "cublasLtMatmulDescSetAttribute(TRANSA)",
        )?;
        check_cublas(
            cublasLtMatmulDescSetAttribute(
                plan.desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                (&op_b_cu as *const i32).cast::<c_void>(),
                size_of::<i32>(),
            ),
            "cublasLtMatmulDescSetAttribute(TRANSB)",
        )?;
    }

    // SAFETY: Output layout pointers are valid writable stack locations.
    unsafe {
        check_cublas(
            cublasLtMatrixLayoutCreate(
                &mut plan.a_layout,
                half_dtype,
                mapping.first_rows as u64,
                mapping.first_cols as u64,
                mapping.first_ld as i64,
            ),
            "cublasLtMatrixLayoutCreate(first/B^T)",
        )?;
        check_cublas(
            cublasLtMatrixLayoutCreate(
                &mut plan.b_layout,
                half_dtype,
                mapping.second_rows as u64,
                mapping.second_cols as u64,
                mapping.second_ld as i64,
            ),
            "cublasLtMatrixLayoutCreate(second/A^T)",
        )?;
        check_cublas(
            cublasLtMatrixLayoutCreate(
                &mut plan.c_layout,
                half_dtype,
                mapping.out_rows as u64,
                mapping.out_cols as u64,
                mapping.out_ld as i64,
            ),
            "cublasLtMatrixLayoutCreate(C)",
        )?;
        check_cublas(
            cublasLtMatrixLayoutCreate(
                &mut plan.d_layout,
                half_dtype,
                mapping.out_rows as u64,
                mapping.out_cols as u64,
                mapping.out_ld as i64,
            ),
            "cublasLtMatrixLayoutCreate(D)",
        )?;
    }

    let mut pref_raw: CublasLtMatmulPreference = ptr::null_mut();
    // SAFETY: `pref_raw` is a valid writable output pointer.
    check_cublas(
        unsafe { cublasLtMatmulPreferenceCreate(&mut pref_raw) },
        "cublasLtMatmulPreferenceCreate",
    )?;
    let pref = PrefGuard(pref_raw);

    let ws_u64 = max_workspace_bytes as u64;
    // SAFETY: `pref.0` is live and `ws_u64` matches `CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (`uint64_t`).
    check_cublas(
        unsafe {
            cublasLtMatmulPreferenceSetAttribute(
                pref.0,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                (&ws_u64 as *const u64).cast::<c_void>(),
                size_of::<u64>(),
            )
        },
        "cublasLtMatmulPreferenceSetAttribute(MAX_WORKSPACE_BYTES)",
    )?;

    let mut results = [CublasLtMatmulHeuristicResult::default(); 8];
    let mut returned: i32 = 0;
    // SAFETY: All descriptors and `pref.0` are live; `results` has space for 8 elements.
    check_cublas(
        unsafe {
            cublasLtMatmulAlgoGetHeuristic(
                handle,
                plan.desc,
                plan.a_layout,
                plan.b_layout,
                plan.c_layout,
                plan.d_layout,
                pref.0,
                results.len() as i32,
                results.as_mut_ptr(),
                &mut returned,
            )
        },
        "cublasLtMatmulAlgoGetHeuristic",
    )?;

    let valid_count = (returned.max(0) as usize).min(results.len());
    let chosen = results[..valid_count]
        .iter()
        .find(|r| r.state == CUBLAS_STATUS_SUCCESS && r.workspace_size <= max_workspace_bytes)
        .ok_or_else(|| {
            AppError::Cuda(format!(
                "cuBLASLt found no valid BF16->F32 algorithm for {key:?} (returned={returned}, max_workspace={max_workspace_bytes})"
            ))
        })?;

    plan.algo = chosen.algo;
    plan.workspace_size = chosen.workspace_size;
    Ok(plan)
}

// ---------------------------------------------------------------------------
// Static KV-Cache Arena, Activation Arena, and Device Metrics Buffer
// ---------------------------------------------------------------------------

/// Pre-allocated static KV cache and BPTT gradient cache shaped
/// `[n_layers, B_max, n_heads, ctx_len + M, head_dim]`.
///
/// Forward K/V are stored as BF16 (`u16` raw bits); backward accumulators `dK`/`dV`
/// are stored as FP32 to prevent rounding drift across 16–32 rollout steps.
pub struct StaticKvArena {
    pub layout: StaticKvArenaLayout,
    pub k_cache: DeviceBuf<u16>,
    pub v_cache: DeviceBuf<u16>,
    pub dk_cache: DeviceBuf<f32>,
    pub dv_cache: DeviceBuf<f32>,
}

impl StaticKvArena {
    pub fn alloc(
        stream: &Rc<CudaStream>,
        model: &ModelConfig,
        max_batch_size: usize,
    ) -> Result<Self> {
        let layout = StaticKvArenaLayout::new(model, max_batch_size)?;
        let n = layout.elems_per_tensor;
        let k_cache = DeviceBuf::alloc_zeroed(Rc::clone(stream), n)?;
        let v_cache = DeviceBuf::alloc_zeroed(Rc::clone(stream), n)?;
        let dk_cache = DeviceBuf::alloc_zeroed(Rc::clone(stream), n)?;
        let dv_cache = DeviceBuf::alloc_zeroed(Rc::clone(stream), n)?;
        Ok(Self {
            layout,
            k_cache,
            v_cache,
            dk_cache,
            dv_cache,
        })
    }

    pub fn zero_grads_async(&self) -> Result<()> {
        self.dk_cache.zero_async()?;
        self.dv_cache.zero_async()
    }
}

/// Pre-allocated activation slabs for prefill/parallel pass and uncheckpointed `q_len=1` rollout.
///
/// GPU slab allocations are deferred until wired into kernel launches so VRAM is not held unused.
pub struct ActivationArena {
    pub layout: ActivationArenaLayout,
    pub prefill_slab: Option<DeviceBuf<u8>>,
    pub rollout_slab: Option<DeviceBuf<u8>>,
    pub scratch_slab: Option<DeviceBuf<u8>>,
}

impl ActivationArena {
    pub fn deferred(
        model: &ModelConfig,
        max_batch_size: usize,
        prefill_checkpoint: bool,
    ) -> Result<Self> {
        let layout = ActivationArenaLayout::new(model, max_batch_size, prefill_checkpoint)?;
        Ok(Self {
            layout,
            prefill_slab: None,
            rollout_slab: None,
            scratch_slab: None,
        })
    }

    pub fn alloc(
        stream: &Rc<CudaStream>,
        model: &ModelConfig,
        max_batch_size: usize,
        prefill_checkpoint: bool,
    ) -> Result<Self> {
        let layout = ActivationArenaLayout::new(model, max_batch_size, prefill_checkpoint)?;
        let prefill_slab = DeviceBuf::alloc(Rc::clone(stream), layout.prefill_bytes)?;
        let rollout_slab = DeviceBuf::alloc(Rc::clone(stream), layout.rollout_bytes)?;
        let scratch_slab = DeviceBuf::alloc(Rc::clone(stream), layout.scratch_bytes)?;
        Ok(Self {
            layout,
            prefill_slab: Some(prefill_slab),
            rollout_slab: Some(rollout_slab),
            scratch_slab: Some(scratch_slab),
        })
    }
}

/// Fixed device-side FP32 scalar metric slots (zero inner-loop D2H sync).
#[repr(usize)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricSlot {
    TotalLoss = 0,
    PrefixLoss = 1,
    RolloutLoss = 2,
    RegLoss = 3,
    AlignLoss = 4,
    InfoNceLoss = 5,
    CeLoss = 6,
    AnchorLoss = 7,
    GradNormSq = 8,
    ValidTokens = 9,
    StepCount = 10,
    StepJepaLoss = 11,
    InvLoss = 12,
    HaltLoss = 13,
    StepQaCount = 14,
}

pub const NUM_METRIC_SLOTS: usize = 15;

/// Device-resident FP32 scalar accumulator buffer flushed only on `--log-every` or checkpoint.
pub struct MetricsDevBuf {
    buf: DeviceBuf<f32>,
}

impl MetricsDevBuf {
    pub fn alloc(stream: Rc<CudaStream>, slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err(AppError::InvalidInput(
                "MetricsDevBuf slot count must be > 0".to_string(),
            ));
        }
        Ok(Self {
            buf: DeviceBuf::alloc_zeroed(stream, slots)?,
        })
    }

    pub fn zero_async(&self) -> Result<()> {
        self.buf.zero_async()
    }

    pub fn device_ptr(&self) -> CUdeviceptr {
        self.buf.ptr()
    }

    pub fn slots(&self) -> usize {
        self.buf.len()
    }

    /// Explicit D2H readback — call ONLY at log or checkpoint intervals.
    pub fn read_host(&self) -> Result<Vec<f32>> {
        let mut out = vec![0.0f32; self.buf.len()];
        self.buf.download(&mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// CudaBackend (declaration order guarantees safe Drop teardown)
// ---------------------------------------------------------------------------

/// Top-level CUDA `sm_80` training runtime owning context, non-blocking stream,
/// `cuBLASLt` plan cache, kernel modules, workspace, static arenas, and metrics buffer.
///
/// Field declaration order matches reverse teardown order after `Drop` calls
/// `stream.synchronize()`: arenas & metrics -> workspace -> modules -> cuBLASLt -> stream -> ctx.
pub struct CudaBackend {
    pub kv_arena: StaticKvArena,
    pub act_arena: ActivationArena,
    pub metrics: MetricsDevBuf,
    pub workspace: DeviceBuf<u8>,
    #[cfg(feature = "weave-profile")]
    pub weave_buf: Option<DeviceBuf<u8>>,
    #[cfg(feature = "weave-profile")]
    pub weave_max_slices: u32,
    #[cfg(feature = "weave-profile")]
    pub weave_slice_cap: u32,
    #[cfg(feature = "weave-profile")]
    pub weave_active: bool,
    pub core_kernels: CoreKernelHandles,
    pub loss_kernels: LossKernelHandles,
    pub optim_kernels: OptimGlueKernelHandles,
    pub modules: CudaKernelModules,
    pub cublas_lt: CublasLtEngine,
    pub checkpoint_decision: CheckpointDecision,
    pub vram_estimate: VramEstimate,
    pub stream: Rc<CudaStream>,
    pub ctx: Rc<CudaContext>,
}

impl CudaBackend {
    pub fn new(
        device_ordinal: i32,
        model: &ModelConfig,
        max_batch_size: usize,
        grad_ckpt_mode: GradCheckpointMode,
    ) -> Result<Self> {
        model.validate()?;
        let ctx = CudaContext::new(device_ordinal)?;
        let stream = CudaStream::new_non_blocking(Rc::clone(&ctx))?;
        let (free_bytes, total_bytes) = ctx.mem_info()?;

        let (maj, min) = ctx.compute_capability();
        let total_mb = total_bytes / (1024 * 1024);
        println!(
            "device=cuda:{device_ordinal} sm_{maj}{min} ({}) SMs={} max_smem={}B vram={total_mb}MiB",
            ctx.half_precision().name(),
            ctx.sm_count(),
            ctx.max_optin_smem_bytes(),
        );

        let (checkpoint_decision, vram_estimate) = estimate_prefill_checkpointing(
            grad_ckpt_mode,
            free_bytes,
            total_bytes,
            model,
            max_batch_size,
        )?;

        let cublas_lt = CublasLtEngine::new(Rc::clone(&ctx))?;
        let modules = CudaKernelModules::load_all(Rc::clone(&ctx))?;
        let core_kernels = CoreKernelHandles::load(&modules)?;
        let loss_kernels = LossKernelHandles::load(&modules)?;
        let optim_kernels = OptimGlueKernelHandles::load(&modules)?;
        let workspace = DeviceBuf::alloc(Rc::clone(&stream), DEFAULT_CUBLASLT_WORKSPACE_BYTES)?;
        let kv_arena = StaticKvArena::alloc(&stream, model, max_batch_size)?;
        let act_arena = ActivationArena::deferred(
            model,
            max_batch_size,
            checkpoint_decision.prefill_checkpoint,
        )?;
        let metrics = MetricsDevBuf::alloc(Rc::clone(&stream), NUM_METRIC_SLOTS)?;

        Ok(Self {
            kv_arena,
            act_arena,
            metrics,
            workspace,
            #[cfg(feature = "weave-profile")]
            weave_buf: None,
            #[cfg(feature = "weave-profile")]
            weave_max_slices: 0,
            #[cfg(feature = "weave-profile")]
            weave_slice_cap: 0,
            #[cfg(feature = "weave-profile")]
            weave_active: false,
            core_kernels,
            loss_kernels,
            optim_kernels,
            modules,
            cublas_lt,
            checkpoint_decision,
            vram_estimate,
            stream,
            ctx,
        })
    }

    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }

    pub fn half_precision(&self) -> HalfPrecision {
        self.ctx.half_precision()
    }

    pub fn is_fp16(&self) -> bool {
        self.ctx.is_fp16()
    }

    #[cfg(feature = "weave-profile")]
    pub fn enable_weave_profile(&mut self, max_slices: u32, slice_cap: u32) -> Result<()> {
        let bytes = (max_slices as usize)
            .checked_mul(slice_cap as usize)
            .and_then(|slots| slots.checked_mul(16))
            .ok_or_else(|| {
                AppError::InvalidInput("weave-profile buffer size overflow".to_string())
            })?;
        self.weave_buf = Some(DeviceBuf::alloc_zeroed(Rc::clone(&self.stream), bytes)?);
        self.weave_max_slices = max_slices;
        self.weave_slice_cap = slice_cap;
        self.weave_active = false;
        Ok(())
    }

    #[cfg(feature = "weave-profile")]
    pub fn set_weave_active(&mut self, active: bool) -> Result<()> {
        if active && let Some(ref mut buf) = self.weave_buf {
            buf.zero_async()?;
        }
        self.weave_active = active && self.weave_buf.is_some();
        Ok(())
    }

    #[cfg(feature = "weave-profile")]
    pub fn download_weave_raw(&self) -> Result<(Vec<u8>, u32, u32)> {
        let Some(ref buf) = self.weave_buf else {
            return Ok((Vec::new(), 0, 0));
        };
        let mut raw = vec![0u8; buf.len()];
        buf.download(&mut raw)?;
        Ok((raw, self.weave_max_slices, self.weave_slice_cap))
    }

    #[cfg(feature = "weave-profile")]
    fn weave_kernel_args(&self) -> (CUdeviceptr, u32, u32) {
        if self.weave_active
            && let Some(ref buf) = self.weave_buf
        {
            (buf.ptr(), self.weave_max_slices, self.weave_slice_cap)
        } else {
            (0, 0, 0)
        }
    }

    // -----------------------------------------------------------------------
    // Core Transformer kernel launch wrappers (`norm_rope`, `swiglu`, `flash_attn`,
    // `cross_attn`). All pointers must live in `self.ctx`.
    // -----------------------------------------------------------------------

    /// Launches `rmsnorm_fwd_kernel` (BF16 `x`/`out`, FP32 `w`/`inv_rms`).
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized `[rows, dim]` (`x`, `out`),
    /// `[dim]` (`w`), and `[rows]` (`inv_rms`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_fwd(
        &self,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        mut out: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "rmsnorm_fwd: dim must be > 0".to_string(),
            ));
        }
        validate_eps("rmsnorm_fwd", eps)?;
        let mut rows_i = checked_i32("rmsnorm_fwd.rows", rows)?;
        let mut dim_i = checked_i32("rmsnorm_fwd.dim", dim)?;
        let grid_x = rows.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let smem_bytes = (MAX_WARPS_PER_BLOCK * size_of::<f32>()) as u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut out),
            param_ptr(&mut inv_rms),
        ];
        // SAFETY: Parameter order/types match `rmsnorm_fwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.rmsnorm_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `rmsnorm_bwd_kernel` with optional fused residual add (`d_res` may be
    /// `None` or alias `d_x`). Overwrites `d_x` (`=`) and accumulates FP32 `d_w` (`+=`).
    ///
    /// # Safety
    /// Device pointers must reference valid allocations sized `[rows, dim]` (`d_out`, `x`,
    /// `d_x`, optional `d_res`), `[dim]` (`w`, `d_w`), and `[rows]` (`inv_rms`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
        d_res: Option<CUdeviceptr>,
        rows: usize,
        dim: usize,
        mut d_x: CUdeviceptr,
        mut d_w: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "rmsnorm_bwd: dim must be > 0".to_string(),
            ));
        }
        let mut rows_i = checked_i32("rmsnorm_bwd.rows", rows)?;
        let mut dim_i = checked_i32("rmsnorm_bwd.dim", dim)?;
        let mut d_res_ptr: CUdeviceptr = d_res.unwrap_or(0);
        let grid_x = norm_bwd_grid_x(rows, self.ctx.sm_count());
        let block_x = norm_block_x(dim);
        let smem_bytes = norm_bwd_smem_bytes(dim)?;
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut inv_rms),
            param_ptr(&mut d_res_ptr),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut d_x),
            param_ptr(&mut d_w),
        ];
        // SAFETY: Parameter order/types match `rmsnorm_bwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.rmsnorm_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `hybridnorm_fwd_kernel` (BF16 `x`/`out`, FP32 `w`/`rms_out`/`inv_rms`/`l2_norm`).
    ///
    /// # Safety
    /// Device pointers must match `[rows, dim]` (`x`, `out`, `rms_out`), `[dim]` (`w`),
    /// and `[rows]` (`inv_rms`, `l2_norm`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_hybridnorm_fwd(
        &self,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        mut out: CUdeviceptr,
        mut rms_out: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
        mut l2_norm: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "hybridnorm_fwd: dim must be > 0".to_string(),
            ));
        }
        validate_eps("hybridnorm_fwd", eps)?;
        let mut rows_i = checked_i32("hybridnorm_fwd.rows", rows)?;
        let mut dim_i = checked_i32("hybridnorm_fwd.dim", dim)?;
        let grid_x = rows.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let smem_bytes = (MAX_WARPS_PER_BLOCK * size_of::<f32>()) as u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut out),
            param_ptr(&mut rms_out),
            param_ptr(&mut inv_rms),
            param_ptr(&mut l2_norm),
        ];
        // SAFETY: Parameter order/types match `hybridnorm_fwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.hybridnorm_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `hybridnorm_bwd_kernel` (overwrites BF16 `d_x`, accumulates FP32 `d_w`).
    ///
    /// # Safety
    /// Device pointers must match `[rows, dim]` (`d_out`, `x`, `rms_out`, `d_x`),
    /// `[dim]` (`w`, `d_w`), and `[rows]` (`inv_rms`, `l2_norm`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_hybridnorm_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        mut rms_out: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
        mut l2_norm: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        mut d_x: CUdeviceptr,
        mut d_w: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "hybridnorm_bwd: dim must be > 0".to_string(),
            ));
        }
        validate_eps("hybridnorm_bwd", eps)?;
        let mut rows_i = checked_i32("hybridnorm_bwd.rows", rows)?;
        let mut dim_i = checked_i32("hybridnorm_bwd.dim", dim)?;
        let grid_x = norm_bwd_grid_x(rows, self.ctx.sm_count());
        let block_x = norm_block_x(dim);
        let smem_bytes = norm_bwd_smem_bytes(dim)?;
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut rms_out),
            param_ptr(&mut inv_rms),
            param_ptr(&mut l2_norm),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut d_x),
            param_ptr(&mut d_w),
        ];
        // SAFETY: Parameter order/types match `hybridnorm_bwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.hybridnorm_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `l2_norm_fwd_kernel` (`out = x / (||x||_2 + eps)`).
    ///
    /// # Safety
    /// Device pointers must match `[rows, dim]` (`x`, `out`) and `[rows]` (`norm`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_l2_norm_fwd(
        &self,
        mut x: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        mut out: CUdeviceptr,
        mut norm: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "l2_norm_fwd: dim must be > 0".to_string(),
            ));
        }
        validate_eps("l2_norm_fwd", eps)?;
        let mut rows_i = checked_i32("l2_norm_fwd.rows", rows)?;
        let mut dim_i = checked_i32("l2_norm_fwd.dim", dim)?;
        let grid_x = rows.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let smem_bytes = (MAX_WARPS_PER_BLOCK * size_of::<f32>()) as u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut out),
            param_ptr(&mut norm),
        ];
        // SAFETY: Parameter order/types match `l2_norm_fwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.l2_norm_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `l2_norm_bwd_kernel` (exact `d_out / eps` limit when `norm == 0`).
    ///
    /// # Safety
    /// Device pointers must match `[rows, dim]` (`d_out`, `x`, `d_x`) and `[rows]` (`norm`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_l2_norm_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut x: CUdeviceptr,
        mut norm: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut eps: f32,
        mut d_x: CUdeviceptr,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if dim == 0 {
            return Err(AppError::InvalidInput(
                "l2_norm_bwd: dim must be > 0".to_string(),
            ));
        }
        validate_eps("l2_norm_bwd", eps)?;
        let mut rows_i = checked_i32("l2_norm_bwd.rows", rows)?;
        let mut dim_i = checked_i32("l2_norm_bwd.dim", dim)?;
        let grid_x = rows.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let smem_bytes = (MAX_WARPS_PER_BLOCK * size_of::<f32>()) as u32;
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut x),
            param_ptr(&mut norm),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut d_x),
        ];
        // SAFETY: Parameter order/types match `l2_norm_bwd_kernel`; caller validates buffers.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.l2_norm_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `rope_inplace_fwd_kernel` or `rope_inplace_bwd_kernel` on BHSD `[B, H, T, hd]`.
    ///
    /// # Safety
    /// `x` must be BF16 `[b, h, t, hd]`; `cos_tab`/`sin_tab` FP32 `[max_len, hd]`;
    /// `pos_offsets` `i32 [b]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rope_inplace(
        &self,
        mut x: CUdeviceptr,
        mut cos_tab: CUdeviceptr,
        mut sin_tab: CUdeviceptr,
        mut pos_offsets: CUdeviceptr,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        max_len: usize,
        inverse: bool,
    ) -> Result<()> {
        if b == 0 || t == 0 || h == 0 {
            return Ok(());
        }
        if hd == 0 || hd % 2 != 0 {
            return Err(AppError::InvalidInput(format!(
                "rope_inplace: head_dim must be positive and even, got {hd}"
            )));
        }
        if max_len == 0 {
            return Err(AppError::InvalidInput(
                "rope_inplace: max_len must be > 0".to_string(),
            ));
        }
        let mut b_i = checked_i32("rope_inplace.b", b)?;
        let mut t_i = checked_i32("rope_inplace.t", t)?;
        let mut h_i = checked_i32("rope_inplace.h", h)?;
        let mut hd_i = checked_i32("rope_inplace.hd", hd)?;
        let mut max_len_i = checked_i32("rope_inplace.max_len", max_len)?;
        let total_pairs = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(hd / 2))
            .ok_or_else(|| {
                AppError::InvalidInput("rope_inplace item count overflow".to_string())
            })?;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(total_pairs, block_x);
        let func = if inverse {
            self.core_kernels.rope_inplace_bwd
        } else {
            self.core_kernels.rope_inplace_fwd
        };
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut cos_tab),
            param_ptr(&mut sin_tab),
            param_ptr(&mut pos_offsets),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut max_len_i),
        ];
        // SAFETY: Parameter order/types match `rope_inplace_{fwd,bwd}_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                func,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `swiglu_fwd_kernel` (`out = silu(gate) * up`, BF16 in/out, FP32 SiLU).
    ///
    /// # Safety
    /// `gate`, `up`, and `out` must each hold at least `n` BF16 elements on device.
    pub unsafe fn launch_swiglu_fwd(
        &self,
        mut gate: CUdeviceptr,
        mut up: CUdeviceptr,
        n: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut gate),
            param_ptr(&mut up),
            param_ptr(&mut n_u64),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `swiglu_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.swiglu_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `swiglu_bwd_kernel` (overwrites BF16 `d_gate` and `d_up`).
    ///
    /// # Safety
    /// All device buffers must hold at least `n` BF16 elements on device.
    pub unsafe fn launch_swiglu_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut gate: CUdeviceptr,
        mut up: CUdeviceptr,
        n: usize,
        mut d_gate: CUdeviceptr,
        mut d_up: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut gate),
            param_ptr(&mut up),
            param_ptr(&mut n_u64),
            param_ptr(&mut d_gate),
            param_ptr(&mut d_up),
        ];
        // SAFETY: Parameter order/types match `swiglu_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.swiglu_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `embedding_fwd_kernel` (BF16 table `w [vocab_size, dim]`, `u32` `ids`).
    ///
    /// # Safety
    /// Device buffers must match `[vocab_size, dim]` (`w`), `[n_tokens]` (`ids`),
    /// and `[n_tokens, dim]` (`out`).
    pub unsafe fn launch_embedding_fwd(
        &self,
        mut w: CUdeviceptr,
        mut ids: CUdeviceptr,
        vocab_size: usize,
        n_tokens: usize,
        dim: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        if vocab_size == 0 || dim == 0 {
            return Err(AppError::InvalidInput(
                "embedding_fwd: vocab_size and dim must be > 0".to_string(),
            ));
        }
        let mut vocab_i = checked_i32("embedding_fwd.vocab_size", vocab_size)?;
        let mut n_tok_i = checked_i32("embedding_fwd.n_tokens", n_tokens)?;
        let mut dim_i = checked_i32("embedding_fwd.dim", dim)?;
        let grid_x = n_tokens.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let mut params = [
            param_ptr(&mut w),
            param_ptr(&mut ids),
            param_ptr(&mut vocab_i),
            param_ptr(&mut n_tok_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `embedding_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.embedding_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `embedding_bwd_kernel` (`atomicAdd` BF16 `d_out` into FP32 `d_w`).
    ///
    /// # Safety
    /// Device buffers must match `[n_tokens, dim]` (`d_out`), `[n_tokens]` (`ids`),
    /// and FP32 `[vocab_size, dim]` (`d_w`).
    pub unsafe fn launch_embedding_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut ids: CUdeviceptr,
        vocab_size: usize,
        n_tokens: usize,
        dim: usize,
        mut d_w: CUdeviceptr,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        if vocab_size == 0 || dim == 0 {
            return Err(AppError::InvalidInput(
                "embedding_bwd: vocab_size and dim must be > 0".to_string(),
            ));
        }
        let mut vocab_i = checked_i32("embedding_bwd.vocab_size", vocab_size)?;
        let mut n_tok_i = checked_i32("embedding_bwd.n_tokens", n_tokens)?;
        let mut dim_i = checked_i32("embedding_bwd.dim", dim)?;
        let grid_x = n_tokens.min(MAX_GRID_STRIDE_X) as u32;
        let block_x = norm_block_x(dim);
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut ids),
            param_ptr(&mut vocab_i),
            param_ptr(&mut n_tok_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut d_w),
        ];
        // SAFETY: Parameter order/types match `embedding_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.embedding_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches Philox-4x32-10 `dropout_fwd_kernel`. `mask_out` may be `None`.
    ///
    /// # Safety
    /// `x`, `out` must hold `n` BF16 elements; `mask_out` (if `Some`) must hold `n` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_dropout_fwd(
        &self,
        mut x: CUdeviceptr,
        n: usize,
        mut p: f32,
        mut seed: u64,
        mut step: u64,
        mut offset: u64,
        mask_out: Option<CUdeviceptr>,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if !p.is_finite() || !(0.0..1.0).contains(&p) {
            return Err(AppError::InvalidInput(format!(
                "dropout_fwd: p must be in [0, 1), got {p}"
            )));
        }
        let mut n_u64 = n as u64;
        let mut mask_ptr: CUdeviceptr = mask_out.unwrap_or(0);
        let n_groups = n.div_ceil(4);
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n_groups, block_x);
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut n_u64),
            param_ptr(&mut p),
            param_ptr(&mut seed),
            param_ptr(&mut step),
            param_ptr(&mut offset),
            param_ptr(&mut mask_ptr),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `dropout_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.dropout_fwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `dropout_bwd_kernel`. Uses `mask` when `Some`, otherwise regenerates
    /// the deterministic Philox-4x32-10 mask from `(seed, step, offset)`.
    ///
    /// # Safety
    /// `d_out`, `d_x` must hold `n` BF16 elements; `mask` (if `Some`) must hold `n` bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_dropout_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mask: Option<CUdeviceptr>,
        n: usize,
        mut p: f32,
        mut seed: u64,
        mut step: u64,
        mut offset: u64,
        mut d_x: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if !p.is_finite() || !(0.0..1.0).contains(&p) {
            return Err(AppError::InvalidInput(format!(
                "dropout_bwd: p must be in [0, 1), got {p}"
            )));
        }
        let mut n_u64 = n as u64;
        let mut mask_ptr: CUdeviceptr = mask.unwrap_or(0);
        let work_items = if mask.is_some() { n } else { n.div_ceil(4) };
        let block_x = 256u32;
        let grid_x = grid_1d_stride(work_items, block_x);
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut mask_ptr),
            param_ptr(&mut n_u64),
            param_ptr(&mut p),
            param_ptr(&mut seed),
            param_ptr(&mut step),
            param_ptr(&mut offset),
            param_ptr(&mut d_x),
        ];
        // SAFETY: Parameter order/types match `dropout_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.dropout_bwd,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches `flash_attn_prefill_fwd_kernel` on canonical BHSD `[B, H, T, hd]`.
    /// When `k_cache`/`v_cache` are both `Some`, writes valid K/V `[0..valid_len]` and
    /// zeros `[valid_len..t]` directly into `StaticKvArena` slices.
    ///
    /// # Safety
    /// All device buffers must match documented shapes and dtypes (`q,k,v,out,k_cache,v_cache`
    /// BF16; `lse` FP32; optional `valid_lens` `i32 [b]`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_flash_attn_prefill_fwd(
        &self,
        mut q: CUdeviceptr,
        mut k: CUdeviceptr,
        mut v: CUdeviceptr,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<CUdeviceptr>,
        cache_cap: usize,
        k_cache: Option<CUdeviceptr>,
        v_cache: Option<CUdeviceptr>,
        mut scale: f32,
        mut out: CUdeviceptr,
        mut lse: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || t == 0 || h == 0 {
            return Ok(());
        }
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "flash_attn_prefill_fwd: hd must be > 0".to_string(),
            ));
        }
        validate_scale("flash_attn_prefill_fwd", scale)?;
        if k_cache.is_some() != v_cache.is_some() {
            return Err(AppError::InvalidInput(
                "flash_attn_prefill_fwd: k_cache and v_cache must both be Some or both None"
                    .to_string(),
            ));
        }
        if k_cache.is_some() && cache_cap < t {
            return Err(AppError::InvalidInput(format!(
                "flash_attn_prefill_fwd: cache_cap {cache_cap} < t {t}"
            )));
        }
        let mut b_i = checked_i32("flash_attn_prefill_fwd.b", b)?;
        let mut t_i = checked_i32("flash_attn_prefill_fwd.t", t)?;
        let mut h_i = checked_i32("flash_attn_prefill_fwd.h", h)?;
        let mut hd_i = checked_i32("flash_attn_prefill_fwd.hd", hd)?;
        let mut causal_i: i32 = i32::from(is_causal);
        let mut vlen_ptr: CUdeviceptr = valid_lens.unwrap_or(0);
        let mut cap_i = checked_i32("flash_attn_prefill_fwd.cache_cap", cache_cap)?;
        let mut kc_ptr: CUdeviceptr = k_cache.unwrap_or(0);
        let mut vc_ptr: CUdeviceptr = v_cache.unwrap_or(0);

        let grid_x = u32::try_from(t.div_ceil(FA_BLOCK_M)).map_err(|_| {
            AppError::InvalidInput("flash_attn_prefill_fwd grid_x overflow".to_string())
        })?;
        let grid_y = checked_grid_yz("flash_attn_prefill_fwd.h", h)?;
        let grid_z = checked_grid_yz("flash_attn_prefill_fwd.b", b)?;
        let smem_bytes = attn_fwd_smem_bytes(hd);
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut q),
            param_ptr(&mut k),
            param_ptr(&mut v),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut causal_i),
            param_ptr(&mut vlen_ptr),
            param_ptr(&mut cap_i),
            param_ptr(&mut kc_ptr),
            param_ptr(&mut vc_ptr),
            param_ptr(&mut scale),
            param_ptr(&mut out),
            param_ptr(&mut lse),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `flash_attn_prefill_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.flash_attn_prefill_fwd,
                (grid_x, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `flash_attn_prefill_bwd_kernel` on canonical BHSD `[B, H, T, hd]`.
    /// Overwrites BF16 `d_q` (`=`) and accumulates FP32 `d_k`/`d_v` (`+=` via `atomicAdd`).
    /// Pass `dk_dv_seq_stride == t` for packed buffers or `cache_cap` for `StaticKvArena`.
    ///
    /// # Safety
    /// Device buffers must match documented shapes/dtypes (`d_k`/`d_v` FP32).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_flash_attn_prefill_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut q: CUdeviceptr,
        mut k: CUdeviceptr,
        mut v: CUdeviceptr,
        mut out: CUdeviceptr,
        mut lse: CUdeviceptr,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        is_causal: bool,
        valid_lens: Option<CUdeviceptr>,
        dk_dv_seq_stride: usize,
        mut scale: f32,
        mut d_q: CUdeviceptr,
        mut d_k: CUdeviceptr,
        mut d_v: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || t == 0 || h == 0 {
            return Ok(());
        }
        if hd == 0 {
            return Err(AppError::InvalidInput(
                "flash_attn_prefill_bwd: hd must be > 0".to_string(),
            ));
        }
        if dk_dv_seq_stride < t {
            return Err(AppError::InvalidInput(format!(
                "flash_attn_prefill_bwd: dk_dv_seq_stride {dk_dv_seq_stride} < t {t}"
            )));
        }
        validate_scale("flash_attn_prefill_bwd", scale)?;
        let mut b_i = checked_i32("flash_attn_prefill_bwd.b", b)?;
        let mut t_i = checked_i32("flash_attn_prefill_bwd.t", t)?;
        let mut h_i = checked_i32("flash_attn_prefill_bwd.h", h)?;
        let mut hd_i = checked_i32("flash_attn_prefill_bwd.hd", hd)?;
        let mut causal_i: i32 = i32::from(is_causal);
        let mut vlen_ptr: CUdeviceptr = valid_lens.unwrap_or(0);
        let mut stride_i =
            checked_i32("flash_attn_prefill_bwd.dk_dv_seq_stride", dk_dv_seq_stride)?;

        let grid_x = u32::try_from(t.div_ceil(FA_BLOCK_M)).map_err(|_| {
            AppError::InvalidInput("flash_attn_prefill_bwd grid_x overflow".to_string())
        })?;
        let grid_y = checked_grid_yz("flash_attn_prefill_bwd.h", h)?;
        let grid_z = checked_grid_yz("flash_attn_prefill_bwd.b", b)?;
        let smem_bytes = attn_bwd_smem_bytes(hd);
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut q),
            param_ptr(&mut k),
            param_ptr(&mut v),
            param_ptr(&mut out),
            param_ptr(&mut lse),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut causal_i),
            param_ptr(&mut vlen_ptr),
            param_ptr(&mut stride_i),
            param_ptr(&mut scale),
            param_ptr(&mut d_q),
            param_ptr(&mut d_k),
            param_ptr(&mut d_v),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `flash_attn_prefill_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.flash_attn_prefill_bwd,
                (grid_x, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `flash_attn_step_fwd_kernel` (`q_len = 1` over `StaticKvArena`),
    /// automatically launching `flash_attn_step_fwd_reduce_kernel` when `num_splits > 1`.
    ///
    /// # Safety
    /// Device pointers must match `[b, h, hd]` (`q_step, out_step, optional k_step/v_step`),
    /// `[b, h, cache_cap, hd]` (`k_cache, v_cache`), `[b]` (`pos_offsets`, optional `active`),
    /// `[b, h]` (`lse_step`), and when `num_splits > 1`: `[b, h, num_splits, hd]` (`partial_out`)
    /// and `[b, h, num_splits]` (`partial_lse`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_flash_attn_step_fwd(
        &self,
        mut q_step: CUdeviceptr,
        k_step: Option<CUdeviceptr>,
        v_step: Option<CUdeviceptr>,
        mut k_cache: CUdeviceptr,
        mut v_cache: CUdeviceptr,
        mut pos_offsets: CUdeviceptr,
        active: Option<CUdeviceptr>,
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        num_splits: usize,
        mut scale: f32,
        mut out_step: CUdeviceptr,
        mut lse_step: CUdeviceptr,
        partial_out: Option<CUdeviceptr>,
        partial_lse: Option<CUdeviceptr>,
    ) -> Result<()> {
        if b == 0 || h == 0 {
            return Ok(());
        }
        if cache_cap == 0 || hd == 0 || num_splits == 0 {
            return Err(AppError::InvalidInput(
                "flash_attn_step_fwd: cache_cap, hd, and num_splits must be > 0".to_string(),
            ));
        }
        validate_scale("flash_attn_step_fwd", scale)?;
        if k_step.is_some() != v_step.is_some() {
            return Err(AppError::InvalidInput(
                "flash_attn_step_fwd: k_step and v_step must both be Some or both None".to_string(),
            ));
        }
        if num_splits > 1 {
            if k_step.is_some() {
                return Err(AppError::InvalidInput(
                    "flash_attn_step_fwd: k_step/v_step cache write requires num_splits == 1"
                        .to_string(),
                ));
            }
            if partial_out.is_none() || partial_lse.is_none() {
                return Err(AppError::InvalidInput(
                    "flash_attn_step_fwd: partial_out and partial_lse required when num_splits > 1"
                        .to_string(),
                ));
            }
        }
        let mut ks_ptr: CUdeviceptr = k_step.unwrap_or(0);
        let mut vs_ptr: CUdeviceptr = v_step.unwrap_or(0);
        let mut active_ptr: CUdeviceptr = active.unwrap_or(0);
        let mut b_i = checked_i32("flash_attn_step_fwd.b", b)?;
        let mut cap_i = checked_i32("flash_attn_step_fwd.cache_cap", cache_cap)?;
        let mut h_i = checked_i32("flash_attn_step_fwd.h", h)?;
        let mut hd_i = checked_i32("flash_attn_step_fwd.hd", hd)?;
        let mut splits_i = checked_i32("flash_attn_step_fwd.num_splits", num_splits)?;
        let mut pout_ptr: CUdeviceptr = partial_out.unwrap_or(0);
        let mut plse_ptr: CUdeviceptr = partial_lse.unwrap_or(0);

        let grid_y = checked_grid_yz("flash_attn_step_fwd.h", h)?;
        let grid_z = checked_grid_yz("flash_attn_step_fwd.b", b)?;
        let smem_bytes = attn_step_smem_bytes(hd, self.ctx.max_optin_smem_bytes())?;
        ensure_dynamic_smem(
            &self.modules.flash_attn,
            self.core_kernels.flash_attn_step_fwd,
            smem_bytes,
        )?;
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut q_step),
            param_ptr(&mut ks_ptr),
            param_ptr(&mut vs_ptr),
            param_ptr(&mut k_cache),
            param_ptr(&mut v_cache),
            param_ptr(&mut pos_offsets),
            param_ptr(&mut active_ptr),
            param_ptr(&mut b_i),
            param_ptr(&mut cap_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut splits_i),
            param_ptr(&mut scale),
            param_ptr(&mut out_step),
            param_ptr(&mut lse_step),
            param_ptr(&mut pout_ptr),
            param_ptr(&mut plse_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `flash_attn_step_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.flash_attn_step_fwd,
                (num_splits as u32, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }?;

        if num_splits > 1 {
            let mut r_params = [
                param_ptr(&mut pout_ptr),
                param_ptr(&mut plse_ptr),
                param_ptr(&mut active_ptr),
                param_ptr(&mut b_i),
                param_ptr(&mut h_i),
                param_ptr(&mut hd_i),
                param_ptr(&mut splits_i),
                param_ptr(&mut out_step),
                param_ptr(&mut lse_step),
            ];
            // SAFETY: Parameter order/types match `flash_attn_step_fwd_reduce_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.core_kernels.flash_attn_step_fwd_reduce,
                    (1, grid_y, grid_z),
                    (128, 1, 1),
                    0,
                    &mut r_params,
                )
            }?;
        }
        Ok(())
    }

    /// Launches `flash_attn_step_bwd_kernel` (`q_len = 1` split-K over `StaticKvArena`),
    /// accumulating FP32 `d_k_cache`/`d_v_cache` in-place with disjoint split ranges and
    /// automatically launching `flash_attn_step_bwd_reduce_kernel` when `num_splits > 1`.
    ///
    /// # Safety
    /// Device pointers must match `[b, h, hd]` (`d_out_step, q_step, out_step, d_q_step`),
    /// `[b, h, cache_cap, hd]` (`k_cache, v_cache` BF16; `d_k_cache, d_v_cache` FP32),
    /// `[b, h]` (`lse_step`), `[b]` (`pos_offsets`, optional `active`), and when
    /// `num_splits > 1`: FP32 `[b, h, num_splits, hd]` (`d_q_partial`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_flash_attn_step_bwd(
        &self,
        mut d_out_step: CUdeviceptr,
        mut q_step: CUdeviceptr,
        mut k_cache: CUdeviceptr,
        mut v_cache: CUdeviceptr,
        mut out_step: CUdeviceptr,
        mut lse_step: CUdeviceptr,
        mut pos_offsets: CUdeviceptr,
        active: Option<CUdeviceptr>,
        b: usize,
        cache_cap: usize,
        h: usize,
        hd: usize,
        num_splits: usize,
        mut scale: f32,
        mut d_q_step: CUdeviceptr,
        d_q_partial: Option<CUdeviceptr>,
        mut d_k_cache: CUdeviceptr,
        mut d_v_cache: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || h == 0 {
            return Ok(());
        }
        if cache_cap == 0 || hd == 0 || num_splits == 0 {
            return Err(AppError::InvalidInput(
                "flash_attn_step_bwd: cache_cap, hd, and num_splits must be > 0".to_string(),
            ));
        }
        validate_scale("flash_attn_step_bwd", scale)?;
        if num_splits > 1 && d_q_partial.is_none() {
            return Err(AppError::InvalidInput(
                "flash_attn_step_bwd: d_q_partial required when num_splits > 1".to_string(),
            ));
        }
        let mut active_ptr: CUdeviceptr = active.unwrap_or(0);
        let mut b_i = checked_i32("flash_attn_step_bwd.b", b)?;
        let mut cap_i = checked_i32("flash_attn_step_bwd.cache_cap", cache_cap)?;
        let mut h_i = checked_i32("flash_attn_step_bwd.h", h)?;
        let mut hd_i = checked_i32("flash_attn_step_bwd.hd", hd)?;
        let mut splits_i = checked_i32("flash_attn_step_bwd.num_splits", num_splits)?;
        let mut dqp_ptr: CUdeviceptr = d_q_partial.unwrap_or(0);

        let grid_y = checked_grid_yz("flash_attn_step_bwd.h", h)?;
        let grid_z = checked_grid_yz("flash_attn_step_bwd.b", b)?;
        let smem_bytes = attn_step_smem_bytes(hd, self.ctx.max_optin_smem_bytes())?;
        ensure_dynamic_smem(
            &self.modules.flash_attn,
            self.core_kernels.flash_attn_step_bwd,
            smem_bytes,
        )?;
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut d_out_step),
            param_ptr(&mut q_step),
            param_ptr(&mut k_cache),
            param_ptr(&mut v_cache),
            param_ptr(&mut out_step),
            param_ptr(&mut lse_step),
            param_ptr(&mut pos_offsets),
            param_ptr(&mut active_ptr),
            param_ptr(&mut b_i),
            param_ptr(&mut cap_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut splits_i),
            param_ptr(&mut scale),
            param_ptr(&mut d_q_step),
            param_ptr(&mut dqp_ptr),
            param_ptr(&mut d_k_cache),
            param_ptr(&mut d_v_cache),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `flash_attn_step_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.flash_attn_step_bwd,
                (num_splits as u32, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }?;

        if num_splits > 1 {
            let mut r_params = [
                param_ptr(&mut dqp_ptr),
                param_ptr(&mut active_ptr),
                param_ptr(&mut b_i),
                param_ptr(&mut h_i),
                param_ptr(&mut hd_i),
                param_ptr(&mut splits_i),
                param_ptr(&mut d_q_step),
            ];
            // SAFETY: Parameter order/types match `flash_attn_step_bwd_reduce_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.core_kernels.flash_attn_step_bwd_reduce,
                    (1, grid_y, grid_z),
                    (128, 1, 1),
                    0,
                    &mut r_params,
                )
            }?;
        }
        Ok(())
    }

    /// Launches non-causal `cross_attn_fwd_kernel` on canonical BHSD
    /// (`q, out`: `[B, H, t_q, hd]`, `k, v`: `[B, H, m_kv, hd]`, `lse`: `[B, H, t_q]`).
    ///
    /// # Safety
    /// Device buffers must match documented BHSD shapes/dtypes (`q,k,v,out` BF16, `lse` FP32).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cross_attn_fwd(
        &self,
        mut q: CUdeviceptr,
        mut k: CUdeviceptr,
        mut v: CUdeviceptr,
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        mut scale: f32,
        mut out: CUdeviceptr,
        mut lse: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || t_q == 0 || h == 0 {
            return Ok(());
        }
        if m_kv == 0 || hd == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_fwd: m_kv and hd must be > 0".to_string(),
            ));
        }
        validate_scale("cross_attn_fwd", scale)?;
        let mut b_i = checked_i32("cross_attn_fwd.b", b)?;
        let mut tq_i = checked_i32("cross_attn_fwd.t_q", t_q)?;
        let mut mkv_i = checked_i32("cross_attn_fwd.m_kv", m_kv)?;
        let mut h_i = checked_i32("cross_attn_fwd.h", h)?;
        let mut hd_i = checked_i32("cross_attn_fwd.hd", hd)?;
        let grid_x = u32::try_from(t_q.div_ceil(FA_BLOCK_M))
            .map_err(|_| AppError::InvalidInput("cross_attn_fwd grid_x overflow".to_string()))?;
        let grid_y = checked_grid_yz("cross_attn_fwd.h", h)?;
        let grid_z = checked_grid_yz("cross_attn_fwd.b", b)?;
        let smem_bytes = attn_fwd_smem_bytes(hd);
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut q),
            param_ptr(&mut k),
            param_ptr(&mut v),
            param_ptr(&mut b_i),
            param_ptr(&mut tq_i),
            param_ptr(&mut mkv_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut scale),
            param_ptr(&mut out),
            param_ptr(&mut lse),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `cross_attn_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.cross_attn_fwd,
                (grid_x, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches non-causal `cross_attn_bwd_kernel` on canonical BHSD.
    /// Overwrites BF16 `d_q` (`=`) and accumulates FP32 `d_k`/`d_v` (`+=` via `atomicAdd`).
    ///
    /// # Safety
    /// Device buffers must match documented BHSD shapes/dtypes (`d_k, d_v` FP32).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cross_attn_bwd(
        &self,
        mut d_out: CUdeviceptr,
        mut q: CUdeviceptr,
        mut k: CUdeviceptr,
        mut v: CUdeviceptr,
        mut out: CUdeviceptr,
        mut lse: CUdeviceptr,
        b: usize,
        t_q: usize,
        m_kv: usize,
        h: usize,
        hd: usize,
        mut scale: f32,
        mut d_q: CUdeviceptr,
        mut d_k: CUdeviceptr,
        mut d_v: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || t_q == 0 || h == 0 {
            return Ok(());
        }
        if m_kv == 0 || hd == 0 {
            return Err(AppError::InvalidInput(
                "cross_attn_bwd: m_kv and hd must be > 0".to_string(),
            ));
        }
        validate_scale("cross_attn_bwd", scale)?;
        let mut b_i = checked_i32("cross_attn_bwd.b", b)?;
        let mut tq_i = checked_i32("cross_attn_bwd.t_q", t_q)?;
        let mut mkv_i = checked_i32("cross_attn_bwd.m_kv", m_kv)?;
        let mut h_i = checked_i32("cross_attn_bwd.h", h)?;
        let mut hd_i = checked_i32("cross_attn_bwd.hd", hd)?;
        let grid_x = u32::try_from(t_q.div_ceil(FA_BLOCK_M))
            .map_err(|_| AppError::InvalidInput("cross_attn_bwd grid_x overflow".to_string()))?;
        let grid_y = checked_grid_yz("cross_attn_bwd.h", h)?;
        let grid_z = checked_grid_yz("cross_attn_bwd.b", b)?;
        let smem_bytes = attn_bwd_smem_bytes(hd);
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut d_out),
            param_ptr(&mut q),
            param_ptr(&mut k),
            param_ptr(&mut v),
            param_ptr(&mut out),
            param_ptr(&mut lse),
            param_ptr(&mut b_i),
            param_ptr(&mut tq_i),
            param_ptr(&mut mkv_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut scale),
            param_ptr(&mut d_q),
            param_ptr(&mut d_k),
            param_ptr(&mut d_v),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `cross_attn_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.core_kernels.cross_attn_bwd,
                (grid_x, grid_y, grid_z),
                (FA_BLOCK_THREADS, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // Loss kernel launch wrappers (`losses.fatbin`)
    // All loss kernels are FP32 I/O with FP64 internal reductions.
    // `loss_out`, `mean_cos_out`, and `metrics` accumulate via atomicAdd (+=),
    // so callers must zero them before starting a fresh accumulation window.
    // -----------------------------------------------------------------------

    /// Launches streaming online-softmax `chunked_ce_fwd_bwd_kernel`.
    /// `d_logits` may alias `logits` for in-place gradient overwrite (`=`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[n_tokens, vocab_size]` (`logits`, `d_logits`),
    /// `i32 [n_tokens]` (`targets`), and optional scalar/metrics buffers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_chunked_ce_fwd_bwd(
        &self,
        mut logits: CUdeviceptr,
        mut targets: CUdeviceptr,
        n_tokens: usize,
        vocab_size: usize,
        mut ignore_index: i32,
        mut label_smoothing: f32,
        mut grad_scale: f32,
        mut d_logits: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        valid_count_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
        metric_valid_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(AppError::InvalidInput(format!(
                "chunked_ce_fwd_bwd: label_smoothing must be in [0, 1], got {label_smoothing}"
            )));
        }
        let mut n_tok_i = checked_i32("chunked_ce_fwd_bwd.n_tokens", n_tokens)?;
        let mut vocab_i = checked_i32("chunked_ce_fwd_bwd.vocab_size", vocab_size)?;
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut vc_ptr: CUdeviceptr = valid_count_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let mut valid_slot = metric_slot_i32(metric_valid_slot);
        let grid_x = n_tokens.clamp(1, 1024) as u32;
        let smem_bytes = f64_red_smem_bytes();
        #[cfg(feature = "weave-profile")]
        let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
        let mut params = [
            param_ptr(&mut logits),
            param_ptr(&mut targets),
            param_ptr(&mut n_tok_i),
            param_ptr(&mut vocab_i),
            param_ptr(&mut ignore_index),
            param_ptr(&mut label_smoothing),
            param_ptr(&mut grad_scale),
            param_ptr(&mut d_logits),
            param_ptr(&mut loss_ptr),
            param_ptr(&mut vc_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
            param_ptr(&mut valid_slot),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_ptr),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_slices),
            #[cfg(feature = "weave-profile")]
            param_ptr(&mut w_cap),
        ];
        // SAFETY: Parameter order/types match `chunked_ce_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.chunked_ce_fwd_bwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `cosine_sst_fwd_bwd_kernel` (FP32, optional `u8 [rows]` `valid_mask`).
    /// Overwrites `d_pred` (`=`); accumulates `loss_out`, `mean_cos_out`, and `metrics` (`+=`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[rows, dim]` (`pred`, `tgt`, `d_pred`), optional
    /// `u8 [rows]` (`valid_mask`), and optional scalar/metrics buffers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_cosine_sst_fwd_bwd(
        &self,
        mut pred: CUdeviceptr,
        mut tgt: CUdeviceptr,
        valid_mask: Option<CUdeviceptr>,
        rows: usize,
        dim: usize,
        mut k: f32,
        mut eps: f32,
        mut d_pred: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        mean_cos_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        validate_eps("cosine_sst_fwd_bwd", eps)?;
        let mut rows_i = checked_i32("cosine_sst_fwd_bwd.rows", rows)?;
        let mut dim_i = checked_i32("cosine_sst_fwd_bwd.dim", dim)?;
        let mut mask_ptr: CUdeviceptr = valid_mask.unwrap_or(0);
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut cos_ptr: CUdeviceptr = mean_cos_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let grid_x = rows.min(1024) as u32;
        let smem_bytes = f64_red_smem_bytes();
        let mut params = [
            param_ptr(&mut pred),
            param_ptr(&mut tgt),
            param_ptr(&mut mask_ptr),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut k),
            param_ptr(&mut eps),
            param_ptr(&mut d_pred),
            param_ptr(&mut loss_ptr),
            param_ptr(&mut cos_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `cosine_sst_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.cosine_sst_fwd_bwd,
                (grid_x, 1, 1),
                (norm_block_x(dim), 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `sigreg_epps_pulley_fwd_bwd_kernel` (`dirs` row-major `[dim, num_slices]`).
    /// Accumulates `d_z`, `loss_out`, and `metrics` via `atomicAdd` (`+=`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[n_samples, dim]` (`z`, `d_z`), optional
    /// `u8 [n_samples]` (`valid_mask`), FP32 `[dim, num_slices]` (`dirs`), and optional scalars.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sigreg_epps_pulley_fwd_bwd(
        &self,
        mut z: CUdeviceptr,
        valid_mask: Option<CUdeviceptr>,
        mut dirs: CUdeviceptr,
        n_samples: usize,
        dim: usize,
        num_slices: usize,
        num_knots: usize,
        mut t_max: f32,
        mut loss_scale: f32,
        mut d_z: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if n_samples < 2 || dim == 0 || num_slices == 0 {
            return Ok(());
        }
        if num_knots < 2 {
            return Err(AppError::InvalidInput(format!(
                "sigreg_epps_pulley_fwd_bwd: num_knots must be >= 2, got {num_knots}"
            )));
        }
        if !t_max.is_finite() || t_max <= 0.0 {
            return Err(AppError::InvalidInput(format!(
                "sigreg_epps_pulley_fwd_bwd: t_max must be finite and > 0, got {t_max}"
            )));
        }
        let mut n_i = checked_i32("sigreg.n_samples", n_samples)?;
        let mut dim_i = checked_i32("sigreg.dim", dim)?;
        let mut slices_i = checked_i32("sigreg.num_slices", num_slices)?;
        let mut knots_i = checked_i32("sigreg.num_knots", num_knots)?;
        let mut mask_ptr: CUdeviceptr = valid_mask.unwrap_or(0);
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let (cache_u, smem_bytes) =
            plan_sigreg_smem(n_samples, num_knots, self.ctx.max_optin_smem_bytes())?;
        let mut cache_u_i: i32 = i32::from(cache_u);
        ensure_dynamic_smem(
            &self.modules.losses,
            self.loss_kernels.sigreg_epps_pulley_fwd_bwd,
            smem_bytes,
        )?;
        let grid_x = num_slices.min(1024) as u32;
        let mut params = [
            param_ptr(&mut z),
            param_ptr(&mut mask_ptr),
            param_ptr(&mut dirs),
            param_ptr(&mut n_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut slices_i),
            param_ptr(&mut knots_i),
            param_ptr(&mut cache_u_i),
            param_ptr(&mut t_max),
            param_ptr(&mut loss_scale),
            param_ptr(&mut d_z),
            param_ptr(&mut loss_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `sigreg_epps_pulley_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.sigreg_epps_pulley_fwd_bwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches the multi-CTA tiled VICReg (variance + Wishart-debiased covariance) and
    /// capped-512 hypersphere uniformity pipeline using pooled scratch buffers on `self.stream`.
    /// Accumulates (`+=`) into `d_z`, `loss_out`, and `metrics` (zero D2H syncs).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[n_samples, dim]` (`z`, `d_z`), optional
    /// `u8 [n_samples]` (`valid_mask`), and optional scalar/metrics buffers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_vicreg_unif_fwd_bwd(
        &self,
        mut z: CUdeviceptr,
        valid_mask: Option<CUdeviceptr>,
        n_samples: usize,
        dim: usize,
        mut lambda_var: f32,
        mut lambda_cov: f32,
        mut lambda_unif: f32,
        mut d_z: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if n_samples == 0
            || dim == 0
            || (lambda_var == 0.0 && lambda_cov == 0.0 && lambda_unif == 0.0)
        {
            return Ok(());
        }
        let mut n_i = checked_i32("vicreg.n_samples", n_samples)?;
        let mut dim_i = checked_i32("vicreg.dim", dim)?;
        let mut mask_ptr: CUdeviceptr = valid_mask.unwrap_or(0);
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);

        // 4a. Count valid rows and build capped-512 subsample index map.
        let nv_m_u = DeviceBuf::<i32>::alloc(Rc::clone(&self.stream), 2)?;
        let sub_orig = DeviceBuf::<i32>::alloc(Rc::clone(&self.stream), VICREG_UNIF_MAX_SAMPLES)?;
        let mut nv_m_u_ptr = nv_m_u.ptr();
        let mut sub_orig_ptr = sub_orig.ptr();
        {
            let mut params = [
                param_ptr(&mut mask_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut nv_m_u_ptr),
                param_ptr(&mut sub_orig_ptr),
            ];
            // SAFETY: Parameter order/types match `vicreg_prep_mask_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.vicreg_prep_mask,
                    (1, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        let need_cov = lambda_cov != 0.0 && n_samples > 1 && dim > 1;
        let need_var = lambda_var != 0.0;
        let zc_buf = if need_cov {
            let zc_elems = n_samples
                .checked_mul(dim)
                .ok_or_else(|| AppError::InvalidInput("vicreg zc size overflow".to_string()))?;
            Some(DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), zc_elems)?)
        } else {
            None
        };

        // 4b. Center scaled columns (32-column coalesced FP32 tiles) and compute variance loss + grad.
        if need_var || need_cov {
            let grid_d = u32::try_from(dim.div_ceil(32))
                .map_err(|_| AppError::InvalidInput(format!("vicreg dim={dim} exceeds u32")))?;
            let mut zc_ptr: CUdeviceptr = zc_buf.as_ref().map(DeviceBuf::ptr).unwrap_or(0);
            #[cfg(feature = "weave-profile")]
            let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
            let mut params = [
                param_ptr(&mut z),
                param_ptr(&mut mask_ptr),
                param_ptr(&mut nv_m_u_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut lambda_var),
                param_ptr(&mut zc_ptr),
                param_ptr(&mut d_z),
                param_ptr(&mut loss_ptr),
                param_ptr(&mut metrics_ptr),
                param_ptr(&mut loss_slot),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_ptr),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_slices),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_cap),
            ];
            // SAFETY: Parameter order/types match `vicreg_center_and_var_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.vicreg_center_and_var,
                    (grid_d, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 4c-4e. Wishart-debiased covariance Gram, loss gate, and backward GEMM.
        if let Some(ref zc) = zc_buf {
            let tiles_d_usize = dim.div_ceil(32);
            let tiles_d = checked_grid_yz("vicreg.tiles_d", tiles_d_usize)?;
            let tiles_n = u32::try_from(n_samples.div_ceil(32)).map_err(|_| {
                AppError::InvalidInput(format!("vicreg n_samples={n_samples} grid overflow"))
            })?;
            let num_tiles_usize = tiles_d_usize
                .checked_mul(tiles_d_usize)
                .ok_or_else(|| AppError::InvalidInput("vicreg num_tiles overflow".to_string()))?;
            let mut num_tiles_i = checked_i32("vicreg.num_tiles", num_tiles_usize)?;
            let cov_elems = dim
                .checked_mul(dim)
                .ok_or_else(|| AppError::InvalidInput("vicreg cov size overflow".to_string()))?;
            let cov = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), cov_elems)?;
            let tile_off_sq = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), num_tiles_usize)?;
            let cov_bwd_scale = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), 1)?;

            let mut zc_ptr = zc.ptr();
            let mut cov_ptr = cov.ptr();
            let mut tile_sq_ptr = tile_off_sq.ptr();
            let mut scale_ptr = cov_bwd_scale.ptr();

            {
                #[cfg(feature = "weave-profile")]
                let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
                let mut params = [
                    param_ptr(&mut zc_ptr),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut n_i),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut cov_ptr),
                    param_ptr(&mut tile_sq_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_slices),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_cap),
                ];
                // SAFETY: Parameter order/types match `vicreg_cov_gram_tiled_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_cov_gram_tiled,
                        (tiles_d, tiles_d, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
            {
                let mut params = [
                    param_ptr(&mut tile_sq_ptr),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut num_tiles_i),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut lambda_cov),
                    param_ptr(&mut scale_ptr),
                    param_ptr(&mut loss_ptr),
                    param_ptr(&mut metrics_ptr),
                    param_ptr(&mut loss_slot),
                ];
                // SAFETY: Parameter order/types match `vicreg_cov_loss_gate_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_cov_loss_gate,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
            {
                #[cfg(feature = "weave-profile")]
                let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
                let mut params = [
                    param_ptr(&mut zc_ptr),
                    param_ptr(&mut cov_ptr),
                    param_ptr(&mut mask_ptr),
                    param_ptr(&mut scale_ptr),
                    param_ptr(&mut n_i),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut d_z),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_slices),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_cap),
                ];
                // SAFETY: Parameter order/types match `vicreg_cov_bwd_tiled_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_cov_bwd_tiled,
                        (tiles_n, tiles_d, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
        }

        // 4f-4i. Capped-512 hypersphere uniformity forward and backward (pure FP32).
        if lambda_unif > 0.0 && n_samples > 1 {
            let z_u_elems = VICREG_UNIF_MAX_SAMPLES
                .checked_mul(dim)
                .ok_or_else(|| AppError::InvalidInput("vicreg z_u size overflow".to_string()))?;
            let dots_elems = VICREG_UNIF_MAX_SAMPLES * VICREG_UNIF_MAX_SAMPLES;
            let z_u = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), z_u_elems)?;
            let norms = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), VICREG_UNIF_MAX_SAMPLES)?;
            let dots = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), dots_elems)?;
            let unif_meta = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), 3)?;

            let mut z_u_ptr = z_u.ptr();
            let mut norms_ptr = norms.ptr();
            let mut dots_ptr = dots.ptr();
            let mut meta_ptr = unif_meta.ptr();

            {
                let mut params = [
                    param_ptr(&mut z),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut sub_orig_ptr),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut z_u_ptr),
                    param_ptr(&mut norms_ptr),
                ];
                // SAFETY: Parameter order/types match `vicreg_unif_norm_gather_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_unif_norm_gather,
                        (VICREG_UNIF_MAX_SAMPLES as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
            {
                #[cfg(feature = "weave-profile")]
                let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
                let mut params = [
                    param_ptr(&mut z_u_ptr),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut dots_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_slices),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_cap),
                ];
                // SAFETY: Parameter order/types match `vicreg_unif_dots_tiled_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_unif_dots_tiled,
                        (16, 16, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
            {
                let mut params = [
                    param_ptr(&mut dots_ptr),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut lambda_unif),
                    param_ptr(&mut meta_ptr),
                    param_ptr(&mut loss_ptr),
                    param_ptr(&mut metrics_ptr),
                    param_ptr(&mut loss_slot),
                ];
                // SAFETY: Parameter order/types match `vicreg_unif_lse_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_unif_lse,
                        (1, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
            {
                #[cfg(feature = "weave-profile")]
                let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
                let mut params = [
                    param_ptr(&mut z_u_ptr),
                    param_ptr(&mut norms_ptr),
                    param_ptr(&mut dots_ptr),
                    param_ptr(&mut nv_m_u_ptr),
                    param_ptr(&mut sub_orig_ptr),
                    param_ptr(&mut meta_ptr),
                    param_ptr(&mut dim_i),
                    param_ptr(&mut lambda_unif),
                    param_ptr(&mut d_z),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_ptr),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_slices),
                    #[cfg(feature = "weave-profile")]
                    param_ptr(&mut w_cap),
                ];
                // SAFETY: Parameter order/types match `vicreg_unif_bwd_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.vicreg_unif_bwd,
                        (VICREG_UNIF_MAX_SAMPLES as u32, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
            }
        }

        Ok(())
    }

    /// Launches `adaptive_avg_pool1d_varlen_fwd_kernel` (FP32, L2-normalized with `eps`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[b, max_len, dim]` (`z_ans`), `i32 [b]` (`ans_lens`),
    /// and FP32 `[b, m_steps, dim]` (`out`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_adaptive_avg_pool1d_varlen_fwd(
        &self,
        mut z_ans: CUdeviceptr,
        mut ans_lens: CUdeviceptr,
        b: usize,
        max_len: usize,
        m_steps: usize,
        dim: usize,
        mut eps: f32,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || max_len == 0 || m_steps == 0 || dim == 0 {
            return Ok(());
        }
        validate_eps("adaptive_avg_pool1d_varlen_fwd", eps)?;
        let mut b_i = checked_i32("adaptive_pool.b", b)?;
        let mut max_len_i = checked_i32("adaptive_pool.max_len", max_len)?;
        let mut m_i = checked_i32("adaptive_pool.m_steps", m_steps)?;
        let mut dim_i = checked_i32("adaptive_pool.dim", dim)?;
        let total = b
            .checked_mul(m_steps)
            .ok_or_else(|| AppError::InvalidInput("adaptive_pool grid overflow".to_string()))?;
        let grid_x = total.min(MAX_GRID_STRIDE_X) as u32;
        let smem_bytes = f64_red_smem_bytes();
        let mut params = [
            param_ptr(&mut z_ans),
            param_ptr(&mut ans_lens),
            param_ptr(&mut b_i),
            param_ptr(&mut max_len_i),
            param_ptr(&mut m_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut eps),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `adaptive_avg_pool1d_varlen_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.adaptive_avg_pool1d_varlen_fwd,
                (grid_x, 1, 1),
                (norm_block_x(dim), 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `infonce_fwd_bwd_kernel` (single-direction `q -> a` over mean_m L2-normed latents).
    /// Overwrites `d_p_rollout` (`=`); accumulates `loss_out` and `metrics` (`+=`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[b, m, d]` (`p_rollout`, `z_chunks`, `d_p_rollout`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_infonce_fwd_bwd(
        &self,
        mut p_rollout: CUdeviceptr,
        mut z_chunks: CUdeviceptr,
        b: usize,
        m: usize,
        d: usize,
        mut temp: f32,
        mut eps: f32,
        mut loss_scale: f32,
        mut d_p_rollout: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if b == 0 || m == 0 || d == 0 {
            return Ok(());
        }
        if !temp.is_finite() || temp <= 0.0 {
            return Err(AppError::InvalidInput(format!(
                "infonce_fwd_bwd: temp must be finite and > 0, got {temp}"
            )));
        }
        validate_eps("infonce_fwd_bwd", eps)?;
        let mut b_i = checked_i32("infonce.b", b)?;
        let mut m_i = checked_i32("infonce.m", m)?;
        let mut d_i = checked_i32("infonce.d", d)?;
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let smem_bytes = if b >= 2 {
            infonce_smem_bytes(b, d, self.ctx.max_optin_smem_bytes())?
        } else {
            0
        };
        ensure_dynamic_smem(
            &self.modules.losses,
            self.loss_kernels.infonce_fwd_bwd,
            smem_bytes,
        )?;
        let grid_x = b.min(1024) as u32;
        let mut params = [
            param_ptr(&mut p_rollout),
            param_ptr(&mut z_chunks),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut d_i),
            param_ptr(&mut temp),
            param_ptr(&mut eps),
            param_ptr(&mut loss_scale),
            param_ptr(&mut d_p_rollout),
            param_ptr(&mut loss_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `infonce_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.infonce_fwd_bwd,
                (grid_x, 1, 1),
                (norm_block_x(d), 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    /// Launches `latent_anchor_fwd_bwd_kernel` (`weight * mean(1 - cos(latents, z_ref))`).
    /// Overwrites `d_latents` (`=`); accumulates `loss_out` and `metrics` (`+=`).
    ///
    /// # Safety
    /// Device buffers must match FP32 `[rows, dim]` (`latents`, `z_ref`, `d_latents`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_latent_anchor_fwd_bwd(
        &self,
        mut latents: CUdeviceptr,
        mut z_ref: CUdeviceptr,
        rows: usize,
        dim: usize,
        mut weight: f32,
        mut eps: f32,
        mut d_latents: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        validate_eps("latent_anchor_fwd_bwd", eps)?;
        let mut rows_i = checked_i32("latent_anchor.rows", rows)?;
        let mut dim_i = checked_i32("latent_anchor.dim", dim)?;
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let grid_x = rows.min(1024) as u32;
        let smem_bytes = f64_red_smem_bytes();
        let mut params = [
            param_ptr(&mut latents),
            param_ptr(&mut z_ref),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut weight),
            param_ptr(&mut eps),
            param_ptr(&mut d_latents),
            param_ptr(&mut loss_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `latent_anchor_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.latent_anchor_fwd_bwd,
                (grid_x, 1, 1),
                (norm_block_x(dim), 1, 1),
                smem_bytes,
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // Optimizer, EMA, and device glue kernel wrappers (`optim_ema.fatbin`)
    // -----------------------------------------------------------------------

    /// Accumulates `sum(grad^2)` into FP32 `norm_sq_out` via `atomicAdd` (`+=`).
    ///
    /// # Safety
    /// `grad` must hold `n` FP32 elements; `norm_sq_out` must hold 1 zero-initialized FP32 scalar.
    pub unsafe fn launch_global_grad_norm_sq(
        &self,
        mut grad: CUdeviceptr,
        n: usize,
        mut norm_sq_out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut grad),
            param_ptr(&mut n_u64),
            param_ptr(&mut norm_sq_out),
        ];
        // SAFETY: Parameter order/types match `global_grad_norm_sq_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.global_grad_norm_sq,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                f64_red_smem_bytes(),
                &mut params,
            )
        }
    }

    /// Scales FP32 `grad` in-place when `sqrt(*norm_sq_ptr)` exceeds `max_norm`.
    ///
    /// # Safety
    /// `grad` must hold `n` FP32 elements; `norm_sq_ptr` must hold 1 FP32 scalar.
    pub unsafe fn launch_grad_clip_scale(
        &self,
        mut grad: CUdeviceptr,
        n: usize,
        mut norm_sq_ptr: CUdeviceptr,
        mut max_norm: f32,
        mut eps: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        validate_eps("grad_clip_scale", eps)?;
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut grad),
            param_ptr(&mut n_u64),
            param_ptr(&mut norm_sq_ptr),
            param_ptr(&mut max_norm),
            param_ptr(&mut eps),
        ];
        // SAFETY: Parameter order/types match `grad_clip_scale_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.grad_clip_scale,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Multiplies an FP32 buffer in-place by `scale` (`scale_f32_inplace_kernel`).
    ///
    /// # Safety
    /// `data` must hold `n` FP32 elements in `self.ctx`.
    pub unsafe fn launch_scale_f32_inplace(
        &self,
        mut data: CUdeviceptr,
        n: usize,
        mut scale: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut data),
            param_ptr(&mut n_u64),
            param_ptr(&mut scale),
        ];
        // SAFETY: Parameter order/types match `scale_f32_inplace_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.scale_f32_inplace,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Runs fused decoupled AdamW FP32 master update with optional BF16 shadow sync.
    ///
    /// # Safety
    /// FP32 buffers (`param_f32`, `grad_f32`, `m_f32`, `v_f32`) must hold `n` elements;
    /// `param_bf16` (if `Some`) must hold `n` BF16 elements.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_adamw_step_and_cast_bf16(
        &self,
        mut param_f32: CUdeviceptr,
        param_bf16: Option<CUdeviceptr>,
        mut grad_f32: CUdeviceptr,
        mut m_f32: CUdeviceptr,
        mut v_f32: CUdeviceptr,
        n: usize,
        mut lr: f32,
        mut beta1: f32,
        mut beta2: f32,
        mut eps: f32,
        mut weight_decay: f32,
        mut step: i64,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if step <= 0 {
            return Err(AppError::InvalidInput(format!(
                "adamw_step_and_cast_bf16: step must be >= 1, got {step}"
            )));
        }
        let mut n_u64 = n as u64;
        let mut bf16_ptr: CUdeviceptr = param_bf16.unwrap_or(0);
        let mut write_bf16: i32 = i32::from(param_bf16.is_some());
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut param_f32),
            param_ptr(&mut bf16_ptr),
            param_ptr(&mut grad_f32),
            param_ptr(&mut m_f32),
            param_ptr(&mut v_f32),
            param_ptr(&mut n_u64),
            param_ptr(&mut lr),
            param_ptr(&mut beta1),
            param_ptr(&mut beta2),
            param_ptr(&mut eps),
            param_ptr(&mut weight_decay),
            param_ptr(&mut step),
            param_ptr(&mut write_bf16),
        ];
        // SAFETY: Parameter order/types match `adamw_step_and_cast_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.adamw_step_and_cast_bf16,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Runs `ema_update_kernel` (`target = momentum * target + (1 - momentum) * online`).
    ///
    /// # Safety
    /// FP32 buffers must hold `n` elements; `target_bf16` (if `Some`) must hold `n` BF16 elements.
    pub unsafe fn launch_ema_update(
        &self,
        mut online_f32: CUdeviceptr,
        mut target_f32: CUdeviceptr,
        target_bf16: Option<CUdeviceptr>,
        n: usize,
        mut momentum: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(AppError::InvalidInput(format!(
                "ema_update: momentum must be in [0, 1], got {momentum}"
            )));
        }
        let mut n_u64 = n as u64;
        let mut bf16_ptr: CUdeviceptr = target_bf16.unwrap_or(0);
        let mut write_bf16: i32 = i32::from(target_bf16.is_some());
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n, block_x);
        let mut params = [
            param_ptr(&mut online_f32),
            param_ptr(&mut target_f32),
            param_ptr(&mut bf16_ptr),
            param_ptr(&mut n_u64),
            param_ptr(&mut momentum),
            param_ptr(&mut write_bf16),
        ];
        // SAFETY: Parameter order/types match `ema_update_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.ema_update,
                (grid_x, 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Converts FP32 buffer to BF16 (`f32_to_bf16_kernel`).
    ///
    /// # Safety
    /// `src` must hold `n` FP32 elements and `dst` must hold `n` BF16 elements.
    pub unsafe fn launch_f32_to_bf16(
        &self,
        mut src: CUdeviceptr,
        n: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut n_u64),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `f32_to_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.f32_to_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Converts BF16 buffer to FP32 (`bf16_to_f32_kernel`).
    ///
    /// # Safety
    /// `src` must hold `n` BF16 elements and `dst` must hold `n` FP32 elements.
    pub unsafe fn launch_bf16_to_f32(
        &self,
        mut src: CUdeviceptr,
        n: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut n_u64),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `bf16_to_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.bf16_to_f32,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Elementwise BF16 add `out = a + b` (aliasing permitted).
    ///
    /// # Safety
    /// `a`, `b`, `out` must each hold `n` BF16 elements.
    pub unsafe fn launch_add_bf16(
        &self,
        mut a: CUdeviceptr,
        mut b: CUdeviceptr,
        n: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut a),
            param_ptr(&mut b),
            param_ptr(&mut n_u64),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `add_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.add_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Elementwise `out_bf16 = a_bf16 + scale * b_f32` (aliasing `out == a` permitted).
    ///
    /// # Safety
    /// `a`, `out` must hold `n` BF16 elements; `b` must hold `n` FP32 elements.
    pub unsafe fn launch_add_scaled_f32_to_bf16(
        &self,
        mut a: CUdeviceptr,
        mut b: CUdeviceptr,
        mut scale: f32,
        n: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut a),
            param_ptr(&mut b),
            param_ptr(&mut scale),
            param_ptr(&mut n_u64),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `add_scaled_f32_to_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.add_scaled_f32_to_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Elementwise FP32 `out += scale * src`.
    ///
    /// # Safety
    /// `out` and `src` must each hold `n` FP32 elements.
    pub unsafe fn launch_add_scaled_f32(
        &self,
        mut out: CUdeviceptr,
        mut src: CUdeviceptr,
        mut scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut out),
            param_ptr(&mut src),
            param_ptr(&mut scale),
            param_ptr(&mut n_u64),
        ];
        // SAFETY: Parameter order/types match `add_scaled_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.add_scaled_f32,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Transposes BF16 `[B, T, H*hd]` -> `[B, H, T, hd]`.
    ///
    /// # Safety
    /// `src` and `dst` must each hold `b * t * h * hd` BF16 elements (non-aliasing).
    pub unsafe fn launch_bshd_to_bhsd_bf16(
        &self,
        mut src: CUdeviceptr,
        b: usize,
        t: usize,
        h: usize,
        hd: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(t)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| AppError::InvalidInput("bshd_to_bhsd overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("bshd_to_bhsd.b", b)?;
        let mut t_i = checked_i32("bshd_to_bhsd.t", t)?;
        let mut h_i = checked_i32("bshd_to_bhsd.h", h)?;
        let mut hd_i = checked_i32("bshd_to_bhsd.hd", hd)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut h_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `bshd_to_bhsd_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.bshd_to_bhsd_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Transposes BF16 `[B, H, T, hd]` -> `[B, T, H*hd]`.
    ///
    /// # Safety
    /// `src` and `dst` must each hold `b * h * t * hd` BF16 elements (non-aliasing).
    pub unsafe fn launch_bhsd_to_bshd_bf16(
        &self,
        mut src: CUdeviceptr,
        b: usize,
        h: usize,
        t: usize,
        hd: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(t))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| AppError::InvalidInput("bhsd_to_bshd overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("bhsd_to_bshd.b", b)?;
        let mut h_i = checked_i32("bhsd_to_bshd.h", h)?;
        let mut t_i = checked_i32("bhsd_to_bshd.t", t)?;
        let mut hd_i = checked_i32("bhsd_to_bshd.hd", hd)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut b_i),
            param_ptr(&mut h_i),
            param_ptr(&mut t_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `bhsd_to_bshd_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.bhsd_to_bshd_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Slices `[0..valid_len]` (or `[0..row_lens[b]]`) from `cache_cap`-strided FP32 BHSD
    /// into packed BF16 BSHD `[B, valid_len, H*hd]`, zeroing positions beyond the row limit.
    ///
    /// # Safety
    /// `src` must hold FP32 `[b, h, cache_cap, hd]`, optional `row_lens` `i32 [b]`,
    /// and `dst` BF16 `[b, valid_len, h * hd]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_bhsd_f32_to_bshd_bf16(
        &self,
        mut src: CUdeviceptr,
        b: usize,
        h: usize,
        cache_cap: usize,
        valid_len: usize,
        hd: usize,
        row_lens: Option<CUdeviceptr>,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(valid_len)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| AppError::InvalidInput("bhsd_f32_to_bshd_bf16 overflow".to_string()))?;
        if total == 0 || cache_cap == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("bhsd_f32_to_bshd_bf16.b", b)?;
        let mut h_i = checked_i32("bhsd_f32_to_bshd_bf16.h", h)?;
        let mut cap_i = checked_i32("bhsd_f32_to_bshd_bf16.cache_cap", cache_cap)?;
        let mut vlen_i = checked_i32("bhsd_f32_to_bshd_bf16.valid_len", valid_len)?;
        let mut hd_i = checked_i32("bhsd_f32_to_bshd_bf16.hd", hd)?;
        let mut rl_ptr: CUdeviceptr = row_lens.unwrap_or(0);
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut b_i),
            param_ptr(&mut h_i),
            param_ptr(&mut cap_i),
            param_ptr(&mut vlen_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut rl_ptr),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `bhsd_f32_to_bshd_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.bhsd_f32_to_bshd_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Accumulates (`+=`) `[0..limit]` from FP32 BHSD `src` (`src_cap` stride) into `dst` (`dst_cap` stride).
    ///
    /// # Safety
    /// `dst` must hold FP32 `[b, h, dst_cap, hd]`, `src` FP32 `[b, h, src_cap, hd]`,
    /// and optional `row_lens` `i32 [b]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_accumulate_kv_prefix_f32(
        &self,
        mut dst: CUdeviceptr,
        mut src: CUdeviceptr,
        b: usize,
        h: usize,
        dst_cap: usize,
        src_cap: usize,
        valid_len: usize,
        hd: usize,
        row_lens: Option<CUdeviceptr>,
    ) -> Result<()> {
        let total = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(valid_len))
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| {
                AppError::InvalidInput("accumulate_kv_prefix_f32 overflow".to_string())
            })?;
        if total == 0 || dst_cap == 0 || src_cap == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("acc_kv.b", b)?;
        let mut h_i = checked_i32("acc_kv.h", h)?;
        let mut dcap_i = checked_i32("acc_kv.dst_cap", dst_cap)?;
        let mut scap_i = checked_i32("acc_kv.src_cap", src_cap)?;
        let mut vlen_i = checked_i32("acc_kv.valid_len", valid_len)?;
        let mut hd_i = checked_i32("acc_kv.hd", hd)?;
        let mut rl_ptr: CUdeviceptr = row_lens.unwrap_or(0);
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut dst),
            param_ptr(&mut src),
            param_ptr(&mut b_i),
            param_ptr(&mut h_i),
            param_ptr(&mut dcap_i),
            param_ptr(&mut scap_i),
            param_ptr(&mut vlen_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut rl_ptr),
        ];
        // SAFETY: Parameter order/types match `accumulate_kv_prefix_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.accumulate_kv_prefix_f32,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Extracts `z_cur[b, j] = p_prefix[b, t0s[b] - 1, j]` (BF16).
    ///
    /// # Safety
    /// `p_prefix` must hold BF16 `[b, t_max, d]`, `t0s` `i32 [b]`, and `z_cur` BF16 `[b, d]`.
    pub unsafe fn launch_gather_prefix_last_bf16(
        &self,
        mut p_prefix: CUdeviceptr,
        mut t0s: CUdeviceptr,
        b: usize,
        t_max: usize,
        d: usize,
        mut z_cur: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(d)
            .ok_or_else(|| AppError::InvalidInput("gather_prefix_last overflow".to_string()))?;
        if total == 0 || t_max == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("gather_prefix_last.b", b)?;
        let mut t_i = checked_i32("gather_prefix_last.t_max", t_max)?;
        let mut d_i = checked_i32("gather_prefix_last.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut p_prefix),
            param_ptr(&mut t0s),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut d_i),
            param_ptr(&mut z_cur),
        ];
        // SAFETY: Parameter order/types match `gather_prefix_last_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.gather_prefix_last_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Scatter-adds `d_p_prefix[b, t0s[b] - 1, j] += d_z_cur[b, j]` (BF16 via FP32 sum).
    ///
    /// # Safety
    /// `d_z_cur` must hold BF16 `[b, d]`, `t0s` `i32 [b]`, and `d_p_prefix` BF16 `[b, t_max, d]`.
    pub unsafe fn launch_scatter_add_prefix_last_bf16(
        &self,
        mut d_z_cur: CUdeviceptr,
        mut t0s: CUdeviceptr,
        b: usize,
        t_max: usize,
        d: usize,
        mut d_p_prefix: CUdeviceptr,
    ) -> Result<()> {
        let total = b.checked_mul(d).ok_or_else(|| {
            AppError::InvalidInput("scatter_add_prefix_last overflow".to_string())
        })?;
        if total == 0 || t_max == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("scatter_add_prefix_last.b", b)?;
        let mut t_i = checked_i32("scatter_add_prefix_last.t_max", t_max)?;
        let mut d_i = checked_i32("scatter_add_prefix_last.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut d_z_cur),
            param_ptr(&mut t0s),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut d_i),
            param_ptr(&mut d_p_prefix),
        ];
        // SAFETY: Parameter order/types match `scatter_add_prefix_last_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.scatter_add_prefix_last_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Runs deterministic Philox row+token prompt-mask dropout (`DualTalker`).
    ///
    /// # Safety
    /// `x` must hold BF16 `[b * t, d]`; optional `prompt_mask`/`drop_mask_out` `u8 [b * t]`;
    /// optional `targets` `i32 [b * t]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_context_dropout_bf16(
        &self,
        mut x: CUdeviceptr,
        prompt_mask: Option<CUdeviceptr>,
        targets: Option<CUdeviceptr>,
        drop_mask_out: Option<CUdeviceptr>,
        b: usize,
        t: usize,
        d: usize,
        mut p: f32,
        mut seed: u64,
        mut step: u64,
        mut offset: u64,
    ) -> Result<()> {
        if b == 0 || t == 0 || d == 0 {
            return Ok(());
        }
        if !p.is_finite() || !(0.0..1.0).contains(&p) {
            return Err(AppError::InvalidInput(format!(
                "context_dropout_bf16: p must be in [0, 1), got {p}"
            )));
        }
        let mut b_i = checked_i32("context_dropout.b", b)?;
        let mut t_i = checked_i32("context_dropout.t", t)?;
        let mut d_i = checked_i32("context_dropout.d", d)?;
        let mut pm_ptr: CUdeviceptr = prompt_mask.unwrap_or(0);
        let mut tgt_ptr: CUdeviceptr = targets.unwrap_or(0);
        let mut dm_ptr: CUdeviceptr = drop_mask_out.unwrap_or(0);
        let q_rows = b
            .checked_mul(t)
            .ok_or_else(|| AppError::InvalidInput("context_dropout rows overflow".to_string()))?;
        let grid_x = q_rows.min(MAX_GRID_STRIDE_X) as u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut pm_ptr),
            param_ptr(&mut tgt_ptr),
            param_ptr(&mut dm_ptr),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut d_i),
            param_ptr(&mut p),
            param_ptr(&mut seed),
            param_ptr(&mut step),
            param_ptr(&mut offset),
        ];
        // SAFETY: Parameter order/types match `context_dropout_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.context_dropout_bf16,
                (grid_x, 1, 1),
                (norm_block_x(d), 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Packs BF16 `[z_mid, p_rollout]` each `[B, M, D]` into `[B, 2*M, D]`.
    ///
    /// # Safety
    /// `z_mid` and `p_rollout` must hold BF16 `[b, m_steps, d]`; `out` BF16 `[b, 2*m_steps, d]`.
    pub unsafe fn launch_pack_multilayer_bf16(
        &self,
        mut z_mid: CUdeviceptr,
        mut p_rollout: CUdeviceptr,
        b: usize,
        m_steps: usize,
        d: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(2)
            .and_then(|v| v.checked_mul(m_steps))
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| AppError::InvalidInput("pack_multilayer overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("pack_multilayer.b", b)?;
        let mut m_i = checked_i32("pack_multilayer.m_steps", m_steps)?;
        let mut d_i = checked_i32("pack_multilayer.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut z_mid),
            param_ptr(&mut p_rollout),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut d_i),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `pack_multilayer_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.pack_multilayer_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Unpacks FP32 `[B, 2*M, D]` gradient into `(d_z_mid, d_p_rollout)` each `[B, M, D]` (`=`).
    ///
    /// # Safety
    /// `d_latents` must hold FP32 `[b, 2*m_steps, d]`; outputs FP32 `[b, m_steps, d]`.
    pub unsafe fn launch_unpack_multilayer_grad(
        &self,
        mut d_latents: CUdeviceptr,
        b: usize,
        m_steps: usize,
        d: usize,
        mut d_z_mid: CUdeviceptr,
        mut d_p_rollout: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(2)
            .and_then(|v| v.checked_mul(m_steps))
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| AppError::InvalidInput("unpack_multilayer_grad overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("unpack_multilayer_grad.b", b)?;
        let mut m_i = checked_i32("unpack_multilayer_grad.m_steps", m_steps)?;
        let mut d_i = checked_i32("unpack_multilayer_grad.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut d_latents),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut d_i),
            param_ptr(&mut d_z_mid),
            param_ptr(&mut d_p_rollout),
        ];
        // SAFETY: Parameter order/types match `unpack_multilayer_grad_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.unpack_multilayer_grad,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Extracts `out[bi, hi, di] = bf16(cache[bi, hi, pos_offsets[bi], di])` from FP32 `StaticKvArena`.
    ///
    /// # Safety
    /// `cache` must hold FP32 `[b, h, cache_cap, hd]`, `pos_offsets` `i32 [b]`,
    /// optional `active` `i32 [b]`, and `out` BF16 `[b, h, hd]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather_kv_pos_f32_to_bf16(
        &self,
        mut cache: CUdeviceptr,
        mut pos_offsets: CUdeviceptr,
        active: Option<CUdeviceptr>,
        b: usize,
        h: usize,
        cache_cap: usize,
        hd: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(h)
            .and_then(|v| v.checked_mul(hd))
            .ok_or_else(|| AppError::InvalidInput("gather_kv_pos overflow".to_string()))?;
        if total == 0 || cache_cap == 0 {
            return Ok(());
        }
        let mut active_ptr: CUdeviceptr = active.unwrap_or(0);
        let mut b_i = checked_i32("gather_kv_pos.b", b)?;
        let mut h_i = checked_i32("gather_kv_pos.h", h)?;
        let mut cap_i = checked_i32("gather_kv_pos.cache_cap", cache_cap)?;
        let mut hd_i = checked_i32("gather_kv_pos.hd", hd)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut cache),
            param_ptr(&mut pos_offsets),
            param_ptr(&mut active_ptr),
            param_ptr(&mut b_i),
            param_ptr(&mut h_i),
            param_ptr(&mut cap_i),
            param_ptr(&mut hd_i),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `gather_kv_pos_f32_to_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.gather_kv_pos_f32_to_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Zeros BF16 `x[bi, ti, di]` for `ti >= clamp(lens[bi], 0, t_max)`.
    ///
    /// # Safety
    /// `x` must hold BF16 `[b, t_max, d]` and `lens` must hold `i32 [b]`.
    pub unsafe fn launch_mask_prefix_rows_bf16(
        &self,
        mut x: CUdeviceptr,
        mut lens: CUdeviceptr,
        b: usize,
        t_max: usize,
        d: usize,
    ) -> Result<()> {
        let total = b
            .checked_mul(t_max)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| AppError::InvalidInput("mask_prefix_rows_bf16 overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("mask_prefix_rows.b", b)?;
        let mut t_i = checked_i32("mask_prefix_rows.t_max", t_max)?;
        let mut d_i = checked_i32("mask_prefix_rows.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut lens),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `mask_prefix_rows_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.mask_prefix_rows_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Zeros BF16 `x[bi, di]` where `active[bi] == 0`.
    ///
    /// # Safety
    /// `x` must hold BF16 `[b, d]` and `active` must hold `i32 [b]`.
    pub unsafe fn launch_mask_active_rows_bf16(
        &self,
        mut x: CUdeviceptr,
        mut active: CUdeviceptr,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b
            .checked_mul(d)
            .ok_or_else(|| AppError::InvalidInput("mask_active_rows_bf16 overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("mask_active_bf16.b", b)?;
        let mut d_i = checked_i32("mask_active_bf16.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut active),
            param_ptr(&mut b_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `mask_active_rows_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.mask_active_rows_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Zeros FP32 `x[bi, di]` where `active[bi] == 0`.
    ///
    /// # Safety
    /// `x` must hold FP32 `[b, d]` and `active` must hold `i32 [b]`.
    pub unsafe fn launch_mask_active_rows_f32(
        &self,
        mut x: CUdeviceptr,
        mut active: CUdeviceptr,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b
            .checked_mul(d)
            .ok_or_else(|| AppError::InvalidInput("mask_active_rows_f32 overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("mask_active_f32.b", b)?;
        let mut d_i = checked_i32("mask_active_f32.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut active),
            param_ptr(&mut b_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `mask_active_rows_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.mask_active_rows_f32,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Multiplies BF16 `src` by device FP32 scalar `*alpha_ptr` into BF16 `dst` (aliasing permitted).
    ///
    /// # Safety
    /// `src` and `dst` must hold `n` BF16 elements; `alpha_ptr` must hold 1 FP32 scalar.
    pub unsafe fn launch_scale_by_f32_ptr_bf16(
        &self,
        mut src: CUdeviceptr,
        mut alpha_ptr: CUdeviceptr,
        n: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut alpha_ptr),
            param_ptr(&mut n_u64),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `scale_by_f32_ptr_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.scale_by_f32_ptr_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Accumulates `dot(a, b)` (BF16 inputs, FP64 reduction) into FP32 `*out` via `atomicAdd` (`+=`).
    ///
    /// # Safety
    /// `a` and `b` must hold `n` BF16 elements; `out` must hold 1 FP32 scalar.
    pub unsafe fn launch_dot_bf16_accum_f32(
        &self,
        mut a: CUdeviceptr,
        mut b: CUdeviceptr,
        n: usize,
        mut out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut a),
            param_ptr(&mut b),
            param_ptr(&mut n_u64),
            param_ptr(&mut out),
        ];
        // SAFETY: Parameter order/types match `dot_bf16_accum_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.dot_bf16_accum_f32,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                f64_red_smem_bytes(),
                &mut params,
            )
        }
    }

    /// Writes `dst_rollout[bi, step_idx, di] = active[bi] ? src_step[bi, di] : 0` (BF16).
    ///
    /// # Safety
    /// `src_step` must hold BF16 `[b, d]`, `active` `i32 [b]`, and `dst_rollout` BF16 `[b, max_steps, d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_scatter_rollout_step_bf16(
        &self,
        mut src_step: CUdeviceptr,
        mut active: CUdeviceptr,
        b: usize,
        max_steps: usize,
        step_idx: usize,
        d: usize,
        mut dst_rollout: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(d)
            .ok_or_else(|| AppError::InvalidInput("scatter_rollout_step overflow".to_string()))?;
        if total == 0 || max_steps == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("scatter_rollout.b", b)?;
        let mut m_i = checked_i32("scatter_rollout.max_steps", max_steps)?;
        let mut s_i = checked_i32("scatter_rollout.step_idx", step_idx)?;
        let mut d_i = checked_i32("scatter_rollout.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src_step),
            param_ptr(&mut active),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut s_i),
            param_ptr(&mut d_i),
            param_ptr(&mut dst_rollout),
        ];
        // SAFETY: Parameter order/types match `scatter_rollout_step_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.scatter_rollout_step_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Adds FP32 `src_rollout[bi, step_idx, di]` into BF16 `dst_step[bi, di]` for active rows; zeros inactive.
    ///
    /// # Safety
    /// `src_rollout` must hold FP32 `[b, max_steps, d]`, `active` `i32 [b]`, and `dst_step` BF16 `[b, d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_gather_add_rollout_step_f32_to_bf16(
        &self,
        mut src_rollout: CUdeviceptr,
        mut active: CUdeviceptr,
        b: usize,
        max_steps: usize,
        step_idx: usize,
        d: usize,
        mut dst_step: CUdeviceptr,
    ) -> Result<()> {
        let total = b.checked_mul(d).ok_or_else(|| {
            AppError::InvalidInput("gather_add_rollout_step overflow".to_string())
        })?;
        if total == 0 || max_steps == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("gather_rollout.b", b)?;
        let mut m_i = checked_i32("gather_rollout.max_steps", max_steps)?;
        let mut s_i = checked_i32("gather_rollout.step_idx", step_idx)?;
        let mut d_i = checked_i32("gather_rollout.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src_rollout),
            param_ptr(&mut active),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut s_i),
            param_ptr(&mut d_i),
            param_ptr(&mut dst_step),
        ];
        // SAFETY: Parameter order/types match `gather_add_rollout_step_f32_to_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.gather_add_rollout_step_f32_to_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Shifts BF16 `z_target [b, t_max, d]` into FP32 `tgt_out [b, out_steps, d]` by per-row `offsets`/`lens`.
    ///
    /// # Safety
    /// `z_target` must hold BF16 `[b, t_max, d]`, `offsets` and `lens` `i32 [b]`,
    /// and `tgt_out` FP32 `[b, out_steps, d]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_build_shifted_targets_f32(
        &self,
        mut z_target: CUdeviceptr,
        mut offsets: CUdeviceptr,
        mut lens: CUdeviceptr,
        b: usize,
        t_max: usize,
        out_steps: usize,
        d: usize,
        mut tgt_out: CUdeviceptr,
    ) -> Result<()> {
        let total = b
            .checked_mul(out_steps)
            .and_then(|v| v.checked_mul(d))
            .ok_or_else(|| {
                AppError::InvalidInput("build_shifted_targets_f32 overflow".to_string())
            })?;
        if total == 0 || t_max == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("shifted_targets.b", b)?;
        let mut t_i = checked_i32("shifted_targets.t_max", t_max)?;
        let mut o_i = checked_i32("shifted_targets.out_steps", out_steps)?;
        let mut d_i = checked_i32("shifted_targets.d", d)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut z_target),
            param_ptr(&mut offsets),
            param_ptr(&mut lens),
            param_ptr(&mut b_i),
            param_ptr(&mut t_i),
            param_ptr(&mut o_i),
            param_ptr(&mut d_i),
            param_ptr(&mut tgt_out),
        ];
        // SAFETY: Parameter order/types match `build_shifted_targets_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.build_shifted_targets_f32,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    // -----------------------------------------------------------------------
    // v0.2.0 launch wrappers: radial glue, ASM-Muon, Weak-SIGReg, PolarReg
    // -----------------------------------------------------------------------

    /// Adds pre-L2 radial gradient into BF16 `d_sum`:
    /// `d_sum[r, j] += (d_l2[r * d_l2_stride + d_l2_offset] / l2_norm[r]) * sum_zh[r, j]`.
    ///
    /// # Safety
    /// `d_sum` and `sum_zh` must hold `rows * dim` BF16 elements; `l2_norm` must hold `rows`
    /// FP32 elements; `d_l2_norm` must cover indices `0..=(rows - 1) * d_l2_stride + d_l2_offset`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_add_radial_grad_bf16(
        &self,
        mut d_sum: CUdeviceptr,
        mut sum_zh: CUdeviceptr,
        mut l2_norm: CUdeviceptr,
        mut d_l2_norm: CUdeviceptr,
        rows: usize,
        dim: usize,
        d_l2_stride: usize,
        d_l2_offset: usize,
    ) -> Result<()> {
        let total = rows
            .checked_mul(dim)
            .ok_or_else(|| AppError::InvalidInput("add_radial_grad_bf16 overflow".to_string()))?;
        if total == 0 {
            return Ok(());
        }
        let mut rows_i = checked_i32("add_radial_grad.rows", rows)?;
        let mut dim_i = checked_i32("add_radial_grad.dim", dim)?;
        let mut stride_i = checked_i32("add_radial_grad.stride", d_l2_stride)?;
        let mut off_i = checked_i32("add_radial_grad.offset", d_l2_offset)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut d_sum),
            param_ptr(&mut sum_zh),
            param_ptr(&mut l2_norm),
            param_ptr(&mut d_l2_norm),
            param_ptr(&mut rows_i),
            param_ptr(&mut dim_i),
            param_ptr(&mut stride_i),
            param_ptr(&mut off_i),
        ];
        // SAFETY: Parameter order/types match `add_radial_grad_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.add_radial_grad_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Writes `dst[bi * max_steps + step_idx] = src[bi]` (FP32 scalar pack).
    ///
    /// # Safety
    /// `src` must hold `b` FP32 elements; `dst` must hold `b * max_steps` FP32 elements.
    pub unsafe fn launch_scatter_rollout_scalar_f32(
        &self,
        mut src: CUdeviceptr,
        b: usize,
        max_steps: usize,
        step_idx: usize,
        mut dst: CUdeviceptr,
    ) -> Result<()> {
        if b == 0 || max_steps == 0 || step_idx >= max_steps {
            return Ok(());
        }
        let mut b_i = checked_i32("scatter_scalar.b", b)?;
        let mut m_i = checked_i32("scatter_scalar.max_steps", max_steps)?;
        let mut s_i = checked_i32("scatter_scalar.step_idx", step_idx)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut src),
            param_ptr(&mut b_i),
            param_ptr(&mut m_i),
            param_ptr(&mut s_i),
            param_ptr(&mut dst),
        ];
        // SAFETY: Parameter order/types match `scatter_rollout_scalar_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.scatter_rollout_scalar_f32,
                (grid_1d_stride(b, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Updates ASM-Muon momentum `m_f32`, writes lookahead `h_f32`, and accumulates `||h||_F^2`.
    /// Caller must zero `h_norm_sq_out` before launching.
    ///
    /// # Safety
    /// `grad_f32`, `m_f32`, `h_f32` must hold `n` FP32 elements; `h_norm_sq_out` must hold 1 FP32 scalar.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_muon_momentum_and_norm_sq(
        &self,
        mut grad_f32: CUdeviceptr,
        mut m_f32: CUdeviceptr,
        mut h_f32: CUdeviceptr,
        n: usize,
        mut momentum: f32,
        nesterov: bool,
        mut h_norm_sq_out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let mut nesterov_i: i32 = i32::from(nesterov);
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut grad_f32),
            param_ptr(&mut m_f32),
            param_ptr(&mut h_f32),
            param_ptr(&mut n_u64),
            param_ptr(&mut momentum),
            param_ptr(&mut nesterov_i),
            param_ptr(&mut h_norm_sq_out),
        ];
        // SAFETY: Parameter order/types match `muon_momentum_and_norm_sq_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.muon_momentum_and_norm_sq,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                f64_red_smem_bytes(),
                &mut params,
            )
        }
    }

    /// Normalizes FP32 `h_f32` by `sqrt(*h_norm_sq_ptr) + 1e-7` and casts to BF16 `x0_bf16`.
    ///
    /// # Safety
    /// `h_f32` must hold `n` FP32 elements; `h_norm_sq_ptr` 1 FP32 scalar; `x0_bf16` `n` BF16 elements.
    pub unsafe fn launch_muon_scale_to_bf16(
        &self,
        mut h_f32: CUdeviceptr,
        mut h_norm_sq_ptr: CUdeviceptr,
        n: usize,
        mut x0_bf16: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut h_f32),
            param_ptr(&mut h_norm_sq_ptr),
            param_ptr(&mut n_u64),
            param_ptr(&mut x0_bf16),
        ];
        // SAFETY: Parameter order/types match `muon_scale_to_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.muon_scale_to_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Accumulates `||x_bf16||_F^2` into FP32 `norm_sq_out` via `atomicAdd` (`+=`).
    ///
    /// # Safety
    /// `x_bf16` must hold `n` BF16 elements; `norm_sq_out` must hold 1 zeroed FP32 scalar.
    pub unsafe fn launch_bf16_norm_sq(
        &self,
        mut x_bf16: CUdeviceptr,
        n: usize,
        mut norm_sq_out: CUdeviceptr,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x_bf16),
            param_ptr(&mut n_u64),
            param_ptr(&mut norm_sq_out),
        ];
        // SAFETY: Parameter order/types match `bf16_norm_sq_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.bf16_norm_sq,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                f64_red_smem_bytes(),
                &mut params,
            )
        }
    }

    /// Explicit angle-scheduled ASM-Muon update with decoupled weight decay and optional BF16 sync.
    ///
    /// # Safety
    /// `param_f32` must hold `n` FP32 elements; `y_bf16` and optional `param_bf16` must hold `n`
    /// BF16 elements; `w_norm_sq_ptr` and `y_norm_sq_ptr` must hold 1 FP32 scalar each.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_asm_muon_update_and_cast_bf16(
        &self,
        mut param_f32: CUdeviceptr,
        param_bf16: Option<CUdeviceptr>,
        mut y_bf16: CUdeviceptr,
        n: usize,
        mut w_norm_sq_ptr: CUdeviceptr,
        mut y_norm_sq_ptr: CUdeviceptr,
        mut theta: f32,
        mut decay_lr_wd: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let mut bf16_ptr: CUdeviceptr = param_bf16.unwrap_or(0);
        let mut write_bf16: i32 = i32::from(param_bf16.is_some());
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut param_f32),
            param_ptr(&mut bf16_ptr),
            param_ptr(&mut y_bf16),
            param_ptr(&mut n_u64),
            param_ptr(&mut w_norm_sq_ptr),
            param_ptr(&mut y_norm_sq_ptr),
            param_ptr(&mut theta),
            param_ptr(&mut decay_lr_wd),
            param_ptr(&mut write_bf16),
        ];
        // SAFETY: Parameter order/types match `asm_muon_update_and_cast_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.asm_muon_update_and_cast_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches the AF-Muon support-aware finite-cap LMO kernel (1 CTA of 128 threads per row).
    ///
    /// # Safety
    /// `param_f32`, `grad_f32`, `m_f32`, and optional `param_bf16` must hold `rows * cols` elems.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_af_muon_vocab_lmo_step_and_cast_bf16(
        &self,
        mut param_f32: CUdeviceptr,
        param_bf16: Option<CUdeviceptr>,
        mut grad_f32: CUdeviceptr,
        mut m_f32: CUdeviceptr,
        rows: usize,
        cols: usize,
        mut momentum: f32,
        nesterov: bool,
        mut cap: f32,
        mut eps: f32,
        mut lr_eff: f32,
        mut decay_lr_wd: f32,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let mut rows_i = rows as i32;
        let mut cols_i = cols as i32;
        let mut nesterov_i = i32::from(nesterov);
        let mut bf16_ptr: CUdeviceptr = param_bf16.unwrap_or(0);
        let mut write_bf16: i32 = i32::from(param_bf16.is_some());
        let block_x = 128u32;
        let smem = (MAX_WARPS_PER_BLOCK * std::mem::size_of::<f64>()) as u32;
        let mut params = [
            param_ptr(&mut param_f32),
            param_ptr(&mut bf16_ptr),
            param_ptr(&mut grad_f32),
            param_ptr(&mut m_f32),
            param_ptr(&mut rows_i),
            param_ptr(&mut cols_i),
            param_ptr(&mut momentum),
            param_ptr(&mut nesterov_i),
            param_ptr(&mut cap),
            param_ptr(&mut eps),
            param_ptr(&mut lr_eff),
            param_ptr(&mut decay_lr_wd),
            param_ptr(&mut write_bf16),
        ];
        // SAFETY: Parameter order/types match `af_muon_vocab_lmo_step_and_cast_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.af_muon_vocab_lmo_step_and_cast_bf16,
                (rows as u32, 1, 1),
                (block_x, 1, 1),
                smem,
                &mut params,
            )
        }
    }

    /// Launches the AF-Muon RMS-normalized 1D/scalar/LoRA update kernel (zero D2H syncs).
    ///
    /// # Safety
    /// `param_f32`, `h_f32`, and optional `param_bf16` must hold `n` elems;
    /// `h_norm_sq_ptr` must hold 1 FP32 scalar populated by `muon_momentum_and_norm_sq_kernel`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_af_muon_rms1d_update_and_cast_bf16(
        &self,
        mut param_f32: CUdeviceptr,
        param_bf16: Option<CUdeviceptr>,
        mut h_f32: CUdeviceptr,
        mut h_norm_sq_ptr: CUdeviceptr,
        n: usize,
        mut eps: f32,
        mut lr_eff: f32,
        mut decay_lr_wd: f32,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_u64 = n as u64;
        let mut bf16_ptr: CUdeviceptr = param_bf16.unwrap_or(0);
        let mut write_bf16: i32 = i32::from(param_bf16.is_some());
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut param_f32),
            param_ptr(&mut bf16_ptr),
            param_ptr(&mut h_f32),
            param_ptr(&mut h_norm_sq_ptr),
            param_ptr(&mut n_u64),
            param_ptr(&mut eps),
            param_ptr(&mut lr_eff),
            param_ptr(&mut decay_lr_wd),
            param_ptr(&mut write_bf16),
        ];
        // SAFETY: Parameter order/types match `af_muon_rms1d_update_and_cast_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.optim_kernels.af_muon_rms1d_update_and_cast_bf16,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Launches the pure-FP32 Weak-SIGReg sketched covariance matching pipeline (`0` FP64).
    /// Accumulates (`+=`) into `d_z`, `loss_out`, and `metrics`.
    ///
    /// # Safety
    /// Device buffers must match FP32 `[n_samples, dim]` (`z`, `d_z`), optional
    /// `u8 [n_samples]` (`valid_mask`), FP32 `[dim, num_slices]` (`dirs`), and optional scalars.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_weak_sigreg_fwd_bwd(
        &self,
        mut z: CUdeviceptr,
        valid_mask: Option<CUdeviceptr>,
        mut dirs: CUdeviceptr,
        n_samples: usize,
        dim: usize,
        num_slices: usize,
        mut loss_scale: f32,
        mut d_z: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if n_samples < 2 || dim == 0 || num_slices == 0 || loss_scale == 0.0 {
            return Ok(());
        }
        let mut n_i = checked_i32("weak_sigreg.n_samples", n_samples)?;
        let mut dim_i = checked_i32("weak_sigreg.dim", dim)?;
        let mut s_i = checked_i32("weak_sigreg.num_slices", num_slices)?;
        let mut mask_ptr: CUdeviceptr = valid_mask.unwrap_or(0);
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);

        let d_hat_elems = dim
            .checked_mul(num_slices)
            .ok_or_else(|| AppError::InvalidInput("weak_sigreg d_hat overflow".to_string()))?;
        let u_elems = n_samples
            .checked_mul(num_slices)
            .ok_or_else(|| AppError::InvalidInput("weak_sigreg u overflow".to_string()))?;
        let e_elems = num_slices
            .checked_mul(num_slices)
            .ok_or_else(|| AppError::InvalidInput("weak_sigreg e_mat overflow".to_string()))?;

        let d_hat = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), d_hat_elems)?;
        let u_buf = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), u_elems)?;
        let e_buf = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), e_elems)?;
        let nv_buf = DeviceBuf::<i32>::alloc_zeroed(Rc::clone(&self.stream), 1)?;

        let mut d_hat_ptr = d_hat.ptr();
        let mut u_ptr = u_buf.ptr();
        let mut e_ptr = e_buf.ptr();
        let mut nv_ptr = nv_buf.ptr();

        // 8a. Normalize dirs columns.
        {
            let grid_s = u32::try_from(num_slices).map_err(|_| {
                AppError::InvalidInput(format!("weak_sigreg num_slices={num_slices} exceeds u32"))
            })?;
            let mut params = [
                param_ptr(&mut dirs),
                param_ptr(&mut dim_i),
                param_ptr(&mut s_i),
                param_ptr(&mut d_hat_ptr),
            ];
            // SAFETY: Parameter order/types match `weak_sigreg_normalize_dirs_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.weak_sigreg_normalize_dirs,
                    (grid_s, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 8b. Project U = sqrt(dim) * Z * D_hat (masked rows zeroed).
        {
            let tiles_s = u32::try_from(num_slices.div_ceil(32)).map_err(|_| {
                AppError::InvalidInput(format!("weak_sigreg tiles_s overflow for S={num_slices}"))
            })?;
            let tiles_n = checked_grid_yz("weak_sigreg.tiles_n", n_samples.div_ceil(32))?;
            #[cfg(feature = "weave-profile")]
            let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
            let mut params = [
                param_ptr(&mut z),
                param_ptr(&mut mask_ptr),
                param_ptr(&mut d_hat_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut s_i),
                param_ptr(&mut u_ptr),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_ptr),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_slices),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_cap),
            ];
            // SAFETY: Parameter order/types match `weak_sigreg_project_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.weak_sigreg_project,
                    (tiles_s, tiles_n, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 8c. Count valid rows and center U in-place.
        {
            let grid_s = u32::try_from(num_slices).map_err(|_| {
                AppError::InvalidInput(format!("weak_sigreg num_slices={num_slices} exceeds u32"))
            })?;
            let mut params = [
                param_ptr(&mut u_ptr),
                param_ptr(&mut mask_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut s_i),
                param_ptr(&mut nv_ptr),
            ];
            // SAFETY: Parameter order/types match `weak_sigreg_center_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.weak_sigreg_center,
                    (grid_s, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 8d. Covariance diff E = Sigma_U - G and loss.
        {
            let tiles_s = checked_grid_yz("weak_sigreg.tiles_s", num_slices.div_ceil(32))?;
            #[cfg(feature = "weave-profile")]
            let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
            let mut params = [
                param_ptr(&mut u_ptr),
                param_ptr(&mut d_hat_ptr),
                param_ptr(&mut nv_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut s_i),
                param_ptr(&mut loss_scale),
                param_ptr(&mut e_ptr),
                param_ptr(&mut loss_ptr),
                param_ptr(&mut metrics_ptr),
                param_ptr(&mut loss_slot),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_ptr),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_slices),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_cap),
            ];
            // SAFETY: Parameter order/types match `weak_sigreg_cov_diff_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.weak_sigreg_cov_diff,
                    (tiles_s, tiles_s, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 8e. Backward d_z += coeff * (U_bar @ E) @ D_hat^T.
        {
            let tiles_r = u32::try_from(n_samples.div_ceil(16)).map_err(|_| {
                AppError::InvalidInput(format!("weak_sigreg tiles_r overflow for N={n_samples}"))
            })?;
            let tiles_d = checked_grid_yz("weak_sigreg.tiles_d", dim.div_ceil(32))?;
            #[cfg(feature = "weave-profile")]
            let (mut w_ptr, mut w_slices, mut w_cap) = self.weave_kernel_args();
            let mut params = [
                param_ptr(&mut u_ptr),
                param_ptr(&mut e_ptr),
                param_ptr(&mut d_hat_ptr),
                param_ptr(&mut mask_ptr),
                param_ptr(&mut nv_ptr),
                param_ptr(&mut n_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut s_i),
                param_ptr(&mut loss_scale),
                param_ptr(&mut d_z),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_ptr),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_slices),
                #[cfg(feature = "weave-profile")]
                param_ptr(&mut w_cap),
            ];
            // SAFETY: Parameter order/types match `weak_sigreg_bwd_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.weak_sigreg_bwd,
                    (tiles_r, tiles_d, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        Ok(())
    }

    /// Launches a Thrust-free power-of-2 bitonic sort on `(keys: f32, vals: u32)` ascending.
    ///
    /// # Safety
    /// `keys` and `vals` must each hold `n_pad` elements where `n_pad` is a power of two.
    pub unsafe fn launch_bitonic_sort_f32_u32(
        &self,
        mut keys: CUdeviceptr,
        mut vals: CUdeviceptr,
        n_pad: usize,
    ) -> Result<()> {
        if n_pad <= 1 {
            return Ok(());
        }
        if !n_pad.is_power_of_two() {
            return Err(AppError::InvalidInput(format!(
                "bitonic sort requires power-of-2 length, got {n_pad}"
            )));
        }
        let mut n_u32 = u32::try_from(n_pad)
            .map_err(|_| AppError::InvalidInput(format!("bitonic n_pad={n_pad} exceeds u32")))?;
        let block_x = 256u32;
        let grid_x = grid_1d_stride(n_pad, block_x);
        let mut k = 2u32;
        while k <= n_u32 {
            let mut j = k >> 1;
            while j > 0 {
                let mut params = [
                    param_ptr(&mut keys),
                    param_ptr(&mut vals),
                    param_ptr(&mut n_u32),
                    param_ptr(&mut j),
                    param_ptr(&mut k),
                ];
                // SAFETY: Parameter order/types match `bitonic_sort_f32_u32_step_kernel`.
                unsafe {
                    launch_kernel(
                        &self.stream,
                        self.loss_kernels.bitonic_sort_f32_u32_step,
                        (grid_x, 1, 1),
                        (block_x, 1, 1),
                        0,
                        &mut params,
                    )
                }?;
                j >>= 1;
            }
            if k == n_u32 {
                break;
            }
            k <<= 1;
        }
        Ok(())
    }

    /// Launches pure-FP32 PolarReg directional marginal pipeline using host-provided
    /// `sub_orig` (`i32 [m]`, exact `even_indices_capped`) and `q_grid` (`f32 [k_pairs]`).
    /// Accumulates (`+=`) into `d_z`, `loss_out`, and `metrics`.
    ///
    /// # Safety
    /// `z` and `d_z` must hold FP32 `[n_samples, dim]`; `sub_orig` `i32 [m]`; `q_grid` FP32 `[m*(m-1)/2]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_polarreg_dir_fwd_bwd(
        &self,
        mut z: CUdeviceptr,
        mut sub_orig: CUdeviceptr,
        mut q_grid: CUdeviceptr,
        m: usize,
        dim: usize,
        mut loss_scale: f32,
        mut d_z: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if m < 2 || dim < 2 || loss_scale == 0.0 {
            return Ok(());
        }
        let k_pairs = m * (m - 1) / 2;
        let n_pad = k_pairs.next_power_of_two();
        let mut m_i = checked_i32("polarreg_dir.m", m)?;
        let mut dim_i = checked_i32("polarreg_dir.dim", dim)?;
        let mut kp_i = checked_i32("polarreg_dir.k_pairs", k_pairs)?;
        let mut npad_i = checked_i32("polarreg_dir.n_pad", n_pad)?;
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);

        let z_u = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), m * dim)?;
        let norms = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), m)?;
        let keys = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), n_pad)?;
        let vals = DeviceBuf::<u32>::alloc(Rc::clone(&self.stream), n_pad)?;
        let pair_p = DeviceBuf::<u16>::alloc(Rc::clone(&self.stream), k_pairs)?;
        let pair_q = DeviceBuf::<u16>::alloc(Rc::clone(&self.stream), k_pairs)?;
        let d_zu = DeviceBuf::<f32>::alloc_zeroed(Rc::clone(&self.stream), m * dim)?;

        let mut z_u_ptr = z_u.ptr();
        let mut norms_ptr = norms.ptr();
        let mut keys_ptr = keys.ptr();
        let mut vals_ptr = vals.ptr();
        let mut pp_ptr = pair_p.ptr();
        let mut pq_ptr = pair_q.ptr();
        let mut d_zu_ptr = d_zu.ptr();

        // 9a. Gather + L2-normalize.
        {
            let grid_m = u32::try_from(m)
                .map_err(|_| AppError::InvalidInput(format!("polarreg_dir m={m} exceeds u32")))?;
            let mut params = [
                param_ptr(&mut z),
                param_ptr(&mut sub_orig),
                param_ptr(&mut m_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut z_u_ptr),
                param_ptr(&mut norms_ptr),
            ];
            // SAFETY: Parameter order/types match `polarreg_norm_gather_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_norm_gather,
                    (grid_m, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 9b. Pairwise dots + sentinel padding.
        {
            let block_x = 256u32;
            let mut params = [
                param_ptr(&mut z_u_ptr),
                param_ptr(&mut m_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut kp_i),
                param_ptr(&mut npad_i),
                param_ptr(&mut keys_ptr),
                param_ptr(&mut vals_ptr),
                param_ptr(&mut pp_ptr),
                param_ptr(&mut pq_ptr),
            ];
            // SAFETY: Parameter order/types match `polarreg_pairwise_dots_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_pairwise_dots,
                    (grid_1d_stride(n_pad, block_x), 1, 1),
                    (block_x, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 9c. Thrust-free bitonic sort.
        // SAFETY: `keys` and `vals` hold `n_pad` elements (power of two).
        unsafe { self.launch_bitonic_sort_f32_u32(keys_ptr, vals_ptr, n_pad)? };

        // 9d. Directional MSE loss + symmetric gradient scatter.
        {
            let grid_k = k_pairs.div_ceil(256).clamp(1, 1024) as u32;
            let mut params = [
                param_ptr(&mut keys_ptr),
                param_ptr(&mut vals_ptr),
                param_ptr(&mut pp_ptr),
                param_ptr(&mut pq_ptr),
                param_ptr(&mut q_grid),
                param_ptr(&mut z_u_ptr),
                param_ptr(&mut kp_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut loss_scale),
                param_ptr(&mut d_zu_ptr),
                param_ptr(&mut loss_ptr),
                param_ptr(&mut metrics_ptr),
                param_ptr(&mut loss_slot),
            ];
            // SAFETY: Parameter order/types match `polarreg_dir_mse_grad_scatter_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_dir_mse_grad_scatter,
                    (grid_k, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 9e. L2-norm backward accumulated into `d_z`.
        {
            let grid_m = u32::try_from(m)
                .map_err(|_| AppError::InvalidInput(format!("polarreg_dir m={m} exceeds u32")))?;
            let mut params = [
                param_ptr(&mut d_zu_ptr),
                param_ptr(&mut z_u_ptr),
                param_ptr(&mut norms_ptr),
                param_ptr(&mut sub_orig),
                param_ptr(&mut m_i),
                param_ptr(&mut dim_i),
                param_ptr(&mut d_z),
            ];
            // SAFETY: Parameter order/types match `polarreg_dir_l2_bwd_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_dir_l2_bwd,
                    (grid_m, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        Ok(())
    }

    /// Launches pure-FP32 PolarReg radial marginal pipeline using host-provided
    /// `sub_orig` (`i32 [m]`, exact `even_indices_capped`) and `q_grid` (`f32 [m]`).
    /// Accumulates (`+=`) into `d_norms_all`, `loss_out`, and `metrics`.
    ///
    /// # Safety
    /// `norms_all` and `d_norms_all` must hold FP32 `[n_samples]`; `sub_orig` `i32 [m]`;
    /// `q_grid` FP32 `[m]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_polarreg_radial_fwd_bwd(
        &self,
        mut norms_all: CUdeviceptr,
        mut sub_orig: CUdeviceptr,
        mut q_grid: CUdeviceptr,
        m: usize,
        mut loss_scale: f32,
        mut d_norms_all: CUdeviceptr,
        loss_out: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if m < 2 || loss_scale == 0.0 {
            return Ok(());
        }
        let n_pad = m.next_power_of_two();
        let mut m_i = checked_i32("polarreg_radial.m", m)?;
        let mut npad_i = checked_i32("polarreg_radial.n_pad", n_pad)?;
        let mut loss_ptr: CUdeviceptr = loss_out.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);

        let keys = DeviceBuf::<f32>::alloc(Rc::clone(&self.stream), n_pad)?;
        let vals = DeviceBuf::<u32>::alloc(Rc::clone(&self.stream), n_pad)?;
        let mut keys_ptr = keys.ptr();
        let mut vals_ptr = vals.ptr();

        // 9f. Gather norms + sentinel padding.
        {
            let block_x = 256u32;
            let mut params = [
                param_ptr(&mut norms_all),
                param_ptr(&mut sub_orig),
                param_ptr(&mut m_i),
                param_ptr(&mut npad_i),
                param_ptr(&mut keys_ptr),
                param_ptr(&mut vals_ptr),
            ];
            // SAFETY: Parameter order/types match `polarreg_radial_gather_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_radial_gather,
                    (grid_1d_stride(n_pad, block_x), 1, 1),
                    (block_x, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        // 9c. Thrust-free bitonic sort.
        // SAFETY: `keys` and `vals` hold `n_pad` elements (power of two).
        unsafe { self.launch_bitonic_sort_f32_u32(keys_ptr, vals_ptr, n_pad)? };

        // 9g. Radial MSE loss + gradient scatter.
        {
            let grid_m = m.div_ceil(256).clamp(1, 4) as u32;
            let mut params = [
                param_ptr(&mut keys_ptr),
                param_ptr(&mut vals_ptr),
                param_ptr(&mut q_grid),
                param_ptr(&mut sub_orig),
                param_ptr(&mut m_i),
                param_ptr(&mut loss_scale),
                param_ptr(&mut d_norms_all),
                param_ptr(&mut loss_ptr),
                param_ptr(&mut metrics_ptr),
                param_ptr(&mut loss_slot),
            ];
            // SAFETY: Parameter order/types match `polarreg_radial_mse_grad_scatter_kernel`.
            unsafe {
                launch_kernel(
                    &self.stream,
                    self.loss_kernels.polarreg_radial_mse_grad_scatter,
                    (grid_m, 1, 1),
                    (256, 1, 1),
                    0,
                    &mut params,
                )
            }?;
        }

        Ok(())
    }

    /// Adds FP32 `emb[step_idx, :]` to active rows of `jepa_f16_t z_in [b, d]`.
    ///
    /// # Safety
    /// `z_in` must hold `b * d` half/BF16 elements; `emb` must cover `(step_idx + 1) * d` FP32
    /// elements; optional `active` must hold `b` `i32` flags.
    pub unsafe fn launch_step_emb_add_bf16(
        &self,
        mut z_in: CUdeviceptr,
        mut emb: CUdeviceptr,
        active: Option<CUdeviceptr>,
        b: usize,
        d: usize,
        step_idx: usize,
    ) -> Result<()> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut active_ptr: CUdeviceptr = active.unwrap_or(0);
        let mut b_i = checked_i32("step_emb_add_bf16.b", b)?;
        let mut d_i = checked_i32("step_emb_add_bf16.d", d)?;
        let mut s_i = checked_i32("step_emb_add_bf16.step_idx", step_idx)?;
        let total = b
            .checked_mul(d)
            .ok_or_else(|| AppError::InvalidInput("step_emb_add_bf16 size overflow".to_string()))?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut z_in),
            param_ptr(&mut emb),
            param_ptr(&mut active_ptr),
            param_ptr(&mut b_i),
            param_ptr(&mut d_i),
            param_ptr(&mut s_i),
        ];
        // SAFETY: Parameter order/types match `step_emb_add_bf16_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.step_emb_add_bf16,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Accumulates `sum_{b active} d_z_mod[b, d]` into FP32 `d_emb[step_idx, d]`.
    ///
    /// # Safety
    /// `d_z_mod` must hold `b * d` half/BF16 elements; `d_emb` must cover `(step_idx + 1) * d`
    /// FP32 elements; optional `active` must hold `b` `i32` flags.
    pub unsafe fn launch_step_emb_grad_reduce_f32(
        &self,
        mut d_z_mod: CUdeviceptr,
        active: Option<CUdeviceptr>,
        mut d_emb: CUdeviceptr,
        b: usize,
        d: usize,
        step_idx: usize,
    ) -> Result<()> {
        if b == 0 || d == 0 {
            return Ok(());
        }
        let mut active_ptr: CUdeviceptr = active.unwrap_or(0);
        let mut b_i = checked_i32("step_emb_grad_reduce_f32.b", b)?;
        let mut d_i = checked_i32("step_emb_grad_reduce_f32.d", d)?;
        let mut s_i = checked_i32("step_emb_grad_reduce_f32.step_idx", step_idx)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut d_z_mod),
            param_ptr(&mut active_ptr),
            param_ptr(&mut d_emb),
            param_ptr(&mut b_i),
            param_ptr(&mut d_i),
            param_ptr(&mut s_i),
        ];
        // SAFETY: Parameter order/types match `step_emb_grad_reduce_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.step_emb_grad_reduce_f32,
                (grid_1d_stride(d, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Concatenates `[z_q, p0, p0 - z_q]` in strict FP32 (`[b, 3*d]`).
    ///
    /// # Safety
    /// `p_prefix` must hold `[b, t_max, d]` half/BF16, `t0s` `[b]` `i32`, `p_rollout`
    /// `[b, max_steps, d]` half/BF16, `feat` `[b, 3*d]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_inv_dyn_concat_f32(
        &self,
        mut p_prefix: CUdeviceptr,
        mut t0s: CUdeviceptr,
        mut p_rollout: CUdeviceptr,
        mut feat: CUdeviceptr,
        b: usize,
        t_max: usize,
        max_steps: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 || t_max == 0 || max_steps == 0 || d == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("inv_dyn_concat_f32.b", b)?;
        let mut tmax_i = checked_i32("inv_dyn_concat_f32.t_max", t_max)?;
        let mut msteps_i = checked_i32("inv_dyn_concat_f32.max_steps", max_steps)?;
        let mut d_i = checked_i32("inv_dyn_concat_f32.d", d)?;
        let total = b.checked_mul(d).ok_or_else(|| {
            AppError::InvalidInput("inv_dyn_concat_f32 size overflow".to_string())
        })?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut p_prefix),
            param_ptr(&mut t0s),
            param_ptr(&mut p_rollout),
            param_ptr(&mut feat),
            param_ptr(&mut b_i),
            param_ptr(&mut tmax_i),
            param_ptr(&mut msteps_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `inv_dyn_concat_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.inv_dyn_concat_f32,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Splits FP32 `d_feat = [d0, d1, d2]` into `d_p_prefix[b, t0[b]-1, :] += d0 - d2`
    /// and `d_p_rollout[b, 0, :] += d1 + d2`.
    ///
    /// # Safety
    /// `d_feat` must hold `[b, 3*d]` FP32, `t0s` `[b]` `i32`, `d_p_prefix` `[b, t_max, d]` FP32,
    /// `d_p_rollout` `[b, max_steps, d]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_inv_dyn_split_grad_f32(
        &self,
        mut d_feat: CUdeviceptr,
        mut t0s: CUdeviceptr,
        mut d_p_prefix: CUdeviceptr,
        mut d_p_rollout: CUdeviceptr,
        b: usize,
        t_max: usize,
        max_steps: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 || t_max == 0 || max_steps == 0 || d == 0 {
            return Ok(());
        }
        let mut b_i = checked_i32("inv_dyn_split_grad_f32.b", b)?;
        let mut tmax_i = checked_i32("inv_dyn_split_grad_f32.t_max", t_max)?;
        let mut msteps_i = checked_i32("inv_dyn_split_grad_f32.max_steps", max_steps)?;
        let mut d_i = checked_i32("inv_dyn_split_grad_f32.d", d)?;
        let total = b.checked_mul(d).ok_or_else(|| {
            AppError::InvalidInput("inv_dyn_split_grad_f32 size overflow".to_string())
        })?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut d_feat),
            param_ptr(&mut t0s),
            param_ptr(&mut d_p_prefix),
            param_ptr(&mut d_p_rollout),
            param_ptr(&mut b_i),
            param_ptr(&mut tmax_i),
            param_ptr(&mut msteps_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `inv_dyn_split_grad_f32_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.inv_dyn_split_grad_f32,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 SiLU forward.
    ///
    /// # Safety
    /// `x` and `y` must hold `n` FP32 elements.
    pub unsafe fn launch_silu_f32_fwd(
        &self,
        mut x: CUdeviceptr,
        mut y: CUdeviceptr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = checked_i32("silu_f32_fwd.n", n)?;
        let block_x = 256u32;
        let mut params = [param_ptr(&mut x), param_ptr(&mut y), param_ptr(&mut n_i)];
        // SAFETY: Parameter order/types match `silu_f32_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.silu_f32_fwd,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 SiLU backward.
    ///
    /// # Safety
    /// `x`, `dy`, and `dx` must hold `n` FP32 elements.
    pub unsafe fn launch_silu_f32_bwd(
        &self,
        mut x: CUdeviceptr,
        mut dy: CUdeviceptr,
        mut dx: CUdeviceptr,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let mut n_i = checked_i32("silu_f32_bwd.n", n)?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut dy),
            param_ptr(&mut dx),
            param_ptr(&mut n_i),
        ];
        // SAFETY: Parameter order/types match `silu_f32_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.silu_f32_bwd,
                (grid_1d_stride(n, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 RMSNorm forward with FP64 row reduction.
    ///
    /// # Safety
    /// `x` and `out` must hold `[rows, d]` FP32; `w` `[d]` FP32; `inv_rms` `[rows]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_f32_fwd(
        &self,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        mut out: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
        rows: usize,
        d: usize,
        mut eps: f32,
    ) -> Result<()> {
        if rows == 0 || d == 0 {
            return Ok(());
        }
        let mut rows_i = checked_i32("rmsnorm_f32_fwd.rows", rows)?;
        let mut d_i = checked_i32("rmsnorm_f32_fwd.d", d)?;
        let grid_x = rows.clamp(1, 1024) as u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut out),
            param_ptr(&mut inv_rms),
            param_ptr(&mut rows_i),
            param_ptr(&mut d_i),
            param_ptr(&mut eps),
        ];
        // SAFETY: Parameter order/types match `rmsnorm_f32_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.rmsnorm_f32_fwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 RMSNorm backward (overwrites `dx`, accumulates `+=` into optional `dw`).
    ///
    /// # Safety
    /// `dout`, `x`, and `dx` must hold `[rows, d]` FP32; `w` and optional `dw` `[d]` FP32;
    /// `inv_rms` `[rows]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_rmsnorm_f32_bwd(
        &self,
        mut dout: CUdeviceptr,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        mut inv_rms: CUdeviceptr,
        mut dx: CUdeviceptr,
        dw: Option<CUdeviceptr>,
        rows: usize,
        d: usize,
    ) -> Result<()> {
        if rows == 0 || d == 0 {
            return Ok(());
        }
        let mut dw_ptr: CUdeviceptr = dw.unwrap_or(0);
        let mut rows_i = checked_i32("rmsnorm_f32_bwd.rows", rows)?;
        let mut d_i = checked_i32("rmsnorm_f32_bwd.d", d)?;
        let grid_x = rows.clamp(1, 1024) as u32;
        let mut params = [
            param_ptr(&mut dout),
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut inv_rms),
            param_ptr(&mut dx),
            param_ptr(&mut dw_ptr),
            param_ptr(&mut rows_i),
            param_ptr(&mut d_i),
        ];
        // SAFETY: Parameter order/types match `rmsnorm_f32_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.rmsnorm_f32_bwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 linear forward: `out = x @ w^T` (`x: [rows, in_f]`, `w: [out_f, in_f]`).
    ///
    /// # Safety
    /// Buffers must hold their documented FP32 dimensions.
    pub unsafe fn launch_linear_f32_fwd(
        &self,
        mut x: CUdeviceptr,
        mut w: CUdeviceptr,
        mut out: CUdeviceptr,
        rows: usize,
        out_f: usize,
        in_f: usize,
    ) -> Result<()> {
        if rows == 0 || out_f == 0 || in_f == 0 {
            return Ok(());
        }
        let mut rows_i = checked_i32("linear_f32_fwd.rows", rows)?;
        let mut out_i = checked_i32("linear_f32_fwd.out_f", out_f)?;
        let mut in_i = checked_i32("linear_f32_fwd.in_f", in_f)?;
        let total = rows
            .checked_mul(out_f)
            .ok_or_else(|| AppError::InvalidInput("linear_f32_fwd size overflow".to_string()))?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut x),
            param_ptr(&mut w),
            param_ptr(&mut out),
            param_ptr(&mut rows_i),
            param_ptr(&mut out_i),
            param_ptr(&mut in_i),
        ];
        // SAFETY: Parameter order/types match `linear_f32_fwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.linear_f32_fwd,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 linear backward w.r.t. input: `dx = dout @ w` (overwrites `dx`).
    ///
    /// # Safety
    /// Buffers must hold their documented FP32 dimensions.
    pub unsafe fn launch_linear_f32_bwd_dx(
        &self,
        mut dout: CUdeviceptr,
        mut w: CUdeviceptr,
        mut dx: CUdeviceptr,
        rows: usize,
        out_f: usize,
        in_f: usize,
    ) -> Result<()> {
        if rows == 0 || out_f == 0 || in_f == 0 {
            return Ok(());
        }
        let mut rows_i = checked_i32("linear_f32_bwd_dx.rows", rows)?;
        let mut out_i = checked_i32("linear_f32_bwd_dx.out_f", out_f)?;
        let mut in_i = checked_i32("linear_f32_bwd_dx.in_f", in_f)?;
        let total = rows
            .checked_mul(in_f)
            .ok_or_else(|| AppError::InvalidInput("linear_f32_bwd_dx size overflow".to_string()))?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut dout),
            param_ptr(&mut w),
            param_ptr(&mut dx),
            param_ptr(&mut rows_i),
            param_ptr(&mut out_i),
            param_ptr(&mut in_i),
        ];
        // SAFETY: Parameter order/types match `linear_f32_bwd_dx_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.linear_f32_bwd_dx,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Strict FP32 linear backward w.r.t. weight: `dw += dout^T @ x`.
    ///
    /// # Safety
    /// Buffers must hold their documented FP32 dimensions.
    pub unsafe fn launch_linear_f32_bwd_dw(
        &self,
        mut dout: CUdeviceptr,
        mut x: CUdeviceptr,
        mut dw: CUdeviceptr,
        rows: usize,
        out_f: usize,
        in_f: usize,
    ) -> Result<()> {
        if rows == 0 || out_f == 0 || in_f == 0 {
            return Ok(());
        }
        let mut rows_i = checked_i32("linear_f32_bwd_dw.rows", rows)?;
        let mut out_i = checked_i32("linear_f32_bwd_dw.out_f", out_f)?;
        let mut in_i = checked_i32("linear_f32_bwd_dw.in_f", in_f)?;
        let total = out_f
            .checked_mul(in_f)
            .ok_or_else(|| AppError::InvalidInput("linear_f32_bwd_dw size overflow".to_string()))?;
        let block_x = 256u32;
        let mut params = [
            param_ptr(&mut dout),
            param_ptr(&mut x),
            param_ptr(&mut dw),
            param_ptr(&mut rows_i),
            param_ptr(&mut out_i),
            param_ptr(&mut in_i),
        ];
        // SAFETY: Parameter order/types match `linear_f32_bwd_dw_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.linear_f32_bwd_dw,
                (grid_1d_stride(total, block_x), 1, 1),
                (block_x, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Fused linear dot + bias + stable masked BCEWithLogits for `HaltingHead`.
    /// Writes optional `out_logits`, accumulates `+=` into `d_p_step` (active rows only),
    /// `d_w`, `d_b`, and unscaled `lambda_halt * mean_bce` into optional `metrics[metric_loss_slot]`.
    ///
    /// # Safety
    /// `p_step` and optional `d_p_step` must hold `[rows, d]` FP32; `w` and optional `d_w` `[d]`
    /// FP32; `b` and optional `d_b` `[1]` FP32; `targets` `[rows]` FP32; optional `mask` `[rows]`
    /// `u8`; optional `out_logits` `[rows]` FP32.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_halting_bce_fwd_bwd(
        &self,
        mut p_step: CUdeviceptr,
        mut w: CUdeviceptr,
        mut b: CUdeviceptr,
        mut targets: CUdeviceptr,
        mask: Option<CUdeviceptr>,
        rows: usize,
        d: usize,
        active_count: usize,
        mut lambda_halt: f32,
        mut grad_scale: f32,
        out_logits: Option<CUdeviceptr>,
        d_p_step: Option<CUdeviceptr>,
        d_w: Option<CUdeviceptr>,
        d_b: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if rows == 0 || d == 0 {
            return Ok(());
        }
        let mut mask_ptr: CUdeviceptr = mask.unwrap_or(0);
        let mut rows_i = checked_i32("halting_bce_fwd_bwd.rows", rows)?;
        let mut d_i = checked_i32("halting_bce_fwd_bwd.d", d)?;
        let mut active_i = checked_i32("halting_bce_fwd_bwd.active_count", active_count)?;
        let mut out_logits_ptr: CUdeviceptr = out_logits.unwrap_or(0);
        let mut d_p_ptr: CUdeviceptr = d_p_step.unwrap_or(0);
        let mut d_w_ptr: CUdeviceptr = d_w.unwrap_or(0);
        let mut d_b_ptr: CUdeviceptr = d_b.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let grid_x = rows.clamp(1, 1024) as u32;
        let mut params = [
            param_ptr(&mut p_step),
            param_ptr(&mut w),
            param_ptr(&mut b),
            param_ptr(&mut targets),
            param_ptr(&mut mask_ptr),
            param_ptr(&mut rows_i),
            param_ptr(&mut d_i),
            param_ptr(&mut active_i),
            param_ptr(&mut lambda_halt),
            param_ptr(&mut grad_scale),
            param_ptr(&mut out_logits_ptr),
            param_ptr(&mut d_p_ptr),
            param_ptr(&mut d_w_ptr),
            param_ptr(&mut d_b_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `halting_bce_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.halting_bce_fwd_bwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Fused bias add + masked softmax CE (`ignore = 0xFFFF`, `2 <= c <= 1024`).
    /// Accumulates unscaled `lambda_inv * mean_ce` into optional `metrics[metric_loss_slot]`.
    ///
    /// # Safety
    /// `logits`, optional `out_logits`, and optional `d_logits` must hold `[rows, c]` FP32;
    /// `bias` and optional `d_bias` `[c]` FP32; `labels` `[rows]` `u16`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_small_ce_bias_fwd_bwd(
        &self,
        mut logits: CUdeviceptr,
        mut bias: CUdeviceptr,
        mut labels: CUdeviceptr,
        rows: usize,
        c: usize,
        valid_count: usize,
        mut lambda_inv: f32,
        mut grad_scale: f32,
        out_logits: Option<CUdeviceptr>,
        d_logits: Option<CUdeviceptr>,
        d_bias: Option<CUdeviceptr>,
        metrics_dev: Option<&MetricsDevBuf>,
        metric_loss_slot: Option<MetricSlot>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if !(2..=1024).contains(&c) {
            return Err(AppError::InvalidInput(format!(
                "small_ce_bias_fwd_bwd requires 2 <= classes <= 1024, got {c}"
            )));
        }
        let mut rows_i = checked_i32("small_ce_bias_fwd_bwd.rows", rows)?;
        let mut c_i = checked_i32("small_ce_bias_fwd_bwd.c", c)?;
        let mut valid_i = checked_i32("small_ce_bias_fwd_bwd.valid_count", valid_count)?;
        let mut out_logits_ptr: CUdeviceptr = out_logits.unwrap_or(0);
        let mut d_logits_ptr: CUdeviceptr = d_logits.unwrap_or(0);
        let mut d_bias_ptr: CUdeviceptr = d_bias.unwrap_or(0);
        let mut metrics_ptr: CUdeviceptr = metrics_dev.map(MetricsDevBuf::device_ptr).unwrap_or(0);
        let mut loss_slot = metric_slot_i32(metric_loss_slot);
        let grid_x = rows.clamp(1, 1024) as u32;
        let mut params = [
            param_ptr(&mut logits),
            param_ptr(&mut bias),
            param_ptr(&mut labels),
            param_ptr(&mut rows_i),
            param_ptr(&mut c_i),
            param_ptr(&mut valid_i),
            param_ptr(&mut lambda_inv),
            param_ptr(&mut grad_scale),
            param_ptr(&mut out_logits_ptr),
            param_ptr(&mut d_logits_ptr),
            param_ptr(&mut d_bias_ptr),
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut loss_slot),
        ];
        // SAFETY: Parameter order/types match `small_ce_bias_fwd_bwd_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.small_ce_bias_fwd_bwd,
                (grid_x, 1, 1),
                (256, 1, 1),
                0,
                &mut params,
            )
        }
    }

    /// Zero-sync scalar increment for a device `MetricsDevBuf` slot.
    ///
    /// # Safety
    /// Caller ensures `slot` is in bounds of `metrics_dev`.
    pub unsafe fn launch_metrics_add_scalar(
        &self,
        metrics_dev: &MetricsDevBuf,
        slot: MetricSlot,
        mut val: f32,
    ) -> Result<()> {
        let mut metrics_ptr = metrics_dev.device_ptr();
        let mut slot_i = metric_slot_i32(Some(slot));
        let mut params = [
            param_ptr(&mut metrics_ptr),
            param_ptr(&mut slot_i),
            param_ptr(&mut val),
        ];
        // SAFETY: Parameter order/types match `metrics_add_scalar_kernel`.
        unsafe {
            launch_kernel(
                &self.stream,
                self.loss_kernels.metrics_add_scalar,
                (1, 1, 1),
                (1, 1, 1),
                0,
                &mut params,
            )
        }
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        // Synchronize stream before Rust drops `kv_arena`, `act_arena`, `metrics`,
        // `workspace`, `modules`, `cublas_lt`, `stream`, and `ctx` in declaration order.
        let _ = self.stream.synchronize();
    }
}
