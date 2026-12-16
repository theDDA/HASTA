// CUDA 12.4+ conditional WHILE nodes for device-side BiCGSTAB convergence.
// Built by _cuda_graph_cond.py with nvcc -rdc=true and cudadevrt.

#include <cuda_runtime.h>

// ---------------------------------------------------------------------------
// Error plumbing: C callers get an int status + a last-error string.
// ---------------------------------------------------------------------------
static cudaError_t g_last_err = cudaSuccess;
// Application-specific error text; cleared by each failing runtime call.
static const char* g_last_msg = nullptr;

extern "C" const char* condgraph_last_error() {
    return g_last_msg ? g_last_msg : cudaGetErrorString(g_last_err);
}

#define CK(call)                                   \
    do {                                           \
        cudaError_t _e = (call);                   \
        if (_e != cudaSuccess) {                   \
            g_last_err = _e;                       \
            g_last_msg = nullptr;                  \
            return (int)_e;                        \
        }                                          \
    } while (0)

// ---------------------------------------------------------------------------
// Device kernels
// ---------------------------------------------------------------------------

// Conditional-node connectivity probe.
__global__ void demo_while_kernel(cudaGraphConditionalHandle handle, int* count) {
    int c = *count - 1;
    *count = c;
    cudaGraphSetConditional(handle, c > 0 ? 1u : 0u);
}

// Single-thread convergence setter. pre resets the per-step iteration state.
// Status bits: 1 NaN, 2 iteration limit, 4 floored rho, 8 small previous rho.
// Unconverged breakdowns stop capture replay and request eager recovery.
__global__ void set_cond_track_kernel(
        cudaGraphConditionalHandle handle,
        const double* r_sqnorm,
        const double* threshold_sq,
        double* bd_thresh_sq,
        const double* rho_prev,
        const int* rho_bd,
        int* k,
        int maxiter,
        int* iters_ring,
        const long long* counter,
        int* attention,
        int* status_ring,
        double eps_breakdown,
        int pre) {
    double rs = *r_sqnorm;
    double th = *threshold_sq;
    long long idx = *counter;
    int nan = (rs != rs) ? 1 : 0;
    int converged = (!nan && rs <= th) ? 1 : 0;

    if (pre) {
        *k = 0;
        // Reset the breakdown floor and status for this step.
        *bd_thresh_sq = eps_breakdown * rs;
        status_ring[idx] = 0;
        if (nan) {
            attention[0] = 1;
            status_ring[idx] |= 1;
            iters_ring[idx] = 0;
            cudaGraphSetConditional(handle, 0u);
            return;
        }
        if (converged) {
            iters_ring[idx] = 0;
            cudaGraphSetConditional(handle, 0u);
        } else {
            cudaGraphSetConditional(handle, 1u);
        }
        return;
    }

    int kk = *k + 1;
    *k = kk;
    int cont = (!converged) && (kk < maxiter);
    if (nan) {
        attention[0] = 1;
        status_ring[idx] |= 1;
        iters_ring[idx] = kk;
        cont = 0;
    } else if (converged) {
        iters_ring[idx] = kk;
    } else {
        int st = 0;
        if (*rho_bd > 0) st |= 4;
        double rp2 = rho_prev[0] * rho_prev[0] + rho_prev[1] * rho_prev[1];
        if (rp2 < *bd_thresh_sq) st |= 8;
        if (kk >= maxiter) {
            st |= 2;
            iters_ring[idx] = kk;
        }
        if (st) {
            status_ring[idx] |= st;
            attention[0] = 1;
            // Stop the graph loop so eager recovery can restart.
            cont = 0;
        }
    }
    cudaGraphSetConditional(handle, cont ? 1u : 0u);
}

// ---------------------------------------------------------------------------
// Kernel launchers (so the kernels enqueue onto a caller-provided stream and
// therefore participate in whatever capture that stream is under).
// ---------------------------------------------------------------------------

extern "C" int condgraph_launch_demo(
        unsigned long long handle, void* stream, int* count) {
    demo_while_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        (cudaGraphConditionalHandle)handle, count);
    CK(cudaGetLastError());
    return 0;
}

extern "C" int condgraph_launch_set_cond(
        unsigned long long handle, void* stream,
        const double* r_sqnorm, const double* threshold_sq,
        double* bd_thresh_sq, const double* rho_prev, const int* rho_bd,
        int* k, int maxiter, int* iters_ring, const long long* counter,
        int* attention, int* status_ring, double eps_breakdown, int pre) {
    set_cond_track_kernel<<<1, 1, 0, (cudaStream_t)stream>>>(
        (cudaGraphConditionalHandle)handle, r_sqnorm, threshold_sq,
        bd_thresh_sq, rho_prev, rho_bd, k, maxiter,
        iters_ring, counter, attention, status_ring, eps_breakdown, pre);
    CK(cudaGetLastError());
    return 0;
}

// ---------------------------------------------------------------------------
// Graph construction
// ---------------------------------------------------------------------------

// Build a WHILE graph with an empty body for subsequent stream capture.
extern "C" int condgraph_build_while(
        void** out_graph, unsigned long long* out_handle, void** out_body,
        unsigned int default_value) {
    cudaGraph_t graph;
    CK(cudaGraphCreate(&graph, 0));

    cudaGraphConditionalHandle handle;
    CK(cudaGraphConditionalHandleCreate(&handle, graph, default_value,
                                        cudaGraphCondAssignDefault));

    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;

    cudaGraphNode_t node;
    CK(cudaGraphAddNode(&node, graph, nullptr, 0, &params));

    *out_graph = (void*)graph;
    *out_handle = (unsigned long long)handle;
    *out_body = (void*)params.conditional.phGraph_out[0];
    return 0;
}

// Insert a WHILE node at the current capture frontier.
// An inactive stream must be rejected before using its graph pointer.
#define CK_CAPTURING(status)                                        \
    do {                                                            \
        if ((status) != cudaStreamCaptureStatusActive) {            \
            g_last_err = cudaErrorStreamCaptureUnsupported;         \
            g_last_msg = "stream is NOT capturing: "                \
                "condgraph_add_while_capturing must be called "     \
                "inside an active stream capture";                  \
            return (int)cudaErrorStreamCaptureUnsupported;          \
        }                                                           \
    } while (0)

extern "C" int condgraph_add_while_capturing(
        void* stream, unsigned long long* out_handle, void** out_body,
        unsigned int default_value) {
    cudaStreamCaptureStatus status;
    unsigned long long id;
    cudaGraph_t graph;
    const cudaGraphNode_t* deps;
    size_t num_deps;
    CK(cudaStreamGetCaptureInfo((cudaStream_t)stream, &status, &id, &graph,
                                &deps, &num_deps));
    CK_CAPTURING(status);

    cudaGraphConditionalHandle handle;
    CK(cudaGraphConditionalHandleCreate(&handle, graph, default_value,
                                        cudaGraphCondAssignDefault));

    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;

    cudaGraphNode_t node;
    CK(cudaGraphAddNode(&node, graph, deps, num_deps, &params));

    // Subsequent captured work depends on the conditional node.
    CK(cudaStreamUpdateCaptureDependencies((cudaStream_t)stream, &node, 1,
                                           cudaStreamSetCaptureDependencies));

    *out_handle = (unsigned long long)handle;
    *out_body = (void*)params.conditional.phGraph_out[0];
    return 0;
}

// Separate handle creation lets the initial residual set the condition before
// node insertion, including a converged warm start with zero iterations.
extern "C" int condgraph_create_handle(
        void* stream, unsigned long long* out_handle, unsigned int default_value) {
    cudaStreamCaptureStatus status;
    unsigned long long id;
    cudaGraph_t graph;
    const cudaGraphNode_t* deps;
    size_t num_deps;
    CK(cudaStreamGetCaptureInfo((cudaStream_t)stream, &status, &id, &graph,
                                &deps, &num_deps));
    CK_CAPTURING(status);
    cudaGraphConditionalHandle handle;
    CK(cudaGraphConditionalHandleCreate(&handle, graph, default_value,
                                        cudaGraphCondAssignDefault));
    *out_handle = (unsigned long long)handle;
    return 0;
}

extern "C" int condgraph_add_while_node(
        void* stream, unsigned long long handle, void** out_body) {
    cudaStreamCaptureStatus status;
    unsigned long long id;
    cudaGraph_t graph;
    const cudaGraphNode_t* deps;
    size_t num_deps;
    CK(cudaStreamGetCaptureInfo((cudaStream_t)stream, &status, &id, &graph,
                                &deps, &num_deps));
    CK_CAPTURING(status);
    cudaGraphNodeParams params = {};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = (cudaGraphConditionalHandle)handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
    cudaGraphNode_t node;
    CK(cudaGraphAddNode(&node, graph, deps, num_deps, &params));
    CK(cudaStreamUpdateCaptureDependencies((cudaStream_t)stream, &node, 1,
                                           cudaStreamSetCaptureDependencies));
    *out_body = (void*)params.conditional.phGraph_out[0];
    return 0;
}

// ---------------------------------------------------------------------------
// Capture / instantiate / launch (thin wrappers so the caller need not
// replicate the runtime signatures via ctypes).
// ---------------------------------------------------------------------------

// mode: 0 = Global, 1 = ThreadLocal, 2 = Relaxed.
extern "C" int condgraph_begin_capture(void* stream, void* graph, int mode) {
    CK(cudaStreamBeginCaptureToGraph((cudaStream_t)stream, (cudaGraph_t)graph,
                                     nullptr, nullptr, 0,
                                     (cudaStreamCaptureMode)mode));
    return 0;
}

extern "C" int condgraph_begin_capture_plain(void* stream, int mode) {
    CK(cudaStreamBeginCapture((cudaStream_t)stream,
                              (cudaStreamCaptureMode)mode));
    return 0;
}

extern "C" int condgraph_end_capture(void* stream, void** out_graph) {
    cudaGraph_t g;
    CK(cudaStreamEndCapture((cudaStream_t)stream, &g));
    if (out_graph) {
        *out_graph = (void*)g;
    }
    return 0;
}

extern "C" int condgraph_instantiate(void** out_exec, void* graph) {
    cudaGraphExec_t exec;
    CK(cudaGraphInstantiate(&exec, (cudaGraph_t)graph, 0));
    *out_exec = (void*)exec;
    return 0;
}

extern "C" int condgraph_launch(void* exec, void* stream) {
    CK(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream));
    return 0;
}

extern "C" int condgraph_upload(void* exec, void* stream) {
    CK(cudaGraphUpload((cudaGraphExec_t)exec, (cudaStream_t)stream));
    return 0;
}

extern "C" int condgraph_graph_num_nodes(void* graph, unsigned long long* out_n) {
    size_t n = 0;
    CK(cudaGraphGetNodes((cudaGraph_t)graph, nullptr, &n));
    *out_n = (unsigned long long)n;
    return 0;
}

extern "C" int condgraph_exec_destroy(void* exec) {
    CK(cudaGraphExecDestroy((cudaGraphExec_t)exec));
    return 0;
}

extern "C" int condgraph_graph_destroy(void* graph) {
    CK(cudaGraphDestroy((cudaGraph_t)graph));
    return 0;
}
