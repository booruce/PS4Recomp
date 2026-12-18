// SPDX-License-Identifier: GPL-2.0-or-later
// PS4Recomp - the Metal 3 renderer backend (ps4_gnm_backend_metal3.h). Each method is the Metal 3
// code of the renderer site named in its comment (ps4_gnm_draw.mm before the backend seam), made a
// command: the method keeps the bookkeeping, Exec runs the Metal calls (at once, or on the replay
// thread with PS4_GNM_DEFER_METAL=1).
#include "ps4_gnm_backend_metal3.h"
#include "ps4_gnm_resources.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <memory>

namespace ps4gnm {

Metal3Backend::Metal3Backend() {
    ops_.buffer = OpBuffer;
    ops_.buffer_offset = OpBufferOffset;
    ops_.bytes = OpBytes;
    ops_.texture = OpTexture;
    ops_.sampler = OpSampler;
    ops_.use = OpUse;
}

// Every completion handler of a main commit has returned before the backend's members (and the
// renderer state its done() callbacks use) go: WaitAll may return while one is still running, as
// CompletedSeq counts a seq when its handler starts. A GPU that never finishes is FATAL after 10 s,
// as on Metal 4. Deferred: the replay thread first runs what it was handed.
Metal3Backend::~Metal3Backend() {
    if (defer_) {
        Submit();
        Drain();
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_ = true;
        }
        q_cv_.notify_all();
        if (replay_.joinable()) replay_.join();
    }
    std::unique_lock<std::mutex> lk(finished_->mu);
    if (!finished_->cv.wait_for(lk, std::chrono::seconds(10), [&] { return finished_->n >= main_commits_; })) {
        fprintf(stderr, "[gnm-draw] FATAL: Metal3Backend destroyed with %llu of %llu completion handlers not finished "
                        "after 10 s (a GPU hang?)\n",
                (unsigned long long)(main_commits_ - finished_->n), (unsigned long long)main_commits_);
        abort();
    }
}

std::unique_ptr<GnmBackend> MakeMetal3Backend() { return std::make_unique<Metal3Backend>(); }

// A queue whose command buffers deliver the shaders' os_log messages (the loop budget,
// ps4_gnm_loop_budget.h): each message printed once.
// shortcut: Metal 3 only (the Metal 4 backend sets no log state), add it there when it is the default.
static id<MTLCommandQueue> NewLoggingQueue(id<MTLDevice> dev) {
    if (@available(macOS 15.0, *)) {
        static id<MTLLogState> logs;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            NSError* e = nil;
            logs = [dev newLogStateWithDescriptor:[MTLLogStateDescriptor new] error:&e];
            if (!logs) {
                fprintf(stderr, "[gnm-draw] no shader log: %s\n", e.localizedDescription.UTF8String);
                return;
            }
            NSMutableSet<NSString*>* seen = [NSMutableSet new];
            [logs addLogHandler:^(NSString*, NSString*, MTLLogLevel, NSString* message) {
                @synchronized(seen) {
                    if ([seen containsObject:message]) return;
                    [seen addObject:message];
                }
                fprintf(stderr, "[gnm-draw] %s\n", message.UTF8String);
            }];
        });
        MTLCommandQueueDescriptor* d = [MTLCommandQueueDescriptor new];
        d.maxCommandBufferCount = kGnmMaxCommandBuffers;
        d.logState = logs;
        return [dev newCommandQueueWithDescriptor:d];
    }
    return [dev newCommandQueueWithMaxCommandBufferCount:kGnmMaxCommandBuffers];
}

// Init: S.queue = [S.dev newCommandQueueWithMaxCommandBufferCount:kMaxCommandBuffers]; label "gnm"
bool Metal3Backend::Init(id<MTLDevice> dev, std::string* why) {
    dev_ = dev;
    times_ = EncoderTimes::Make(dev);
    queue_ = NewLoggingQueue(dev);
    if (!queue_) {
        if (why) *why = "newCommandQueueWithMaxCommandBufferCount failed";
        return false;
    }
    queue_.label = @"gnm";
    async_queue_ = NewLoggingQueue(dev);
    if (!async_queue_) {
        if (why) *why = "newCommandQueueWithMaxCommandBufferCount failed (asynchronous compute queue)";
        return false;
    }
    async_queue_.label = @"gnm async compute";
    const char* d = getenv("PS4_GNM_DEFER_METAL");
    defer_ = d && !strcmp(d, "1");
    if (defer_) {
        replay_ = std::thread([this] { ReplayLoop(); });
        fprintf(stderr, "[gnm-draw] Metal calls run on their own thread (PS4_GNM_DEFER_METAL=1)\n");
    }
    return true;
}

// ---- Commands ----

Metal3Backend::Cmd& Metal3Backend::Push(Op op) {
    rec_->cmds.emplace_back();
    Cmd& c = rec_->cmds.back();
    c.op = op;
    c.target = (uint8_t)cur_;
    return c;
}

void Metal3Backend::Submit() {
    Chunk& k = *rec_;
    if (k.cmds.empty()) return;
    if (!defer_) {
        for (const Cmd& c : k.cmds) Exec(c, k);
        k.Clear();
        return;
    }
    std::unique_ptr<Chunk> next;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        commits_handed_ += k.commits;
        q_.push_back(std::move(rec_));
        if (!spare_.empty()) {
            next = std::move(spare_.back());
            spare_.pop_back();
        }
    }
    q_cv_.notify_one();
    rec_ = next ? std::move(next) : std::make_unique<Chunk>();
}

void Metal3Backend::ReplayLoop() {
    pthread_setname_np("GNM Metal");
    // on the frame's critical path, as the encoder thread
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        std::unique_ptr<Chunk> k;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return; // stop_, nothing left
            k = std::move(q_.front());
            q_.pop_front();
            replaying_ = true;
        }
        @autoreleasepool {
            for (const Cmd& c : k->cmds) Exec(c, *k);
        }
        const uint64_t n = k->commits;
        k->Clear(); // the objects the commands held go here, off the encoder thread
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            replaying_ = false;
            commits_ran_.fetch_add(n, std::memory_order_release);
            spare_.push_back(std::move(k));
        }
        ran_cv_.notify_all();
    }
}

void Metal3Backend::Drain() {
    if (!defer_) return;
    std::unique_lock<std::mutex> lk(q_mu_);
    ran_cv_.wait(lk, [&] { return q_.empty() && !replaying_; });
}

// The encoder thread does not run further ahead of the GPU work than Metal's command buffer limit
// let it run before: kMaxCommitsAhead command buffers may wait for the replay thread.
void Metal3Backend::WaitCommitsAhead() {
    if (!defer_) return;
    std::unique_lock<std::mutex> lk(q_mu_);
    ran_cv_.wait(lk, [&] {
        return commits_handed_ <= commits_ran_.load(std::memory_order_acquire) + kMaxCommitsAhead;
    });
}

static MTLLoadAction LoadOf(GnmLoad l) {
    return l == GnmLoad::Clear ? MTLLoadActionClear : l == GnmLoad::DontCare ? MTLLoadActionDontCare : MTLLoadActionLoad;
}
static MTLStoreAction StoreOf(GnmStore s) {
    return s == GnmStore::MultisampleResolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
}
static MTLRenderStages RenderStagesOf(uint32_t s) {
    MTLRenderStages r = 0;
    if (s & kGnmStageVertex) r |= MTLRenderStageVertex;
    if (s & kGnmStageFragment) r |= MTLRenderStageFragment;
    return r;
}

// Every encoder of a target waits for the one before it, in its command buffer or in the target's
// command buffer committed before (PS4_GNM_ENCODER_CHAIN=0: not). Not the upload target: its
// command buffers are committed before the open main one, so they cannot wait for it.
// Metal orders encoders only through the resources they use, by MTLBuffer object, and guest memory
// reaches the GPU through buffers that overlap (windows of several sizes, re-made whenever the
// guest remaps memory under them): a DMA writing a counter through one window and the dispatch
// reading it through another ran out of order (garbage indirect dispatch sizes, black frames, GPU
// hangs), which the windows' access fences (FlushAliasOrders) did not always prevent.
static bool ChainEncoders() {
    static const bool on = [] {
        const char* e = getenv("PS4_GNM_ENCODER_CHAIN");
        return !e || *e != '0';
    }();
    return on;
}

void Metal3Backend::ChainBegin(TargetState& x) {
    if (!ChainEncoders() || x.chain_off || !x.chain_live) return;
    if (x.renc) [x.renc waitForFence:x.chain beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
    else if (x.cenc) [x.cenc waitForFence:x.chain];
    else if (x.blit) [x.blit waitForFence:x.chain];
}

void Metal3Backend::ChainEnd(TargetState& x) {
    if (!ChainEncoders() || x.chain_off || !(x.renc || x.cenc || x.blit)) return;
    if (!x.chain) x.chain = [dev_ newFence];
    if (x.renc) [x.renc updateFence:x.chain afterStages:MTLRenderStageVertex | MTLRenderStageFragment];
    else if (x.cenc) [x.cenc updateFence:x.chain];
    else [x.blit updateFence:x.chain];
    x.chain_live = x.chain_dirty = true;
}

// The Metal calls of one command (the replay thread, or the caller at once).
void Metal3Backend::Exec(const Cmd& c, const Chunk& k) {
    TargetState& x = t_[c.target];
    switch (c.op) {
    case Op::BeginCmd: {
        // EnsureCmd / SampledTexture (S.upload_cmd): commandBuffer or commandBufferWithDescriptor with
        // MTLCommandBufferErrorOptionEncoderExecutionStatus; the upload command buffer logs its failure.
        const GnmCmdTarget t = (GnmCmdTarget)c.target;
        id<MTLCommandQueue> q = t == GnmCmdTarget::AsyncCompute ? async_queue_ : queue_;
        if (c.flag) {
            MTLCommandBufferDescriptor* d = [MTLCommandBufferDescriptor new];
            d.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
            x.cmd = [q commandBufferWithDescriptor:d];
        } else {
            x.cmd = [q commandBuffer];
        }
        x.cmd.label = c.o0;
        x.chain_off = t == GnmCmdTarget::Upload;
        x.chain_live = x.chain_committed; // a command buffer never committed must not be waited for
        x.chain_dirty = false;
        if (times_) x.times = times_->Begin();
        GnmWatchFailures(x.cmd, t == GnmCmdTarget::Upload         ? "texture upload"
                                : t == GnmCmdTarget::AsyncCompute ? "async compute"
                                                                  : "main");
        break;
    }
    case Op::CommitUpload:
        // Commit: [S.upload_cmd commit] before S.cmd (same queue: the uploads run first)
        if (!x.cmd) break;
        FinishTimes(x, x.cmd);
        [x.cmd commit];
        x.cmd = nil;
        commits_.fetch_add(1, std::memory_order_relaxed);
        break;
    case Op::Commit: {
        id<MTLCommandBuffer> cb = x.cmd;
        FinishTimes(x, cb);
        x.cmd = nil;
        x.chain_committed |= x.chain_dirty;
        CommitOn(c.target == (uint8_t)GnmCmdTarget::AsyncCompute ? 1 : 0, cb, c.x,
                 reinterpret_cast<GnmCompletionFn>(c.y), reinterpret_cast<void*>(c.z));
        break;
    }
    // GmCloseChain / DebugStallGpu / GmWaitForCommitted: encodeSignalEvent / encodeWaitForEvent
    case Op::QueueSignal: [x.cmd encodeSignalEvent:c.o0 value:c.x]; break;
    case Op::QueueWait: [x.cmd encodeWaitForEvent:c.o0 value:c.x]; break;
    case Op::BeginRender: {
        // BeginPass (:5664-5710) and every helper pass's MTLRenderPassDescriptor
        const GnmPassDesc& d = k.passes[c.extra].d;
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        for (int i = 0; i < 8; ++i) {
            const GnmAttachment& a = d.color[i];
            if (!a.tex) continue;
            MTLRenderPassColorAttachmentDescriptor* ca = rp.colorAttachments[i];
            ca.texture = a.tex;
            ca.slice = a.slice;
            ca.loadAction = LoadOf(a.load);
            if (a.load == GnmLoad::Clear) ca.clearColor = d.clear_color[i];
            ca.storeAction = StoreOf(a.store);
            if (a.store == GnmStore::MultisampleResolve) ca.resolveTexture = a.resolve;
        }
        if (d.depth.tex) {
            rp.depthAttachment.texture = d.depth.tex;
            rp.depthAttachment.slice = d.depth.slice;
            rp.depthAttachment.loadAction = LoadOf(d.depth.load);
            if (d.depth.load == GnmLoad::Clear) rp.depthAttachment.clearDepth = d.clear_depth;
            rp.depthAttachment.storeAction = StoreOf(d.depth.store);
        }
        if (d.stencil.tex) {
            rp.stencilAttachment.texture = d.stencil.tex;
            rp.stencilAttachment.slice = d.stencil.slice;
            rp.stencilAttachment.loadAction = LoadOf(d.stencil.load);
            if (d.stencil.load == GnmLoad::Clear) rp.stencilAttachment.clearStencil = d.clear_stencil;
            rp.stencilAttachment.storeAction = StoreOf(d.stencil.store);
        }
        rp.renderTargetArrayLength = d.array_length;
        if (d.width) rp.renderTargetWidth = d.width;
        if (d.height) rp.renderTargetHeight = d.height;
        if (d.default_samples) rp.defaultRasterSampleCount = d.default_samples;
        if (d.num_sample_positions) [rp setSamplePositions:d.sample_positions count:d.num_sample_positions];
        if (d.visibility) rp.visibilityResultBuffer = d.visibility; // reset when the encoder is made (the default)
        if (x.times) EncoderTimes::Attach(*x.times, rp, d.label);
        x.renc = [x.cmd renderCommandEncoderWithDescriptor:rp];
        if (!x.renc) {
            static int n = 0;
            if (n++ < 20) fprintf(stderr, "[gnm-draw] a render pass could not begin (deferred Metal calls): its work is lost\n");
            break;
        }
        if (d.label) x.renc.label = d.label;
        ChainBegin(x);
        break;
    }
    case Op::BeginCompute:
        // ComputeEncoder (:5745-5747) and EncodeGpuUploadAt's side encoder (:5258)
        if (x.times) {
            MTLComputePassDescriptor* d = [MTLComputePassDescriptor computePassDescriptor];
            d.dispatchType = c.flag ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent;
            EncoderTimes::Attach(*x.times, d);
            x.cenc = [x.cmd computeCommandEncoderWithDescriptor:d];
        } else
            x.cenc = c.flag ? [x.cmd computeCommandEncoder] : [x.cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        ChainBegin(x);
        break;
    case Op::BeginCopies:
        if (x.times) {
            MTLBlitPassDescriptor* d = [MTLBlitPassDescriptor blitPassDescriptor];
            EncoderTimes::Attach(*x.times, d);
            x.blit = [x.cmd blitCommandEncoderWithDescriptor:d];
        } else
            x.blit = [x.cmd blitCommandEncoder];
        ChainBegin(x);
        break;
    case Op::EndEncoder:
        // EndEncoders (:1671-1679) and every [e endEncoding] / [bl endEncoding]
        if (c.o0) {
            id<MTLFence> f = c.o0;
            if (x.renc) [x.renc updateFence:f afterStages:MTLRenderStageVertex | MTLRenderStageFragment];
            else if (x.cenc) [x.cenc updateFence:f];
            else if (x.blit) [x.blit updateFence:f];
        }
        ChainEnd(x);
        if (x.renc) [x.renc endEncoding], x.renc = nil;
        if (x.cenc) [x.cenc endEncoding], x.cenc = nil;
        if (x.blit) [x.blit endEncoding], x.blit = nil;
        break;
    case Op::Label: {
        NSString* label = c.o0;
        if (x.times && (x.renc || x.cenc || x.blit)) x.times->labels.back() = label.UTF8String;
        if (x.renc) x.renc.label = label;
        else if (x.cenc) x.cenc.label = label;
        else if (x.blit) x.blit.label = label;
        break;
    }
    case Op::Barrier:
        // ComputeBarrierImpl (:6538), the guest memory chain (:7861, :7993), the upload detile (:5261):
        // memoryBarrierWithScope on the compute encoder; ps4gnm_rect::Encode: the render-stage form
        if (x.cenc) [x.cenc memoryBarrierWithScope:(MTLBarrierScope)c.c];
        else if (x.renc)
            [x.renc memoryBarrierWithScope:(MTLBarrierScope)c.c afterStages:RenderStagesOf(c.a)
                              beforeStages:RenderStagesOf(c.b)];
        break;
    case Op::RenderPipeline: [x.renc setRenderPipelineState:c.o0]; break;
    case Op::DepthStencil: [x.renc setDepthStencilState:c.o0]; break;
    case Op::Fixed: {
        // DrawEncode (:7473-7483)
        const GnmFixedState& f = k.fixed[c.extra].f;
        const uint32_t changed = k.fixed[c.extra].changed;
        id<MTLRenderCommandEncoder> e = x.renc;
        if (changed & kGnmFixedStencilRef) [e setStencilFrontReferenceValue:f.stencil_ref[0] backReferenceValue:f.stencil_ref[1]];
        if (changed & kGnmFixedViewport) [e setViewport:f.vp];
        if (changed & kGnmFixedScissor) [e setScissorRect:f.sc];
        if (changed & kGnmFixedCull) [e setCullMode:(MTLCullMode)f.cull];
        if (changed & kGnmFixedWinding) [e setFrontFacingWinding:(MTLWinding)f.winding];
        if (changed & kGnmFixedFill) [e setTriangleFillMode:(MTLTriangleFillMode)f.fill];
        if (changed & kGnmFixedClip) [e setDepthClipMode:(MTLDepthClipMode)f.clip];
        if (changed & kGnmFixedBias) [e setDepthBias:f.bias[0] slopeScale:f.bias[1] clamp:f.bias[2]];
        if (changed & kGnmFixedBlend) [e setBlendColorRed:f.blend[0] green:f.blend[1] blue:f.blend[2] alpha:f.blend[3]];
        break;
    }
    case Op::VisibilityMode: [x.renc setVisibilityResultMode:(MTLVisibilityResultMode)c.a offset:c.x]; break;
    case Op::ComputePipeline: [x.cenc setComputePipelineState:c.o0]; break;
    case Op::Draw: {
        // DrawEncode (:7522-7550), ps4gnm_rect::Encode, the helper passes' full-screen triangles
        const GnmDraw& d = k.draws[c.extra].d;
        id<MTLRenderCommandEncoder> e = x.renc;
        switch (d.kind) {
        case GnmDrawKind::Direct:
            if (d.instances == 1 && d.base_instance == 0)
                [e drawPrimitives:d.prim vertexStart:d.vertex_start vertexCount:d.count];
            else
                [e drawPrimitives:d.prim vertexStart:d.vertex_start vertexCount:d.count instanceCount:d.instances
                     baseInstance:d.base_instance];
            break;
        case GnmDrawKind::Indexed:
            [e drawIndexedPrimitives:d.prim indexCount:d.count indexType:d.index_type indexBuffer:d.index_buffer
                   indexBufferOffset:d.index_offset instanceCount:d.instances baseVertex:d.base_vertex
                        baseInstance:d.base_instance];
            break;
        case GnmDrawKind::Indirect:
            [e drawPrimitives:d.prim indirectBuffer:d.indirect_buffer indirectBufferOffset:d.indirect_offset];
            break;
        case GnmDrawKind::IndexedIndirect:
            [e drawIndexedPrimitives:d.prim indexType:d.index_type indexBuffer:d.index_buffer indexBufferOffset:d.index_offset
                      indirectBuffer:d.indirect_buffer indirectBufferOffset:d.indirect_offset];
            break;
        }
        break;
    }
    case Op::TessFactors:
        if (x.renc) [x.renc setTessellationFactorBuffer:c.o0 offset:c.x instanceStride:c.y];
        break;
    case Op::Patches:
        if (!x.renc) break;
        [x.renc drawPatches:c.a
                 patchStart:c.b
                 patchCount:c.c
           patchIndexBuffer:c.o0
     patchIndexBufferOffset:c.x
              instanceCount:c.d
               baseInstance:(uint32_t)c.y];
        break;
    case Op::Dispatch: [x.cenc dispatchThreadgroups:c.s0 threadsPerThreadgroup:c.s1]; break;
    case Op::DispatchThreads: [x.cenc dispatchThreads:c.s0 threadsPerThreadgroup:c.s1]; break;
    case Op::DispatchIndirect:
        [x.cenc dispatchThreadgroupsWithIndirectBuffer:c.o0 indirectBufferOffset:c.x threadsPerThreadgroup:c.s1];
        break;
    case Op::CopyBuffer: [x.blit copyFromBuffer:c.o0 sourceOffset:c.x toBuffer:c.o1 destinationOffset:c.y size:c.z]; break;
    case Op::FillBuffer: [x.blit fillBuffer:c.o0 range:NSMakeRange(c.x, c.y) value:(uint8_t)c.a]; break;
    case Op::CopyTexture: [x.blit copyFromTexture:c.o0 toTexture:c.o1]; break;
    case Op::CopyTextureSlices:
        [x.blit copyFromTexture:c.o0 sourceSlice:c.a sourceLevel:0 toTexture:c.o1 destinationSlice:0
               destinationLevel:c.b sliceCount:c.c levelCount:1];
        break;
    case Op::CopyTextureRegion:
        // DrawEncode's grown depth array and ResolvePass
        [x.blit copyFromTexture:c.o0 sourceSlice:c.a sourceLevel:c.b sourceOrigin:c.g0 sourceSize:c.s0
                      toTexture:c.o1 destinationSlice:c.c destinationLevel:c.d destinationOrigin:c.g1];
        break;
    case Op::CopyTextureToBuffer:
        [x.blit copyFromTexture:c.o0 sourceSlice:c.a sourceLevel:0 sourceOrigin:c.g0
                     sourceSize:c.s0 toBuffer:c.o1 destinationOffset:c.y destinationBytesPerRow:c.x
       destinationBytesPerImage:0];
        break;
    case Op::CopyBufferToTexture:
        [x.blit copyFromBuffer:c.o0 sourceOffset:c.x sourceBytesPerRow:c.y sourceBytesPerImage:c.z
                    sourceSize:c.s0 toTexture:c.o1 destinationSlice:c.a destinationLevel:c.b destinationOrigin:c.g0];
        break;
    // ---- Binder (:2903-2965): set*Buffer / set*BufferOffset / set*Bytes / set*Texture / set*SamplerState / useResource
    case Op::Buffer:
        if (c.stage == (uint8_t)GnmStage::Vertex) [x.renc setVertexBuffer:c.o0 offset:c.x atIndex:c.a];
        else if (c.stage == (uint8_t)GnmStage::Fragment) [x.renc setFragmentBuffer:c.o0 offset:c.x atIndex:c.a];
        else [x.cenc setBuffer:c.o0 offset:c.x atIndex:c.a];
        break;
    case Op::BufferOffset:
        if (c.stage == (uint8_t)GnmStage::Vertex) [x.renc setVertexBufferOffset:c.x atIndex:c.a];
        else if (c.stage == (uint8_t)GnmStage::Fragment) [x.renc setFragmentBufferOffset:c.x atIndex:c.a];
        else [x.cenc setBufferOffset:c.x atIndex:c.a];
        break;
    case Op::Bytes: {
        const void* p = k.bytes.data() + c.x;
        if (c.stage == (uint8_t)GnmStage::Vertex) [x.renc setVertexBytes:p length:c.y atIndex:c.a];
        else if (c.stage == (uint8_t)GnmStage::Fragment) [x.renc setFragmentBytes:p length:c.y atIndex:c.a];
        else [x.cenc setBytes:p length:c.y atIndex:c.a];
        break;
    }
    case Op::Texture:
        if (c.stage == (uint8_t)GnmStage::Vertex) [x.renc setVertexTexture:c.o0 atIndex:c.a];
        else if (c.stage == (uint8_t)GnmStage::Fragment) [x.renc setFragmentTexture:c.o0 atIndex:c.a];
        else [x.cenc setTexture:c.o0 atIndex:c.a];
        break;
    case Op::Sampler:
        if (c.stage == (uint8_t)GnmStage::Vertex) [x.renc setVertexSamplerState:c.o0 atIndex:c.a];
        else if (c.stage == (uint8_t)GnmStage::Fragment) [x.renc setFragmentSamplerState:c.o0 atIndex:c.a];
        else [x.cenc setSamplerState:c.o0 atIndex:c.a];
        break;
    case Op::Use: {
        const MTLResourceUsage u = c.flag ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        if (c.stage == (uint8_t)GnmStage::Compute) [x.cenc useResource:c.o0 usage:u];
        else [x.renc useResource:c.o0 usage:u stages:(c.stage == (uint8_t)GnmStage::Vertex ? MTLRenderStageVertex : MTLRenderStageFragment)];
        break;
    }
    case Op::WaitFence:
        if (x.renc) [x.renc waitForFence:c.o0 beforeStages:MTLRenderStageVertex | MTLRenderStageFragment];
        else if (x.cenc) [x.cenc waitForFence:c.o0];
        else if (x.blit) [x.blit waitForFence:c.o0];
        break;
    }
}

// ---- Methods: bookkeeping here, Metal in Exec ----

void Metal3Backend::BeginCmd(GnmCmdTarget t, NSString* label, bool encoder_status) {
    const GnmCmdTarget prev = cur_;
    cur_ = t;
    Cmd& c = Push(Op::BeginCmd);
    cur_ = prev;
    c.flag = encoder_status;
    c.o0 = label;
    rec_t_[(int)t].cmd_open = true;
    Submit();
}

void Metal3Backend::CommitUpload() {
    RecTarget& u = rec_t_[(int)GnmCmdTarget::Upload];
    if (!u.cmd_open) return;
    const GnmCmdTarget prev = cur_;
    UseTarget(GnmCmdTarget::Upload);
    if (OpenEncoder() != GnmEncoder::None) EndEncoder();
    Push(Op::CommitUpload);
    UseTarget(prev);
    u.cmd_open = false;
    Submit();
}

// Commit: addCompletedHandler (GPU times, status) + commit; S.inflight
void Metal3Backend::Commit(uint64_t seq, GnmCompletionFn done, void* ctx) {
    CommitUpload();
    StampFences(false, seq); // the fences made in this seq's main and upload command buffers
    RetireFences();
    const GnmCmdTarget prev = cur_;
    cur_ = GnmCmdTarget::Main;
    Cmd& c = Push(Op::Commit);
    cur_ = prev;
    c.x = seq;
    c.y = reinterpret_cast<uint64_t>(done);
    c.z = reinterpret_cast<uint64_t>(ctx);
    rec_->commits++;
    rec_t_[(int)GnmCmdTarget::Main].cmd_open = false;
    main_cbs_++;
    Submit();
    WaitCommitsAhead();
}

// The asynchronous compute command buffer, as seq, on its own queue.
void Metal3Backend::CommitAsync(uint64_t seq, GnmCompletionFn done, void* ctx) {
    StampFences(true, seq);
    RetireFences();
    const GnmCmdTarget prev = cur_;
    cur_ = GnmCmdTarget::AsyncCompute;
    Cmd& c = Push(Op::Commit);
    cur_ = prev;
    c.x = seq;
    c.y = reinterpret_cast<uint64_t>(done);
    c.z = reinterpret_cast<uint64_t>(ctx);
    rec_->commits++;
    rec_t_[(int)GnmCmdTarget::AsyncCompute].cmd_open = false;
    Submit();
    WaitCommitsAhead();
}

void Metal3Backend::CommitOn(int queue, id<MTLCommandBuffer> cb, uint64_t seq, GnmCompletionFn done, void* ctx) {
    // CompletedSeq() counts seq before its completion runs (the status its walk reads may not say
    // Completed yet inside this handler; handlers of one queue run in commit order). The handler
    // holds its own reference to the counter: it may run after the backend is gone.
    std::shared_ptr<std::atomic<uint64_t>> handled = handled_[queue];
    std::shared_ptr<Finished> finished = finished_;
    {
        std::lock_guard<std::mutex> lk(finished->mu);
        main_commits_++;
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) {
        uint64_t h = handled->load(std::memory_order_relaxed);
        while (h < seq && !handled->compare_exchange_weak(h, seq, std::memory_order_release)) {
        }
        GnmCompletion r;
        r.seq = seq;
        r.failed = c.status == MTLCommandBufferStatusError;
        r.gpu_start = c.GPUStartTime;
        r.gpu_end = c.GPUEndTime;
        r.error = c.error;
        done(ctx, r);
        {
            std::lock_guard<std::mutex> lk(finished->mu);
            finished->n++;
        }
        finished->cv.notify_all();
    }];
    [cb commit];
    commits_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(inflight_mu_);
    inflight_.push_back({seq, cb, queue});
}

// WaitAll's status walk over S.inflight: the longest completed prefix of the committed seqs, of
// both queues (a seq counts once its queue's handlers reached it, or its status says so). A seq
// still waiting for the replay thread is not in inflight_ yet: it has not completed.
uint64_t Metal3Backend::CompletedSeq() const {
    std::lock_guard<std::mutex> lk(inflight_mu_);
    const uint64_t h[2] = {handled_[0]->load(std::memory_order_acquire), handled_[1]->load(std::memory_order_acquire)};
    while (!inflight_.empty() && (inflight_.front().seq <= h[inflight_.front().queue] ||
                                  inflight_.front().cb.status >= MTLCommandBufferStatusCompleted)) {
        completed_ = std::max(completed_, inflight_.front().seq);
        inflight_.pop_front();
    }
    // with nothing in flight, everything a handler started is complete
    if (inflight_.empty()) completed_ = std::max(completed_, std::max(h[0], h[1]));
    return completed_;
}

void Metal3Backend::QueueSignal(id<MTLSharedEvent> ev, uint64_t value) {
    Cmd& c = Push(Op::QueueSignal);
    c.o0 = ev;
    c.x = value;
    if (!defer_) Submit();
}
void Metal3Backend::QueueWait(id<MTLSharedEvent> ev, uint64_t value) {
    Cmd& c = Push(Op::QueueWait);
    c.o0 = ev;
    c.x = value;
    if (!defer_) Submit();
}

bool Metal3Backend::BeginRender(const GnmPassDesc& d) {
    rec_->passes.emplace_back();
    PassRec& p = rec_->passes.back();
    p.d = d;
    int n = 0;
    for (int i = 0; i < 8; ++i) p.keep[n++] = d.color[i].tex, p.keep[n++] = d.color[i].resolve;
    p.keep[n++] = d.depth.tex;
    p.keep[n++] = d.stencil.tex;
    p.visibility = d.visibility;
    p.label = d.label;
    Push(Op::BeginRender).extra = (uint32_t)rec_->passes.size() - 1;
    NoteEncoderOpened(GnmEncoder::Render);
    if (!defer_) {
        Submit();
        if (!t_[(int)cur_].renc) {
            NoteEncoderOpened(GnmEncoder::None);
            return false;
        }
    }
    return true;
}

void Metal3Backend::BeginCompute(bool serial) {
    Push(Op::BeginCompute).flag = serial;
    NoteEncoderOpened(GnmEncoder::Compute);
    if (!defer_) {
        Submit();
        if (!t_[(int)cur_].cenc) NoteEncoderOpened(GnmEncoder::None);
    }
}

void Metal3Backend::BeginCopies() {
    Push(Op::BeginCopies);
    NoteEncoderOpened(GnmEncoder::Copy);
    if (!defer_) {
        Submit();
        if (!t_[(int)cur_].blit) NoteEncoderOpened(GnmEncoder::None);
    }
}

void Metal3Backend::EndEncoder() {
    RecTarget& r = Rec();
    Cmd& c = Push(Op::EndEncoder);
    if (r.fence) {
        c.o0 = fences_[r.fence - first_fence_].fence;
        r.fence = 0;
    }
    r.waited.clear();
    NoteEncoderEnded();
    if (rec_->cmds.size() >= kChunkCmds || !defer_) Submit();
}

void Metal3Backend::FinishTimes(TargetState& x, id<MTLCommandBuffer> cb) {
    if (!x.times) return;
    std::shared_ptr<EncoderTimes> t = times_; // the handler may run after the backend is gone
    std::shared_ptr<EncoderTimes::Cmd> c = std::move(x.times);
    x.times = nullptr;
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { t->Finish(c); }];
}

void Metal3Backend::SetEncoderLabel(NSString* label) {
    Cmd& c = Push(Op::Label);
    c.o0 = label;
    if (!defer_) Submit();
}

void Metal3Backend::Barrier(uint32_t after, uint32_t before, uint8_t scope) {
    const GnmEncoder e = OpenEncoder();
    if (e != GnmEncoder::Compute && e != GnmEncoder::Render) return;
    Cmd& c = Push(Op::Barrier);
    c.a = after;
    c.b = before;
    c.c = scope;
    if (!defer_) Submit();
}

void Metal3Backend::SetRenderPipeline(id<MTLRenderPipelineState> p) {
    Push(Op::RenderPipeline).o0 = p;
    if (!defer_) Submit();
}
void Metal3Backend::SetDepthStencil(id<MTLDepthStencilState> d) {
    Push(Op::DepthStencil).o0 = d;
    if (!defer_) Submit();
}
void Metal3Backend::SetFixed(const GnmFixedState& f, uint32_t changed) {
    rec_->fixed.push_back({f, changed});
    Push(Op::Fixed).extra = (uint32_t)rec_->fixed.size() - 1;
    if (!defer_) Submit();
}
void Metal3Backend::SetVisibilityResultMode(MTLVisibilityResultMode mode, uint64_t offset) {
    Cmd& c = Push(Op::VisibilityMode);
    c.a = (uint32_t)mode;
    c.x = offset;
    if (!defer_) Submit();
}
void Metal3Backend::SetComputePipeline(id<MTLComputePipelineState> p) {
    Push(Op::ComputePipeline).o0 = p;
    if (!defer_) Submit();
}

void Metal3Backend::Draw(const GnmDraw& d) {
    BeforeCommand();
    rec_->draws.push_back({d, d.index_buffer, d.indirect_buffer});
    Push(Op::Draw).extra = (uint32_t)rec_->draws.size() - 1;
    if (!defer_) Submit();
}

void Metal3Backend::SetTessellationFactorBuffer(id<MTLBuffer> buf, uint64_t offset, uint64_t instance_stride) {
    if (OpenEncoder() != GnmEncoder::Render) return;
    Cmd& c = Push(Op::TessFactors);
    c.o0 = buf;
    c.x = offset;
    c.y = instance_stride;
    if (!defer_) Submit();
}

void Metal3Backend::DrawPatches(uint32_t num_control_points, uint32_t patch_start, uint32_t patch_count,
                                id<MTLBuffer> patch_index_buffer, uint64_t patch_index_buffer_offset,
                                uint32_t instance_count, uint32_t base_instance) {
    if (OpenEncoder() != GnmEncoder::Render) return;
    BeforeCommand();
    Cmd& c = Push(Op::Patches);
    c.a = num_control_points;
    c.b = patch_start;
    c.c = patch_count;
    c.o0 = patch_index_buffer;
    c.x = patch_index_buffer_offset;
    c.d = instance_count;
    c.y = base_instance;
    if (!defer_) Submit();
}

void Metal3Backend::Dispatch(MTLSize groups, MTLSize tpt) {
    BeforeCommand();
    Cmd& c = Push(Op::Dispatch);
    c.s0 = groups;
    c.s1 = tpt;
    if (!defer_) Submit();
}
void Metal3Backend::DispatchThreads(MTLSize threads, MTLSize tpt) {
    BeforeCommand();
    Cmd& c = Push(Op::DispatchThreads);
    c.s0 = threads;
    c.s1 = tpt;
    if (!defer_) Submit();
}
void Metal3Backend::DispatchIndirect(id<MTLBuffer> args, uint64_t off, MTLSize tpt) {
    BeforeCommand();
    Cmd& c = Push(Op::DispatchIndirect);
    c.o0 = args;
    c.x = off;
    c.s1 = tpt;
    if (!defer_) Submit();
}
void Metal3Backend::CopyBuffer(id<MTLBuffer> src, uint64_t src_off, id<MTLBuffer> dst, uint64_t dst_off, uint64_t n) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyBuffer);
    c.o0 = src;
    c.x = src_off;
    c.o1 = dst;
    c.y = dst_off;
    c.z = n;
    if (!defer_) Submit();
}
void Metal3Backend::FillBuffer(id<MTLBuffer> dst, uint64_t off, uint64_t n, uint8_t value) {
    BeforeCommand();
    Cmd& c = Push(Op::FillBuffer);
    c.o0 = dst;
    c.x = off;
    c.y = n;
    c.a = value;
    if (!defer_) Submit();
}
void Metal3Backend::CopyTexture(id<MTLTexture> src, id<MTLTexture> dst) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyTexture);
    c.o0 = src;
    c.o1 = dst;
    if (!defer_) Submit();
}
void Metal3Backend::CopyTextureSlices(id<MTLTexture> src, uint32_t src_slice, id<MTLTexture> dst,
                                      uint32_t dst_level, uint32_t slices) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyTextureSlices);
    c.o0 = src;
    c.a = src_slice;
    c.o1 = dst;
    c.b = dst_level;
    c.c = slices;
    if (!defer_) Submit();
}
void Metal3Backend::CopyTextureRegion(id<MTLTexture> src, uint32_t src_slice, uint32_t src_level, MTLOrigin src_origin,
                                      MTLSize size, id<MTLTexture> dst, uint32_t dst_slice, uint32_t dst_level,
                                      MTLOrigin dst_origin) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyTextureRegion);
    c.o0 = src;
    c.a = src_slice;
    c.b = src_level;
    c.g0 = src_origin;
    c.s0 = size;
    c.o1 = dst;
    c.c = dst_slice;
    c.d = dst_level;
    c.g1 = dst_origin;
    if (!defer_) Submit();
}
void Metal3Backend::CopyTextureToBuffer(id<MTLTexture> src, MTLSize size, id<MTLBuffer> dst, uint64_t row_bytes,
                                        uint64_t dst_off, uint32_t src_slice, MTLOrigin origin) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyTextureToBuffer);
    c.o0 = src;
    c.s0 = size;
    c.o1 = dst;
    c.x = row_bytes;
    c.y = dst_off;
    c.a = src_slice;
    c.g0 = origin;
    if (!defer_) Submit();
}
void Metal3Backend::CopyBufferToTexture(id<MTLBuffer> src, uint64_t src_off, uint64_t row_bytes, uint64_t image_bytes,
                                        MTLSize size, id<MTLTexture> dst, uint32_t slice, uint32_t level, MTLOrigin origin) {
    BeforeCommand();
    Cmd& c = Push(Op::CopyBufferToTexture);
    c.o0 = src;
    c.x = src_off;
    c.y = row_bytes;
    c.z = image_bytes;
    c.s0 = size;
    c.o1 = dst;
    c.a = slice;
    c.b = level;
    c.g0 = origin;
    if (!defer_) Submit();
}

GnmBackendStats Metal3Backend::Stats() const {
    GnmBackendStats s;
    s.commits = commits_.load(std::memory_order_relaxed);
    s.access_fences = access_fences_;
    s.alias_waits = alias_waits_;
    return s;
}

// ---- Binder (:2903-2965): set*Buffer / set*BufferOffset / set*Bytes / set*Texture / set*SamplerState / useResource
void Metal3Backend::OpBuffer(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLBuffer> buf, uint64_t off) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    Cmd& c = m->Push(Op::Buffer);
    c.stage = (uint8_t)st;
    c.a = slot;
    c.o0 = buf;
    c.x = off;
    if (!m->defer_) m->Submit();
}
void Metal3Backend::OpBufferOffset(GnmBackend* b, GnmStage st, uint32_t slot, uint64_t off) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    Cmd& c = m->Push(Op::BufferOffset);
    c.stage = (uint8_t)st;
    c.a = slot;
    c.x = off;
    if (!m->defer_) m->Submit();
}
void Metal3Backend::OpBytes(GnmBackend* b, GnmStage st, uint32_t slot, const void* p, size_t n) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    std::vector<uint8_t>& bytes = m->rec_->bytes;
    const size_t at = (bytes.size() + 15) & ~size_t(15);
    bytes.resize(at + n);
    memcpy(bytes.data() + at, p, n);
    Cmd& c = m->Push(Op::Bytes);
    c.stage = (uint8_t)st;
    c.a = slot;
    c.x = at;
    c.y = n;
    if (!m->defer_) m->Submit();
}
void Metal3Backend::OpTexture(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLTexture> t) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    Cmd& c = m->Push(Op::Texture);
    c.stage = (uint8_t)st;
    c.a = slot;
    c.o0 = t;
    if (!m->defer_) m->Submit();
}
void Metal3Backend::OpSampler(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLSamplerState> s) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    Cmd& c = m->Push(Op::Sampler);
    c.stage = (uint8_t)st;
    c.a = slot;
    c.o0 = s;
    if (!m->defer_) m->Submit();
}
void Metal3Backend::OpUse(GnmBackend* b, GnmStage st, __unsafe_unretained id<MTLResource> buf, bool written) {
    Metal3Backend* m = static_cast<Metal3Backend*>(b);
    Cmd& c = m->Push(Op::Use);
    c.stage = (uint8_t)st;
    c.o0 = buf;
    c.flag = written;
    if (!m->defer_) m->Submit();
}

// The open encoder's fence, made at the first call and updated at its end (EndEncoder).
uint64_t Metal3Backend::AccessFence() {
    RecTarget& x = Rec();
    if (x.fence) return x.fence;
    id<MTLFence> f = nil;
    if (!free_fences_.empty()) {
        f = free_fences_.back();
        free_fences_.pop_back();
    } else {
        f = [dev_ newFence];
    }
    fences_.push_back({f, cur_, main_cbs_, kOpenSeq});
    x.fence = first_fence_ + fences_.size() - 1;
    access_fences_++;
    return x.fence;
}

// Not from the upload command buffer for a fence of the open main one: that one is committed
// after it (the upload runs first, as it does for any one object).
void Metal3Backend::WaitAccessFence(uint64_t id) {
    RecTarget& x = Rec();
    if (!id || id < first_fence_ || id == x.fence) return; // none, its seq completed, or this encoder's own
    if (id >= first_fence_ + fences_.size()) return;
    const LiveFence& l = fences_[id - first_fence_];
    if (cur_ == GnmCmdTarget::Upload && l.target == GnmCmdTarget::Main && l.main_cb == main_cbs_) return;
    for (uint64_t w : x.waited)
        if (w == id) return;
    if (OpenEncoder() == GnmEncoder::None) return;
    Push(Op::WaitFence).o0 = l.fence;
    if (!defer_) Submit();
    x.waited.push_back(id);
    alias_waits_++;
}

// The open fences of one queue's targets get the seq of the command buffer being committed.
// From the newest back to the first of this queue stamped already (each queue stamps in commit order).
void Metal3Backend::StampFences(bool async, uint64_t seq) {
    for (auto it = fences_.rbegin(); it != fences_.rend(); ++it) {
        if ((it->target == GnmCmdTarget::AsyncCompute) != async) continue;
        if (it->seq != kOpenSeq) break;
        it->seq = seq;
    }
}

bool Metal3Backend::AccessFenceOtherQueue(uint64_t id) const {
    if (!id || id < first_fence_ || id >= first_fence_ + fences_.size()) return false;
    const bool fence_async = fences_[id - first_fence_].target == GnmCmdTarget::AsyncCompute;
    return fence_async != (cur_ == GnmCmdTarget::AsyncCompute);
}

// The fences whose seqs completed go back to the free list, in id order (a fence of a seq still in
// flight keeps the later ones too).
void Metal3Backend::RetireFences() {
    const uint64_t done = CompletedSeq();
    while (!fences_.empty() && fences_.front().seq <= done) {
        free_fences_.push_back(fences_.front().fence);
        fences_.pop_front();
        first_fence_++;
    }
}

} // namespace ps4gnm
