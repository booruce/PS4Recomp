// SPDX-License-Identifier: GPL-2.0-or-later
// PS4Recomp - the Metal 3 renderer backend (ps4_gnm_backend.h): MTLCommandQueue, one
// MTLCommandBuffer per seq (plus the upload one), Metal's hazard tracking between encoders,
// setBytes, useResource. The renderer's Metal 3 calls, moved here unchanged. Asynchronous
// compute: a second MTLCommandQueue for the AsyncCompute target, whose command buffers are seqs of
// the same numbering (CommitAsync); Metal tracks nothing between the two queues.
//
// Every call is a command (Cmd): the bookkeeping the renderer reads back (open command buffers,
// encoders, fences) is done by the caller, and the Metal calls run either at once or, with
// PS4_GNM_DEFER_METAL=1, on a replay thread that runs the commands in the order they were made
// (the encoder thread then spends its time on the renderer's own work, the replay thread in the
// driver). A deferred command holds the objects it names and a copy of its bytes.
#ifndef PS4_GNM_BACKEND_METAL3_H
#define PS4_GNM_BACKEND_METAL3_H

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "ps4_gnm_backend.h"
#include "ps4_gnm_encoder_times.h"

namespace ps4gnm {

class Metal3Backend final : public GnmBackend {
public:
    Metal3Backend();
    ~Metal3Backend() override;
    GnmBackendKind Kind() const override { return GnmBackendKind::Metal3; }
    uint32_t Caps() const override { return kGnmCapAll | kGnmCapAsyncCompute | kGnmCapPatchDraws; }
    bool Init(id<MTLDevice> dev, std::string* why) override;
    id<MTLDevice> Device() const override { return dev_; }
    id<MTLCommandQueue> SideQueue() const override { return queue_; }

    void BeginCmd(GnmCmdTarget t, NSString* label, bool encoder_status) override;
    bool CmdOpen(GnmCmdTarget t) const override { return rec_t_[(int)t].cmd_open; }
    void UseTarget(GnmCmdTarget t) override {
        cur_ = t;
        NoteEncoderTarget(t);
    }
    GnmCmdTarget Target() const override { return cur_; }
    void CommitUpload() override;
    void Commit(uint64_t seq, GnmCompletionFn done, void* ctx) override;
    void CommitAsync(uint64_t seq, GnmCompletionFn done, void* ctx) override;
    uint64_t CompletedSeq() const override;
    // The queue was made with kGnmMaxCommandBuffers: BeginCmd itself blocks while that many are
    // uncompleted (Metal's own limit), so there is nothing to wait for here. Deferred, a commit
    // waits for the replay thread instead (kMaxCommitsAhead).
    bool WaitForRoom(uint64_t, uint64_t, double) override { return true; }
    void QueueSignal(id<MTLSharedEvent> ev, uint64_t value) override;
    void QueueWait(id<MTLSharedEvent> ev, uint64_t value) override;

    bool BeginRender(const GnmPassDesc& d) override;
    void BeginCompute(bool serial) override;
    void BeginCopies() override;
    void EndEncoder() override;
    void SetEncoderLabel(NSString* label) override;
    void Barrier(uint32_t after, uint32_t before, uint8_t scope) override;

    void SetRenderPipeline(id<MTLRenderPipelineState> p) override;
    void SetDepthStencil(id<MTLDepthStencilState> d) override;
    void SetFixed(const GnmFixedState& f, uint32_t changed) override;
    void SetVisibilityResultMode(MTLVisibilityResultMode mode, uint64_t offset) override;
    void SetComputePipeline(id<MTLComputePipelineState> p) override;

    void Draw(const GnmDraw& d) override;
    void SetTessellationFactorBuffer(id<MTLBuffer> buf, uint64_t offset, uint64_t instance_stride) override;
    void DrawPatches(uint32_t num_control_points, uint32_t patch_start, uint32_t patch_count,
                     id<MTLBuffer> patch_index_buffer, uint64_t patch_index_buffer_offset,
                     uint32_t instance_count, uint32_t base_instance) override;
    void Dispatch(MTLSize groups, MTLSize tpt) override;
    void DispatchThreads(MTLSize threads, MTLSize tpt) override;
    void DispatchIndirect(id<MTLBuffer> args, uint64_t off, MTLSize tpt) override;
    void CopyBuffer(id<MTLBuffer> src, uint64_t src_off, id<MTLBuffer> dst, uint64_t dst_off, uint64_t n) override;
    void FillBuffer(id<MTLBuffer> dst, uint64_t off, uint64_t n, uint8_t value) override;
    void CopyTexture(id<MTLTexture> src, id<MTLTexture> dst) override;
    void CopyTextureSlices(id<MTLTexture> src, uint32_t src_slice, id<MTLTexture> dst,
                           uint32_t dst_level, uint32_t slices) override;
    void CopyTextureRegion(id<MTLTexture> src, uint32_t src_slice, uint32_t src_level, MTLOrigin src_origin, MTLSize size,
                           id<MTLTexture> dst, uint32_t dst_slice, uint32_t dst_level, MTLOrigin dst_origin) override;
    void CopyTextureToBuffer(id<MTLTexture> src, MTLSize size, id<MTLBuffer> dst, uint64_t row_bytes,
                             uint64_t dst_off, uint32_t src_slice, MTLOrigin origin) override;
    void CopyBufferToTexture(id<MTLBuffer> src, uint64_t src_off, uint64_t row_bytes, uint64_t image_bytes, MTLSize size,
                             id<MTLTexture> dst, uint32_t slice, uint32_t level, MTLOrigin origin) override;

    void MakeResident(id<MTLAllocation>, GnmResidencyClass) override {} // bound resources are resident by themselves
    void Evict(id<MTLAllocation>, uint64_t) override {}
    uint64_t AccessFence() override;
    void WaitAccessFence(uint64_t id) override;
    bool AccessFenceOtherQueue(uint64_t id) const override;
    bool IsResident(id<MTLAllocation>) const override { return true; }
    GnmBackendStats Stats() const override;
    void PrintEncoderTimes(uint64_t frames) override {
        if (times_) times_->Print(frames);
    }

private:
    // ---- Commands ----
    enum class Op : uint8_t {
        BeginCmd, CommitUpload, Commit, QueueSignal, QueueWait, BeginRender, BeginCompute, BeginCopies,
        EndEncoder, Label, Barrier, RenderPipeline, DepthStencil, Fixed, VisibilityMode, ComputePipeline, Draw,
        TessFactors, Patches, Dispatch, DispatchThreads, DispatchIndirect, CopyBuffer, FillBuffer, CopyTexture,
        CopyTextureSlices, CopyTextureRegion, CopyTextureToBuffer, CopyBufferToTexture, Buffer, BufferOffset,
        Bytes, Texture, Sampler, Use, WaitFence,
    };
    struct Cmd {
        Op op;
        uint8_t target = 0; // GnmCmdTarget the command goes to
        uint8_t stage = 0;  // GnmStage of a bind
        uint8_t flag = 0;
        uint32_t a = 0, b = 0, c = 0, d = 0;
        uint64_t x = 0, y = 0, z = 0;
        id o0 = nil, o1 = nil; // the objects the command names, held until it ran
        MTLSize s0{}, s1{};
        MTLOrigin g0{}, g1{};
        uint32_t extra = 0; // index into the chunk's side data (passes, draws, fixed state)
    };
    // A render pass description with its objects held (GnmPassDesc only names them).
    struct PassRec {
        GnmPassDesc d;
        id keep[20] = {};
        id visibility = nil, label = nil;
    };
    struct DrawRec {
        GnmDraw d;
        id index = nil, indirect = nil;
    };
    struct FixedRec {
        GnmFixedState f;
        uint32_t changed = 0;
    };
    // Commands handed to the replay thread together, with their side data.
    struct Chunk {
        std::vector<Cmd> cmds;
        std::vector<uint8_t> bytes;
        std::vector<PassRec> passes;
        std::vector<DrawRec> draws;
        std::vector<FixedRec> fixed;
        uint64_t commits = 0; // Commit and CommitAsync commands in it
        void Clear() {
            cmds.clear();
            bytes.clear();
            passes.clear();
            draws.clear();
            fixed.clear();
            commits = 0;
        }
    };
    Cmd& Push(Op op);                  // a command for the current target, in the chunk being recorded
    void Submit();                     // runs the chunk being recorded (at once), or hands it over
    void Exec(const Cmd& c, const Chunk& k);
    void ReplayLoop();
    void Drain();                      // deferred: until the replay thread ran everything handed over
    void WaitCommitsAhead();           // deferred: until at most kMaxCommitsAhead commits wait for replay
    static constexpr size_t kChunkCmds = 384;
    static constexpr uint64_t kMaxCommitsAhead = 2;
    bool defer_ = false;
    std::unique_ptr<Chunk> rec_ = std::make_unique<Chunk>(); // being recorded (encoder thread)
    std::mutex q_mu_;
    std::condition_variable q_cv_, ran_cv_;
    std::deque<std::unique_ptr<Chunk>> q_;    // handed over, not run yet
    std::vector<std::unique_ptr<Chunk>> spare_; // run, for reuse
    bool stop_ = false;
    bool replaying_ = false;
    uint64_t commits_handed_ = 0;              // encoder thread
    std::atomic<uint64_t> commits_ran_{0};     // replay thread
    std::thread replay_;

    // ---- What the Metal calls run against (the replay thread's, or the caller's at once) ----
    // One command buffer being recorded and its open encoder. (Not named Target: the Target()
    // method would hide it.)
    struct TargetState {
        id<MTLCommandBuffer> cmd = nil;
        id<MTLRenderCommandEncoder> renc = nil;
        id<MTLComputeCommandEncoder> cenc = nil;
        id<MTLBlitCommandEncoder> blit = nil;
        std::shared_ptr<EncoderTimes::Cmd> times; // PS4_GNM_ENCODER_TIMES
        // ChainEncoders: updated by each encoder at its end, waited for by the next one, in this
        // command buffer or a later one of the target (chain_live: updated by an encoder of this
        // command buffer or of a committed one; chain_dirty: by one of this command buffer;
        // chain_committed: by a committed one; chain_off: the upload target, not chained)
        id<MTLFence> chain = nil;
        bool chain_live = false, chain_dirty = false, chain_committed = false, chain_off = false;
    };
    void ChainBegin(TargetState& x);
    void ChainEnd(TargetState& x);
    // ---- The caller's bookkeeping (encoder thread) ----
    struct RecTarget {
        bool cmd_open = false;
        uint64_t fence = 0;           // the open encoder's AccessFence id, 0: none
        std::vector<uint64_t> waited; // AccessFence ids the open encoder waited for
    };
    RecTarget& Rec() { return rec_t_[(int)cur_]; }
    static void OpBuffer(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLBuffer> buf, uint64_t off);
    static void OpBufferOffset(GnmBackend* b, GnmStage st, uint32_t slot, uint64_t off);
    static void OpBytes(GnmBackend* b, GnmStage st, uint32_t slot, const void* p, size_t n);
    static void OpTexture(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLTexture> t);
    static void OpSampler(GnmBackend* b, GnmStage st, uint32_t slot, __unsafe_unretained id<MTLSamplerState> s);
    static void OpUse(GnmBackend* b, GnmStage st, __unsafe_unretained id<MTLResource> buf, bool written);

    std::shared_ptr<EncoderTimes> times_; // PS4_GNM_ENCODER_TIMES
    void FinishTimes(TargetState& x, id<MTLCommandBuffer> cb); // before its commit
    id<MTLDevice> dev_ = nil;
    id<MTLCommandQueue> queue_ = nil, async_queue_ = nil;
    TargetState t_[3];
    RecTarget rec_t_[3];
    GnmCmdTarget cur_ = GnmCmdTarget::Main;
    // committed seqs in seq order, with the queue they went to (0 main, 1 async)
    struct Inflight {
        uint64_t seq;
        id<MTLCommandBuffer> cb;
        int queue;
    };
    mutable std::mutex inflight_mu_;
    mutable std::deque<Inflight> inflight_;
    mutable uint64_t completed_ = 0;
    // per queue: the highest seq whose completed handler started (handlers of one queue run in
    // commit order; shared with the handlers, which may outlive the backend)
    std::shared_ptr<std::atomic<uint64_t>> handled_[2] = {std::make_shared<std::atomic<uint64_t>>(0),
                                                          std::make_shared<std::atomic<uint64_t>>(0)};
    void CommitOn(int queue, id<MTLCommandBuffer> cb, uint64_t seq, GnmCompletionFn done, void* ctx);
    // completion handlers that ran to their end (after done()), against the main commits made: the
    // destructor waits for every one, as CompletedSeq counts a seq when its handler starts
    struct Finished {
        std::mutex mu;
        std::condition_variable cv;
        uint64_t n = 0;
    };
    std::shared_ptr<Finished> finished_ = std::make_shared<Finished>();
    uint64_t main_commits_ = 0; // commits with a completion handler (both queues); where Metal runs
    uint64_t main_cbs_ = 0;     // main command buffers committed; encoder thread
    std::atomic<uint64_t> commits_{0};
    // AccessFence (guest windows that alias, docs/gnm-ordering.md): the fences of
    // live ids, id first_fence_ first; each with the target of its encoder, for Main the command
    // buffer (main_cbs_ then: the upload command buffer of a seq is committed before its main
    // one), and the seq of its command buffer once committed (kOpenSeq before: Commit stamps the
    // fences of Main and Upload, CommitAsync those of AsyncCompute). Fences are retired (their
    // objects reused) in id order, each once its own seq completed. Encoder thread.
    static constexpr uint64_t kOpenSeq = UINT64_MAX;
    struct LiveFence {
        id<MTLFence> fence;
        GnmCmdTarget target;
        uint64_t main_cb;
        uint64_t seq;
    };
    std::deque<LiveFence> fences_;
    uint64_t first_fence_ = 1;
    std::vector<id<MTLFence>> free_fences_;
    void StampFences(bool async, uint64_t seq);
    void RetireFences();
    uint64_t access_fences_ = 0, alias_waits_ = 0;
};

} // namespace ps4gnm

#endif // PS4_GNM_BACKEND_METAL3_H
