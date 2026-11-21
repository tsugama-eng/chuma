#include "cuda_bridge.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

static cudaStream_t stream0;
static cudaStream_t stream1;

static uint8_t* d_read_seqs_st0 = nullptr;
static uint8_t* d_read_seqs_st1 = nullptr;
static uint32_t* d_read_offsets_st0 = nullptr;
static uint32_t* d_read_offsets_st1 = nullptr;
static uint32_t* d_read_lengths_st0 = nullptr;
static uint32_t* d_read_lengths_st1 = nullptr;

static double* d_global_gene_depth = nullptr;
static double* d_global_gene_counts = nullptr; 
static uint32_t* d_gene_offsets_in_depth = nullptr;
static uint32_t* d_gene_lengths = nullptr;

static DeviceAlignmentOutput* d_read_align_outputs_st0 = nullptr;
static DeviceAlignmentOutput* d_read_align_outputs_st1 = nullptr;

static uint32_t g_num_genes = 0;
static size_t g_total_depth_cells = 0;
static size_t g_max_reads_capacity = 0;

extern "C" void init_cuda_runtime_buffers(size_t max_reads, size_t max_bases, uint32_t num_genes, const uint32_t* h_gene_lengths) {
    g_num_genes = num_genes;
    g_max_reads_capacity = max_reads * 4;
    
    cudaStreamCreate(&stream0);
    cudaStreamCreate(&stream1);

    cudaMalloc(&d_read_seqs_st0, max_bases * sizeof(uint8_t));
    cudaMalloc(&d_read_seqs_st1, max_bases * sizeof(uint8_t));
    cudaMalloc(&d_read_offsets_st0, max_reads * sizeof(uint32_t));
    cudaMalloc(&d_read_offsets_st1, max_reads * sizeof(uint32_t));
    cudaMalloc(&d_read_lengths_st0, max_reads * sizeof(uint32_t));
    cudaMalloc(&d_read_lengths_st1, max_reads * sizeof(uint32_t));

    cudaMalloc(&d_read_align_outputs_st0, g_max_reads_capacity * sizeof(DeviceAlignmentOutput));
    cudaMalloc(&d_read_align_outputs_st1, g_max_reads_capacity * sizeof(DeviceAlignmentOutput));

    uint32_t* h_gene_offsets = new uint32_t[num_genes];
    uint32_t current_offset = 0;
    for (uint32_t i = 0; i < num_genes; ++i) {
        h_gene_offsets[i] = current_offset;
        current_offset += h_gene_lengths[i];
    }
    g_total_depth_cells = current_offset;

    cudaMalloc(&d_global_gene_depth, g_total_depth_cells * sizeof(double));
    cudaMalloc(&d_global_gene_counts, num_genes * sizeof(double)); 
    cudaMalloc(&d_gene_offsets_in_depth, num_genes * sizeof(uint32_t));
    cudaMalloc(&d_gene_lengths, num_genes * sizeof(uint32_t));

    cudaMemcpy(d_gene_offsets_in_depth, h_gene_offsets, num_genes * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gene_lengths, h_gene_lengths, num_genes * sizeof(uint32_t), cudaMemcpyHostToDevice);

    delete[] h_gene_offsets;
}

extern "C" void free_cuda_runtime_buffers() {
    cudaStreamDestroy(stream0);
    cudaStreamDestroy(stream1);
    if (d_read_seqs_st0) { cudaFree(d_read_seqs_st0); cudaFree(d_read_seqs_st1); }
    if (d_read_offsets_st0) { cudaFree(d_read_offsets_st0); cudaFree(d_read_offsets_st1); }
    if (d_read_lengths_st0) { cudaFree(d_read_lengths_st0); cudaFree(d_read_lengths_st1); }
    if (d_read_align_outputs_st0) { cudaFree(d_read_align_outputs_st0); cudaFree(d_read_align_outputs_st1); }
    if (d_global_gene_depth) cudaFree(d_global_gene_depth);
    if (d_global_gene_counts) cudaFree(d_global_gene_counts);
    if (d_gene_offsets_in_depth) cudaFree(d_gene_offsets_in_depth);
    if (d_gene_lengths) cudaFree(d_gene_lengths);
}

extern "C" void reset_cuda_depth_buffers() {
    cudaMemset(d_global_gene_depth, 0, g_total_depth_cells * sizeof(double));
    cudaMemset(d_global_gene_counts, 0, g_num_genes * sizeof(double)); 
}

extern "C" void download_cuda_alignment_outputs(DeviceAlignmentOutput* h_dest_aligns, double* h_dest_gene_counts, size_t num_gpu_calls) {
    cudaDeviceSynchronize(); 
    cudaMemcpy(h_dest_aligns, d_read_align_outputs_st0, num_gpu_calls * sizeof(DeviceAlignmentOutput), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dest_gene_counts, d_global_gene_counts, g_num_genes * sizeof(double), cudaMemcpyDeviceToHost); 
}

extern "C" void download_cuda_depth_and_counts(double* h_dest_flat_depth, double* h_dest_gene_counts) {
    cudaDeviceSynchronize(); 
    cudaMemcpy(h_dest_flat_depth, d_global_gene_depth, g_total_depth_cells * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_dest_gene_counts, d_global_gene_counts, g_num_genes * sizeof(double), cudaMemcpyDeviceToHost); 
}

__device__ inline uint64_t cuda_pack_kmer(const uint8_t* seq, size_t start, size_t length, bool is_protein) {
    uint64_t packed = 0;
    size_t shift_val = is_protein ? 4 : 2;
    for (size_t i = 0; i < length; ++i) { packed = (packed << shift_val) | seq[start + i]; }
    return packed;
}

__global__ void kmer_mapping_vram_complete_kernel(
    uint64_t* d_sorted_keys, uint32_t* d_value_offsets, uint32_t* d_value_sizes, DeviceMatchInfo* d_flat_values, size_t total_elements,
    const uint8_t* d_read_seqs, const uint32_t* d_read_offsets, const uint32_t* d_read_lengths, size_t num_reads,
    size_t kmer_len, uint64_t kmer_mask, bool is_protein, bool is_pair_end,
    double* d_global_gene_depth, double* d_global_gene_counts, DeviceAlignmentOutput* d_outputs,
    uint32_t* d_gene_offsets, uint32_t* g_gene_lengths, size_t read_window_step,
    bool enable_vcall // 💡 追記：これでカーネル内部の 171行目で enable_vcall が正しく認識されます！
) {
    size_t read_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (read_idx >= num_reads) return;

    // ✨ 構造体に合わせて初期化（mountain_mapのループは削除）
    d_outputs[read_idx].mapped_gene_id = -1;
    d_outputs[read_idx].best_offset1 = -1;
    d_outputs[read_idx].best_offset2 = -1;
    d_outputs[read_idx].max_h1 = 0;
    d_outputs[read_idx].max_h2 = 0;

    uint32_t read_len = d_read_lengths[read_idx];
    if (read_len < kmer_len) return;

    const uint8_t* my_seq = d_read_seqs + d_read_offsets[read_idx];
    size_t windows = read_len - kmer_len;
    double base_weight = is_pair_end ? 0.5 : 1.0;

    uint32_t vote_gids[16] = {0};
    uint32_t vote_counts[16] = {0};
    uint32_t unique_votes = 0;

    for (size_t w = 0; w <= windows; w += read_window_step) {
        uint64_t packed = cuda_pack_kmer(my_seq, w, kmer_len, is_protein) & kmer_mask;
        int low = 0, high = (int)total_elements - 1;
        int hit_idx = -1;
        while (low <= high) {
            int mid = low + ((high - low) >> 1);
            uint64_t mid_key = d_sorted_keys[mid];
            if (mid_key == packed) { hit_idx = mid; break; }
            if (mid_key < packed) low = mid + 1; else high = mid - 1;
        }

        if (hit_idx != -1) {
            uint32_t count = d_value_sizes[hit_idx];
            uint32_t off = d_value_offsets[hit_idx];
            for (uint32_t c = 0; c < count; ++c) {
                uint32_t gid = d_flat_values[off + c].gene_id;
                int slot = -1;
                for (uint32_t u = 0; u < unique_votes; ++u) {
                    if (vote_gids[u] == gid) { slot = (int)u; break; }
                }
                if (slot != -1) {
                    vote_counts[slot]++;
                } else if (unique_votes < 16) {
                    vote_gids[unique_votes] = gid;
                    vote_counts[unique_votes] = 1;
                    unique_votes++;
                }
            }
        }
    }

    uint32_t max_hits = 0;
    uint32_t best_gid_idx = 0;
    for (uint32_t u = 0; u < unique_votes; ++u) {
        if (vote_counts[u] > max_hits) { max_hits = vote_counts[u]; best_gid_idx = u; }
    }

    if (max_hits < 3) return; 

    uint32_t best_pair_gene = vote_gids[best_gid_idx];
    d_outputs[read_idx].mapped_gene_id = best_pair_gene;

    // 🟢 追記：バリアントコールもプロテイン詳細も不要（純粋な expression count のみ）なら、ここで即座に終了してGPUスレッドを解放！
    if (!enable_vcall && !is_protein) { // 💡 DNAカウントのみのフラグ判定
        uint32_t tied_gene_count = 0;
        for (uint32_t u = 0; u < unique_votes; ++u) {
            if (vote_counts[u] == max_hits) { tied_gene_count++; }
        }
        double share_weight = base_weight / static_cast<double>(tied_gene_count);
        atomicAdd(&d_global_gene_counts[best_pair_gene], share_weight);
        return; // 💡 2番目の山を探す重い処理を完全にスキップして帰還！
    }

    // 2番目の山が必要な（-v や -P の）時だけ、以下の重い探索を渋々実行する
    int32_t local_offsets[128];

    uint8_t local_heights[128];
    int local_count = 0;

    for (size_t w = 0; w <= windows; w += read_window_step) {
        uint64_t packed = cuda_pack_kmer(my_seq, w, kmer_len, is_protein) & kmer_mask;
        int low = 0, high = (int)total_elements - 1;
        int hit_idx = -1;
        while (low <= high) {
            int mid = low + ((high - low) >> 1);
            if (d_sorted_keys[mid] == packed) { hit_idx = mid; break; }
            if (d_sorted_keys[mid] < packed) low = mid + 1; else high = mid - 1;
        }

        if (hit_idx != -1) {
            uint32_t count = d_value_sizes[hit_idx];
            uint32_t off = d_value_offsets[hit_idx];
            for (uint32_t c = 0; c < count; ++c) {
                if (d_flat_values[off + c].gene_id == best_pair_gene) {
                    // ✨ リファレンス上の真のオフセット絶対位置を計算 (ゲノム上の開始座標)
                    int32_t true_offset = (int32_t)d_flat_values[off + c].pos - (int32_t)w;
                    
                    // ローカルバッファ内を検索して集計（簡易ハッシュ/線形探索）
                    int slot = -1;
                    for (int s = 0; s < local_count; ++s) {
                        if (local_offsets[s] == true_offset) { slot = s; break; }
                    }
                    if (slot != -1) {
                        if (local_heights[slot] < 255) local_heights[slot]++;
                    } else if (local_count < 128) {
                        local_offsets[local_count] = true_offset;
                        local_heights[local_count] = 1;
                        local_count++;
                    }
                }
            }
        }
    }

    // 1番目と2番目のトップ（山）を決定する
    int32_t b_off1 = -1, b_off2 = -1;
    uint32_t mx1 = 0, mx2 = 0;

    // ファイル4の時系列（見つかった順）タイブレーク仕様を完全再現
    for (int s = 0; s < local_count; ++s) {
        uint32_t h = local_heights[s];
        if (h > mx1) {
            mx2 = mx1; b_off2 = b_off1;
            mx1 = h; b_off1 = local_offsets[s];
        } else if (h > mx2) {
            mx2 = h; b_off2 = local_offsets[s];
        }
    }

    // 出力構造体へダイレクトに格納
    d_outputs[read_idx].best_offset1 = b_off1;
    d_outputs[read_idx].best_offset2 = b_off2;
    d_outputs[read_idx].max_h1 = mx1;
    d_outputs[read_idx].max_h2 = mx2;

    uint32_t tied_gene_count = 0;
    for (uint32_t u = 0; u < unique_votes; ++u) {
        if (vote_counts[u] == max_hits) { tied_gene_count++; }
    }
    double share_weight = base_weight / static_cast<double>(tied_gene_count);

    // 遺伝子カウントの加算
    atomicAdd(&d_global_gene_counts[best_pair_gene], share_weight);
}

extern "C" void run_kmer_lookup_cuda_vram_complete(
    const CudaFlatIndex& index, const uint8_t* h_read_seqs, size_t total_flat_bases, const uint32_t* h_read_lengths,
    size_t num_reads, size_t kmer_len, uint64_t kmer_mask, bool is_protein, bool is_pair_end, int stream_idx,
    size_t read_window_step, bool enable_vcall // 💡 追記：ヘッダーと完全同期
) {
    cudaStream_t active_stream = (stream_idx == 0) ? stream0 : stream1;
    uint8_t* d_seqs            = (stream_idx == 0) ? d_read_seqs_st0 : d_read_seqs_st1;
    uint32_t* d_offsets        = (stream_idx == 0) ? d_read_offsets_st0 : d_read_offsets_st1;
    uint32_t* d_lengths        = (stream_idx == 0) ? d_read_lengths_st0 : d_read_lengths_st1;

    uint32_t* h_read_offsets = new uint32_t[num_reads];
    uint32_t current_offset = 0;
    for (size_t i = 0; i < num_reads; ++i) { 
        h_read_offsets[i] = current_offset; 
        current_offset += h_read_lengths[i]; 
    }

    cudaMemcpyAsync(d_seqs, h_read_seqs, total_flat_bases * sizeof(uint8_t), cudaMemcpyHostToDevice, active_stream);
    cudaMemcpyAsync(d_offsets, h_read_offsets, num_reads * sizeof(uint32_t), cudaMemcpyHostToDevice, active_stream);
    cudaMemcpyAsync(d_lengths, h_read_lengths, num_reads * sizeof(uint32_t), cudaMemcpyHostToDevice, active_stream);

    int blockSize = 256;
    int gridSize = (num_reads + blockSize - 1) / blockSize;

    kmer_mapping_vram_complete_kernel<<<gridSize, blockSize, 0, active_stream>>>(
        index.d_sorted_keys, index.d_value_offsets, index.d_value_sizes, index.d_flat_values, index.total_elements,
        d_seqs, d_offsets, d_lengths, num_reads, kmer_len, kmer_mask, is_protein, is_pair_end,
        d_global_gene_depth, d_global_gene_counts, 
        ((stream_idx == 0) ? d_read_align_outputs_st0 : d_read_align_outputs_st1),
        d_gene_offsets_in_depth, d_gene_lengths, read_window_step,
        enable_vcall // 💡 追記：カーネル関数側へ確実にスイッチをパス！
    );

    delete[] h_read_offsets;
}
