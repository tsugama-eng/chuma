#ifndef CUDA_BRIDGE_H
#define CUDA_BRIDGE_H

#include <cstdint>
#include <cstddef>

struct DeviceMatchInfo {
    uint32_t gene_id;
    uint32_t pos;
};

struct CudaFlatIndex {
    uint64_t* d_sorted_keys;
    uint32_t* d_value_offsets;
    uint32_t* d_value_sizes;
    DeviceMatchInfo* d_flat_values;
    size_t total_elements;
};

// 🎯 [MODIFIED] CPU版のアライメント復元に必要な生の位置と高さを直接返す構造体
struct DeviceAlignmentOutput {
    int32_t mapped_gene_id;   // マップ先の遺伝子ID (-1なら未マップ)
    int32_t best_offset1;     // 最もシードが密集したリファレンス上のマッピング開始位置（絶対座標）
    int32_t best_offset2;     // 2番目にシードが密集したマッピング開始位置（インデル判定用絶対座標）
    uint32_t max_h1;          // 1番目の山の高さ（シードヒット数）
    uint32_t max_h2;          // 2番目の山の高さ（シードヒット数）
};

extern "C" {
    void init_cuda_runtime_buffers(size_t max_reads, size_t max_bases, uint32_t num_genes, const uint32_t* h_gene_lengths);
    void free_cuda_runtime_buffers();
    void reset_cuda_depth_buffers();
    void download_cuda_alignment_outputs(DeviceAlignmentOutput* h_dest_aligns, double* h_dest_gene_counts, size_t num_gpu_calls);
    void download_cuda_depth_and_counts(double* h_dest_flat_depth, double* h_dest_gene_counts);
    // cuda_bridge.h の最下部
    void run_kmer_lookup_cuda_vram_complete(
        const CudaFlatIndex& index, const uint8_t* h_read_seqs, size_t total_flat_bases, const uint32_t* h_read_lengths,
        size_t num_reads, size_t kmer_len, uint64_t kmer_mask, bool is_protein, bool is_pair_end, int stream_idx,
        size_t read_window_step, bool enable_vcall
    );
}

#endif // CUDA_BRIDGE_H
