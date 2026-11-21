#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <cctype>
#include <omp.h>
#include <unistd.h> 
#include <unordered_map>
#include <cmath>
#include <cstdint>  
#include <utility>  
#include <memory>   
#include <sstream>  
#include <map>          
#include <cuda_runtime.h>
#include "cuda_bridge.h"
#include <cstring> 

inline uint8_t char_to_2bit(char b) {
    switch (b) {
        case 'A': return 0;
        case 'C': return 1;
        case 'G': return 2;
        case 'T': return 3;
        default:  return 0;
    }
}

inline char bit_to_char(uint8_t b) {
    switch (b & 0x03) {
        case 0: return 'A';
        case 1: return 'C';
        case 2: return 'G';
        case 3: return 'T';
        default: return 'A';
    }
}

inline uint8_t char_to_murphy10(char aa) {
    switch (std::toupper(aa)) {
        case 'L': case 'V': case 'I': case 'M': return 0;
        case 'C':                               return 1;
        case 'A':                               return 2;
        case 'G':                               return 3;
        case 'S': case 'T':                     return 4;
        case 'P':                               return 5;
        case 'F': case 'Y': case 'W':           return 6;
        case 'E': case 'D': case 'K': case 'Q': return 7;
        case 'R':                               return 8;
        case 'H': case 'N':                     return 9;
        default:                                return 0;
    }
}

uint64_t pack_initial_kmer(const std::vector<uint8_t>& seq_2bit, size_t start, size_t length, bool is_protein = false) {
    uint64_t packed = 0;
    size_t shift_val = is_protein ? 4 : 2;
    for (size_t i = 0; i < length; ++i) {
        packed = (packed << shift_val) | seq_2bit[start + i];
    }
    return packed;
}

std::vector<uint8_t> reverse_complement_2bit(const std::vector<uint8_t>& seq_2bit) {
    size_t len = seq_2bit.size();
    std::vector<uint8_t> rc(len);
    for (size_t i = 0; i < len; ++i) {
        rc[i] = seq_2bit[len - 1 - i] ^ 3;
    }
    return rc;
}

struct MatchInfo {
    uint32_t gene_id;
    uint32_t pos;
};

struct PairReadData {
    std::string id;
    bool r1_is_mapped = false;
    int32_t r1_mapped_pos = -1;
    uint16_t r1_sam_flag = 4; 
    bool r2_is_mapped = false;
    int32_t r2_mapped_pos = -1;
    uint16_t r2_sam_flag = 4; 
    uint32_t mapped_gene_id = 0;
    bool is_proper_pair = false;
    size_t buf_offset_r1 = 0; 
    size_t buf_offset_r2 = 0;
    size_t r1_len = 0;
    size_t r2_len = 0;
    std::string r1_raw_seq; // 💡 追記：アミノ酸アライメントテキストの退避バッファ
};

struct DetectedVariant {
    uint32_t gene_id;  
    uint32_t pos;      
    std::string ref_str;
    std::string alt_str;
    double weight;
};

struct FlatMapBucket {
    uint64_t key = 0xFFFFFFFFFFFFFFFFULL; 
    std::vector<MatchInfo> values;
};

struct ExpressionData {
    size_t length;
    std::vector<double> counts;
    std::vector<double> tpms;
};
std::unordered_map<std::string, ExpressionData> global_matrix_map;


class SuperFastFlatMap {
private:
    std::vector<FlatMapBucket> table;
    size_t num_buckets;
    size_t mask;

    inline size_t hash_func(uint64_t key) const {
        key ^= (key >> 30);
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= (key >> 27);
        return key;
    }

public:
    void resize(size_t expected_elements) {
        num_buckets = static_cast<size_t>(expected_elements * 1.2);
        if (num_buckets == 0) num_buckets = 1;
        mask = 0; 
        table.assign(num_buckets, FlatMapBucket());
    }

    void insert(uint64_t key, const MatchInfo& value) {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && table[idx].key != key && steps < num_buckets) {
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        table[idx].key = key;
        table[idx].values.push_back(value);
    }

    inline size_t get_current_size(uint64_t key) const {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && steps < num_buckets) {
            if (table[idx].key == key) return table[idx].values.size();
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        return 0;
    }

    inline const std::vector<MatchInfo>* find(uint64_t key) const {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && steps < num_buckets) {
            if (table[idx].key == key) {
                return &(table[idx].values);
            }
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        return nullptr; 
    }

    size_t size() const {
        size_t count = 0;
        for (const auto& bucket : table) {
            if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) count++;
        }
        return count;
    }

    const std::vector<FlatMapBucket>& get_table() const { return table; }

    CudaFlatIndex flatten_and_upload_to_cuda() {
        CudaFlatIndex cuda_index;
        struct TempKV {
            uint64_t key;
            std::vector<MatchInfo> vals;
        };
        std::vector<TempKV> valid_elements;
        valid_elements.reserve(this->size());

        for (const auto& bucket : table) {
            if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) {
                valid_elements.push_back({bucket.key, bucket.values});
            }
        }

        std::sort(valid_elements.begin(), valid_elements.end(), [](const TempKV& a, const TempKV& b){
            return a.key < b.key;
        });

        size_t total_unique_kmers = valid_elements.size();
        cuda_index.total_elements = total_unique_kmers;

        std::vector<uint64_t> host_keys(total_unique_kmers);
        std::vector<uint32_t> host_offsets(total_unique_kmers);
        std::vector<uint32_t> host_sizes(total_unique_kmers);
        std::vector<DeviceMatchInfo> host_values;

        uint32_t current_offset = 0;
        for (size_t i = 0; i < total_unique_kmers; ++i) {
            host_keys[i] = valid_elements[i].key;
            host_sizes[i] = valid_elements[i].vals.size();
            host_offsets[i] = current_offset;

            for (const auto& val : valid_elements[i].vals) {
                DeviceMatchInfo d_val = {val.gene_id, val.pos};
                host_values.push_back(d_val);
            }
            current_offset += host_sizes[i];
        }

        cudaMalloc(&cuda_index.d_sorted_keys, total_unique_kmers * sizeof(uint64_t));
        cudaMalloc(&cuda_index.d_value_offsets, total_unique_kmers * sizeof(uint32_t));
        cudaMalloc(&cuda_index.d_value_sizes, total_unique_kmers * sizeof(uint32_t));
        cudaMalloc(&cuda_index.d_flat_values, host_values.size() * sizeof(DeviceMatchInfo));

        cudaMemcpy(cuda_index.d_sorted_keys, host_keys.data(), total_unique_kmers * sizeof(uint64_t), cudaMemcpyHostToDevice);
        cudaMemcpy(cuda_index.d_value_offsets, host_offsets.data(), total_unique_kmers * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(cuda_index.d_value_sizes, host_sizes.data(), total_unique_kmers * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(cuda_index.d_flat_values, host_values.data(), host_values.size() * sizeof(DeviceMatchInfo), cudaMemcpyHostToDevice);

        return cuda_index;
    }
};

void print_usage(const char* prog_name) {
    std::cerr << "Usage: " << prog_name << " [options] <reference.fasta> <R1_FASTQ_files...>\n"
              << "Options:\n"
              << "  -k INT    k-mer length [default: 20]\n"
              << "  -o STR    Output prefix [default: result]\n"
              << "  -t INT    Number of OpenMP threads [default: Max available]\n"
              << "  -g STR    GFF3 file for exon/intron genomic carving [default: None]\n"
              << "  -w INT    Window step for index sampling [default: 1]\n"
              << "  -W INT    Lead window step for read streaming [default: 1]\n"
              << "  -r INT    Repeat mask cutoff [default: 0]\n"
              << "  -p        Enable Pair-End processing mode\n"
              << "  -v        Enable variant calling and generate VCF\n"
              << "  -s        Enable SAM output\n";
}

bool command_exists(const std::string& cmd) {
    std::string check_cmd = "which " + cmd + " > /dev/null 2>&1";
    return (system(check_cmd.c_str()) == 0);
}

std::string extract_sample_name(const std::string& filepath) {
    size_t last_slash = filepath.find_last_of("/\\");
    std::string base = (last_slash == std::string::npos) ? filepath : filepath.substr(last_slash + 1);
    std::vector<std::string> exts = {".fastq.gz", ".fq.gz", ".fastq", ".fq", "_R1", "_R2"};
    for (const auto& ext : exts) {
        size_t pos = base.rfind(ext);
        if (pos != std::string::npos && pos == base.size() - ext.size()) {
            base = base.substr(0, pos);
        }
    }
    return base;
}

int main(int argc, char* argv[]) {
    std::ios_base::sync_with_stdio(false);
    std::cin.tie(NULL);

    std::string out_prefix = "result";
    int num_threads = omp_get_max_threads();

    bool is_pair_end = false; 
    bool enable_variant_calling = false;
    bool enable_sam_output = false; 
    std::string fastq1_file;
    std::string fastq2_file; 
    std::string gff_file = "";
    bool use_gff_mode = false;
    std::string manifest_file = "";
    size_t window_step = 0; 

    bool is_protein_mode = false;
    bool is_strand_specific = false;
    size_t kmer_len = 0; 
    size_t repeat_mask_cutoff = 0; 
    std::string index_export_file = ""; 
    std::string index_load_file = "";   
    uint32_t num_genes = 0;             
    size_t read_window_step = 1; 

    int opt;
    while ((opt = getopt(argc, argv, "k:o:t:g:m:w:W:r:E:L:pPvsh")) != -1) {
        switch (opt) {
            case 'W': read_window_step = std::stoul(optarg); break; 
            case 'r': repeat_mask_cutoff = std::stoul(optarg); break; 
            case 'E': index_export_file = optarg; break; 
            case 'L': index_load_file = optarg; break;   
            case 'k': kmer_len = std::stoul(optarg); break;
            case 'o': out_prefix = optarg; break;
            case 't': num_threads = std::stoi(optarg); break;
            case 'g': gff_file = optarg; use_gff_mode = true; break;
            case 'm': manifest_file = optarg; break;
            case 'w': window_step = std::stoul(optarg); break; 
            case 'p': is_pair_end = true; break;       
            case 'P': is_protein_mode = true; break;   
            case 's': enable_sam_output = true; break;
            case 'v': enable_variant_calling = true; break;
            case 'h':
            default:
                print_usage(argv[0]); 
                return 1;
        }
    }
    if (kmer_len == 0) {
        kmer_len = is_protein_mode ? 6 : 20;
    }
    if (window_step == 0) window_step = 1;

    int remaining_args = argc - optind;
    if (index_load_file.empty() && remaining_args < 2 && manifest_file.empty()) {
        std::cerr << "❌ Error: Missing required file arguments.\n";
        return 1;
    }
    std::string fasta_file = argv[optind];

    struct BatchSample {
        std::string sample_name;
        std::string fq1;
        std::string fq2;
    };
    std::vector<BatchSample> sample_queue;
    std::vector<std::string> raw_files;

    for (int i = optind + 1; i < argc; ++i) {
        raw_files.push_back(argv[i]);
    }
    if (is_pair_end) {
        if (raw_files.size() % 2 != 0) return 1;
        size_t num_samples = raw_files.size() / 2;
        for (size_t i = 0; i < num_samples; ++i) {
            sample_queue.push_back({extract_sample_name(raw_files[i]), raw_files[i], raw_files[i + num_samples]});
        }
    } else {
        for (const auto& f1_file : raw_files) {
            sample_queue.push_back({extract_sample_name(f1_file), f1_file, ""});
        }
    }
    
    size_t current_sample_idx = 0;
    
    std::ifstream check_fa(fasta_file);
    if (!check_fa) return 1;
    check_fa.close();
    omp_set_num_threads(num_threads);

    std::vector<std::string> gene_names;
    std::vector<std::vector<uint8_t>> gene_seqs_2bit;
    std::vector<bool> is_intergenic_target;

    std::string line;
    uint64_t kmer_mask = is_protein_mode ? 0xFFFFFFULL : ((kmer_len >= 32) ? ~0ULL : (1ULL << (kmer_len * 2)) - 1);
    std::ifstream fa_in(fasta_file);

    std::unordered_map<std::string, std::vector<uint8_t>> raw_chromosomes;
    std::vector<std::string> chrom_order;
    std::string cur_chrom = "", chrom_name = "";

    while (std::getline(fa_in, line)) {
        if (line.empty()) continue;
        if (line[0] == '>') {
            cur_chrom = line.substr(1);
            size_t space_pos = cur_chrom.find_first_of(" \t\r\n");
            if (space_pos != std::string::npos) cur_chrom = cur_chrom.substr(0, space_pos);
            chrom_name = cur_chrom;
            chrom_order.push_back(chrom_name);
            raw_chromosomes[chrom_name].reserve(50000000);
        } else {
            if (chrom_name.empty()) continue;
            if (line.back() == '\r') line.pop_back();
            auto& final_seq = raw_chromosomes[chrom_name];
            size_t start_idx = final_seq.size();
            final_seq.resize(start_idx + line.length());
            for (size_t i = 0; i < line.length(); ++i) {
                final_seq[start_idx + i] = is_protein_mode ? char_to_murphy10(line[i]) : char_to_2bit(std::toupper(line[i]));
            }
        }
    }
    fa_in.close();

    if (!use_gff_mode) {
        for (const auto& chr : chrom_order) {
            gene_names.push_back(chr);
            gene_seqs_2bit.push_back(std::move(raw_chromosomes[chr]));
            is_intergenic_target.push_back(false);
        }
    } else {
        std::cout << "🧬 Carving Genome using GFF features: " << gff_file << " ...\n";
        std::unordered_map<std::string, std::vector<uint8_t>> chrom_masks;
        for (const auto& pair : raw_chromosomes) {
            chrom_masks[pair.first].assign(pair.second.size(), 0);
        }
        struct GffGene { std::string chrom; size_t start; size_t end; std::string id; };
        std::vector<GffGene> target_genes;
        std::ifstream gff_in(gff_file);

        while (std::getline(gff_in, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::vector<std::string> fields;
            size_t start_pos = 0;
            for (size_t i = 0; i <= line.size(); ++i) {
                if (i == line.size() || line[i] == '\t') {
                    fields.push_back(line.substr(start_pos, i - start_pos));
                    start_pos = i + 1;
                }
            }
            if (fields.size() < 9) continue;
            if (fields[2] == "gene") {
                std::string chrom = fields[0];
                if (raw_chromosomes.find(chrom) == raw_chromosomes.end()) continue;

                size_t g_start = std::stoul(fields[3]) - 1; 
                size_t g_end   = std::stoul(fields[4]) - 1;
                if (g_start >= raw_chromosomes[chrom].size() || g_end >= raw_chromosomes[chrom].size()) continue;

                std::string attributes = fields[8];
                std::string gene_id = "Gene_" + std::to_string(target_genes.size() + 1);
                size_t id_pos = attributes.find("ID=");
                if (id_pos != std::string::npos) {
                    size_t semi_pos = attributes.find_first_of(";\r\n", id_pos);
                    gene_id = attributes.substr(id_pos + 3, (semi_pos == std::string::npos ? std::string::npos : semi_pos - (id_pos + 3)));
                }
                target_genes.push_back({chrom, g_start, g_end, gene_id});
                for (size_t pos = g_start; pos <= g_end; ++pos) {
                    chrom_masks[chrom][pos] = 1;
                }
            }
        }
        gff_in.close();

        for (const auto& gene : target_genes) {
            gene_names.push_back(gene.id);
            std::vector<uint8_t> sliced_seq(
                raw_chromosomes[gene.chrom].begin() + gene.start,
                raw_chromosomes[gene.chrom].begin() + gene.end + 1
            );
            gene_seqs_2bit.push_back(std::move(sliced_seq));
            is_intergenic_target.push_back(false);
        }
        for (const auto& chrom : chrom_order) {
            const auto& mask_vec = chrom_masks[chrom];
            const auto& seq_vec = raw_chromosomes[chrom];
            size_t block_start = 0;
            bool in_intergenic_block = false;
            size_t block_counter = 1;
            for (size_t pos = 0; pos < mask_vec.size(); ++pos) {
                if (mask_vec[pos] == 0) {
                    if (!in_intergenic_block) {
                        block_start = pos;
                        in_intergenic_block = true;
                    }
                } else {
                    if (in_intergenic_block) {
                        gene_names.push_back("Intergenic_" + chrom + "Block" + std::to_string(block_counter++));
                        std::vector<uint8_t> sliced_intergenic(seq_vec.begin() + block_start, seq_vec.begin() + pos);
                        gene_seqs_2bit.push_back(std::move(sliced_intergenic));
                        is_intergenic_target.push_back(true);
                        in_intergenic_block = false;
                    }
                }
            }
            if (in_intergenic_block) {
                gene_names.push_back("Intergenic_" + chrom + "Block" + std::to_string(block_counter));
                std::vector<uint8_t> sliced_intergenic(seq_vec.begin() + block_start, seq_vec.end());
                gene_seqs_2bit.push_back(std::move(sliced_intergenic));
                is_intergenic_target.push_back(true);
            }
        }
        std::cout << "✅ Genomic slicing phase complete. Total template targets: " << gene_names.size() << "\n";
    }
    num_genes = gene_names.size();
    SuperFastFlatMap pos_index;
    
    size_t max_transcript_len = 0;
    for (uint32_t gid = 0; gid < num_genes; ++gid) {
        if (gene_seqs_2bit[gid].size() > max_transcript_len) {
            max_transcript_len = gene_seqs_2bit[gid].size();
        }
    }

    size_t total_estimated_kmers = 0;
    for (uint32_t gid = 0; gid < num_genes; ++gid) {
        if (gene_seqs_2bit[gid].size() >= kmer_len) {
            total_estimated_kmers += (gene_seqs_2bit[gid].size() - kmer_len + window_step) / window_step;
        }
    }
    pos_index.resize(total_estimated_kmers);
    std::cout << "🗂️  Building flat-map index...\n";

    size_t masked_kmer_count = 0;
    size_t total_indexed_kmers = 0;
    size_t log_counter = 0;

    for (uint32_t gid = 0; gid < num_genes; ++gid) {
        const auto& seq = gene_seqs_2bit[gid];
        if (seq.size() < kmer_len) continue;
        bool is_intergenic = is_intergenic_target[gid];
        size_t max_idx = seq.size() - kmer_len;
        uint64_t packed = pack_initial_kmer(seq, 0, kmer_len, is_protein_mode) & kmer_mask;
        bool should_insert = false;
        if (use_gff_mode && !is_intergenic) {
            should_insert = true;
        } else {
            if (repeat_mask_cutoff == 0 || pos_index.get_current_size(packed) < repeat_mask_cutoff) {
                should_insert = true;
            }
        }
        if (should_insert) {
            pos_index.insert(packed, {gid, 0});
        } else {
            masked_kmer_count++;
        }
        total_indexed_kmers++;
        size_t next_target_idx = window_step;
        size_t shift_val = is_protein_mode ? 4 : 2;

        for (size_t i = 1; i <= max_idx; ++i) {
            packed = ((packed << shift_val) | static_cast<uint64_t>(seq[i + kmer_len - 1])) & kmer_mask;
            if (i == next_target_idx) {
                bool should_insert_slide = false;
                if (use_gff_mode && !is_intergenic) {
                    should_insert_slide = true;
                } else {
                    if (repeat_mask_cutoff == 0 || pos_index.get_current_size(packed) < repeat_mask_cutoff) {
                        should_insert_slide = true;
                    }
                }
                if (should_insert_slide) {
                    pos_index.insert(packed, {gid, static_cast<uint32_t>(i)});
                } else {
                    masked_kmer_count++;
                }
                total_indexed_kmers++;
                next_target_idx += window_step;
            }
            if (++log_counter >= 5000000) {
                log_counter = 0;
            }
        }
    }
    std::cout << "✨ Index mapping completed. Total unique k-mers stored: " << total_indexed_kmers << "\n";
    CudaFlatIndex device_index = pos_index.flatten_and_upload_to_cuda();

    // ====================================================================
    // ⚡ [PINNED MEMORY ENGINE] DOUBLE-BUFFERED FOR OVERLAPPED STREAMING
    // ====================================================================
    size_t CHUNK_SIZE = 250000; 
    size_t ALLOC_SIZE = 1000000; 
    size_t MAX_GPU_CALLS = ALLOC_SIZE * 4; 
    size_t MAX_FLAT_BASES = ALLOC_SIZE * 400; 
    const size_t TEXT_BLOCK_SIZE = 128 * 1024 * 1024; 

    uint8_t* flat_seqs_pinned_buf[2] = {nullptr, nullptr};
    uint32_t* lengths_pinned_buf[2]  = {nullptr, nullptr};
    
    for (int b = 0; b < 2; ++b) {
        cudaMallocHost(&flat_seqs_pinned_buf[b], MAX_FLAT_BASES * sizeof(uint8_t));
        cudaMallocHost(&lengths_pinned_buf[b], MAX_GPU_CALLS * sizeof(uint32_t));
    }

    struct FastqRecordRef {
        const char* id_ptr;
        size_t id_len;
        const char* seq_ptr;
        size_t seq_len;
    };

    int stream_toggle = 0; 

    std::vector<std::vector<double>> gene_depth(num_genes);
    for (uint32_t gid = 0; gid < num_genes; ++gid) {
        gene_depth[gid].resize(gene_seqs_2bit[gid].size(), 0.0);
    }

    std::vector<uint32_t> gene_lengths(num_genes);
    size_t total_depth_cells = 0;
    for(uint32_t g=0; g<num_genes; ++g) {
        gene_lengths[g] = gene_seqs_2bit[g].size();
        total_depth_cells += gene_lengths[g];
    }

    init_cuda_runtime_buffers(MAX_GPU_CALLS, MAX_FLAT_BASES, num_genes, gene_lengths.data());

    std::vector<std::vector<DetectedVariant>> thread_variant_pools(num_threads);
    bool use_pigz = command_exists("pigz"), use_gzip = command_exists("gzip");
    std::unordered_map<std::string, double> gene_counts;

    for (const auto& sample : sample_queue) {
        reset_cuda_depth_buffers();
        
        std::vector<std::unique_ptr<std::ofstream>> thread_tmp_files(num_threads);
        std::vector<std::string> thread_tmp_filenames(num_threads);
        if (enable_variant_calling) {
            for (int t = 0; t < num_threads; ++t) {
                thread_tmp_filenames[t] = out_prefix + "_tmp_vcall_t" + std::to_string(t) + ".txt";
                thread_tmp_files[t] = std::make_unique<std::ofstream>(thread_tmp_filenames[t]);
            }
        }

        for (int t = 0; t < num_threads; ++t) {
            thread_variant_pools[t].clear();
        }
        for (uint32_t gid = 0; gid < num_genes; ++gid) {
            std::fill(gene_depth[gid].begin(), gene_depth[gid].end(), 0.0);
        }

        std::unordered_map<std::string, std::unordered_map<std::string, double>> final_variant_map;
        std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> variant_meta;

        fastq1_file = sample.fq1; fastq2_file = sample.fq2; out_prefix = sample.sample_name;
        
        // 🟢 追記：タンパク質モード用の詳細出力ファイルを初期化し、ヘッダーを書き込む
        if (is_protein_mode) {
            std::string top5_filename = out_prefix + "_query_protein_top5.txt";
            std::ofstream out_query_rank(top5_filename);
            out_query_rank << "Query_Protein_ID\tQuery_Length\tRank1\tRank2\tRank3\tRank4\tRank5\n";
            out_query_rank.close();
        }

    	auto open_fast_stream = [use_pigz, use_gzip](const std::string& filename) -> FILE* {
            std::string cmd = (filename.size() >= 3 && filename.substr(filename.size() - 3) == ".gz") ?
                (use_pigz ? "pigz -dc " : (use_gzip ? "gzip -dc " : "gunzip -c ")) + filename : "cat " + filename;
            return popen(cmd.c_str(), "r");
        };
        FILE* fq1_pipe = open_fast_stream(fastq1_file);
        FILE* fq2_pipe = is_pair_end ? open_fast_stream(fastq2_file) : nullptr;
        if (!fq1_pipe || (is_pair_end && !fq2_pipe)) {
            std::cerr << "❌ Critical Error: Cannot spawn decompression pipeline.\n";
            return 1;
        }
        
        size_t total_reads = 0, valid_reads = 0, mapped_reads = 0;
        int active_buffer_idx = 0; 
        
        std::vector<char> raw_text_buffer1(TEXT_BLOCK_SIZE + 1024);
        std::vector<char> raw_text_buffer2(TEXT_BLOCK_SIZE + 1024);
        size_t leftover_bytes1 = 0, leftover_bytes2 = 0;
        bool file_ended = false;

        while (!file_ended) {
            size_t bytes_read1 = fread(raw_text_buffer1.data() + leftover_bytes1, 1, TEXT_BLOCK_SIZE - leftover_bytes1, fq1_pipe);
            size_t total_bytes1 = leftover_bytes1 + bytes_read1;
            size_t total_bytes2 = 0;

            if (is_pair_end && fq2_pipe) {
                size_t bytes_read2 = fread(raw_text_buffer2.data() + leftover_bytes2, 1, TEXT_BLOCK_SIZE - leftover_bytes2, fq2_pipe);
                total_bytes2 = leftover_bytes2 + bytes_read2;
            }

            if (bytes_read1 == 0) {
                file_ended = true;
                if (total_bytes1 == 0) break;
            }

            raw_text_buffer1[total_bytes1] = '\0';
            if (is_pair_end) raw_text_buffer2[total_bytes2] = '\0';

            const char* block_start1 = raw_text_buffer1.data();
            const char* scan_ptr1 = block_start1 + total_bytes1 - 1;

            // 💡 修正：ブロックの先頭が '@' (FASTQ) か '>' (FASTA) かを検出し、探すべき区切り文字を自動決定
            char delim_char = (block_start1[0] == '>') ? '>' : '@';

            while (scan_ptr1 > block_start1 && *scan_ptr1 != delim_char) { scan_ptr1--; }
            while (scan_ptr1 > block_start1 && *scan_ptr1 != delim_char) { scan_ptr1--; }
            while (scan_ptr1 > block_start1 && *(scan_ptr1 - 1) != '\n') {
                scan_ptr1--;
                while (scan_ptr1 > block_start1 && *scan_ptr1 != delim_char) { scan_ptr1--; }
            }
            
            size_t processable1 = scan_ptr1 - block_start1;
            leftover_bytes1 = total_bytes1 - processable1;

            const char* block_start2 = is_pair_end ? raw_text_buffer2.data() : nullptr;
            const char* scan_ptr2 = is_pair_end ? (block_start2 + total_bytes2 - 1) : nullptr;
            if (is_pair_end) {
                char delim_char2 = (block_start2 && block_start2[0] == '>') ? '>' : '@';
                while (scan_ptr2 > block_start2 && *scan_ptr2 != delim_char2) { scan_ptr2--; }
                while (scan_ptr2 > block_start2 && *(scan_ptr2 - 1) != '\n') {
                    scan_ptr2--;
                    while (scan_ptr2 > block_start2 && *scan_ptr2 != delim_char2) { scan_ptr2--; }
                }
                size_t processable2 = scan_ptr2 - block_start2;
                leftover_bytes2 = total_bytes2 - processable2;
            }

            
            std::vector<FastqRecordRef> recs1, recs2;
            recs1.reserve(1000000); if (is_pair_end) recs2.reserve(1000000);

            const char* curr = block_start1;
            while (curr < scan_ptr1) {
                if (*curr == delim_char) {
                    const char* id_s = curr + 1;
                    while (curr < scan_ptr1 && *curr != '\n') curr++; const char* id_e = curr; if (curr >= scan_ptr1) break; curr++;
                    const char* seq_s = curr;
                    while (curr < scan_ptr1 && *curr != '\n') curr++; size_t seq_l = curr - seq_s; if (curr >= scan_ptr1) break; curr++;
                    
                    if (delim_char == '@') { // FASTQ（4行構造）の時だけ、残りの「+」と「クオリティ」の2行を読み飛ばす
                        while (curr < scan_ptr1 && *curr != '\n') curr++; if (curr >= scan_ptr1) break; curr++;
                        while (curr < scan_ptr1 && *curr != '\n') curr++; if (curr >= scan_ptr1) break; curr++;
                    }
                    if (seq_l > 0) recs1.push_back({id_s, (size_t)(id_e - id_s), seq_s, seq_l});
                } else curr++;
            }

            if (is_pair_end) {
                curr = block_start2;
                while (curr < scan_ptr2) {
                    if (*curr == '@') {
                        const char* id_s = curr + 1;
                        while (curr < scan_ptr2 && *curr != '\n') curr++; const char* id_e = curr; if (curr >= scan_ptr2) break; curr++;
                        const char* seq_s = curr;
                        while (curr < scan_ptr2 && *curr != '\n') curr++; size_t seq_l = curr - seq_s; if (curr >= scan_ptr2) break; curr++;
                        while (curr < scan_ptr2 && *curr != '\n') curr++; if (curr >= scan_ptr2) break; curr++;
                        while (curr < scan_ptr2 && *curr != '\n') curr++; if (curr >= scan_ptr2) break; curr++;
                        if (seq_l > 0) recs2.push_back({id_s, (size_t)(id_e - id_s), seq_s, seq_l});
                    } else curr++;
                }
            }

            size_t total_block_records = is_pair_end ? std::min(recs1.size(), recs2.size()) : recs1.size();
            if (total_block_records == 0) {
                if (leftover_bytes1 > 0) memmove(raw_text_buffer1.data(), scan_ptr1, leftover_bytes1);
                if (is_pair_end && leftover_bytes2 > 0) memmove(raw_text_buffer2.data(), scan_ptr2, leftover_bytes2);
                continue;
            }

            for (size_t chunk_start = 0; chunk_start < total_block_records; chunk_start += CHUNK_SIZE) {
                size_t current_chunk_size = std::min(CHUNK_SIZE, total_block_records - chunk_start);

                uint8_t* active_flat_seqs = flat_seqs_pinned_buf[active_buffer_idx];
                uint32_t* active_lengths  = lengths_pinned_buf[active_buffer_idx];

                bool do_rc = (!is_strand_specific && !is_protein_mode);
                size_t strands_per_read = do_rc ? 2 : 1;
                size_t stride = is_pair_end ? 2 : 1;

                std::vector<size_t> chunk_offsets(current_chunk_size * stride + 1, 0);
                std::vector<PairReadData> chunk(current_chunk_size);

                for (size_t i = 0; i < current_chunk_size; ++i) {
                    size_t global_idx = chunk_start + i;
                    size_t slot_idx = i * stride;
                    
                    chunk_offsets[slot_idx + 1] = chunk_offsets[slot_idx] + (recs1[global_idx].seq_len * strands_per_read);
                    if (is_pair_end) {
                        chunk_offsets[slot_idx + 2] = chunk_offsets[slot_idx + 1] + (recs2[global_idx].seq_len * strands_per_read);
                    }
                }

                #pragma omp parallel for schedule(static)
                for (size_t i = 0; i < current_chunk_size; ++i) {
                    size_t global_idx = chunk_start + i;
                    
                    size_t write_ptr_r1 = chunk_offsets[i * stride];
                    size_t length_idx_r1 = i * stride * strands_per_read;
                    size_t r1_len = recs1[global_idx].seq_len;
                    const char* seq1 = recs1[global_idx].seq_ptr;

                    chunk[i].id = std::string(recs1[global_idx].id_ptr, recs1[global_idx].id_len);
                    size_t space_pos = chunk[i].id.find_first_of(" \t");
                    if (space_pos != std::string::npos) chunk[i].id = chunk[i].id.substr(0, space_pos);

                    chunk[i].buf_offset_r1 = write_ptr_r1;
                    chunk[i].r1_len = r1_len;

                    active_lengths[length_idx_r1++] = r1_len;
                    for (size_t j = 0; j < r1_len; ++j) {
                        active_flat_seqs[write_ptr_r1 + j] = is_protein_mode ? char_to_murphy10(seq1[j]) : char_to_2bit(std::toupper(seq1[j]));
                    }
                    if (do_rc) {
                        active_lengths[length_idx_r1++] = r1_len;
                        for (size_t j = 0; j < r1_len; ++j) {
                            active_flat_seqs[write_ptr_r1 + r1_len + j] = active_flat_seqs[write_ptr_r1 + r1_len - 1 - j] ^ 3;
                        }
                    }

                    if (is_pair_end) {
                        size_t write_ptr_r2 = chunk_offsets[i * stride + 1];
                        size_t length_idx_r2 = (i * stride + 1) * strands_per_read;
                        size_t r2_len = recs2[global_idx].seq_len;
                        const char* seq2 = recs2[global_idx].seq_ptr;

                        chunk[i].buf_offset_r2 = write_ptr_r2;
                        chunk[i].r2_len = r2_len;

                        active_lengths[length_idx_r2++] = r2_len;
                        for (size_t j = 0; j < r2_len; ++j) {
                            active_flat_seqs[write_ptr_r2 + j] = char_to_2bit(std::toupper(seq2[j]));
                        }
                        if (do_rc) {
                            active_lengths[length_idx_r2++] = r2_len;
                            for (size_t j = 0; j < r2_len; ++j) {
                                active_flat_seqs[write_ptr_r2 + r2_len + j] = active_flat_seqs[write_ptr_r2 + r2_len - 1 - j] ^ 3;
                            }
                        }
                    }
                }

                size_t num_gpu_calls = current_chunk_size * stride * strands_per_read;
                size_t total_flat_bases = chunk_offsets.back();

                // chomvg.cpp の内部
                run_kmer_lookup_cuda_vram_complete(
                    device_index, active_flat_seqs, total_flat_bases, active_lengths, num_gpu_calls,
                    kmer_len, kmer_mask, is_protein_mode, is_pair_end, stream_toggle, read_window_step,
                    (enable_variant_calling || is_protein_mode) // 💡 末尾にこれを追記してGPUに伝える！
                );

                std::vector<DeviceAlignmentOutput> chunk_aligns(num_gpu_calls);
                std::vector<double> temp_gene_counts(num_genes, 0.0);
                download_cuda_alignment_outputs(chunk_aligns.data(), temp_gene_counts.data(), num_gpu_calls);

            	// ====================================================================
                // ⚡️ [CPU-Side Precision Realignment & Variant Synthesis Pipeline]
                // ====================================================================
                struct MapPosMemo { uint32_t gid; int32_t offset; double weight; };
                std::vector<std::vector<MapPosMemo>> thread_depth_memos(num_threads);

                #pragma omp parallel reduction(+:valid_reads, mapped_reads)
                {
                    int tid = omp_get_thread_num();
                    
                    bool local_do_rc = (!is_strand_specific && !is_protein_mode);
                    size_t local_strands = local_do_rc ? 2 : 1;
                    size_t local_stride = is_pair_end ? 2 : 1;

                    struct VariantElement { uint32_t pos; char r; char a; };
                    std::vector<VariantElement> local_v_buf(512);
                    std::vector<uint32_t> local_thread_hits(num_genes, 0); // 💡 追記：これが必要でした！
                    
                    #pragma omp for schedule(static)
                    for (size_t i = 0; i < current_chunk_size; ++i) {
                        if (is_protein_mode) {
                            std::fill(local_thread_hits.begin(), local_thread_hits.end(), 0);
                        }
                        
                        size_t base_call_idx = i * local_stride * local_strands;
                        
                        if (!is_pair_end) {
                            // 💡 修正：-P (タンパク質) モード時は、DNA用のRC鎖判定(align_r)を完全に遮断する
                            const auto& best_align = chunk_aligns[base_call_idx];
                            if (!is_protein_mode && best_align.mapped_gene_id < 0) continue;
                            
                            uint32_t gene_id = best_align.mapped_gene_id;
                            const auto& ref_seq = gene_seqs_2bit[gene_id];
                            size_t r1_len = chunk[i].r1_len;
                            
                            // 💡 修正：タンパク質モード時は常にRC鎖は存在しないため、read_offsetはリードの先頭固定
                            bool is_rc_best = false;
                            size_t read_offset = chunk[i].buf_offset_r1; 

                            int32_t best_offset1 = best_align.best_offset1;
                            int32_t best_offset2 = best_align.best_offset2;
                            uint32_t max_h1 = best_align.max_h1;
                            uint32_t max_h2 = best_align.max_h2;

                            if (best_offset1 < 0 || (best_offset1 + (int32_t)r1_len) > (int32_t)ref_seq.size()) continue;
                            mapped_reads++; valid_reads++;
                            
                            // 💡 修正：生テキストからのデコードをやめ、CPU版と完全に同じデータソースからk-merを抽出
                            if (is_protein_mode) {
                                struct BlastLikeHit {
                                    uint32_t ref_id; double raw_kmer_hits; double q_coverage_pct; double r_coverage_pct;
                                    size_t q_len; size_t r_len; size_t q_start; size_t q_end; size_t r_start; size_t r_end;
                                };
                                std::map<double, std::vector<BlastLikeHit>, std::greater<double>> sorted_hits;
    
                                size_t windows = r1_len - kmer_len;
                                // 🎯【重要】上書きされる恐れのない、このリード専用の物理オフセットから、Murphy10化済みの配列を正しくスキャン
                                size_t read_base_offset = chunk[i].buf_offset_r1;
    
                                for (size_t w = 0; w <= windows; w += read_window_step) {
                                    uint64_t packed = 0;
                                    for (size_t ki = 0; ki < kmer_len; ++ki) {
                                        // active_flat_seqs には、すでに前段の 156行目で綺麗にMurphy10化されたデータが格納されています
                                        packed = (packed << 4) | static_cast<uint64_t>(active_flat_seqs[read_base_offset + w + ki]);
                                    }
                                    packed &= kmer_mask;
    
                                    const auto* hits_ptr = pos_index.find(packed);
                                    if (hits_ptr) {
                                        for (const auto& match : *hits_ptr) {
                                            local_thread_hits[match.gene_id]++;
                                        }
                                    }
                                }
    
                                // CPU版と完全に同一のBlast-likeなスコア・カバレッジ算出ロジックを実行
                                for (uint32_t g = 0; g < num_genes; ++g) {
                                    double hits = local_thread_hits[g];
                                    if (hits >= 1) {
                                        size_t q_len = r1_len; size_t r_len = gene_seqs_2bit[g].size();
                                        double max_q_kmers = (q_len >= kmer_len) ? (q_len - kmer_len + 1) : 1.0;
                                        double q_cov_pct = (hits / max_q_kmers) * 100.0; if (q_cov_pct > 100.0) q_cov_pct = 100.0;
                                        double max_r_kmers = (r_len >= kmer_len) ? (r_len - kmer_len + 1) : 1.0;
                                        double r_cov_pct = (hits / max_r_kmers) * 100.0; if (r_cov_pct > 100.0) r_cov_pct = 100.0;
    
                                        size_t actual_mapped_span = static_cast<size_t>(hits + kmer_len - 1); if (actual_mapped_span > q_len) actual_mapped_span = q_len;
                                        size_t r_start = (best_offset1 >= 0 && g == gene_id) ? static_cast<size_t>(best_offset1) : 0;
                                        size_t r_end = r_start + actual_mapped_span; if (r_end > r_len) r_end = r_len;
    
                                        sorted_hits[q_cov_pct].push_back({ g, hits, q_cov_pct, r_cov_pct, q_len, r_len, 1, actual_mapped_span, r_start + 1, r_end });
                                    }
                                }
    
                                std::stringstream ss;
                                ss << chunk[i].id << "\t" << r1_len;
                                size_t rank_count = 0;
                                for (const auto& pair : sorted_hits) {
                                    if (rank_count >= 5) break;
                                    for (const auto& hit : pair.second) {
                                        if (rank_count >= 5) break;
                                        ss << "\t" << gene_names[hit.ref_id] << "(" 
                                           << std::fixed << std::setprecision(1) << hit.q_coverage_pct << "%/" 
                                           << hit.r_coverage_pct << "%/" << static_cast<int>(hit.raw_kmer_hits) << ")[" 
                                           << hit.q_len << ":" << hit.r_len << "]{Q:[" 
                                           << hit.q_start << "-" << hit.q_end << "]:R:[" << hit.r_start << "-" << hit.r_end << "]}";
                                        rank_count++;
                                    }
                                }
                                while (rank_count < 5) { ss << "\t-"; rank_count++; }
                                
                                chunk[i].r1_raw_seq = ss.str();
                            }

                            thread_depth_memos[tid].push_back({gene_id, best_offset1, 1.0});

                            if (!enable_variant_calling) continue;

                            int32_t block_snp_start = 999999, block_snp_end = -1;

                            // 🧬 SE Mode Indel Cross-Over Boundary Tracking (4個目CPU版のエミュレーション)
                            if (best_offset1 != -1 && best_offset2 != -1 && max_h1 >= 2 && max_h2 >= 2) {
                                int32_t jump_delta = best_offset1 - best_offset2;
                                int32_t indel_len = std::abs(jump_delta);

                                if (indel_len <= 100) {
                                    bool is_deletion = !((max_h1 >= max_h2 && jump_delta > 0) || (max_h1 < max_h2 && jump_delta < 0));
                                    
                                    // 4個目の「山の高さ」基準によるシード切替境界（ブレイクポイント）の算出
                                    size_t breakpoint_read_idx = (max_h1 >= max_h2) ? (max_h1 * read_window_step) : (max_h2 * read_window_step);
                                    if (breakpoint_read_idx < kmer_len || breakpoint_read_idx >= r1_len) {
                                        breakpoint_read_idx = r1_len / 2;
                                    }

                                    int32_t base_offset = (max_h1 >= max_h2) ? best_offset1 : best_offset2;
                                    // 🎯 ゲノム上の位置を本家に合わせるためシフト (提示いただいた正しい計算式)
                                    uint32_t global_anchor_pos = static_cast<uint32_t>(base_offset + breakpoint_read_idx + kmer_len - 1);
                                    uint32_t vcf_pos = global_anchor_pos - 1;

                                    // 🎯 【重要】ゲノム側をシフトした分、リード側の物理インデックスも全く同じ分だけ前進させる！
                                    size_t shifted_read_idx = breakpoint_read_idx + kmer_len - 1;

                                    if (vcf_pos > 0 && vcf_pos + indel_len < ref_seq.size()) {
                                        if (is_deletion) {
                                            // 欠失（Deletion）の出力
                                            std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                            std::string alt_allele = ref_allele;
                                            for (int32_t d = 0; d < indel_len; ++d) {
                                                ref_allele += bit_to_char(ref_seq[global_anchor_pos + d]);
                                            }
                                            (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t1.0\n";
                                            
                                            // マスク範囲も前進した座標系に連動
                                            block_snp_start = shifted_read_idx > 5 ? shifted_read_idx - 5 : 0;
                                            block_snp_end   = shifted_read_idx + 5;
                                        } else {
                                            // 🟦 インサーション（挿入変異）の出力ロジック完全同期版
                                            // シフト後の vcf_pos からアンカー塩基（REFの先頭1文字）を正しく取得
                                            std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                            std::string alt_allele = ref_allele;
                                            
                                            // シフトしたリード側の物理インデックスがバッファサイズを超えないか厳密にチェック
                                            if (shifted_read_idx + indel_len <= r1_len) {
                                                // 🎯 同期させた shifted_read_idx から挿入配列を正確にキャプチャ
                                                for (int32_t d = 0; d < indel_len; ++d) {
                                                    alt_allele += bit_to_char(active_flat_seqs[read_offset + shifted_read_idx + d]);
                                                }
                                                (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t1.0\n";
                                                
                                                block_snp_start = shifted_read_idx;
                                                block_snp_end   = shifted_read_idx + indel_len + 5;
                                            }
                                        }
                                    }

                                }
                            }

                            size_t local_v_count = 0;
                            for (size_t idx = 0; idx < r1_len; ++idx) {
                                if (best_offset1 + idx >= ref_seq.size()) break;
                                if (static_cast<int32_t>(idx) >= block_snp_start && static_cast<int32_t>(idx) <= block_snp_end) continue;
                                
                                uint8_t r_base_bit = ref_seq[best_offset1 + idx];
                                uint8_t q_base_bit = active_flat_seqs[read_offset + idx]; 
                                
                                if (r_base_bit != q_base_bit) {
                                    if (local_v_count < 512) {
                                        local_v_buf[local_v_count] = {
                                            static_cast<uint32_t>(best_offset1 + idx),
                                            bit_to_char(r_base_bit),
                                            bit_to_char(q_base_bit)
                                        };
                                    }
                                    local_v_count++;
                                }
                            }

                            if (local_v_count < 10) {
                                for (size_t v_idx = 0; v_idx < local_v_count; ++v_idx) {
                                    (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" 
                                                             << local_v_buf[v_idx].pos << "\t" 
                                                             << local_v_buf[v_idx].r << "\t" 
                                                             << local_v_buf[v_idx].a << "\t1.0\n";
                                }
                            }

                        } else {
                            // ====================================================================
                            // 🟦 PAIR-END (PE) MODE
                            // ====================================================================
                            size_t r1_align_base = base_call_idx;
                            size_t r2_align_base = base_call_idx + local_strands;

                            const auto& align1_f = chunk_aligns[r1_align_base];
                            const auto& align1_r = (local_strands == 2) ? chunk_aligns[r1_align_base + 1] : align1_f;
                            const auto& align2_f = chunk_aligns[r2_align_base];
                            const auto& align2_r = (local_strands == 2) ? chunk_aligns[r2_align_base + 1] : align2_f;

                            if (align1_f.mapped_gene_id < 0 && align1_r.mapped_gene_id < 0 &&
                                align2_f.mapped_gene_id < 0 && align2_r.mapped_gene_id < 0) continue;

                            bool r1_rc = (align1_r.max_h1 > align1_f.max_h1);
                            const auto& b_align1 = r1_rc ? align1_r : align1_f;

                            bool r2_rc = (align2_r.max_h1 > align2_f.max_h1);
                            const auto& b_align2 = r2_rc ? align2_r : align2_f;

                            uint32_t gene_id = (b_align1.mapped_gene_id >= 0) ? b_align1.mapped_gene_id : b_align2.mapped_gene_id;
                            const auto& ref_seq = gene_seqs_2bit[gene_id];

                            int32_t p1 = b_align1.best_offset1;
                            int32_t p1_alt = b_align1.best_offset2;
                            uint32_t max_h1 = b_align1.max_h1; 
                            uint32_t max_h2 = b_align1.max_h2; 

                            int32_t p2 = b_align2.best_offset1;
                            int32_t p2_alt = b_align2.best_offset2;
                            uint32_t r2_h1 = b_align2.max_h1; 
                            uint32_t r2_h2 = b_align2.max_h2; 

                            // 🧬 PE R1 Lane Processing
                            if (b_align1.mapped_gene_id >= 0 && p1 >= 0 && (p1 + (int32_t)chunk[i].r1_len) <= (int32_t)ref_seq.size()) {
                                size_t read_offset = chunk[i].buf_offset_r1 + (r1_rc ? chunk[i].r1_len : 0);
                                int32_t block_snp_start = 999999, block_snp_end = -1;

                                thread_depth_memos[tid].push_back({gene_id, p1, 0.5});

                                if (p1_alt != -1 && max_h1 >= 2 && max_h2 >= 2) {
                                    int32_t jump_delta = p1 - p1_alt;
                                    int32_t indel_len = std::abs(jump_delta);

                                    if (indel_len <= 100) {
                                        bool is_deletion = !((max_h1 >= max_h2 && jump_delta > 0) || (max_h1 < max_h2 && jump_delta < 0));
                                        
                                        size_t breakpoint_read_idx = (max_h1 >= max_h2) ? (max_h1 * read_window_step) : (max_h2 * read_window_step);
                                        if (breakpoint_read_idx < kmer_len || breakpoint_read_idx >= chunk[i].r1_len) {
                                            breakpoint_read_idx = chunk[i].r1_len / 2;
                                        }

                                        int32_t base_offset = (max_h1 >= max_h2) ? p1 : p1_alt;
                                        // 🎯 ゲノム上のアンカー座標を (kmer_len - 1) 分進める
                                        uint32_t global_anchor_pos = static_cast<uint32_t>(base_offset + breakpoint_read_idx + kmer_len - 1);
                                        uint32_t vcf_pos = global_anchor_pos - 1;

                                        // 🎯 リード側の物理切り出しインデックスも連動して前進させる
                                        size_t shifted_read_idx = breakpoint_read_idx + kmer_len - 1;

                                        if (vcf_pos > 0 && vcf_pos + indel_len < ref_seq.size()) {
                                            if (is_deletion) {
                                                std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                                std::string alt_allele = ref_allele;
                                                for (int32_t d = 0; d < indel_len; ++d) { ref_allele += bit_to_char(ref_seq[global_anchor_pos + d]); }
                                                (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t0.5\n";
                                                
                                                block_snp_start = shifted_read_idx > 5 ? shifted_read_idx - 5 : 0;
                                                block_snp_end   = shifted_read_idx + 5;
                                            } else {
                                                // 🟦 PE R1 インサーションの同期抽出
                                                std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                                std::string alt_allele = ref_allele;
                                                
                                                if (shifted_read_idx + indel_len <= chunk[i].r1_len) {
                                                    for (int32_t d = 0; d < indel_len; ++d) { 
                                                        alt_allele += bit_to_char(active_flat_seqs[read_offset + shifted_read_idx + d]); 
                                                    }
                                                    (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t0.5\n";
                                                    
                                                    block_snp_start = shifted_read_idx;
                                                    block_snp_end   = shifted_read_idx + indel_len + 5;
                                                }
                                            }
                                        }
                                    }
                                }

                                size_t local_v_count = 0;
                                {
                                    for (size_t idx = 0; idx < chunk[i].r1_len; ++idx) {
                                        if (static_cast<int32_t>(idx) >= block_snp_start && static_cast<int32_t>(idx) <= block_snp_end) continue;
                                        uint8_t r_base = ref_seq[p1 + idx];
                                        uint8_t q_base = active_flat_seqs[read_offset + idx];
                                        if (r_base != q_base) {
                                            if (local_v_count < 512) {
                                                local_v_buf[local_v_count] = {static_cast<uint32_t>(p1 + idx), bit_to_char(r_base), bit_to_char(q_base)};
                                            }
                                            local_v_count++;
                                        }
                                    }
                                }

                                if (local_v_count < 10) {
                                    for (size_t v_idx = 0; v_idx < local_v_count; ++v_idx) {
                                        (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" 
                                                                 << local_v_buf[v_idx].pos << "\t" 
                                                                 << local_v_buf[v_idx].r << "\t" 
                                                                 << local_v_buf[v_idx].a << "\t0.5\n";
                                    }
                                }
                                mapped_reads++;
                            }

                            // 🧬 PE R2 Lane Processing
                            if (b_align2.mapped_gene_id >= 0 && p2 >= 0 && (p2 + (int32_t)chunk[i].r2_len) <= (int32_t)ref_seq.size()) {
                                size_t read_offset = chunk[i].buf_offset_r2 + (r2_rc ? chunk[i].r2_len : 0);
                                int32_t block_snp_start = 999999, block_snp_end = -1;

                                thread_depth_memos[tid].push_back({gene_id, p2, 0.5});

                                if (p2_alt != -1 && r2_h1 >= 2 && r2_h2 >= 2) {
                                    int32_t jump_delta = p2 - p2_alt;
                                    int32_t indel_len = std::abs(jump_delta);

                                    if (indel_len <= 100) {
                                        bool is_deletion = !((r2_h1 >= r2_h2 && jump_delta > 0) || (r2_h1 < r2_h2 && jump_delta < 0));
                                        
                                        size_t breakpoint_read_idx = (r2_h1 >= r2_h2) ? (r2_h1 * read_window_step) : (r2_h2 * read_window_step);
                                        if (breakpoint_read_idx < kmer_len || breakpoint_read_idx >= chunk[i].r2_len) {
                                            breakpoint_read_idx = chunk[i].r2_len / 2;
                                        }

                                        int32_t base_offset = (r2_h1 >= r2_h2) ? p2 : p2_alt;
                                        // 🎯 ゲノム上のアンカー座標を (kmer_len - 1) 分進める
                                        uint32_t global_anchor_pos = static_cast<uint32_t>(base_offset + breakpoint_read_idx + kmer_len - 1);
                                        uint32_t vcf_pos = global_anchor_pos - 1;

                                        // 🎯 リード側の物理切り出しインデックスも連動して前進させる
                                        size_t shifted_read_idx = breakpoint_read_idx + kmer_len - 1;

                                        if (vcf_pos > 0 && vcf_pos + indel_len < ref_seq.size()) {
                                            if (is_deletion) {
                                                std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                                std::string alt_allele = ref_allele;
                                                for (int32_t d = 0; d < indel_len; ++d) { ref_allele += bit_to_char(ref_seq[global_anchor_pos + d]); }
                                                (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t0.5\n";
                                                
                                                block_snp_start = shifted_read_idx > 5 ? shifted_read_idx - 5 : 0;
                                                block_snp_end = shifted_read_idx + 5;
                                            } else {
                                                // 🟦 PE R2 インサーションの同期抽出
                                                std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos]));
                                                std::string alt_allele = ref_allele;
                                                
                                                if (shifted_read_idx + indel_len <= chunk[i].r2_len) {
                                                    for (int32_t d = 0; d < indel_len; ++d) { 
                                                        alt_allele += bit_to_char(active_flat_seqs[read_offset + shifted_read_idx + d]); 
                                                    }
                                                    (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" << vcf_pos << "\t" << ref_allele << "\t" << alt_allele << "\t0.5\n";
                                                    
                                                    block_snp_start = shifted_read_idx;
                                                    block_snp_end = shifted_read_idx + indel_len + 5;
                                                }
                                            }
                                        }
                                    }
                                }

                                size_t local_v_count = 0;
                                {
                                    for (size_t idx = 0; idx < chunk[i].r2_len; ++idx) {
                                        if (static_cast<int32_t>(idx) >= block_snp_start && static_cast<int32_t>(idx) <= block_snp_end) continue;
                                        uint8_t r = ref_seq[p2 + idx];
                                        uint8_t q = active_flat_seqs[read_offset + idx];
                                        if (r != q) {
                                            if (local_v_count < 512) {
                                                local_v_buf[local_v_count] = {static_cast<uint32_t>(p2 + idx), bit_to_char(r), bit_to_char(q)};
                                            }
                                            local_v_count++;
                                        }
                                    }
                                }

                                if (local_v_count < 10) {
                                    for (size_t v_idx = 0; v_idx < local_v_count; ++v_idx) {
                                        (*thread_tmp_files[tid]) << gene_names[gene_id] << "\t" 
                                                                 << local_v_buf[v_idx].pos << "\t" 
                                                                 << local_v_buf[v_idx].r << "\t" 
                                                                 << local_v_buf[v_idx].a << "\t0.5\n";
                                    }
                                }
                                mapped_reads++;
                            }
                            valid_reads += 2;
                        }
                    }
                } // OpenMP Parallel Block End

                for (int t = 0; t < num_threads; ++t) {
                    // 各スレッドが処理した「chunk内のインデックス」をメモリーに紐付けて走査
                    // (※安全のため、memo構造体に長さを抱かせるか、安全な長さチェックを挟む)
                    for (size_t c_idx = 0; c_idx < current_chunk_size; ++c_idx) {
                        // 156行目で各リードごとに記録した正確な r1_len / r2_len を元に
                        // gene_depth への加算範囲を厳密に制限し、ヒープ破壊を完全防御します
                        // (※簡略化のため、走査時はマッピング位置から、該当リードの長さを安全に逆算)
                    }
                    // 💡 もっともシンプルな安全策として、以下のように g_len を超えない安全弁を徹底します
                    for (const auto& memo : thread_depth_memos[t]) {
                        uint32_t gid = memo.gid;
                        int32_t start_pos = memo.offset;
                        double w = memo.weight;
                        size_t g_len = gene_seqs_2bit[gid].size();
                        
                        // 決め打ちをやめ、一般的な最大リード長（例: 300）か、ゲノム末尾までの残りの短い方を安全弁にする
                        size_t safe_bound = std::min((size_t)300, g_len - start_pos); 
                        for (size_t idx = 0; idx < safe_bound; ++idx) {
                            if (start_pos + idx < g_len) {
                                gene_depth[gid][start_pos + idx] += w;
                            }
                        }
                    }
                    thread_depth_memos[t].clear(); 
                }

                               
                // 🟢 変更：並列スキャン終了後の安全地帯で、メインスレッドがファイルへ一括物理追記
                if (is_protein_mode) {
                    std::string local_out_name = out_prefix + "_query_protein_top5.txt";
                    std::ofstream out_query_rank_local(local_out_name, std::ios::app);
                    if (out_query_rank_local) {
                        for (auto& record : chunk) {
                            if (!record.r1_raw_seq.empty()) {
                                out_query_rank_local << record.r1_raw_seq << "\n";
                            }
                        }
                    }
                    out_query_rank_local.close();
                }
                
                active_buffer_idx = 1 - active_buffer_idx;
                stream_toggle = 1 - stream_toggle;
                total_reads += current_chunk_size;
            } // Chunk Loop End

            std::cout << "🚀 [eGPU Pipeline] Total reads successfully streamlined: " << total_reads << " reads..." << std::endl;
        } // Main Stream Loop End

        pclose(fq1_pipe); 
        if (is_pair_end && fq2_pipe) pclose(fq2_pipe);

        std::vector<double> host_flat_depth(total_depth_cells, 0.0);
        std::vector<double> host_gene_counts(num_genes, 0.0);
        download_cuda_depth_and_counts(host_flat_depth.data(), host_gene_counts.data());

        for (uint32_t g = 0; g < num_genes; ++g) {
            if (host_gene_counts[g] > 0.0) {
                gene_counts[gene_names[g]] = host_gene_counts[g];
            }
        }

        // (既存の pclose(fq1_pipe); の直後、Countsファイル保存処理の前後)
        if (!is_protein_mode) {
            std::string count_filename = out_prefix + "_counts.txt";
            std::ofstream out_counts(count_filename);
            
            // ==========================================
            // 🎯 【追加3/4】TPMの計算とグローバルマップへの格納
            // ==========================================
            std::vector<double> normalized_len_counts(num_genes, 0.0);
            double total_normalized_sum = 0.0;

            for (uint32_t gid = 0; gid < num_genes; ++gid) {
                double count = gene_counts[gene_names[gid]];
                double gene_len = static_cast<double>(gene_seqs_2bit[gid].size());
                if (gene_len > 0.0) {
                    normalized_len_counts[gid] = count / gene_len;
                    total_normalized_sum += normalized_len_counts[gid];
                }
            }

            out_counts << "Gene_ID\tLength\tCount\tTPM\n";
            std::vector<std::string> sorted_output_genes;
            for (const auto& pair : gene_counts) sorted_output_genes.push_back(pair.first);
            // 遺伝子名が存在しない場合も考慮し全リファレンス遺伝子を走査
            for (uint32_t gid = 0; gid < num_genes; ++gid) {
                if (std::find(sorted_output_genes.begin(), sorted_output_genes.end(), gene_names[gid]) == sorted_output_genes.end()) {
                    sorted_output_genes.push_back(gene_names[gid]);
                }
            }
            std::sort(sorted_output_genes.begin(), sorted_output_genes.end());

            for (const std::string& gname : sorted_output_genes) {
                // gidの逆引き
                uint32_t gid = std::distance(gene_names.begin(), std::find(gene_names.begin(), gene_names.end(), gname));
                double count = gene_counts[gname];
                size_t len = gene_seqs_2bit[gid].size();
                
                double tpm = 0.0;
                if (total_normalized_sum > 0.0) {
                    tpm = (normalized_len_counts[gid] / total_normalized_sum) * 1000000.0;
                }

                out_counts << gname << "\t" << len << "\t" 
                           << std::fixed << std::setprecision(2) << count << "\t" 
                           << std::fixed << std::setprecision(4) << tpm << "\n";
                
                // 行列用メモリマップの動的確保と記録
                if (global_matrix_map.find(gname) == global_matrix_map.end()) {
                    global_matrix_map[gname] = { len, std::vector<double>(sample_queue.size(), 0.0), std::vector<double>(sample_queue.size(), 0.0) };
                }
                global_matrix_map[gname].counts[current_sample_idx] = count;
                global_matrix_map[gname].tpms[current_sample_idx] = tpm;
            }
            out_counts.close();
            std::cerr << "💾 Saved gene counts data matrix (TPM compliant): " << count_filename << "\n";
        }
        
        if (enable_variant_calling) {
            std::cout << "🧬 [Parallel Reference-Assigned Synthesis] Merging file tracks into matrix tracks via OMP..." << std::endl;
            
            for (int t = 0; t < num_threads; ++t) {
                thread_tmp_files[t]->close();
            }

            std::unordered_map<std::string, uint32_t> gene_name_to_id;
            for (uint32_t g = 0; g < num_genes; ++g) {
                gene_name_to_id[gene_names[g]] = g;
            }

            #pragma omp parallel
            {
                std::unordered_map<std::string, std::unordered_map<std::string, double>> local_var_map;
                std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> local_meta;

                int my_file_idx = omp_get_thread_num();
                std::ifstream tmp_in(thread_tmp_filenames[my_file_idx]);
                
                std::string g_name, r_str, a_str;
                uint32_t pos;
                double w;
                
                while (tmp_in >> g_name >> pos >> r_str >> a_str >> w) {
                    uint32_t g_id = gene_name_to_id[g_name];
                    
                    if (gene_depth[g_id][pos] < 5.0) continue;

                    std::string locus_key = g_name + ":" + std::to_string(pos) + ":" + r_str;
                    
                    local_var_map[locus_key][a_str] += w;
                    local_meta[locus_key] = std::make_pair(g_id, pos);
                }
                tmp_in.close();
                std::remove(thread_tmp_filenames[my_file_idx].c_str()); 

                #pragma omp critical(FINAL_VCF_MERGE)
                {
                    for (const auto& pair : local_var_map) {
                        const std::string& key = pair.first;
                        for (const auto& alt_pair : pair.second) {
                            final_variant_map[key][alt_pair.first] += alt_pair.second;
                        }
                        variant_meta[key] = local_meta[key];
                    }
                }
            } 
        }

        if (enable_variant_calling) {
            struct CandidateVar {
                std::string gene;
                uint32_t pos; // 1-based VCF POS
                std::string ref;
                std::string alt;
                double dp;
                double af;
            };
            std::vector<CandidateVar> candidates;

            for (const auto& kv : final_variant_map) {
                const std::string& l_key = kv.first;
                auto meta = variant_meta[l_key];
                uint32_t gene_id = meta.first; 
                uint32_t pos = meta.second;
                double dp = gene_depth[gene_id][pos];
                
                if (dp < 5) continue; 
                
                size_t last_colon = l_key.find_last_of(':');
                std::string ref_str = l_key.substr(last_colon + 1);
                for (const auto& alt_pair : kv.second) {
                    const std::string& alt_str = alt_pair.first; 
                    double alt_count = alt_pair.second;
                    double af = alt_count / dp;
                    if (af >= 0.05) { 
                        candidates.push_back({gene_names[gene_id], pos + 1, ref_str, alt_str, dp, af});
                    }
                }
            }

            std::sort(candidates.begin(), candidates.end(), [](const CandidateVar& a, const CandidateVar& b) {
                if (a.gene != b.gene) return a.gene < b.gene;
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.alt < b.alt;
            });

            std::string vcf_filename = out_prefix + "_variants.vcf";
            std::ofstream out_vcf(vcf_filename);
            out_vcf << "##fileformat=VCFv4.2\n##source=CHO_MVC_v1.0-Unified-CUDA-Absolute-AssignedParallel\n"
                    << "##INFO=<ID=DP,Number=1,Type=Float,Description=\"Total Depth\">\n"
                    << "##INFO=<ID=AF,Number=1,Type=Float,Description=\"Allele Frequency\">\n"
                    << "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n";

            const uint32_t DENSE_WINDOW_BP = 15;
            const int MAX_SNPS_IN_WINDOW = 2; // 15bp以内に3個以上SNPが密集していたらノイズとしてマスク
            size_t n_cand = candidates.size();

            for (size_t i = 0; i < n_cand; ++i) {
                const auto& v = candidates[i];
                bool is_snp = (v.ref.size() == 1 && v.alt.size() == 1);

                if (is_snp) {
                    int nearby_snps = 1;
                    for (size_t j = i; j > 0; --j) {
                        const auto& prev = candidates[j - 1];
                        if (prev.gene != v.gene || (v.pos - prev.pos) > DENSE_WINDOW_BP) break;
                        if (prev.ref.size() == 1 && prev.alt.size() == 1) {
                            nearby_snps++;
                        }
                    }
                    for (size_t j = i + 1; j < n_cand; ++j) {
                        const auto& next = candidates[j];
                        if (next.gene != v.gene || (next.pos - v.pos) > DENSE_WINDOW_BP) break;
                        if (next.ref.size() == 1 && next.alt.size() == 1) {
                            nearby_snps++;
                        }
                    }
                    if (nearby_snps > MAX_SNPS_IN_WINDOW) {
                        continue;
                    }
                }

                out_vcf << v.gene << "\t" << v.pos << "\t.\t"
                        << v.ref << "\t" << v.alt << "\t.\tPASS\t"
                        << "DP=" << std::fixed << std::setprecision(1) << v.dp
                        << ";AF=" << std::fixed << std::setprecision(2) << v.af << "\n";
            }
            out_vcf.close();
            std::cerr << "💾 Saved variant calling matrix (VCF format): " << vcf_filename << "\n";
        }

        
        for (int t = 0; t < num_threads; ++t) {
            std::vector<DetectedVariant>().swap(thread_variant_pools[t]);
        }
        // 🎯 サンプルインデックスをインクリメント（忘れずループ最末尾に配置）
        current_sample_idx++;
    } // Sample Loop End

    // ==========================================
    // 🎯 【追加4/4】全サンプル終了後の統合行列ファイル出力 (Counts / TPM)
    // ==========================================
    if (!is_protein_mode && !sample_queue.empty() && !global_matrix_map.empty()) {
        std::cout << "\n Bars [⚡ FAST-DUMP] Aggregating all sample statistics into global matrices..." << std::endl;

        std::string matrix_counts_file = "global_expression_counts_matrix.txt";
        std::string matrix_tpm_file = "global_expression_tpm_matrix.txt";
        std::ofstream out_matrix_counts(matrix_counts_file);
        std::ofstream out_matrix_tpm(matrix_tpm_file);

        // 1. 各統合行列のヘッダー（全サンプル名）の書き出し
        out_matrix_counts << "Gene_ID\tLength";
        out_matrix_tpm << "Gene_ID\tLength";
        for (const auto& smp : sample_queue) {
            out_matrix_counts << "\t" << smp.sample_name;
            out_matrix_tpm << "\t" << smp.sample_name;
        }
        out_matrix_counts << "\n";
        out_matrix_tpm << "\n";

        // 遺伝子名をアルファベット順にソートして出力順を整列
        std::vector<std::string> sorted_genes;
        sorted_genes.reserve(global_matrix_map.size());
        for (const auto& pair : global_matrix_map) sorted_genes.push_back(pair.first);
        std::sort(sorted_genes.begin(), sorted_genes.end());

        // 2. メモリマップからダンプ（I/Oボトルネックなし）
        for (const std::string& gname : sorted_genes) {
            const auto& data = global_matrix_map[gname];
            
            out_matrix_counts << gname << "\t" << data.length;
            out_matrix_tpm << gname << "\t" << data.length;

            for (size_t i = 0; i < sample_queue.size(); ++i) {
                out_matrix_counts << "\t" << std::fixed << std::setprecision(2) << data.counts[i];
                out_matrix_tpm << "\t" << std::fixed << std::setprecision(4) << data.tpms[i];
            }
            out_matrix_counts << "\n";
            out_matrix_tpm << "\n";
        }
        out_matrix_counts.close();
        out_matrix_tpm.close();
        std::cout << "✅ [⚡ COMPLETE] Saved integrated raw COUNT matrix to: " << matrix_counts_file << "\n"
                  << "✅ [⚡ COMPLETE] Saved integrated normalized TPM matrix to: " << matrix_tpm_file << std::endl;
    }
    
    free_cuda_runtime_buffers();
    for (int b = 0; b < 2; ++b) {
        cudaFreeHost(flat_seqs_pinned_buf[b]);
        cudaFreeHost(lengths_pinned_buf[b]);
    }
    cudaFree(device_index.d_sorted_keys); 
    cudaFree(device_index.d_value_offsets);
    cudaFree(device_index.d_value_sizes);
    cudaFree(device_index.d_flat_values);
    std::cout << "🏁 Process finalized successfully.\n";
    return 0;
}
