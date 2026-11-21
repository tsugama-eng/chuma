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
#include <cstring>
#include <tuple>

// Fast 2-bit base conversion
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
    std::vector<uint8_t> r1_seq_2bit;  
    std::string r1_raw_seq;
    std::string r1_raw_qual;
    bool r1_is_mapped = false;
    int32_t r1_mapped_pos = -1;
    uint16_t r1_sam_flag = 4; 

    std::vector<uint8_t> r2_seq_2bit;  
    std::string r2_raw_seq;
    std::string r2_raw_qual;
    bool r2_is_mapped = false;
    int32_t r2_mapped_pos = -1;
    uint16_t r2_sam_flag = 4; 

    uint32_t mapped_gene_id = 0;
    bool is_proper_pair = false;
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
    const MatchInfo* data_ptr = nullptr; // 🎯 ロード時 (-L)：巨大プールを直接指す生のポインタ
    uint32_t size = 0;                   // 要素数
    std::vector<MatchInfo> values;       // 🎯 構築時 (-E)：オンザフライビルド時に通常通り使用するバッファ
};

// 🎯 全バケットのデータを1つに集約する巨大な1次元配列
std::vector<MatchInfo> global_match_pool; 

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

    // 🎯 ロード時 (-L)：1次元配列へのポインタとしてダイレクトにマウント
    void insert_flat_direct(uint64_t key, const MatchInfo* ptr, uint32_t size) {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && table[idx].key != key && steps < num_buckets) {
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        table[idx].key = key;
        table[idx].data_ptr = ptr;
        table[idx].size = size;
    }

    // 🎯 構築時 (-E)：オンザフライビルド時に通常通り values へ追加する
    void insert(uint64_t key, const MatchInfo& value) {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && table[idx].key != key && steps < num_buckets) {
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        table[idx].key = key;
        table[idx].values.push_back(value);
        table[idx].size = static_cast<uint32_t>(table[idx].values.size());
    }

    // 🎯 【バグ修正完了】新規構築完了後、各バケットの values の中身を安全にコピーする関数
    void flatten_after_build() {
        uint64_t total_elements = 0;
        for (const auto& bucket : table) {
            if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) {
                total_elements += bucket.values.size();
            }
        }
        global_match_pool.resize(total_elements);

        uint32_t current_idx = 0;
        for (auto& bucket : table) {
            if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) {
                bucket.size = static_cast<uint32_t>(bucket.values.size()); // サイズの同期のみ実行
                
                // 物理メモリ空間 global_match_pool にデータを連続コピー
                for (size_t j = 0; j < bucket.values.size(); ++j) {
                    global_match_pool[current_idx].gene_id = bucket.values[j].gene_id;
                    global_match_pool[current_idx].pos = bucket.values[j].pos;
                    current_idx++;
                }
            }
        }
    }

    // 🎯 マッピング時：ポインタと要素数のペアを一撃で返す爆速の find
    inline std::pair<const MatchInfo*, uint32_t> find_fast(uint64_t key) const {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && steps < num_buckets) {
            if (table[idx].key == key) {
                // ロード時なら data_ptr、オンザフライ構築時なら values.data() を自動で返す無敵の切替
                const MatchInfo* ptr = table[idx].data_ptr ? table[idx].data_ptr : table[idx].values.data();
                return {ptr, table[idx].size};
            }
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        return {nullptr, 0}; 
    }

    inline size_t get_current_size(uint64_t key) const {
        size_t idx = hash_func(key) % num_buckets;
        size_t steps = 0;
        while (table[idx].key != 0xFFFFFFFFFFFFFFFFULL && steps < num_buckets) {
            if (table[idx].key == key) return table[idx].size;
            idx = (idx + 1) % num_buckets;
            steps++;
        }
        return 0;
    }

    size_t size() const {
        size_t count = 0;
        for (const auto& bucket : table) {
            if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) count++;
        }
        return count;
    }

    const std::vector<FlatMapBucket>& get_table() const { return table; }
};

void print_usage(const char* prog_name) {
    std::cerr << "Usage Modes:\n"
              << "  1. On-the-fly Build & Run (Traditional):\n"
              << "     " << prog_name << " [options] <reference.fasta> <FASTQ_files...>\n"
              << "  2. Index Export Mode (-E):\n"
              << "     " << prog_name << " -E <output_index.chk> [options] <reference.fasta>\n"
              << "  3. Pre-built Index Load Mode (-L):\n"
              << "     " << prog_name << " -L <input_index.chk> [options] <FASTQ_files...>\n\n"
              << "Options:\n"
              << "  -E FILE   Export compiled flat-map index to FILE (Stops after build)\n"
              << "  -L FILE   Load pre-built flat-map index from FILE (Bypasses FASTA build)\n"
              << "  -k INT    k-mer length [default: 20 for DNA, 6 for Protein (-P)]\n"
              << "  -o STR    Output prefix [default: result]\n"
              << "  -t INT    Number of OpenMP threads [default: Max available]\n"
              << "  -g STR    GFF3 file for exon/intron genomic carving [default: None]\n"
              << "  -w INT    Window step for index sampling [default: 1]\n"
              << "  -W INT    Lead window step for read streaming [default: 1]\n"
              << "  -r INT    Repeat mask cutoff [default: 0]\n"
              << "  -p        Enable Pair-End processing mode\n"
              << "  -P        Enable Protein mapping mode (using Murphy10 amino acid alphabet)\n"
              << "  -s        Enable Strand-specific mode\n"
              << "  -v        Enable variant calling and generate VCF\n"
              << "  -h        Show this help message\n";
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

    bool is_index_export_mode = false; // 🎯 -E フラグが押されたかどうかの管理
    
    int opt;
    while ((opt = getopt(argc, argv, "k:o:t:g:m:w:W:r:E:L:pPvsh")) != -1) {
        switch (opt) {
            case 'W': read_window_step = std::stoul(optarg); break;
            case 'r': repeat_mask_cutoff = std::stoul(optarg); break; 
            case 'E': 
                is_index_export_mode = true; 
                index_export_file = optarg; // 🎯 【バグ修正】指定された値をファイル名として受け取る
                break;
            case 'L': index_load_file = optarg; break;   
            case 'k': kmer_len = std::stoul(optarg); break;
            case 'o': out_prefix = optarg; break;
            case 't': num_threads = std::stoi(optarg); break;
            case 'g': gff_file = optarg; use_gff_mode = true; break;
            case 'm': manifest_file = optarg; break;
            case 'w': window_step = std::stoul(optarg); break; 
            case 'p': is_pair_end = true; break;       
            case 'P': is_protein_mode = true; break;   
            case 's': is_strand_specific = true; break;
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

    // 🎯 [ARCHITECTURAL AMENDMENT] Clear Three-Way Exclusive Switch Gate
    if (is_index_export_mode) {
        // Mode 1: Pure Index Generation Mode (-E) -> Requires ONLY the reference FASTA
        if (remaining_args < 1) {
            std::cerr << "❌ Error: Index export mode requires at least a reference FASTA file argument.\n";
            return 1;
        }
    } 
    else if (!index_load_file.empty()) {
        // Mode 2: Pre-built Load Mode (-L) -> Index is loaded from disk, so we ONLY need the FASTQ reads
        if (remaining_args < 1 && manifest_file.empty()) {
            std::cerr << "❌ Error: Pre-built index loaded via -L, but no read files (FASTQ) or manifest provided.\n";
            return 1;
        }
    } 
    else {
        // Mode 3: Traditional On-the-fly Build & Run Mode -> Requires BOTH Reference FASTA and FASTQ Reads
        if (remaining_args < 2 && manifest_file.empty()) {
            std::cerr << "❌ Error: Missing required file arguments. Traditional pipeline requires both Reference FASTA and FASTQ reads.\n";
            return 1;
        }
    }

    // Assign the primary positional argument as the fasta_file
    // (Note: In Mode 2, argv[optind] represents the first FASTQ file instead of the FASTA)
    std::string fasta_file = (remaining_args > 0) ? argv[optind] : "";
    
        // 🎯 [AUTOMATIC FILENAME INFERENCE]
    if (is_index_export_mode && index_export_file.empty()) {
        if (!fasta_file.empty()) {
            index_export_file = fasta_file + ".chk";
        } else {
            index_export_file = "tempref_index.chk";
        }
    }
    
    struct BatchSample {
        std::string sample_name;
        std::string fq1;
        std::string fq2;
    };
    std::vector<BatchSample> sample_queue;

    std::vector<std::string> raw_files;
    int fastq_start_idx = index_load_file.empty() ? (optind + 1) : optind;
    for (int i = fastq_start_idx; i < argc; ++i) {
        raw_files.push_back(argv[i]);
    }
    if (is_pair_end) {
        if (raw_files.size() % 2 != 0) {
            std::cerr << "❌ Error: Pair-End mode requires an even number of FASTQ files.\n";
            return 1;
        }
        size_t num_samples = raw_files.size() / 2;
        for (size_t i = 0; i < num_samples; ++i) {
            sample_queue.push_back({extract_sample_name(raw_files[i]), raw_files[i], raw_files[i + num_samples]});
        }
    } else {
        for (const auto& f1_file : raw_files) {
            sample_queue.push_back({extract_sample_name(f1_file), f1_file, ""});
        }
    }

    if (is_protein_mode && enable_variant_calling) {
        std::cout << "⚠️  Warning: Variant calling (-v) is disabled in Protein Mode (-P).\n";
        enable_variant_calling = false;
    }

    // ====================================================================
    // 🎯 【完全修正】メインスコープの広域変数を一意に定義（多重定義を完全排除）
    // ====================================================================
    std::vector<std::string> gene_names;
    std::vector<std::vector<uint8_t>> gene_seqs_2bit;
    std::vector<bool> is_intergenic_target; 
    uint64_t kmer_mask = is_protein_mode 
        ? ((kmer_len >= 16) ? ~0ULL : ((1ULL << (kmer_len * 4)) - 1))
        : ((kmer_len >= 32) ? ~0ULL : ((1ULL << (kmer_len * 2)) - 1));
    SuperFastFlatMap pos_index;
    
    omp_set_num_threads(num_threads);
    std::string line; 
   
    std::ifstream fa_in(fasta_file);
    std::unordered_map<std::string, std::vector<uint8_t>> raw_chromosomes;
    std::vector<std::string> chrom_order; 
    std::string cur_chrom = "", chrom_name = "";

    
    // ====================================================================
    // 🎯 【既存ファイル完全自動適合版】 爆速フラットロード (-L モード)
    // ====================================================================
    if (!index_load_file.empty()) {
        std::cout << "📂 Loading pre-built flat-map index from: " << index_load_file << " ..." << std::endl;
        std::ifstream in_idx(index_load_file, std::ios::binary | std::ios::ate);
        if (!in_idx) {
            std::cerr << "❌ Critical Error: Cannot open index file for reading: " << index_load_file << "\n";
            return 1;
        }

        std::streamsize file_size = in_idx.tellg();
        in_idx.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(file_size);
        if (!in_idx.read(reinterpret_cast<char*>(buffer.data()), file_size)) {
            std::cerr << "❌ Error: Failed to read index file into memory.\n";
            return 1;
        }
        in_idx.close();

        uint64_t buffer_offset = 0;
        auto read_bytes_from_buf = [&](void* dest, size_t bytes) {
            if (buffer_offset + bytes > static_cast<uint64_t>(file_size)) return false;
            std::memcpy(dest, buffer.data() + buffer_offset, bytes);
            buffer_offset += bytes;
            return true;
        };

        // 1. 遺伝子の総数をデシリアライズ（既存ファイルの最先頭 8バイト）
        uint64_t total_genes = 0;
        if (!read_bytes_from_buf(&total_genes, sizeof(total_genes))) return 1;
        num_genes = static_cast<uint32_t>(total_genes);
        
        gene_names.resize(num_genes);
        gene_seqs_2bit.resize(num_genes);
        is_intergenic_target.assign(num_genes, false);

        uint64_t total_reference_bases = 0;

        // 2. 各遺伝子のメタ情報と塩基配列データをロードしながら、総塩基数をカウント
        for (uint32_t i = 0; i < num_genes; ++i) {
            uint64_t name_len = 0;
            read_bytes_from_buf(&name_len, sizeof(name_len));
            std::vector<char> name_buf(name_len);
            read_bytes_from_buf(name_buf.data(), name_len);
            gene_names[i] = std::string(name_buf.begin(), name_buf.end());
            
            uint64_t glen = 0;
            read_bytes_from_buf(&glen, sizeof(glen));
            gene_seqs_2bit[i].resize(glen);
            if (glen > 0) {
                read_bytes_from_buf(gene_seqs_2bit[i].data(), glen);
                total_reference_bases += glen; // 逆算のための全塩基数を集計
            }
        }

        // 3. 有効なバケット数をデシリアライズ
        uint64_t valid_bucket_count = 0;
        read_bytes_from_buf(&valid_bucket_count, sizeof(valid_bucket_count));
        pos_index.resize(valid_bucket_count);

        // 4. 【🤖 パラメータ自動検知アルゴリズム】
        // 遺伝子セクションが終わった現在の buffer_offset から、ファイル全体の末尾までの残りバイト数を計算
        uint64_t remaining_bytes = static_cast<uint64_t>(file_size) - buffer_offset;
        
        // 有効バケット1つにつき、bkey(8B) と val_size(8B) = 計16バイトを必ず消費する
        uint64_t bucket_overhead = valid_bucket_count * 16;
        
        // 残りバイト数からバケットヘッダーのオーバーヘッドを引いたものが、純粋な MatchInfo 配列の実体サイズ
        uint64_t pure_data_bytes = (remaining_bytes > bucket_overhead) ? (remaining_bytes - bucket_overhead) : 0;
        
        // MatchInfo 1個は 8バイト (gene_id:4B + pos:4B) なので、ファイルに格納されている正確な総k-mer数が逆算できる！
        uint64_t actual_stored_kmers = pure_data_bytes / 8;

        // 🧐 最も可能性の高いパラメータの組み合わせをシミュレーションして自動マッチング
        size_t detected_k = kmer_len;
        size_t detected_w = window_step;
        bool match_found = false;

        // 一般的に使われる k-mer 長 (15〜32) と window_step (1〜5) の総当たりチェック
        // 🧐 [🛠️ AUTO-DETECT FIX] プロテインとDNAで探索するk-mer範囲を切り替える
        size_t min_k = is_protein_mode ? 3 : 15;
        size_t max_k = is_protein_mode ? 12 : 32;

        for (size_t try_w = 1; try_w <= 50; ++try_w) {
            for (size_t try_k = min_k; try_k <= max_k; ++try_k) {
                uint64_t simulated_kmers = 0;
                for (uint32_t gid = 0; gid < num_genes; ++gid) {
                    if (gene_seqs_2bit[gid].size() >= try_k) {
                        simulated_kmers += (gene_seqs_2bit[gid].size() - try_k + try_w) / try_w;
                    }
                }
                // 誤差を考慮し、最も近い値を選択
                if (simulated_kmers >= actual_stored_kmers && (simulated_kmers - actual_stored_kmers) < 1000) {
                    detected_k = try_k;
                    detected_w = try_w;
                    match_found = true;
                    break;
                }
            }
            if (match_found) break;
        }

        // コマンドラインの変数をインデックスから検出した正解値で強制上書き
        kmer_len = detected_k;
        window_step = detected_w;

        // 🔥 【完全同期】自動検出した kmer_len に基づいて、マスクを正しく再整列！
        kmer_mask = is_protein_mode ? ((kmer_len >= 16) ? ~0ULL : ((1ULL << (kmer_len * 4)) - 1)) : ((kmer_len >= 32) ? ~0ULL : ((1ULL << (kmer_len * 2)) - 1));

        std::cout << "🤖 [🛠️ AUTO-DETECT] Successfully analyzed index binary layout:\n"
                  << "   -> Detected k-mer length: " << kmer_len << "\n"
                  << "   -> Detected window step (-w): " << window_step << "\n"
                  << "   -> Match status: " << (match_found ? "PERFECT MATCH" : "ESTIMATED") << std::endl;

        // 5. 【神速ハック】一撃で1次元プールを確保してメモリ展開（既存の爆速ロジックのまま）
        global_match_pool.resize(actual_stored_kmers);
        uint32_t current_pool_idx = 0;

        for (uint64_t i = 0; i < valid_bucket_count; ++i) {
            uint64_t bkey = 0; uint64_t val_size = 0;
            read_bytes_from_buf(&bkey, sizeof(bkey));
            read_bytes_from_buf(&val_size, sizeof(val_size));

            uint32_t start_pool_idx = current_pool_idx;
            if (val_size > 0) {
                std::memcpy(&global_match_pool[start_pool_idx], buffer.data() + buffer_offset, val_size * 8);
                buffer_offset += val_size * 8;
                current_pool_idx += val_size;
            }
            pos_index.insert_flat_direct(bkey, &global_match_pool[start_pool_idx], static_cast<uint32_t>(val_size));
        }

        in_idx.close();
        std::cout << "✨ Index successfully loaded and flattened. Total genes: " << num_genes << std::endl;
    }

    // ====================================================================
    // 従来のオンザフライビルド処理 (FASTA から構築)
    // ====================================================================    
    else { 
        std::ifstream check_fa(fasta_file);
        if (!check_fa) { std::cerr << "❌ Critical Error: Cannot open FASTA: \"" << fasta_file << "\"\n"; return 1; }
        check_fa.close();
    
        
        while (std::getline(fa_in, line)) {
            if (line.empty()) continue;
            if (line[0] == '>') {
                cur_chrom = line.substr(1);
                size_t space_pos = cur_chrom.find_first_of(" \t\r\n");
                if (space_pos != std::string::npos) cur_chrom = cur_chrom.substr(0, space_pos);
                chrom_name = cur_chrom;
                chrom_order.push_back(chrom_name);
                raw_chromosomes[chrom_name] = std::vector<uint8_t>();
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
            std::unordered_map<std::string, std::vector<uint8_t>> chrom_masks;
            for (const auto& pair : raw_chromosomes) {
                chrom_masks[pair.first].assign(pair.second.size(), 0); 
            }
            struct GffGene { std::string chrom; size_t start; size_t end; std::string id; };
            std::vector<GffGene> target_genes;
            std::ifstream gff_in(gff_file);
            while (std::getline(gff_in, line)) {
                if (line.empty() || line[0] == '#') continue; // 💡 line[0] に修正
                std::vector<std::string> fields;
                size_t start_pos = 0;
                for (size_t i = 0; i <= line.size(); ++i) {
                    if (i == line.size() || line[i] == '\t') {
                        fields.push_back(line.substr(start_pos, i - start_pos));
                        start_pos = i + 1;
                    }
                }
                if (fields.size() < 9) continue;
                if (fields[2] == "gene") {  // 💡 fields[2] に修正
                    std::string chrom = fields[0];  // 💡 fields[0] に修正
                    if (raw_chromosomes.find(chrom) == raw_chromosomes.end()) continue; 
                    size_t g_start = std::stoul(fields[3]) - 1;  // 💡 fields[3] に修正
                    size_t g_end   = std::stoul(fields[4]) - 1;  // 💡 fields[4] に修正
                    if (g_start >= raw_chromosomes[chrom].size() || g_end >= raw_chromosomes[chrom].size()) continue;
                    std::string attributes = fields[8];  // 💡 fields[8] に修正
    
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
                std::vector<uint8_t> sliced_seq(raw_chromosomes[gene.chrom].begin() + gene.start, raw_chromosomes[gene.chrom].begin() + gene.end + 1);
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
                        if (!in_intergenic_block) { block_start = pos; in_intergenic_block = true; }
                    } else {
                        if (in_intergenic_block) {
                            gene_names.push_back("Intergenic_" + chrom + "_Block_" + std::to_string(block_counter++));
                            std::vector<uint8_t> sliced_intergenic(seq_vec.begin() + block_start, seq_vec.begin() + pos);
                            gene_seqs_2bit.push_back(std::move(sliced_intergenic));
                            is_intergenic_target.push_back(true); 
                            in_intergenic_block = false;
                        }
                    }
                }
                if (in_intergenic_block) {
                    gene_names.push_back("Intergenic_" + chrom + "_Block_" + std::to_string(block_counter));
                    std::vector<uint8_t> sliced_intergenic(seq_vec.begin() + block_start, seq_vec.end());
                    gene_seqs_2bit.push_back(std::move(sliced_intergenic));
                    is_intergenic_target.push_back(true); 
                }
            }
        }
        num_genes = gene_names.size(); 
    
        size_t total_estimated_kmers = 0;
        for (uint32_t gid = 0; gid < num_genes; ++gid) {
            if (gene_seqs_2bit[gid].size() >= kmer_len) {
                total_estimated_kmers += (gene_seqs_2bit[gid].size() - kmer_len + window_step) / window_step;
            }
        }
        pos_index.resize(total_estimated_kmers);
    	
        std::cout << "🗂️  Building flat-map index..." << std::endl;
        kmer_mask = is_protein_mode ? ((kmer_len >= 16) ? ~0ULL : ((1ULL << (kmer_len * 4)) - 1)) : ((kmer_len >= 32) ? ~0ULL : ((1ULL << (kmer_len * 2)) - 1));
        size_t total_indexed_kmers = 0; 
    
        for (uint32_t gid = 0; gid < num_genes; ++gid) {
            const auto& seq = gene_seqs_2bit[gid];
            if (seq.size() < kmer_len) continue;
            bool is_intergenic = is_intergenic_target[gid];
            size_t max_idx = seq.size() - kmer_len;
            
            uint64_t packed = pack_initial_kmer(seq, 0, kmer_len, is_protein_mode) & kmer_mask;
            bool should_insert = (use_gff_mode && !is_intergenic) || repeat_mask_cutoff == 0 || pos_index.get_current_size(packed) < repeat_mask_cutoff;
            if (should_insert) pos_index.insert(packed, {gid, 0});
            total_indexed_kmers++;
    
            size_t next_target_idx = window_step; 
            size_t shift_val = is_protein_mode ? 4 : 2;
            for (size_t i = 1; i <= max_idx; ++i) {
                packed = ((packed << shift_val) | static_cast<uint64_t>(seq[i + kmer_len - 1])) & kmer_mask;
                if (i == next_target_idx) {
                    bool should_insert_slide = (use_gff_mode && !is_intergenic) || repeat_mask_cutoff == 0 || pos_index.get_current_size(packed) < repeat_mask_cutoff;
                    if (should_insert_slide) pos_index.insert(packed, {gid, static_cast<uint32_t>(i)});
                    total_indexed_kmers++;
                    next_target_idx += window_step; 
                }
            }
        }
        std::cout << "✨ Index mapping completed. Total k-mers stored: " << total_indexed_kmers << std::endl;
    
        if (is_index_export_mode) {
            // pos_index.flatten_after_build();

            std::cout << "💾 Exporting compiled flat-map index to: " << index_export_file << " ..." << std::endl;
            std::ofstream out_idx(index_export_file, std::ios::binary);
            if (!out_idx) {
                std::cerr << "❌ Error: Cannot open export index file for writing: " << index_export_file << std::endl;
                return 1;
            }
                    
            // 1. 遺伝子の総数を書き込む
            uint64_t total_genes = static_cast<uint64_t>(gene_names.size());
            out_idx.write(reinterpret_cast<const char*>(&total_genes), sizeof(total_genes));
            
            // 2. 各遺伝子のメタ情報と塩基配列データを書き込む
            for (uint32_t i = 0; i < num_genes; ++i) {
                uint64_t name_len = static_cast<uint64_t>(gene_names[i].size());
                out_idx.write(reinterpret_cast<const char*>(&name_len), sizeof(name_len));
                out_idx.write(gene_names[i].data(), name_len);
                
                uint64_t glen = static_cast<uint64_t>(gene_seqs_2bit[i].size());
                out_idx.write(reinterpret_cast<const char*>(&glen), sizeof(glen));
                
                if (glen > 0) {
                    out_idx.write(reinterpret_cast<const char*>(gene_seqs_2bit[i].data()), glen);
                }
            }
        
            // 🎯【ピンポイント修正】ハッシュ挿入順バイアスを破壊するため、有効バケットを「キー昇順」でソートして書き出す
            const auto& table = pos_index.get_table();
            std::vector<const FlatMapBucket*> sorted_buckets;
            for (const auto& bucket : table) {
                if (bucket.key != 0xFFFFFFFFFFFFFFFFULL) {
                    sorted_buckets.push_back(&bucket);
                }
            }
            std::sort(sorted_buckets.begin(), sorted_buckets.end(), [](const FlatMapBucket* a, const FlatMapBucket* b) {
                return a->key < b->key;
            });

            // 3. 有効なバケット数を書き込む
            uint64_t valid_bucket_count = static_cast<uint64_t>(sorted_buckets.size());
            out_idx.write(reinterpret_cast<const char*>(&valid_bucket_count), sizeof(valid_bucket_count));
        
            // 4. ソートされた有効なバケットのデータのみをファイルに詰める
            for (const auto* bucket_ptr : sorted_buckets) {
                uint64_t bkey = bucket_ptr->key;
                out_idx.write(reinterpret_cast<const char*>(&bkey), sizeof(bkey));
    
                uint64_t val_size = static_cast<uint64_t>(bucket_ptr->size);
                out_idx.write(reinterpret_cast<const char*>(&val_size), sizeof(val_size));
                
                for (size_t j = 0; j < bucket_ptr->size; ++j) {
                    uint32_t gid = bucket_ptr->values[j].gene_id;
                    uint32_t mpos = bucket_ptr->values[j].pos;
                    out_idx.write(reinterpret_cast<const char*>(&gid), sizeof(gid));
                    out_idx.write(reinterpret_cast<const char*>(&mpos), sizeof(mpos));
                }
            }
       
            out_idx.close();
            std::cout << "✅ Index compilation exported successfully." << std::endl;
            return 0; 
        }
    }
    
    num_genes = gene_names.size();
    
    std::vector<std::vector<double>> gene_depth(num_genes);
    for (uint32_t gid = 0; gid < num_genes; ++gid) {
        gene_depth[gid].resize(gene_seqs_2bit[gid].size(), 0.0);
    }
    
    // キー形式: "gene_id:pos:REF:ALT" -> 値: 検出された重み(カウント)の合計
    std::vector<std::unordered_map<std::string, double>> thread_variant_hash_pools(num_threads);

    std::unordered_map<std::string, double> gene_counts;
    bool use_pigz = command_exists("pigz"), use_gzip = command_exists("gzip");
    size_t CHUNK_SIZE = 10000; 
    if (num_threads >= 10) CHUNK_SIZE = 100000;
    if (num_threads >= 30) CHUNK_SIZE = 300000;
    if (num_threads >= 60) CHUNK_SIZE = 600000;

    // ====================================================================
    // 📊 【ピンポイント追加】全サンプルのCountとTPMをメモリ上で一元集計するための構造
    // ====================================================================
    struct ExpressionData {
        size_t length;
        std::vector<double> counts;
        std::vector<double> tpms;
    };
    // 遺伝子名 -> 発現データ（サンプル数分の配列を持つ）
    std::unordered_map<std::string, ExpressionData> global_matrix_map;
    
    // サンプル位置特定用のインデックスカウンター
    size_t current_sample_idx = 0;
    
    for (const auto& sample : sample_queue) {
        std::string file_out_prefix = out_prefix + "_" + sample.sample_name;

        fastq1_file = sample.fq1; fastq2_file = sample.fq2; out_prefix  = sample.sample_name; 
        
        std::cout << "🔄 Processing Target Sample: " << out_prefix << "..." << std::endl;

        std::ofstream out_query_rank;
        if (is_protein_mode) {
            out_query_rank.open(file_out_prefix + "_query_protein_top5.txt");
            out_query_rank << "Query_Protein_ID\tQuery_Length\tRank1\tRank2\tRank3\tRank4\tRank5\n";
        }

        gene_counts.clear();
        for (uint32_t gid = 0; gid < num_genes; ++gid) std::fill(gene_depth[gid].begin(), gene_depth[gid].end(), 0.0); 
        for (int t = 0; t < num_threads; ++t) thread_variant_hash_pools[t].clear(); // 🎯 マップをクリア

        auto open_fast_stream = [use_pigz, use_gzip](const std::string& filename) -> FILE* {
            std::string cmd = (filename.size() >= 3 && filename.substr(filename.size() - 3) == ".gz") ?
                (use_pigz ? "pigz -dc -p 2 " : (use_gzip ? "gzip -dc " : "gunzip -c ")) + filename : "cat " + filename;
            return popen(cmd.c_str(), "r");
        };

        FILE* fq1_pipe = open_fast_stream(fastq1_file);
        FILE* fq2_pipe = is_pair_end ? open_fast_stream(fastq2_file) : nullptr;

        class PipeStreamBuf : public std::streambuf {
        private:
            FILE* pipe_fp; std::vector<char> buffer;
        protected:
            int underflow() override {
                if (gptr() < egptr()) return traits_type::to_int_type(*gptr());
                size_t read_bytes = fread(buffer.data(), 1, buffer.size(), pipe_fp);
                if (read_bytes == 0) return traits_type::eof();
                setg(buffer.data(), buffer.data(), buffer.data() + read_bytes);
                return traits_type::to_int_type(*gptr());
            }
        public:
            PipeStreamBuf(FILE* fp) : pipe_fp(fp), buffer(1024 * 1024) { setg(nullptr, nullptr, nullptr); }
        };

        PipeStreamBuf buf1(fq1_pipe); std::istream fq1_in(&buf1);
        std::unique_ptr<PipeStreamBuf> buf2; std::unique_ptr<std::istream> fq2_in_ptr;
        if (is_pair_end) { buf2 = std::make_unique<PipeStreamBuf>(fq2_pipe); fq2_in_ptr = std::make_unique<std::istream>(buf2.get()); }
        std::istream& fq2_in = is_pair_end ? *fq2_in_ptr : std::cin;

        std::ofstream sam_out;
        if (enable_sam_output) {
            sam_out.open(file_out_prefix + ".sam"); sam_out << "@HD\tVN:1.6\tSO:unknown\n";
            for (uint32_t gid = 0; gid < num_genes; ++gid) sam_out << "@SQ\tSN:" << gene_names[gid] << "\tLN:" << gene_seqs_2bit[gid].size() << "\n";
        }
    
        size_t total_reads = 0, valid_reads = 0, mapped_reads = 0;
        bool file_ended = false;
        fq1_in >> std::ws;
        bool is_fastq_input = (fq1_in.peek() == '@');
        std::string l1, l2, p1, p2, q1, q2, body_seq1 = "", body_seq2 = "", fasta_next_header1 = "", fasta_next_header2 = "";

        while (!file_ended) {
            std::vector<PairReadData> chunk; chunk.reserve(CHUNK_SIZE);
    
            if (is_fastq_input) {
                while (chunk.size() < CHUNK_SIZE) {
                    if (!std::getline(fq1_in, l1)) { file_ended = true; break; }
                    if (l1.empty()) continue;
                    if (is_pair_end) { if (!std::getline(fq2_in, l2)) { file_ended = true; break; } }
                    PairReadData prd;
                    if (l1.back() == '\r') l1.pop_back();
                    size_t space1 = l1.find_first_of(" \t");
                    prd.id = (space1 != std::string::npos) ? l1.substr(1, space1 - 1) : l1.substr(1);
                    std::getline(fq1_in, body_seq1); if (body_seq1.back() == '\r') body_seq1.pop_back();
                    std::getline(fq1_in, p1); std::getline(fq1_in, q1);
                    if (enable_sam_output) { prd.r1_raw_seq = body_seq1; prd.r1_raw_qual = q1; }
                    if (is_pair_end) {
                        std::getline(fq2_in, body_seq2); if (body_seq2.back() == '\r') body_seq2.pop_back();
                        std::getline(fq2_in, p2); std::getline(fq2_in, q2);
                        if (enable_sam_output) { prd.r2_raw_seq = body_seq2; prd.r2_raw_qual = q2; }
                    }
                    prd.r1_seq_2bit.resize(body_seq1.length());
                    for (size_t idx = 0; idx < body_seq1.length(); ++idx) prd.r1_seq_2bit[idx] = is_protein_mode ? char_to_murphy10(body_seq1[idx]) : char_to_2bit(std::toupper(body_seq1[idx]));
                    if (is_pair_end) {
                        prd.r2_seq_2bit.resize(body_seq2.length());
                        for (size_t idx = 0; idx < body_seq2.length(); ++idx) prd.r2_seq_2bit[idx] = is_protein_mode ? char_to_murphy10(body_seq2[idx]) : char_to_2bit(std::toupper(body_seq2[idx]));
                    }
                    chunk.push_back(std::move(prd));
                }
            } else {
                while (chunk.size() < CHUNK_SIZE) {
                    std::string h1 = !fasta_next_header1.empty() ? fasta_next_header1 : ""; fasta_next_header1 = "";
                    if (h1.empty()) { if (!std::getline(fq1_in, h1)) { file_ended = true; break; } }
                    while (h1.empty() && std::getline(fq1_in, h1)); if (h1.empty()) { file_ended = true; break; }
                    PairReadData prd; if (h1.back() == '\r') h1.pop_back();
                    size_t space1 = h1.find_first_of(" \t"); prd.id = (space1 != std::string::npos) ? h1.substr(1, space1 - 1) : h1.substr(1);
                    body_seq1 = "";
                    while (std::getline(fq1_in, l1)) {
                        if (l1.empty()) continue; 
                        if (l1[0] == '>') { fasta_next_header1 = l1; break; }
                        if (l1.back() == '\r') l1.pop_back(); body_seq1 += l1;
                    }
                    if (body_seq1.empty()) continue;
                    prd.r1_seq_2bit.resize(body_seq1.length());
                    for (size_t idx = 0; idx < body_seq1.length(); ++idx) prd.r1_seq_2bit[idx] = is_protein_mode ? char_to_murphy10(body_seq1[idx]) : char_to_2bit(std::toupper(body_seq1[idx]));
                    chunk.push_back(std::move(prd));
                }
            }
    
            if (chunk.empty()) break;

        	#pragma omp parallel reduction(+:total_reads, valid_reads, mapped_reads)
            {
                int tid = omp_get_thread_num();
                size_t max_transcript_len = 0;
                for (uint32_t gid = 0; gid < num_genes; ++gid) { if (gene_seqs_2bit[gid].size() > max_transcript_len) max_transcript_len = gene_seqs_2bit[gid].size(); }
                size_t flat_array_size = max_transcript_len + 500;
                std::vector<uint32_t> flat_thread_starts(flat_array_size, 0);
                std::vector<double> local_gene_counts(num_genes, 0.0);
                std::vector<uint32_t> local_thread_hits(num_genes, 0); // 💡 追記：プロテインヒット計測用配列

                #pragma omp for schedule(static)
                for (size_t c_idx = 0; c_idx < chunk.size(); ++c_idx) {
                    auto& prd = chunk[c_idx]; 

                	// 🎯 Put this right where a fresh read or chunk processing starts (Outside the strand loop!)
                    struct RankSlot { uint32_t gid; uint32_t hits; double q_cov; bool valid; };
                    static thread_local RankSlot strand_ranks[2][5]; // Memory is persistent on the thread stack!
                    for(int s=0; s<2; ++s) {
                       for(int r=0; r<5; ++r) {
                            strand_ranks[s][r] = {0, 0, -1.0, false};
                        }
                    }

                	if (is_pair_end) {
                        total_reads += 2; 
                        size_t r1_len = prd.r1_seq_2bit.size(), r2_len = prd.r2_seq_2bit.size();
                        if (r1_len < kmer_len || r2_len < kmer_len) continue;
    
                        std::vector<DetectedVariant> r1_local_variants;
                        std::vector<DetectedVariant> r2_local_variants;

                        // ====================================================================
                        // ⚡️ 【移植フィルター】3個目GPU/ストリーミング準拠 of CPU-Side Scan (PE)
                        // ====================================================================
                        auto evaluate_read = [&](const std::vector<uint8_t>& read_seq, size_t r_len, uint32_t& best_gid, int32_t& best_offset1, int32_t& best_offset2, uint32_t& max_h1, uint32_t& max_h2, bool& is_rc, std::vector<DetectedVariant>& local_v_pool) {
                            uint32_t top_h1 = 0, top_h2 = 0; int32_t top_off1 = -1, top_off2 = -1; uint32_t top_gid = 0; bool top_rc = false;
                            std::vector<std::vector<uint8_t>> strands = {read_seq};
                            if (!is_strand_specific && !is_protein_mode) strands.push_back(reverse_complement_2bit(read_seq));

                            for (size_t st = 0; st < strands.size(); ++st) {
                                std::unordered_map<uint32_t, std::vector<int32_t>> hits_by_gene;
                                size_t windows = r_len - kmer_len;
                                for (size_t i = 0; i <= windows; i += read_window_step) {
                                    uint64_t packed = pack_initial_kmer(strands[st], i, kmer_len, is_protein_mode) & kmer_mask;
                                    auto slice = pos_index.find_fast(packed); // ポインタと要素数のペアを一撃取得
                                    if (slice.first) {
                                        const MatchInfo* hits = slice.first; // 連続するメモリを指す生のポインタ
                                        uint32_t hit_size = slice.second;
                                        for (uint32_t s = 0; s < hit_size; ++s) { // 🎯 CPUが最も得意とする生のポインタによるSIMD爆速ループ
                                            int32_t offset = static_cast<int32_t>(hits[s].pos) - i;
                                            hits_by_gene[hits[s].gene_id].push_back(offset);
                                        }
                                    }
                                }
                                for (const auto& pair : hits_by_gene) {
                                    uint32_t gid = pair.first; const auto& offs = pair.second;
                                    std::unordered_map<int32_t, uint32_t> off_counts;
                                    for (int32_t o : offs) off_counts[o]++;
                                    uint32_t h1 = 0, h2 = 0; int32_t o1 = -1, o2 = -1;
                                    for (const auto& c : off_counts) {
                                        if (c.second > h1) { h2 = h1; o2 = o1; h1 = c.second; o1 = c.first; }
                                        else if (c.second > h2) { h2 = c.second; o2 = c.first; }
                                    }
                                    if (h1 > top_h1) { top_h1 = h1; top_h2 = h2; top_off1 = o1; top_off2 = o2; top_gid = gid; top_rc = (st == 1); }
                                }
                            }
                            best_gid = top_gid; best_offset1 = top_off1; best_offset2 = top_off2; max_h1 = top_h1; max_h2 = top_h2; is_rc = top_rc;

                            if (top_h1 >= 3 && top_off1 >= 0 && (top_off1 + static_cast<int32_t>(r_len)) <= static_cast<int32_t>(gene_seqs_2bit[top_gid].size()) && enable_variant_calling) {
                                const auto& ref_seq = gene_seqs_2bit[top_gid];
                                int32_t block_snp_start = 999999, block_snp_end = -1;
                                if (top_off2 != -1 && top_h1 >= 2 && top_h2 >= 2) {
                                    int32_t jump_delta = top_off1 - top_off2; int32_t indel_len = std::abs(jump_delta);
                                    if (indel_len <= 100) {
                                        bool is_deletion = !((top_h1 >= top_h2 && jump_delta > 0) || (top_h1 < top_h2 && jump_delta < 0));
                                        size_t bp_read_idx = (top_h1 >= top_h2) ? (top_h1 * read_window_step) : (top_h2 * read_window_step);
                                        if (bp_read_idx < kmer_len || bp_read_idx >= r_len) bp_read_idx = r_len / 2;
                                        int32_t base_offset = (top_h1 >= top_h2) ? top_off1 : top_off2;
                                        uint32_t global_anchor_pos = static_cast<uint32_t>(base_offset + bp_read_idx + kmer_len - 1);
                                        uint32_t vcf_pos = global_anchor_pos - 1;
                                        size_t shifted_read_idx = bp_read_idx + kmer_len - 1;

                                        if (vcf_pos > 0 && vcf_pos + indel_len < ref_seq.size()) {
                                            std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos])), alt_allele = ref_allele;
                                            if (is_deletion) {
                                                for (int32_t d = 0; d < indel_len; ++d) ref_allele += bit_to_char(ref_seq[global_anchor_pos + d]);
                                                // ❌ 古い vector 配列への push_back が残っています
                                                local_v_pool.push_back({top_gid, vcf_pos, ref_allele, alt_allele, 0.5});
                                                block_snp_start = shifted_read_idx > 5 ? shifted_read_idx - 5 : 0; block_snp_end = shifted_read_idx + 5;
                                            } else {
                                                if (shifted_read_idx + indel_len <= r_len) {
                                                    std::vector<uint8_t> r_best_seq = top_rc ? reverse_complement_2bit(read_seq) : read_seq;
                                                    for (int32_t d = 0; d < indel_len; ++d) alt_allele += bit_to_char(r_best_seq[shifted_read_idx + d]);
                                                    // ❌ ここにも残っています
                                                    local_v_pool.push_back({top_gid, vcf_pos, ref_allele, alt_allele, 0.5});
                                                    block_snp_start = shifted_read_idx; block_snp_end = shifted_read_idx + indel_len + 5;
                                                }
                                            }
                                        }
                                    }
                                }

                                std::vector<uint8_t> r_best_seq = top_rc ? reverse_complement_2bit(read_seq) : read_seq;
                                for (size_t idx = 0; idx < r_len; ++idx) {
                                    if (static_cast<int32_t>(idx) >= block_snp_start && static_cast<int32_t>(idx) <= block_snp_end) continue;
                                    uint8_t r_base_bit = ref_seq[top_off1 + idx], q_base_bit = r_best_seq[idx];
                                    if (r_base_bit != q_base_bit) {
                                        local_v_pool.push_back({top_gid, static_cast<uint32_t>(top_off1 + idx), std::string(1, bit_to_char(r_base_bit)), std::string(1, bit_to_char(q_base_bit)), 0.5});
                                    }
                                }
                            }
                        };

                        uint32_t r1_gid = 0, r2_gid = 0; int32_t p1 = -1, p1_alt = -1, p2 = -1, p2_alt = -1;
                        uint32_t r1_h1 = 0, r1_h2 = 0, r2_h1 = 0, r2_h2 = 0; bool r1_rc = false, r2_rc = false;

                        evaluate_read(prd.r1_seq_2bit, r1_len, r1_gid, p1, p1_alt, r1_h1, r1_h2, r1_rc, r1_local_variants);
                        evaluate_read(prd.r2_seq_2bit, r2_len, r2_gid, p2, p2_alt, r2_h1, r2_h2, r2_rc, r2_local_variants);

                        if (r1_h1 < 3 && r2_h1 < 3) continue; // Noise filter cutoff gate
                        if (r1_gid != r2_gid) continue;       // Discard mismatched pairs
                        if (r1_rc == r2_rc) continue;         // Polarity pairing filter

                        // バリアントコール有効時、どちらかのリードに2個目のピークがなければ次のリードへ
                        if (enable_variant_calling) {
                            if (p1_alt == -1 || r1_h2 < 2 || p2_alt == -1 || r2_h2 < 2) {
                                // 発現量カウントだけ行ってバリアント検出（重い塩基走査）はスキップ
                                uint32_t gene_id = r1_gid;
                                valid_reads += 2; mapped_reads += 2;
                                local_gene_counts[gene_id] += 1.0;
                                continue; 
                            }
                        }
                        
                        uint32_t gene_id = r1_gid;
                        const auto& ref_seq = gene_seqs_2bit[gene_id];
                        valid_reads += 2; mapped_reads += 2;
                        local_gene_counts[gene_id] += 1.0;

                        if (enable_sam_output && p1 >= 0 && (p1 + r1_len) <= ref_seq.size()) {
                            prd.r1_is_mapped = true; prd.mapped_gene_id = gene_id; prd.r1_mapped_pos = p1;
                            prd.r1_sam_flag = 1 | 2 | (r1_rc ? 16 : 0) | 64;
                        }
                        if (enable_sam_output && p2 >= 0 && (p2 + r2_len) <= ref_seq.size()) {
                            prd.r2_is_mapped = true; prd.mapped_gene_id = gene_id; prd.r2_mapped_pos = p2;
                            prd.r2_sam_flag = 1 | 2 | (r2_rc ? 16 : 0) | 128;
                        }

                        if (!enable_variant_calling) continue;

                        // 🧬 Variant/Indel Scan Track (PE R1)
                        if (p1 >= 0 && (p1 + r1_len) <= ref_seq.size()) {
                            for (size_t idx = 0; idx < r1_len; ++idx) { 
#pragma omp atomic
                                gene_depth[gene_id][p1 + idx] += 0.5; 
                            }
                            for (const auto& var : r1_local_variants) {
                                std::string key = std::to_string(var.gene_id) + ":" + std::to_string(var.pos) + ":" + var.ref_str + ":" + var.alt_str;
                                thread_variant_hash_pools[tid][key] += var.weight;
                            }
                        }

                        // 🧬 Variant/Indel Scan Track (PE R2)
                        if (p2 >= 0 && (p2 + r2_len) <= ref_seq.size()) {
                            for (size_t idx = 0; idx < r2_len; ++idx) { 
#pragma omp atomic
                                gene_depth[gene_id][p2 + idx] += 0.5; 
                            }
                            for (const auto& var : r2_local_variants) {
                                std::string key = std::to_string(var.gene_id) + ":" + std::to_string(var.pos) + ":" + var.ref_str + ":" + var.alt_str;
                                thread_variant_hash_pools[tid][key] += var.weight;
                            }
                        }

                    } else {
                        // ====================================================================
                        // 🟥 【移植フィルター】3個目GPU/ストリーミング準拠 of CPU-Side Scan (SE)
                        // ====================================================================
                        total_reads++;
                        size_t read_len = prd.r1_seq_2bit.size();
                        if (read_len < kmer_len) continue;
    
                        std::vector<std::vector<uint8_t>> strands = {prd.r1_seq_2bit};
                        if (!is_strand_specific && !is_protein_mode) strands.push_back(reverse_complement_2bit(prd.r1_seq_2bit));
    
                        uint32_t top_h1 = 0, top_h2 = 0; int32_t top_off1 = -1, top_off2 = -1; uint32_t top_gid = 0; bool is_rc_best = false;

                        std::unordered_map<uint32_t, std::vector<int32_t>> hits_by_gene;
                    	
                        for (size_t st = 0; st < strands.size(); ++st) {
                            hits_by_gene.clear(); 
                        	size_t num_windows = read_len - kmer_len;
                            // ⭕ シングルエンド（SE）側のk-mer検索スライスを正しく取得
                            for (size_t i = 0; i <= num_windows; i += read_window_step) {
                                uint64_t packed = pack_initial_kmer(strands[st], i, kmer_len, is_protein_mode) & kmer_mask;
                                
                                // 🎯 ここで find_fast を呼び出して slice を取得する記述が漏れていました
                                auto slice = pos_index.find_fast(packed); 
                                
                                if (slice.first) {
                                    const MatchInfo* hits = slice.first; // 連続するメモリを指す生のポインタ
                                    uint32_t hit_size = slice.second;
                                    for (uint32_t s = 0; s < hit_size; ++s) { 
                                        int32_t offset = static_cast<int32_t>(hits[s].pos) - i;
                                        hits_by_gene[hits[s].gene_id].push_back(offset);
                                    }
                                }
                            }

                            for (const auto& pair : hits_by_gene) {
                                uint32_t gid = pair.first; const auto& offs = pair.second;
                                if (st == 0) { local_thread_hits[gid] += offs.size(); } // 💡 追記：順方向鎖(st=0)の総ヒット数を正確に加算
                                std::unordered_map<int32_t, uint32_t> off_counts;
                                for (int32_t o : offs) off_counts[o]++;
                                uint32_t h1 = 0, h2 = 0; int32_t o1 = -1, o2 = -1;
                                for (const auto& c : off_counts) {
                                    if (c.second > h1) { h2 = h1; o2 = o1; h1 = c.second; o1 = c.first; }
                                    else if (c.second > h2) { h2 = c.second; o2 = c.first; }
                                }
                            	
                                if (is_protein_mode) {
                                    // 💡 Your elegant brute-force cumulative count strategy for Murphy10
                                    uint32_t current_score = h1 + h2; 

                                    size_t effective_step = window_step * read_window_step;
                                    if (effective_step == 0) effective_step = 1;
                        
                                    double max_q_kmers = (read_len >= kmer_len) ? static_cast<double>((read_len - kmer_len + effective_step) / effective_step) : 1.0;
                                    if (max_q_kmers < 1.0) max_q_kmers = 1.0;
                                    double q_cov_pct = (static_cast<double>(current_score) / max_q_kmers) * 100.0;
                                    if (q_cov_pct > 100.0) q_cov_pct = 100.0;


                                    // 💡 We look at thread-local storage or pre-allocated array space up-stream
                                    for (int r = 0; r < 5; ++r) {
                                        if (!strand_ranks[st][r].valid || q_cov_pct > strand_ranks[st][r].q_cov) {
                                            for (int j = 4; j > r; --j) strand_ranks[st][j] = strand_ranks[st][j - 1];
                                            strand_ranks[st][r] = {gid, current_score, q_cov_pct, true};
                                            break;
                                        }
                                    }
                                	
                                }
                            	
                                if (h1 > top_h1) { top_h1 = h1; top_h2 = h2; top_off1 = o1; top_off2 = o2; top_gid = gid; is_rc_best = (st == 1); }
                            }
                        }

                        if (is_protein_mode) {
                          if (top_h1 < 2) continue; // タンパク質モードは2ヒット（連続k+1残基一致相当）から通す
                        } else {
                          if (top_h1 < 3) continue; // 塩基配列モードは従来のまま
                        }
                        
                        // バリアントコール有効時、2個目のピークがなければ即次のリードへ
                        if (enable_variant_calling) {
                            if (top_off2 == -1 || top_h2 < 2) {
                                // 発現量カウントだけ行ってバリアント検出はスキップ
                                uint32_t gene_id = top_gid;
                                valid_reads++; mapped_reads++;
                                local_gene_counts[gene_id] += 1.0;
                                continue; 
                            }
                        }
                        
                        uint32_t gene_id = top_gid;
                        const auto& ref_seq = gene_seqs_2bit[gene_id];
                        if (top_off1 < 0 || (top_off1 + static_cast<int32_t>(read_len)) > static_cast<int32_t>(ref_seq.size())) continue;
                        
                        valid_reads++; mapped_reads++;
                        local_gene_counts[gene_id] += 1.0;

                        if (enable_sam_output) {
                            prd.r1_is_mapped = true; prd.mapped_gene_id = gene_id; prd.r1_mapped_pos = top_off1;
                            prd.r1_sam_flag = is_rc_best ? 16 : 0;
                        }

                        // 🟢 追記：プロテインモード時（-P）のオルソログ詳細書き出し処理
                        if (is_protein_mode) {
                            std::stringstream ss;
                            ss << prd.id << "\t" << read_len;
                            size_t active_strand = is_rc_best ? 1 : 0;

                            size_t effective_step = window_step * read_window_step;
                            if (effective_step == 0) effective_step = 1;
                            
                            for (int r = 0; r < 5; ++r) {
                                if (strand_ranks[active_strand][r].valid) {
                                    uint32_t g = strand_ranks[active_strand][r].gid;
                                    uint32_t hits = strand_ranks[active_strand][r].hits;
                                    size_t r_len = gene_seqs_2bit[g].size();

                                    double max_r_kmers = (r_len >= kmer_len) ? static_cast<double>((r_len - kmer_len + effective_step) / effective_step) : 1.0;
                                    if (max_r_kmers < 1.0) max_r_kmers = 1.0;
                                    double r_cov_pct = (static_cast<double>(hits) / max_r_kmers) * 100.0;
                                    if (r_cov_pct > 100.0) r_cov_pct = 100.0;


                                    size_t actual_mapped_span = static_cast<size_t>(hits + kmer_len - 1);
                                    if (actual_mapped_span > read_len) actual_mapped_span = read_len;

                                    size_t r_start = (g == top_gid && top_off1 >= 0) ? static_cast<size_t>(top_off1) : 0;
                                    size_t r_end = r_start + actual_mapped_span;
                                    if (r_end > r_len) r_end = r_len;

                                    ss << "\t" << gene_names[g] << "(" 
                                       << std::fixed << std::setprecision(1) << strand_ranks[active_strand][r].q_cov << "%/" 
                                       << r_cov_pct << "%/" << static_cast<int>(hits) << ")[" 
                                       << read_len << ":" << r_len << "]{Q:[1-" 
                                       << actual_mapped_span << "]:R:[" << (r_start + 1) << "-" << r_end << "]}";
                                } else {
                                    ss << "\t-";
                                }
                            }
                            prd.r1_raw_seq = ss.str();
                        }

                        if (!enable_variant_calling) continue;

                        for (size_t idx = 0; idx < read_len; ++idx) { 
#pragma omp atomic
                            gene_depth[gene_id][top_off1 + idx] += 1.0; 
                        }
                        int32_t block_snp_start = 999999, block_snp_end = -1;

                        if (top_off2 != -1 && top_h1 >= 2 && top_h2 >= 2) {
                            int32_t jump_delta = top_off1 - top_off2; int32_t indel_len = std::abs(jump_delta);
                            if (indel_len <= 100) {
                                bool is_deletion = !((top_h1 >= top_h2 && jump_delta > 0) || (top_h1 < top_h2 && jump_delta < 0));
                                size_t breakpoint_read_idx = (top_h1 >= top_h2) ? (top_h1 * read_window_step) : (top_h2 * read_window_step);
                                if (breakpoint_read_idx < kmer_len || breakpoint_read_idx >= read_len) breakpoint_read_idx = read_len / 2;
                                int32_t base_offset = (top_h1 >= top_h2) ? top_off1 : top_off2;
                                uint32_t global_anchor_pos = static_cast<uint32_t>(base_offset + breakpoint_read_idx + kmer_len - 1);
                                uint32_t vcf_pos = global_anchor_pos - 1;
                                size_t shifted_read_idx = breakpoint_read_idx + kmer_len - 1;

                                if (vcf_pos > 0 && vcf_pos + indel_len < ref_seq.size()) {
                                    std::string ref_allele(1, bit_to_char(ref_seq[vcf_pos])), alt_allele = ref_allele;
                                    if (is_deletion) {
                                        for (int32_t d = 0; d < indel_len; ++d) ref_allele += bit_to_char(ref_seq[global_anchor_pos + d]);
                                        
                                        // 🎯 【変更】ハッシュマップへカウントアップ集約
                                        std::string key = std::to_string(gene_id) + ":" + std::to_string(vcf_pos) + ":" + ref_allele + ":" + alt_allele;
                                        thread_variant_hash_pools[tid][key] += 1.0;
                                        
                                        block_snp_start = shifted_read_idx > 5 ? shifted_read_idx - 5 : 0; block_snp_end = shifted_read_idx + 5;
                                    } else {
                                        if (shifted_read_idx + indel_len <= read_len) {
                                            for (int32_t d = 0; d < indel_len; ++d) alt_allele += bit_to_char(strands[is_rc_best ? 1 : 0][shifted_read_idx + d]);
                                            
                                            // 🎯 【変更】ハッシュマップへカウントアップ集約
                                            std::string key = std::to_string(gene_id) + ":" + std::to_string(vcf_pos) + ":" + ref_allele + ":" + alt_allele;
                                            thread_variant_hash_pools[tid][key] += 1.0;
                                            
                                            block_snp_start = shifted_read_idx; block_snp_end = shifted_read_idx + indel_len + 5;
                                        }
                                    }
                                }

                            }
                        }

                        for (size_t idx = 0; idx < read_len; ++idx) {
                            if (static_cast<int32_t>(idx) >= block_snp_start && static_cast<int32_t>(idx) <= block_snp_end) continue;
                            uint8_t r_base_bit = ref_seq[top_off1 + idx], q_base_bit = strands[is_rc_best ? 1 : 0][idx];
                            if (r_base_bit != q_base_bit) {
                                std::string key = std::to_string(gene_id) + ":" + std::to_string(top_off1 + idx) + ":" + 
                                                  std::string(1, bit_to_char(r_base_bit)) + ":" + std::string(1, bit_to_char(q_base_bit));
                                thread_variant_hash_pools[tid][key] += 1.0; // シングルエンドなので重みは1.0固定
                            }
                        }
                    }
                }

                #pragma omp critical
                {
                    for (uint32_t gid = 0; gid < num_genes; ++gid) { if (local_gene_counts[gid] > 0.0) gene_counts[gene_names[gid]] += local_gene_counts[gid]; }
                }
            } // #pragma omp parallel terminates

            // 💡 追記：並列スキャン終了後の安全地帯で、メインスレッドがファイルへ一括物理書き込み
            if (is_protein_mode) {
                for (auto& prd : chunk) { // 💡 コピークローンを作らない「auto&」参照指定
                    if (!prd.r1_raw_seq.empty()) {
                        out_query_rank << prd.r1_raw_seq << "\n";
                    }
                }
            }

            if (is_pair_end) {
                double p_map = (total_reads > 0) ? ((double)mapped_reads / total_reads * 100.0) : 0.0;
                std::cerr << "⏳ Progress: " << (total_reads / 2) << " pairs processed... (Mapped: " 
                          << (mapped_reads / 2) << " [" << std::fixed << std::setprecision(1) << p_map << "%])" << std::endl;
            } else {
                double p_valid = (total_reads > 0) ? ((double)valid_reads / total_reads * 100.0) : 0.0;
                double p_map   = (total_reads > 0) ? ((double)mapped_reads / total_reads * 100.0) : 0.0;
                std::cerr << "⏳ Progress: " << total_reads << " reads... (Hit>=1: " 
                          << valid_reads << " [" << std::fixed << std::setprecision(1) << p_valid << "%] | Mapped: " 
                          << mapped_reads << " [" << p_map << "%])" << std::endl;
            }

            if (enable_sam_output) {
                for (const auto& prd : chunk) {
                    if (is_pair_end) {
                        if (prd.r1_is_mapped) sam_out << prd.id << "\t" << prd.r1_sam_flag << "\t" << gene_names[prd.mapped_gene_id] << "\t" << (prd.r1_mapped_pos + 1) << "\t60\t" << prd.r1_seq_2bit.size() << "M\t=\t" << (prd.r2_mapped_pos + 1) << "\t" << (prd.r2_mapped_pos - prd.r1_mapped_pos) << "\t*\t*\n";
                        else sam_out << prd.id << "\t73\t*\t0\t0\t*\t*\t0\t0\t*\t*\n";
                        if (prd.r2_is_mapped) sam_out << prd.id << "\t" << prd.r2_sam_flag << "\t" << gene_names[prd.mapped_gene_id] << "\t" << (prd.r2_mapped_pos + 1) << "\t60\t" << prd.r2_seq_2bit.size() << "M\t=\t" << (prd.r1_mapped_pos + 1) << "\t" << (prd.r1_mapped_pos - prd.r2_mapped_pos) << "\t*\t*\n";
                        else sam_out << prd.id << "\t133\t*\t0\t0\t*\t*\t0\t0\t*\t*\n";
                    } else {
                        if (prd.r1_is_mapped) sam_out << prd.id << "\t" << prd.r1_sam_flag << "\t" << gene_names[prd.mapped_gene_id] << "\t" << (prd.r1_mapped_pos + 1) << "\t60\t" << prd.r1_seq_2bit.size() << "M\t*\t0\t0\t*\t*\n";
                        else sam_out << prd.id << "\t4\t*\t0\t0\t*\t*\t0\t0\t*\t*\n";
                    }
                }
            }
        } // End of chunk loop
        pclose(fq1_pipe); if (is_pair_end) pclose(fq2_pipe);
        if (enable_sam_output) sam_out.close();
        if (is_protein_mode) out_query_rank.close();

        if (!is_protein_mode) {
            std::string count_filename = file_out_prefix + "_counts.txt"; std::ofstream out_counts(count_filename);
            
            // ====================================================================
            // 📊 【ピンポイント追加】正確な TPM (Transcripts Per Million) の事前計算
            // ====================================================================
            std::vector<double> normalized_len_counts(num_genes, 0.0);
            double total_normalized_sum = 0.0;

            for (uint32_t gid = 0; gid < num_genes; ++gid) {
                double count = gene_counts[gene_names[gid]];
                double gene_len = static_cast<double>(gene_seqs_2bit[gid].size());
                if (gene_len > 0.0) {
                    // Countを遺伝子長(ベース数)で標準化
                    normalized_len_counts[gid] = count / gene_len;
                    total_normalized_sum += normalized_len_counts[gid];
                }
            }

            // TSVヘッダーにLengthとTPM列を安全に拡張
            out_counts << "Gene_ID\tLength\tCount\tTPM\n";
            
            // 遺伝子名ソート用のメタデータマップを生成
            std::vector<std::pair<std::string, uint32_t>> sorted_output_genes;
            for (uint32_t gid = 0; gid < num_genes; ++gid) {
                sorted_output_genes.push_back({gene_names[gid], gid});
            }
            std::sort(sorted_output_genes.begin(), sorted_output_genes.end());
            
            // 各遺伝子を名前順にファイルへ書き出し
            for (const auto& pair : sorted_output_genes) {
                std::string gname = pair.first;
                uint32_t gid = pair.second;
                double count = gene_counts[gname];
                size_t len = gene_seqs_2bit[gid].size();
                
                // TPMの算出式: (標準化値 / 全標準化値の総和) * 1,000,000
                double tpm = 0.0;
                if (total_normalized_sum > 0.0) {
                    tpm = (normalized_len_counts[gid] / total_normalized_sum) * 1000000.0;
                }

                out_counts << gname << "\t" << len << "\t" 
                           << std::fixed << std::setprecision(2) << count << "\t" 
                           << std::fixed << std::setprecision(4) << tpm << "\n";
                
                if (global_matrix_map.find(gname) == global_matrix_map.end()) {
                    global_matrix_map[gname] = { len, std::vector<double>(sample_queue.size(), 0.0), std::vector<double>(sample_queue.size(), 0.0) };
                }
                global_matrix_map[gname].counts[current_sample_idx] = count;
                global_matrix_map[gname].tpms[current_sample_idx] = tpm;
            }
            out_counts.close();
            std::cerr << "💾 Saved count data（with TPM）: " << count_filename << std::endl;
        }

        if (enable_variant_calling) {
            std::unordered_map<std::string, std::unordered_map<std::string, double>> final_variant_map;
            std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> variant_meta;

            // 🎯 スレッドごとのハッシュマップから、全スレッドのデータを一元集約
            for (int t = 0; t < num_threads; ++t) {
                for (const auto& pair : thread_variant_hash_pools[t]) {
                    std::stringstream keyss(pair.first);
                    std::string sgid, spos, ref, alt;
                    std::getline(keyss, sgid, ':');
                    std::getline(keyss, spos, ':');
                    std::getline(keyss, ref, ':');
                    std::getline(keyss, alt, ':');

                    uint32_t gid = std::stoul(sgid);
                    uint32_t pos = std::stoul(spos);
                    double weight = pair.second;

                    std::string locus_key = gene_names[gid] + ":" + std::to_string(pos) + ":" + ref;
                    final_variant_map[locus_key][alt] += weight; 
                    variant_meta[locus_key] = {gid, pos};
                }
                thread_variant_hash_pools[t].clear(); // メモリ解放
            }

            // 1. まず DP >= 5 かつ AF >= 0.05 を満たす候補バリアントをリストに集める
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

            // 2. 遺伝子名・座標順（数値順）に正しくソート
            std::sort(candidates.begin(), candidates.end(), [](const CandidateVar& a, const CandidateVar& b) {
                if (a.gene != b.gene) return a.gene < b.gene;
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.alt < b.alt;
            });

            // 3. フレームシフト暴走由来の高密度連続SNP（15bp以内に3個以上）を除外してVCF出力
            std::string vcf_filename = file_out_prefix + "_variants.vcf";
            std::ofstream out_vcf(vcf_filename);
            out_vcf << "##fileformat=VCFv4.2\n##source=CHO_MVC_v1.0-CPU-HashFiltered\n"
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
                    // 前方（上流）のSNPをカウント
                    for (size_t j = i; j > 0; --j) {
                        const auto& prev = candidates[j - 1];
                        if (prev.gene != v.gene || (v.pos - prev.pos) > DENSE_WINDOW_BP) break;
                        if (prev.ref.size() == 1 && prev.alt.size() == 1) {
                            nearby_snps++;
                        }
                    }
                    // 後方（下流）のSNPをカウント
                    for (size_t j = i + 1; j < n_cand; ++j) {
                        const auto& next = candidates[j];
                        if (next.gene != v.gene || (next.pos - v.pos) > DENSE_WINDOW_BP) break;
                        if (next.ref.size() == 1 && next.alt.size() == 1) {
                            nearby_snps++;
                        }
                    }
                    if (nearby_snps > MAX_SNPS_IN_WINDOW) {
                        continue; // 密集クラスター偽陽性をスキップ
                    }
                }

                out_vcf << v.gene << "\t" << v.pos << "\t.\t" << v.ref << "\t" << v.alt << "\t.\tPASS\t"
                        << "DP=" << std::fixed << std::setprecision(1) << v.dp
                        << ";AF=" << std::fixed << std::setprecision(2) << v.af << "\n";
            }
            out_vcf.close();
            std::cerr << "💾 Saved called variants (VCF): " << vcf_filename << "\n";
        }

        current_sample_idx++;
    } // 💡 ここで全サンプルの個別処理ループが終了

    // ====================================================================
    // 📊 【本家版ピンポイント追加】メモリ完結型の超高速アグリゲーション出力
    // ====================================================================
    if (!is_protein_mode && !sample_queue.empty() && !global_matrix_map.empty()) {
        std::cout << "\n📊 [⚡ FAST-DUMP] Aggregating all sample statistics into global matrices..." << std::endl;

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

        // 2. メモリマップから一撃でダンプ（ディスクI/O、線形探索は完全にゼロ）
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

    std::cout << "🏁 Execution completed." << std::endl;
    return 0;
}

