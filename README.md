# CHUMA / CHOMVG — Alignment-Free Read Counting & Shift-Based Variant Calling

[![Release](https://shields.io[YOUR_USERNAME]/[YOUR_REPO])](https://github.com[YOUR_USERNAME]/[YOUR_REPO]/releases)
[![License: MIT](https://shields.io)](LICENSE)

**CHUMA** (CPU/OpenMP) and **CHOMVG** (NVIDIA CUDA GPU) are ultra-fast, alignment-free tools for simultaneous **RNA-seq read quantification (raw counts & TPM)**, **protein ortholog mapping**, and **shift-based variant calling (SNPs, Indels, and intron-retention signals)** directly from FASTA/FASTQ files without generating intermediate BAMs.

Part of the **KINGS-OWL** web & CLI bioinformatics suite: `https://[YOUR_UNIVERSITY_SERVER]/kings-owl/`

---

## Installation

### Option 1: Install via APT (Ubuntu / Debian / WSL2)

Add the repository and install both `chuma` and `chomvg` using `apt`:

```bash
echo "deb [trusted=yes] https://[YOUR_USERNAME].github.io/[YOUR_REPO] ./" | sudo tee /etc/apt/sources.list.d/chuma.list
sudo apt update
sudo apt install chuma
```

Alternatively, download the `.deb` package directly from [Releases](https://github.com[YOUR_USERNAME]/[YOUR_REPO]/releases):

```bash
wget https://github.com[YOUR_USERNAME]/[YOUR_REPO]/releases/latest/download/chuma_1.0.0_amd64.deb
sudo apt install ./chuma_1.0.0_amd64.deb
```

### Option 2: Build from Source

#### Requirements
- C++17 compatible compiler (`g++` >= 9) with OpenMP support
- *(Optional for GPU)* NVIDIA CUDA Toolkit (`nvcc`)

#### Compile CPU Version (`chuma`)
```bash
git clone https://github.com[YOUR_USERNAME]/[YOUR_REPO].git
cd [YOUR_REPO]
g++ -O3 -march=native -fopenmp chuma.cpp -o chuma
```

#### Compile CUDA GPU Version (`chomvg`)
```bash
# Adjust -arch=sm_XX to match your GPU (e.g., sm_80 for A100, sm_86 for RTX 3090, sm_89 for RTX 4090)
nvcc -O3 -arch=sm_89 -Xcompiler -fopenmp -DUSE_CUDA chomvg.cpp cuda_kernels.cu -o chomvg
```

---

## Usage Modes & Quick Start

Both `chuma` and `chomvg` support **three execution modes**:

### Mode 1: On-the-Fly Build & Run (Single-End / Paired-End)

**Single-End Read Counting:**
```bash
chuma -o results/run1 reference.fasta sample1.fq.gz sample2.fq.gz
```

**Paired-End Read Counting + Variant Calling (`-p -v`):**
*(Note: In `-p` mode, list all R1 files followed by all R2 files in matching order)*
```bash
chuma -p -v -o results/run1 reference.fasta sample1_R1.fq.gz sample2_R1.fq.gz sample1_R2.fq.gz sample2_R2.fq.gz
```

### Mode 2: Pre-Compile Flat-Map Index (`-E`)

Build and export a binary `.chk` index file once to bypass FASTA parsing in future runs:
```bash
chuma -E ref_index.chk -k 20 -w 1 reference.fasta
```

### Mode 3: Fast Mapping Using Pre-Built Index (`-L`)

Load the `.chk` index directly (`k` and `-w` are auto-detected from the index layout):
```bash
chuma -L ref_index.chk -p -v -o results/run1 sample1_R1.fq.gz sample1_R2.fq.gz
```

### Protein Ortholog Mapping Mode (`-P`)

Map query protein sequences using the reduced Murphy10 amino acid alphabet:
```bash
chuma -P -k 6 -o results/protein_hits reference_proteins.fasta query_proteins.fasta
```

### GPU-Accelerated Execution (`chomvg`)
```bash
chomvg -p -v -o results/gpu_run reference.fasta sample1_R1.fq.gz sample1_R2.fq.gz
```

---

## Command-Line Options

| Option | Description | Default |
| :--- | :--- | :--- |
| `-E <file>` | Export compiled flat-map index to `<file>` and exit | Off |
| `-L <file>` | Load pre-built flat-map index from `<file>` (skips FASTA build) | Off |
| `-k <int>` | K-mer seed length (`20` for DNA, `6` for Protein `-P`) | `20` / `6` |
| `-w <int>` | Reference indexing window step (stride) | `1` |
| `-W <int>` | Query read scanning window step (stride) | `1` |
| `-r <int>` | Repeat mask cutoff (`0` = disabled) | `0` |
| `-g <file>` | GFF3 file for exon/intron genomic carving | None |
| `-p` | Enable Paired-End processing mode | Off |
| `-P` | Enable Protein mapping mode (Murphy10 alphabet) | Off |
| `-s` | Enable strand-specific mode | Off |
| `-v` | Enable variant calling and generate VCFv4.2 output | Off |
| `-o <str>` | Output file prefix | `result` |
| `-t <int>` | Number of OpenMP CPU threads | Max available |
| `-h` | Show help message | — |

---

## Output Files

- **`<prefix>_<sample>_counts.txt`**: Per-sample expression table (`Gene_ID`, `Length`, `Count`, `TPM`).
- **`global_expression_counts_matrix.txt` / `global_expression_tpm_matrix.txt`**: Integrated multi-sample expression matrices.
- **`<prefix>_<sample>_variants.vcf`** *(with `-v`)*: Filtered VCFv4.2 calls (`DP >= 5.0`, `AF >= 0.05`, dense cluster-masked).
- **`<prefix>_<sample>_query_protein_top5.txt`** *(with `-P`)*: Top 5 reference ortholog hits with query/target coverage (`%`).

---

## Interactive Algorithm Overview & Web Portal

- **Interactive Visual Walkthrough:** `https://[YOUR_USERNAME].github.io/[YOUR_REPO]/animation.html`
- **KINGS-OWL Web Portal:** `https://[YOUR_UNIVERSITY_SERVER]/kings-owl/`
