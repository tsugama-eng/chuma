#!/bin/bash
set -e

VERSION="1.0.0"
PKG_NAME="chuma_${VERSION}_amd64"

# 1. ディレクトリ準備とコンパイル
mkdir -p ${PKG_NAME}/DEBIAN ${PKG_NAME}/usr/local/bin
g++ -O3 -march=x86-64 -fopenmp chuma.cpp -o ${PKG_NAME}/usr/local/bin/chuma
chmod 755 ${PKG_NAME}/usr/local/bin/chuma

# 2. controlファイル生成
cat << EOF > ${PKG_NAME}/DEBIAN/control
Package: chuma
Version: ${VERSION}
Section: science
Priority: optional
Architecture: amd64
Depends: libc6, libstdc++6, libgomp1
Maintainer: tsugama-eng <your-email@example.com>
Description: Character-level Hash-Utilizing Mapping Algorithm
 Fast sequence mapping tool for RNA-seq quantification, variant calling, and protein mapping.
EOF

# 3. パッケージ化とAPTインデックス更新
dpkg-deb --build ${PKG_NAME}
mkdir -p docs
mv ${PKG_NAME}.deb docs/
cd docs
dpkg-scanpackages --multiversion . > Packages
gzip -k -f Packages
cd ..

# 作業用一時フォルダの削除
rm -rf ${PKG_NAME}
echo "Build complete!"
