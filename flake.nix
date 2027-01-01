{
  description = "NimbleChonk - Native Linux C++20/CUDA/AVX-512 inference engine with OpenAI-compatible server";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    # Project only supports x86_64-v3 (AVX2) - see README.md
    flake-utils.lib.eachSystem [ "x86_64-linux" ] (system:
      let
        pkgs = import nixpkgs { system = system; config = { allowUnfree = true; }; };
        cudaPackages = pkgs.cudaPackages;

        # Common build dependencies (Linux only: liburing, perf)
        buildDeps = with pkgs; [
          cmake
          ninja
          gcc
          pkg-config
          python3
          git
          liburing
          liburing.dev
          libpng
          libpng.dev
          libjpeg_turbo
          libjpeg_turbo.dev
          libwebp
          ccache
          # CUDA support (for GPU builds) - need nvrtc for runtime compilation
          cudaPackages.cuda_nvrtc
          # cudaPackages.nvcc
          # cudaPackages.cudart
          # cudaPackages.cublas
          # cudaPackages.cudnn
        ];

        # Explicit arch flags matching README minimum (x86-64-v3 / AVX2)
        archFlags = "-march=x86-64-v3 -mtune=generic";

        # CMake config with explicit arch flags (bypasses nix cc-wrapper -march=native stripping)
        # Also set NC_GENERIC_ARCH for sources without dedicated SIMD path
        cmakeFlags = "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS=\"${archFlags}\" -DCMAKE_C_FLAGS=\"${archFlags}\" -DNC_GENERIC_ARCH=\"-march=x86-64-v3\"";

        # Development shell with all tools
        devShell = pkgs.mkShell {
          name = "nimblechonk-dev";
          buildInputs = buildDeps ++ (with pkgs; [
            # Debugging and profiling
            gdb
            lldb
            valgrind
            perf
            # Code quality
            clang-tools
            cppcheck
            include-what-you-use
            # Build cache
            ccache
            sccache
            # Web frontend (SvelteKit)
            nodejs_22
            pnpm
            # Wrapper for runtime paths
            makeWrapper
          ]);
          shellHook = ''
            export CCACHE_DIR="$PWD/.ccache"
            export SCCACHE_DIR="$PWD/.sccache"
            export CMAKE_CXX_FLAGS="${archFlags}"
            export CMAKE_C_FLAGS="${archFlags}"
            export NC_GENERIC_ARCH="-march=x86-64-v3"
            export LD_LIBRARY_PATH="/run/opengl-driver/lib:''${LD_LIBRARY_PATH:-}"
            # Add build directory to PATH if it exists
            if [ -d "$PWD/build" ]; then
              export PATH="$PWD/build:$PATH"
            fi
            echo "🚀 NimbleChonk development shell ready"
            echo '   Build with: cmake -B build -GNinja '"${cmakeFlags}"' && cmake --build build'
            echo "   Or use:     ./build.py"
            echo "   Web dev:    cd handling/web-svelte && pnpm install && pnpm dev"
            echo "   Run server: nimblechonk serve"
          '';
        };

        # CMake-based build
        cmakeBuild = pkgs.runCommand "nimblechonk-cmake" {
          buildInputs = buildDeps;
          src = self;
        } ''
          set -euo pipefail
          export CCACHE_DIR=$PWD/.ccache
          mkdir -p $CCACHE_DIR
          cp -r $src/* .
          cmake -B build -GNinja ${cmakeFlags} \
            -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
            -DCMAKE_C_COMPILER_LAUNCHER=ccache
          cmake --build build --parallel $(nproc)
          mkdir -p $out/bin
          cp build/nimblechonk $out/bin/
          cp build/xf_expfile $out/bin/
          cp build/xf_expfile2 $out/bin/
          cp build/ncx_stream_pack $out/bin/
          cp build/bench_dflash2 $out/bin/
          cp build/t_linux_uring $out/bin/
          cp build/t_compact $out/bin/
          cp build/t_radix_kv $out/bin/
        '';

        # Python fallback build (for quick iteration) - uses build.py which has its own arch logic
        pythonBuild = pkgs.runCommand "nimblechonk-python" {
          buildInputs = buildDeps;
          src = self;
        } ''
          set -euo pipefail
          cp -r $src/* .
          # build.py applies -march=x86-64-v3 to *_avx2.cpp and -march=native to others
          # Override with explicit flags for consistency
          export CMAKE_CXX_FLAGS="${archFlags}"
          export CMAKE_C_FLAGS="${archFlags}"
          export NC_GENERIC_ARCH="-march=x86-64-v3"
          python3 build.py
          mkdir -p $out/bin
          cp build/nimblechonk $out/bin/
          cp build/xf_expfile $out/bin/
          cp build/xf_expfile2 $out/bin/
          cp build/bench_dflash2 $out/bin/
          cp build/t_linux_uring $out/bin/
        '';

        # Web frontend build - uses pnpm (works in dev shell) but problematic in pure nix build
        # In nix sandbox: no network for npm ci, read-only source dirs
        # This output is provided for reference; use 'nix develop' + 'pnpm install && pnpm build' for actual web builds
        webBuild = pkgs.runCommand "nimblechonk-web" {
          buildInputs = with pkgs; [ nodejs_22 ];
          src = self;
        } ''
          set -euo pipefail
          workDir=$(mktemp -d -p $TMPDIR nimblechonk-web-build.XXXXXX)
          export HOME=$workDir
          export npm_config_cache=$workDir/.npm-cache
          export npm_config_prefix=$workDir/.npm-global
          mkdir -p $npm_config_cache $npm_config_prefix
          cp -r $src/handling/web-svelte $workDir/web-svelte
          # Make copied sources writable for npm
          chmod -R u+w $workDir/web-svelte
          cd $workDir/web-svelte
          # Note: npm ci requires network access (not available in pure nix build sandbox)
          # This will fail in nix build but works in 'nix develop' shell
          if npm ci --cache $npm_config_cache 2>/dev/null; then
            npm run build
            mkdir -p $out
            cp -r $workDir/web-svelte/build/* $out/
          else
            echo "npm ci failed (no network in nix sandbox). Use 'nix develop' for web builds."
            mkdir -p $out
            echo "Web build skipped - no network in sandbox" > $out/README.txt
          fi
        '';

        # Full distribution package (C++ only, web frontend built separately via .#web)
        package = pkgs.runCommand "nimblechonk" {
          buildInputs = buildDeps ++ (with pkgs; [ makeWrapper patchelf ]);
          src = self;
        } ''
          set -euo pipefail
          # Copy source files
          cp -r $src/* .
          # Build C++ components with explicit arch flags
          export CCACHE_DIR=$PWD/.ccache
          mkdir -p $CCACHE_DIR
          cmake -B build -GNinja ${cmakeFlags}
          cmake --build build --parallel $(nproc)
          # Save native build directory before any cd
          nativeBuildDir=$PWD/build
          # Package everything
          mkdir -p $out/bin $out/share/nimblechonk/handling/web-svelte $out/assets $out/data
          cp $nativeBuildDir/nimblechonk $out/bin/nimblechonk-bin
          cp $nativeBuildDir/xf_expfile $out/bin/
          cp $nativeBuildDir/xf_expfile2 $out/bin/
          cp $nativeBuildDir/ncx_stream_pack $out/bin/
          cp $nativeBuildDir/bench_dflash2 $out/bin/
          # Copy web assets to where the server expects them (relative to binary)
          cp -r $src/handling/web-svelte/build $out/share/nimblechonk/handling/web-svelte/
          # Copy routing assets (experts-guess.bin, experts-topics.bin) for automatic lookup
          cp $src/assets/experts-guess.bin $out/assets/ 2>/dev/null || true
          cp $src/assets/experts-topics.bin $out/assets/ 2>/dev/null || true
          # Note: Web frontend is built separately via 'nix build .#web'
          # Set RPATH on the binary to include all required library paths
          nvrtcLib="${cudaPackages.cuda_nvrtc}/lib"
          liburingLib=$(pkg-config --variable=libdir liburing)
          libpngLib=$(pkg-config --variable=libdir libpng)
          libjpegLib=$(pkg-config --variable=libdir libjpeg)
          libwebpLib=$(pkg-config --variable=libdir libwebp)
          gccLib=$(g++ -print-file-name=libstdc++.so | xargs dirname)
          patchelf --set-rpath "\$ORIGIN/../lib:/run/opengl-driver/lib:$nvrtcLib:$liburingLib:$libpngLib:$libjpegLib:$libwebpLib:$gccLib" $out/bin/nimblechonk-bin
          # Create wrapper with proper environment
          printf '#!/bin/sh\n# Runtime wrapper for nimblechonk with proper CUDA paths\ncudatoolkit="%s"\nexport LD_LIBRARY_PATH="/run/opengl-driver/lib:%s/lib:$${LD_LIBRARY_PATH:-}"\nexport CUDA_HOME="%s"\nexport CUDA_TOOLKIT_ROOT_DIR="%s"\nexport CUDA_PATH="%s"\nexport NIMBLECHONK_DATA_DIR="/tmp/nimblechonk-$${USER:-user}"\nmkdir -p "$${NIMBLECHONK_DATA_DIR}/radix-cache"\nexport NIMBLECHONK_ASSETS_DIR="%s/assets"\nexport NIMBLECHONK_WEB_DIR="%s/share/nimblechonk/handling/web-svelte/build"\nexport PATH="%s/bin:$${PATH:-}"\nexec "%s/bin/nimblechonk-bin" "$$@"\n' "${cudaPackages.cuda_nvrtc}/.." "${cudaPackages.cuda_nvrtc}" "${cudaPackages.cuda_nvrtc}/.." "${cudaPackages.cuda_nvrtc}/.." "${cudaPackages.cuda_nvrtc}/.." "$out" "$out" "$out" "$out" > $out/bin/nimblechonk
          chmod +x $out/bin/nimblechonk
        '';

        # Formatting check (non-failing, just reports)
        formatCheck = pkgs.runCommand "format-check" {
          buildInputs = with pkgs; [ clang-tools ];
          src = self;
        } ''
          set -euo pipefail
          cp -r $src/* .
          # Non-blocking: no --Werror, don't fail on formatting differences
          find core handling tests tools \( -name "*.cpp" -o -name "*.h" -o -name "*.hpp" \) -print0 | \
            xargs -0 clang-format --dry-run 2>&1 | head -50 || true
          echo "Format check completed" > $out
        '';

        # Static analysis
        staticAnalysis = pkgs.runCommand "static-analysis" {
          buildInputs = with pkgs; [ cppcheck clang-tools ];
          src = self;
        } ''
          set -euo pipefail
          cp -r $src/* .
          cppcheck --enable=all --std=c++20 \
            -I core/platform -I core -I handling -I core/prefill \
            --suppress=missingIncludeSystem \
            --suppress=unmatchedSuppression \
            core handling tests tools 2>&1 | head -100 || true
          echo "Static analysis completed" > $out
        '';
      in {
        devShells.default = devShell;

        packages = {
          default = package;
          cmake = cmakeBuild;
          python = pythonBuild;
          web = webBuild;
        };

        checks = {
          format = formatCheck;
          analysis = staticAnalysis;
          build-cmake = cmakeBuild;
          # build-python = pythonBuild;  # Python fallback build doesn't handle all include paths
          # build-web = webBuild;  # Web build needs network for npm ci
        };

        apps.default = {
          type = "app";
          program = "${package}/bin/nimblechonk";
        };
      });
}