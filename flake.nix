{
  description = "NimbleChonk - Native Linux C++20/CUDA/AVX-512 inference engine with OpenAI-compatible server";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};

        # Common build dependencies
        buildDeps = with pkgs; [
          cmake
          ninja
          gcc
          pkg-config
          python3
          git
          liburing
          libpng
          libjpeg_turbo
          libwebp
          ccache
          # CUDA support (optional, for GPU builds)
          # Using nixpkgs' cudaPackages - may need nixpkgs.config.allowUnfree = true
          # cudaPackages.nvcc
          # cudaPackages.cudart
          # cudaPackages.cublas
          # cudaPackages.cudnn
        ];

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
          ]);
          shellHook = ''
            export CCACHE_DIR="$PWD/.ccache"
            export SCCACHE_DIR="$PWD/.sccache"
            echo "🚀 NimbleChonk development shell ready"
            echo "   Build with: cmake -B build -GNinja && cmake --build build"
            echo "   Or use:     ./build.py"
            echo "   Web dev:    cd handling/web-svelte && pnpm install && pnpm dev"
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
          cmake -B build -GNinja \
            -DCMAKE_BUILD_TYPE=Release \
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

        # Python fallback build (for quick iteration)
        pythonBuild = pkgs.runCommand "nimblechonk-python" {
          buildInputs = buildDeps;
          src = self;
        } ''
          set -euo pipefail
          cp -r $src/* .
          python3 build.py
          mkdir -p $out/bin
          cp build/nimblechonk $out/bin/
          cp build/xf_expfile $out/bin/
          cp build/xf_expfile2 $out/bin/
          cp build/bench_dflash2 $out/bin/
          cp build/t_linux_uring $out/bin/
        '';

        # Web frontend build
        webBuild = pkgs.runCommand "nimblechonk-web" {
          buildInputs = with pkgs; [ nodejs_22 ];
          src = self;
        } ''
          set -euo pipefail
          workDir=$PWD/web-build
          mkdir -p $workDir
          export HOME=$workDir
          export npm_config_cache=$workDir/.npm-cache
          export npm_config_prefix=$workDir/.npm-global
          mkdir -p $npm_config_cache $npm_config_prefix
          cp -r $src/handling/web-svelte $workDir/web-svelte
          cd $workDir/web-svelte
          npm ci --cache $npm_config_cache
          npm run build
          mkdir -p $out
          cp -r $workDir/web-svelte/build/* $out/
        '';

        # Full distribution package
        package = pkgs.runCommand "nimblechonk" {
          buildInputs = buildDeps ++ (with pkgs; [ nodejs_22 ]);
          src = self;
        } ''
          set -euo pipefail
          workDir=$PWD/web-build
          mkdir -p $workDir
          export HOME=$workDir
          export npm_config_cache=$workDir/.npm-cache
          export npm_config_prefix=$workDir/.npm-global
          mkdir -p $npm_config_cache $npm_config_prefix
          # Build C++ components
          export CCACHE_DIR=$workDir/.ccache
          mkdir -p $CCACHE_DIR
          cmake -B build -GNinja -DCMAKE_BUILD_TYPE=Release
          cmake --build build --parallel $(nproc)
          # Build web frontend
          cp -r $src/handling/web-svelte $workDir/web-svelte
          cd $workDir/web-svelte
          npm ci --cache $npm_config_cache
          npm run build
          # Package everything
          mkdir -p $out/bin $out/share/nimblechonk
          cp build/nimblechonk $out/bin/
          cp build/xf_expfile $out/bin/
          cp build/xf_expfile2 $out/bin/
          cp build/ncx_stream_pack $out/bin/
          cp build/bench_dflash2 $out/bin/
          cp -r $workDir/web-svelte/build/* $out/share/nimblechonk/
        '';

        # Formatting check
        formatCheck = pkgs.runCommand "format-check" {
          buildInputs = with pkgs; [ clang-tools ];
          src = self;
        } ''
          set -euo pipefail
          cp -r $src/* .
          find core handling tests tools -name "*.cpp" -o -name "*.h" -o -name "*.hpp" | \
            xargs clang-format --dry-run --Werror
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
            core handling tests tools 2>&1 | head -100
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
          build-python = pythonBuild;
          build-web = webBuild;
        };

        apps.default = {
          type = "app";
          program = "${package}/bin/nimblechonk";
        };
      });
}