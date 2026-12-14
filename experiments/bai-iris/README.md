# bai-iris 的 Qwen-Image-2.1-Turbo 加载实验

2026-12-14，实验 iris-qwen21，运行 20261214-gb10-loader-01。即使文本编码用到了 Qwen，图像主干也需要独立的实现。当前 **不支持** Qwen-Image-2.1-Turbo。此次改动只修复误识别引发的崩溃，不新增生图能力。

## 证据与复跑

- Ubuntu 26.04.1 aarch64，内核 7.0.0-48-generic，GB10，驱动 595.112.07，GCC 15.2.0，CUDA 13.4.92。官方权重 [fc13ba1986fcb905854dc8de2f52eee395f49b5b](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo/tree/fc13ba1986fcb905854dc8de2f52eee395f49b5b) 的原始 BF16 文本塔、分词器、两片 DiT 与 VAE 在本地通过 SHA-256 核对。保留原目录，不重写张量名。
- [上游 iris_load_dir](https://github.com/antirez/iris.c/blob/ff97831282ecc6691710828604165da84b0616f5/iris.c#L287-L512) 只分出 Z-Image 和 FLUX.3，剩余目录按 FLUX.2 配置。实测原版 256×256、seed 42、8 步，检测为 FLUX.2 Klein Base 9B，缺少 VAE 和主干张量，未能加载分词器，上传失败后尝试 CPU，第一步去噪进程收到 SIGSEGV，退出 139。[原始日志](20261214/upstream.log)已替换本地模型根路径。停止后未继续放大分辨率，未得到图片或有效时延。
- 实验修复 [5e92b4a429e6c9113f406b7413b1eb16279c70a4](../../iris.c) 在已有配置读取窗口内识别显式声明的 transformer 类，保留无类旧目录的推断路径。用同一权重请求 1280×720 时在加载 VAE 前[明确拒绝](20261214/guard.log)，退出 1。启动日志的 Loading VAE 是 CLI 在调用加载函数前打印的。另有 [21 组配置检查](20261214/loader.log)覆盖不同头数、空白、字段顺序、已知架构、旧配置和未知架构。只验证分派能否到达缺少 VAE 的预期错误，未验已支持模型的完整渲染。

在实验分支独立干净检出中运行，QWEN 指向原始 Diffusers 目录。make cuda 会清理该检出的编译产物。避免用上游版本重跑已知崩溃。

```sh
make -j6 cuda NVCC=/usr/local/cuda/bin/nvcc
python3 experiments/bai-iris/probe.py ./iris "$QWEN"
./iris -d "$QWEN" -W 1280 -H 720 -s 8 -S 42 -p 'a red cube' -o result.png
```

若要新增支持，先对齐 Qwen3-VL 条件表示、QwenImage21Transformer2DModel 的单流注意力与位置编码、8 步专用 sigma 和 AutoencoderKLQwenImage21 的 RGBA 解码。先逐段对照参考实现，再讨论速度。没有对 ROCm 或 Windows 作运行验证。
