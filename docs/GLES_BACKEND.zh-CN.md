# MHGURecomp OpenGL ES 后端（实验性，面向 H700 / Linux）

本分支给 [MHGURecomp](https://github.com/morerokk/MHGURecomp) 增加了一个 **OpenGL ES 3.1/3.2 后端**，用于在没有可用
Vulkan 驱动的低端 Linux 掌机上运行《怪物猎人 XX / Generations Ultimate》。目前主要目标硬件是全志 **H700**
（4×Cortex-A53、Mali-G31 MP2、640×400 屏幕、1GB 级内存、ROCKNIX Linux）。

> **状态：实验性 / WIP。** 已在 H700 上进到标题/菜单/村庄（含自由移动），但尚未完成全游戏流程验证，部分特效缺失。
> **本仓库不包含任何游戏文件。** 需要自备 MHGU 1.4.0 的 `exefs`/`romfs` 并自行生成游戏代码库（`mhgugame.so`）。

![H700 村庄，默认原版画质](images/h700-village-original-quality.png)

*H700 在 640×400 下使用原版画质默认配置（保留抗锯齿、阴影、光照和 UI）的村庄截图。*

## 本分支改了什么

- **`runtime/nvn/gles/gles.c`**（新增，约 360KB）：把 NVN 命令列表直接翻译成 OpenGL ES 调用，复用 Maxwell→GLSL 着色器翻译，
  在 GLES 后端里适配 GLSL ES 3.1（去除不支持的扩展/语法、按名字绑定 attribute/output、处理 Vulkan/GLES 的 Y 方向与翻转差异等）。
- **`runtime/nvn/gles/mhgu_fs_defaults.h`**：可选的实验性 shader 变体。
- **`runtime/nvn/gles/glibc_compat.c/.h`**：给 glibc 2.35 补 `strlcpy`/`strlcat`/`arc4random`。
- **`runtime/cpu.h`**：Linux 下也采用 64GB `GUEST_BASE`（与 Android 一致）；游戏代码库需用相同配置生成。
- **`runtime/gamelib.c`**：支持 `MHGU_GAMELIB_ID` 覆盖，便于加载 ID 不同的 prebuilt `mhgugame.so`。
- `overlay.h`、`bottom_hud.h`、`main.c`、`ui.c`、`translate.c` 和平台层的小改动，用于在无 Vulkan 时通过编译并创建 GLES 3.1 上下文。
- **`tools/build_gles.sh`**：独立的 Zig 交叉编译脚本（aarch64 Linux / glibc 2.35）。

基线上游版本为 **`0.22.4`**。

## H700 性能实测

环境：H700、640×400、ROCKNIX Linux、`MHGU_GPUL=3`，村庄菜单稳态：

| 指标 | 原版画质默认配置 |
|---|---:|
| 帧时间 / HUD | 149–166 ms（约 **6 FPS**，HUD 173.5 ms） |
| GPU Scene | 57.7–58.3 ms |
| GPU Post（原版 FXAA） | 40.1–40.2 ms |
| GPU Shadow | 7.2–7.4 ms |
| GPU Mask | 5.9–6.1 ms |
| GPU Depth | 约 0.1 ms |
| CPU exec | 63–68 ms（glDraw 26.6、pass 10.0、idx 6.8、tex 5.5、ubo 4.7、attr 4.3） |
| Draws/frame | 513–532 |
| Present/swap 等待 | 约 72–76 ms |

默认配置**优先保证原版观感**：保留抗锯齿、阴影、bloom/小 RT 和原始 ground/flower shader。默认开启但不改变观感的优化：

- `colorfast`：post 颜色矩阵/gamma shader（FS `7a029000`）改为等价直线矩阵/mix/gamma，gamma==1 跳过 pow。
- `overlayfast`：等价语义的 overlay passthrough + Tint（FS `7af34100`）。
- `tex_partial`：4 张 `1024×64` RGBA32F 皮肤调色板纹理首次全量上传后，每帧只传非零顶部行（村庄测试约 1MB/帧 → 0.03MB/帧）。
- `tex_rename`/`tex_nohash`、State Cache、Mesh Cache、VBO Ring、静态索引缓存。

之前的“性能优先”配置通过单采样 FXAA、跳过小 RT/深度/阴影、简化 ground/flower 等把帧时间压到 55–60ms（17–18 FPS），
但观感被否决，因此**不是默认配置**，只能通过显式环境变量开启。

**主要瓶颈和可以发力的方向：**
1. GPU Scene（约 58ms）：Mali-G31 的 3D 场景填充/overdraw/采样，硬件限制。
2. GPU Post（约 40ms）：原版 FXAA 经通用翻译后变成很重的 GLSL ES，最值得做干净的无损翻译/专用 FXAA。
3. CPU exec（约 66ms）：每帧 500+ draw 的 GLES 提交与状态切换，glDraw 一项约 26ms。

实验记录：`MHGU_SKIP_FSH=7aa34300` 可省约 2.4–2.6ms mask GPU，村庄菜单截图观感接近，但仅 opt-in 且未验证移动/战斗；
跳过 `7a8a9900` 阴影会变黑；`MHGU_GPUL=4` 会严重扭曲计时，对比请固定 `3`。

## 已知限制

- 未实现：compute dispatch、indirect draw、storage image、draw texture、NVN event。
- 未支持：MSAA、FSR、HDR、Forge ImGui overlay。
- 只做了主菜单、村庄菜单、村庄自由移动的视觉验收；任务/战斗/长时间运行等未验证。
- 本分支不面向 Android；Android 请使用上游 MHGURecomp 的 Vulkan 版。
- 欢迎基于 profiler 数据优化：Scene shader/填充、FXAA 翻译、CPU draw 提交、三场景自动回归、RK3588/Panthor 等其他 GLES 设备移植。

## 构建与运行

完整说明（环境变量、依赖、启动示例）见 [GLES_BACKEND.md](GLES_BACKEND.md)。简要步骤：

1. 自备 MHGU 1.4.0 游戏文件，用上游流程 `make gen GAME=...` 并生成 aarch64 的 `mhgugame.so`（需用本分支源码生成，保证
   64GB `GUEST_BASE` 一致；已有其他来源的 `mhgugame.so` 可用 `MHGU_GAMELIB_ID` 指定其 ID）。
2. 将 SDL3 / FFmpeg / zstd / zlib 的 aarch64 头文件与 `.so` 放入 `deps/include` 和 `deps/lib`（详见 `deps/README.md`）。
3. 执行 `ZIG=/path/to/zig bash tools/build_gles.sh`，产物在 `build-gles/mhgurecomp_gles`。
4. 参考 `tools/run_h700_example.sh` 在 H700 上设置 `MHGU_DATA_DIR`、`MHGU_GAMELIB_ID` 等环境变量后启动；需要 Wayland 会话。

## 许可与致谢

- 上游：[morerokk/MHGURecomp](https://github.com/morerokk/MHGURecomp)（MIT），保留上游 `LICENSE` 和 `THIRD_PARTY_NOTICES`。
- 《怪物猎人 XX / Generations Ultimate》版权归 Capcom 所有；本仓库不包含任何游戏代码、数据或密钥，请自备合法 dump。
- 本项目为社区非官方项目，与 Capcom、Nintendo 或上游作者无关。