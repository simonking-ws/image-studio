# Image Studio

**本地离线的智能图像处理工作台** —— 智能抠图 · 换背景 · 证件照 · 智能擦除 · 换脸

图片不出本机，模型全部本地推理，**纯 CPU 即可运行**：不联网、不上传、不依赖显卡。

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/推理-ONNX%20Runtime%20CPU-005CED)
![离线](https://img.shields.io/badge/运行-完全离线-success)

**[⬇ 下载 Windows 免安装版](https://github.com/simonking-ws/image-studio/releases/latest)**　程序包 + 模型包，解压即用，不需要装 Python

![主界面](docs/screenshots/main.png)

## 为什么是它

- **不上传**：所有推理在本机完成，处理证件照、人像类素材不必担心图片外流
- **不用显卡**：ONNX Runtime CPU 推理，普通笔记本可用（抠图约 1~2 秒，擦除约 3~4 秒）
- **一套内核三种入口**：桌面界面、命令行、HTTP 接口共用同一份服务层与模型，脚本能调的界面也能调
- **加功能不用改界面**：算子插件化，参数面板由 `ParamSpec` 自动生成

## 功能

| 模块 | 能力 |
|---|---|
| 智能抠图 | 三档质量（快速 / 平衡 / 最高精度），边缘羽化、去噪点；透明结果用棋盘格底预览，可直接导出透明 PNG |
| 手动修正 | 画笔补前景、橡皮擦除，实时写回 mask |
| 换背景 | 纯色 / 渐变 / 图片 / 透明，羽化或泊松融合，前景色彩匹配 |
| 背景虚化 | 柔和高斯或散景光斑、景深过渡、边缘羽化、背景压暗 |
| 背景特效 | 景深虚化、投影、边缘光晕 |
| 图像增强 | 降噪 / 锐化 / 对比度 / 色彩 / 清晰度，强度可调 |
| 智能擦除 | 涂抹掉画面里不想要的东西，由周围内容补上。默认 **LaMa 生成式修补**（补出真实纹理，草地树叶不会糊成色带）；可选「结构延续」（沿线条方向插值，线条不被拧弯）、Telea、Navier-Stokes。**4K 大图按原始像素分块推理**（512 块 + 重叠羽化），厚洞自动改单次推理避免糊成一团 |
| 换脸 | insightface 检测 + inswapper 替换，多脸可选 |
| 证件照 | 6 种规格 @300DPI、**等比缩放裁剪（不拉伸人脸）**、**人物严格居中**（左右不足补纯色背景）、头顶留白自动适配、纯色背景、6 寸拼版；构图可选「人物居中 / 人脸居中」；导出写入 300DPI 元数据，打印尺寸即规格尺寸 |
| 批量处理 | 文件夹批量 + 断点续传，中断后可继续 |
| HTTP API | 界面内一键开启本地 REST 服务（自定义端口、可局域网访问），也可 `--api` 无界面常驻 |
| 主题 | 深色 / 亮色一键切换（`Ctrl+Shift+T`），记忆选择；棋盘格与图标随主题变化 |

## 下载（免安装）

到 [Releases](https://github.com/simonking-ws/image-studio/releases/latest) 下载两个包：

| 附件 | 大小 | 内容 |
|---|---|---|
| `ImageStudio-v1.0.0-win64.zip` | 237 MB | 程序本体：exe + 运行时依赖 + 界面资源 + 内置示例 |
| `models-v1.0.0.zip` | 1.2 GB | 模型：insightface（人脸）+ rembg（抠图）+ LaMa（擦除） |

解压后把 `models` 目录放到 `ImageStudio` 目录里，与 exe 同级，双击即可用：

```
ImageStudio/
├── ImageStudio.exe
├── _internal/
└── models/          <- 模型包解压到这里
```

- 模型必须与 exe 同级：程序按 exe 所在目录查找 `models/`
- 只想用部分功能时，可以只解压需要的子目录，例如只放 `lama_fp32.onnx` 就有智能擦除
- 系统要求：Windows 10/11 64 位、内存 8GB 起（全部模型加载约 3GB），无需显卡

> 为什么模型单独放：GitHub 单文件上限 100MB，`inswapper_128.onnx`（517MB）、`lama_fp32.onnx`（198MB）等都超限，所以模型走 Release 附件而不是仓库。Release 页附有 SHA256，可核对下载完整性。

## 从源码运行

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载模型（约 1.2GB，走国内镜像，存到项目 models/，不占 C 盘）
python tools_download_models.py            # 全部：人脸检测 + 换脸 + LaMa 修补
python tools_download_models.py lama       # 只下智能擦除用的 LaMa（约 208MB）
#    网络不好时，也可以直接下 Release 里的 models-v1.0.0.zip 解压到项目根目录

# 3. 启动
python main.py
```

Windows 下也可以直接双击 `启动.bat`：它会自动挑选装了依赖的解释器，缺依赖先装再启动。

模型按需加载：只用抠图就不必下换脸模型，缺哪个模型只有对应功能不可用，其余照常。

## 三种用法

### 1. 桌面界面

```bash
python main.py
```

拖入图片或 `Ctrl+O` 打开，左侧选功能、右侧调参数、点「执行」。耗时任务走后台线程，界面不卡。

### 2. 命令行

```bash
# 单步
python main.py --input in.png --output out.png --op matting

# 带参数 + 多步流水线（依赖自动补齐）
python main.py --input in.png --op enhance --params '{"mode":"sharpen","strength":0.8}'
python main.py --input in.png --op matting --op background_replace --params '{"color":"#438EDB"}'

# 文件夹批量（默认断点续传）
python main.py --batch ./photos --op background_replace

# 无界面自检（验证架构与模型，不需要显示器）
python main.py --selftest
```

### 3. HTTP 接口

```bash
# 无界面常驻
python main.py --api --port 8765
python main.py --api --port 8765 --host 0.0.0.0   # 允许同局域网访问
```

也可以在界面里开启，见下节。

## HTTP 接口（REST）

工具栏点「接口」→ 填端口 → 开启。开启后程序本身就是一台 REST 服务：

![接口设置](docs/screenshots/api.png)

- **与界面共用同一进程**，模型只加载一份。界面里正在看图调参时，外部脚本照样能调；处理在服务线程串行执行，不会卡界面
- 端口自选（1024–65535），被占用会直接提示换一个，不会假装启动成功
- 监听范围可选「仅本机（127.0.0.1）」或「局域网（0.0.0.0）」，后者同网段设备用本机 IP 访问
- 勾「下次启动界面时自动开启」可记住；端口与监听范围写入 `%LOCALAPPDATA%\image-studio\config.json`（`api_port` / `api_host` / `api_autostart`）
- 关闭对话框**不会**停服务，只有点「停止接口」或退出程序才停
- 状态栏出现 `● 接口 8930` 胶囊，点它随时回到设置；浏览器打开 `http://127.0.0.1:8930/` 有可直接照抄的接口说明页

| 端点 | 说明 |
|---|---|
| `GET /` | 接口说明页（内嵌 HTML，含真实端口与 curl 示例） |
| `GET /api/health` | 服务状态、端口、算子数、模型就绪、可用擦除引擎 |
| `GET /api/operators` | 算子清单 + 参数 schema（默认值 / 范围 / 选项） |
| `POST /api/process` | 单图处理：多步流水线、依赖自动补齐 |
| `POST /api/batch` | 文件夹批量处理（断点续传） |

`/api/process` 支持三种请求形态：

```bash
# 1) 图片直传，直接拿回图片（最短路径；多步用逗号串联）
curl --data-binary "@photo.jpg" -H "Content-Type: image/jpeg" \
  "http://127.0.0.1:8930/api/process?steps=matting&raw=1" -o cutout.png

# 2) JSON：每步各带参数，默认返回 base64
curl -X POST http://127.0.0.1:8930/api/process -H "Content-Type: application/json" \
  -d '{"image_path":"D:/in.jpg","steps":[{"op":"background_replace","params":{"color":"#FFFFFF"}},{"op":"id_photo","params":{"spec":"1inch"}}]}'

# 3) 表单上传（浏览器 FormData / Postman）
curl -X POST http://127.0.0.1:8930/api/process \
  -F "image=@photo.jpg" -F "steps=matting" -F "raw=1" -o cutout.png
```

返回形态：

- `raw=1` 或 `"return":"raw"` → 直接返回图片二进制（配合 `curl -o`）
- 默认 → JSON，`image` 字段为 base64
- `"return":"none"` → 只回处理信息（配 `output_path` 直接存盘）
- 出错统一 `{"ok":false,"error":"..."}`，状态码 400 / 404 / 413 / 500

> query 里 `params` 传 JSON 对象则对所有步骤生效；`steps=a,b` 等价于数组写法。

## 界面快捷键

| 快捷键 | 功能 |
|---|---|
| `Ctrl+O` | 打开图片（也可直接把图片拖进窗口） |
| `Ctrl+W` | 关闭当前图片（有未导出编辑时会二次确认） |
| `Ctrl+S` / `Ctrl+Shift+S` | 保存 / 另存为 |
| `Ctrl+Z` / `Ctrl+Y` | 撤销 / 重做 |
| `Ctrl+Shift+T` | 切换深色 / 亮色主题 |
| `Esc` | 取消正在运行的任务 |

支持读入 PNG / JPG / WebP / BMP / TIFF。

## 效果

| 智能抠图（透明底） | 证件照（等比裁剪 + 人物居中） |
|---|---|
| ![抠图](docs/screenshots/matting.png) | ![证件照](docs/screenshots/id-photo.png) |

## 架构

```
UI 层      PySide6（画布 / 导航 / 参数面板）
入口层     桌面 UI ｜ CLI ｜ HTTP API      ← 共用服务层
服务层     任务队列 · 流水线编排 · 会话撤销 · 导出 · 批量
算子层     Operator 注册表（插件化）
AI 引擎层  ONNX Runtime 统一推理 · 模型懒加载
基础设施   模型管理 · 配置 · 日志 · 网络（CA / 镜像）
```

### 新增一个功能

在 `app/operators/` 新建文件即可，**主窗口零改动**：

```python
from app.core.context import ImageCtx
from app.core.operator import Operator, OperatorMeta, ParamSpec, register

@register
class MyOperator(Operator):
    meta = OperatorMeta(
        id="my_op",
        name="我的功能",
        group="增强",              # 左侧导航分组
        inputs=["image", "mask"],  # 依赖字段，缺失时自动补齐
        outputs=["image"],
        description="...",
    )

    def params(self):
        return [ParamSpec(name="level", label="强度", type="int",
                          default=50, min=0, max=100)]

    def run(self, ctx, options, progress, should_cancel):
        progress(50, "处理中")
        ctx.image = ...  # 修改图像
        return ctx
```

然后在 `app/operators/__init__.py` 里导入该模块。参数面板、CLI 参数、API 的 schema 都会自动出现。

### 依赖自动补齐

算子声明 `inputs`，服务层发现 `ctx` 中缺字段时，自动查找能产出它的算子先执行：

```
换背景 inputs=[image, mask]，ctx 无 mask
  → 自动先跑抠图 → 再跑换背景
```

## 目录结构

```
image-studio/
├── main.py                 # 入口（GUI / selftest / CLI / API）
├── cli.py                  # 命令行（多步流水线 + 参数）
├── app/
│   ├── bootstrap.py        # 启动引导
│   ├── core/               # ImageCtx、Operator 协议、依赖解析
│   ├── operators/          # 算子插件（新增功能放这里）
│   ├── engine/             # AI 推理封装（rembg / insightface / LaMa / 擦除算法）
│   ├── api/                # 本地 HTTP API（REST，纯标准库）
│   │   ├── server.py       # 端点与请求解析
│   │   └── service.py      # 启停 / 端口 / 生命周期（界面与 CLI 共用）
│   ├── services/           # 任务队列、流水线、会话、导出、批量
│   └── infra/              # 配置、模型管理、日志、网络
├── ui/                     # PySide6 界面
│   ├── main_window.py
│   ├── canvas.py           # 画布：缩放 / 对比 / 笔刷
│   └── panels/             # 参数面板（由 ParamSpec 自动生成）
├── packaging/              # PyInstaller spec
├── tests/                  # 回归测试（core / api / ui / 全流程）
└── samples/examples/       # 界面内置示例图
```

## 模型与数据目录

**模型**（约 1.2GB，随项目存放）：

```
models/
├── insightface/
│   ├── models/buffalo_l/          # 人脸检测 / 识别
│   └── models/inswapper_128.onnx  # 换脸
├── rembg/                         # 抠图（u2netp / isnet-general-use / birefnet）
└── lama_fp32.onnx                 # 智能擦除的 LaMa 生成式修补（208MB）
```

**配置、日志、缓存**：

- Windows：`%LOCALAPPDATA%\image-studio\`
- Linux / macOS：`~/.image-studio/`

模型缺失时 `tools_download_models.py` 会自动下载到项目 `models/` 下。

## 打包分发

```bash
python tools_build_exe.py
```

产物 `dist/ImageStudio/` 为便携版，整个文件夹拷走即可在其他机器运行：

```
dist/ImageStudio/
├── ImageStudio.exe         # 双击启动，无需安装 Python
├── _internal/              # 运行时依赖、界面资源、内置示例图
├── models/                 # 模型外置在 exe 同级（约 1.2GB）
└── README.md
```

- 模型外置在 exe 同级目录（config 自动识别打包环境），升级时只替换 exe，不必重下模型
- `samples/examples/` 的示例图打进 `_internal`，界面里「或点开一张内置示例」的卡片直接可用
- 日志：`%LOCALAPPDATA%\image-studio\logs\app.log`

分发给别人时建议拆成两个包传 Release：**程序包**（`dist/ImageStudio`，去掉 `models/`，压完约 237MB）+ **模型包**（`models/`，约 1.2GB）。GitHub 单个附件上限 2GB，`models/` 不能进仓库（单文件 100MB 硬限制）。

## 常见问题

**首次执行智能擦除要等十几秒？**
LaMa 模型 208MB，首次加载需要约 13 秒，之后常驻内存，单次推理约 3~4 秒。空闲一分钟会卸载模型释放内存。

**擦除后线条歪了 / 糊成一条色带？**
默认引擎已是 LaMa；如果想要更快，可切「结构延续」，它沿结构方向插值，但厚区域不如 LaMa 真实。

**4K 图很慢？**
大图走分块推理（512 块 + 重叠羽化），一张 4000×2468 的长条擦除约 20~30 秒，属于正常。洞不厚时会自动降采样改单次推理。

**开启接口提示端口被占用？**
同一个端口只能被一个进程监听。换一个端口，或先关掉旧实例。程序退出时会释放端口。

**证件照人脸被拉宽过？**
已修复：现在全程单一等比缩放，不再分别拉伸宽高。左右空间不足时补纯色背景而不是把人物夹回去，所以人物始终居中。若想要头顶留白更紧，把「构图对齐」切成「人脸居中」。

**打包后双击没反应 / 弹黑框？**
当前 spec 为 `console=False`（窗口模式），不会弹黑框。若异常退出，查 `%LOCALAPPDATA%\image-studio\logs\app.log`。

## 技术选型

| 环节 | 方案 |
|---|---|
| 推理 | ONNX Runtime（CPU），可切 DirectML / OpenVINO |
| 抠图 | rembg（IS-Net / BiRefNet / u2netp） |
| 换脸 | insightface + inswapper_128 |
| 智能擦除 | LaMa（生成式修补）+ 自研结构延续算法 |
| 换背景 | 经典算法（色彩迁移 + 泊松融合），不依赖扩散模型 |
| GUI | PySide6（Qt 6） |
| HTTP | Python 标准库 `http.server`，零额外依赖 |

## 合规说明

- 导出图片默认带 **AIGC 水印**（可见 + EXIF 隐式标识），符合《人工智能生成合成内容标识办法》（2025-09-01 施行）
- 换脸功能需获得人脸当事人授权，请勿用于伪造或传播误导性内容
- 各模型 license 见 `app/engine/` 内注释，商用前请逐一核对
