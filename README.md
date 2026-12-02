# xr-environments

openKylin XR 的可独立安装环境数据。`xr-environment-qingkong` 逐字节保留晴空 0.1.1 全景。`xr-environment-aether` 安装其余四项官方天象和五个主题入口，并依赖晴空数据包。

## 构建与文件

```sh
dpkg-buildpackage -us -uc -b
```

运行时内容安装到 `/usr/share/xr/environments/qingkong/`：

- `environment.json`：版本、方向、色彩、采样和纹理摘要。
- `qingkong-360.png`：4096×2048、sRGB、完整 equirectangular 全景。
- `ARTWORK-LICENSE.txt`：美术资产的原有授权边界。

这是 `Architecture: all` 的纯数据包，没有安装脚本、网络下载、服务、自启动、硬件访问或 runtime 默认值修改。包内容可在任何目录解包检查；Shell 实现后通过环境 ID `qingkong` 选择它。

| 天象 | 运行时全景 | 2D Portal 偏好 |
| --- | --- | --- |
| 晴空 | `qingkong-360.png`，0.1.1 原文件 | `prefer-light` |
| 流霞 | `liuxia-360.png`，1.0.1，4096×2048 sRGB | `prefer-light` |
| 星野 | `xingye-360.png`，4096×2048 sRGB | `prefer-dark` |
| 灵透 | 视频透视 | 亮度自适应，默认 `prefer-light` |
| 晶透 | 光学透视、零背景发光 | `prefer-dark` |

五项主题均包含 512×288 sRGB 封面。`/usr/share/xr/themes/aether.<id>/theme.json` 指向各主题的环境数据目录，清单分别锁定全景与封面的 SHA-256。流霞和星野的 `environment.json` 也可直接交给合成器的 `--environment` 参数。

## 当前资产版本

`0.1.1` 使用连续球面方向场进行天空/地面低频色彩归一化，并在线性色彩空间按方向夹角平滑融合；原六方向素材保留在设计资产中。本包仅替换最终 PNG 与版本/摘要，保持 4096×2048、完整经纬投影和原有采样坐标。

导入时已核对 PNG 与设计的 `scene.json` 纹理摘要一致、与 GLB 内嵌 PNG 逐字节相同，并核对六张源图摘要及 `preview-checks.json` 的连续球面处理记录。这些记录属于设计方的桌面预览范围；包构建和摘要检查不代表新版已在 Shell 或头显中验收。旧资产保留在 Git 历史中。

## 渲染约定

世界坐标为 +Y 向上、-Z 正前、+X 右侧。纹理图片左上角为 UV 原点：

```text
direction = normalized world-space view ray
u = fract(atan2(direction.x, -direction.z) / (2*pi) + 0.5)
v = 0.5 - asin(clamp(direction.y, -1, 1)) / pi
```

前方位于 `(u,v)=(0.5,0.5)`，右侧 `(0.75,0.5)`，左侧 `(0.25,0.5)`，背面为 U 接缝。U repeat、V clamp；按 sRGB 解码后在线性空间采样/合成。采样方向来自世界朝向，忽略相机位置；不跟随头部旋转锁屏。每眼使用各自视线，环境本身位于无限远。

全景中画出的丝带、地面与反射没有近景深度或碰撞。原 GLB 保留在设计资产中供预览；运行包只包含完整纹理，避免在同一包中重复嵌入一份 PNG。桌面 glTF/WebGL 检查不等于 Rust Shell 或头显验收。

## 天象烘焙与离线门禁

`artwork-source/` 保存流霞、星野的原始 3×2 ImageGen 方向图。每行由左到右，顺序为前、右、后、左、天顶、天底。两份原图以 SHA-256 锁定在对应 `environment.json`。

生成使用 Codex 内建 ImageGen。流霞方向图采用低色温暮金、黛紫丝带远山和柔暖雾反光，星野方向图采用墨蓝静夜、宽幅低频蓝灰云带及幽暗远景，排除尖锐星点和点光源。两套方向图保持四面等高地平线，无近景假视差。五张主题封面分别以澄澈蓝天、暖金杏色暮雾、低对比墨蓝夜雾、日光实景书桌与透明空中薄片、深底冰青光学晶格为主，均采用独立的 16:9 构图，无文字。灵透和晶透的图像只用于主题选择器。

在包含两个 `*-atlas.png` 与五个 `*-cover.png` 的源图目录上运行 `python3 tools/bake_aether.py bake SOURCE_DIR`。单独重烘焙已入库的流霞全景可运行 `python3 tools/bake_aether.py rebake-panorama liuxia`。脚本使用 NumPy 与 Pillow，去除拼图细线，以 110° 采样范围重投影六向视图。流霞以平滑五次函数融合相邻面的重叠区，沿完整经度环平滑线性曝光与色度，单独保留地平线轮廓细节。星野使用独立的暗场参数和空间低通，抑制单像素峰值。

`python3 tools/bake_aether.py verify AETHER_COMPILER` 检查 PNG 尺寸、封面和纹理 SHA-256。对流霞和星野，它逐行校验 U 接缝、极点及全周相邻经度采样的最大步进，再遍历四个面交界各 ±5° 的完整纬度窗口。窗口使用跨约 6° 的 RGB 最大变化和 `R-B` 暖色差变化识别窄色带。流霞在 `U=0.375` 窗口内的暖色差最大变化从 30 降到 17 个 sRGB 码值，P99 从 17 降到 9 个码值。全周相邻步进最大值从 9 降到 3 个码值。星野另检验北极盖的相邻采样和 72 Hz 快速转头代理的亮度变化。

`AETHER_COMPILER` 是 `xr-agxrui-bridge` 工作区 `ag-xrui-schema` crate 的 `aether-compiler` 二进制。它使用实际全景逐像素扫描得出的保守线性 RGB 包络检验整个采样域的前景和强调色，强制 `Lc >= 75` 和零内阴影。灵透按视频输入全亮度范围检查，晶透按零背景发光的渲染色检查。物理环境光下的光学对比度、真实扫描输出及佩戴转头属于额外实机验收。

## 维护边界

环境 schema 是本仓的输入格式；Shell 消费受支持的版本。未知版本应明确拒绝并使用 Shell 内建恢复背景。协议变更与纯纹理替换分别管理版本。

当前为本地开发包。美术的来源与使用记录保留在原设计任务；此处没有为美术重新指定开放分发许可证。打包文件按 GPL-3.0-or-later 维护，见 `LICENSE.md`；美术说明随包保存。
