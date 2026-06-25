## 快速启动

```bash
# 进入容器
docker start -ai minicpm

docker exec -it minicpm bash

# 首次安装前端依赖
cd frontend/mobile && npm install
cd ../../docs-app && bun install && cd ..

CUDA_VISIBLE_DEVICES=1 bash start_all.sh

# 查看日志
tail -f ./tmp/worker_0.log
tail -f ./tmp/backend_0.log

# 停止服务
pkill -f "gateway.py|worker.py" && pkill -f python -9
```


## 项目概览

本项目是 MiniCPM-o 4.5 的官方演示系统，支持三种交互模式：轮次对话、音频全双工、全模态全双工（视频+音频）。

**系统架构：**
```
浏览器 (HTTPS/WSS)
    ↓
Gateway 网关 (:8006)          ← 请求路由、负载均衡、FIFO 队列
    ↓
Worker 工作进程 (:22400+)      ← 每 GPU 一个，管理会话
    ↓
PyTorch Backend (:22500+)     ← 实际模型推理，独占 GPU
    ↓
MiniCPM-o 4.5 模型
```

---

## 根目录文件夹说明
```bash
MiniCPM-demo/
├── assets/             # 静态资源：预设人设、参考音频、样例媒体、VAD模型、UI图片
├── certs/              # HTTPS/WSS SSL证书，自签名证书可自动生成
├── core/               # 核心推理抽象层：统一接口、数据模型、处理器、能力声明
├── data/               # 运行时数据：会话录制、临时状态，不纳入版本控制
├── docker/             # Docker部署配置：compose文件、Dockerfile、容器入口脚本
├── docs/               # API文档、部署指南、协议规范、架构说明
├── docs-app/           # Next.js文档站点，构建输出到 static/docs/
├── examples/           # 独立示例：实时音频/视频流接入
├── frontend/           # 移动端React前端源码，构建输出到 static/mobile/
├── gateway_modules/    # 网关业务模块：Worker池、路由、录制、参考音频、应用可见性
├── MiniCPMO45/         # 模型核心实现：模型结构、视觉编码器、预处理、配置、Tokenizer
├── py_backend/         # PyTorch推理后端：模型加载、推理请求、音视频解码、语音/TTS
├── runtime/            # Worker与后端运行时抽象：客户端、会话生命周期、协议定义
├── scripts/            # 服务管理脚本：网关、Worker、配置、启动、安装、预热、压测、清理
├── static/             # 网关托管的静态前端：主页、各模式UI、管理后台、文档、公共组件
├── tests/              # 测试套件：API、集成、压力、模式切换、JS单元测试
└── vad/                # 语音活动检测模块：SileroVAD ONNX封装

```

## 资源需求

| 项目 | 数值 |
|------|------|
| 每 Worker 显存 | ~21.5 GB |
| 最低 GPU | 28 GB VRAM |
| 模型加载时间 | ~16 秒 |
| 模式切换延迟 | < 0.1 ms |
| 全模态双工延迟 | ~0.9s（A100）/ ~0.5s（启用 compile） |

