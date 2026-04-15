# 设计史知识库 - 钧窑月白釉出戟尊

基于 RAG 的中国设计史知识检索系统，聚焦宋代钧窑月白釉出戟尊这一经典文物案例。

## 📖 项目简介

本项目构建了一个垂直领域的知识库，通过语义检索和 AI 问答，帮助用户快速获取钧窑月白釉出戟尊的历史背景、工艺特点、文化内涵等信息。

## ✨ 核心功能

- **语义检索**：基于向量检索的知识查询，支持自然语言提问
- **AI 问答**：通过 RAG 架构，返回有据可查的准确回答
- **多模态交互**：支持 Web 界面和 Python 脚本两种使用方式

## 🛠️ 技术栈

- **大语言模型**：Ollama (deepseek-r1:7b)
- **向量数据库**：ChromaDB
- **容器化部署**：Docker + Docker Compose
- **知识库构建**：基于钧窑月白釉出戟尊相关文献资料

## 🚀 快速开始

### 方式一：Web 界面

```bash
# 启动服务
docker-compose up -d

# 打开浏览器访问
http://localhost:3000
```

### 方式二：Python 脚本

```bash
# 激活环境
conda activate 2024212949

# 安装依赖
pip install requests llama-index llama-index-llms-ollama llama-index-embeddings-ollama llama-index-vector-stores-chroma chromadb docx2txt

# 单次对话
python scripts/call_deepseek.py

# 多轮对话
python scripts/chat_deepseek.py

# RAG 知识检索
python scripts/query.py

# 添加新文档到知识库
python scripts/batch_import_docs.py
```

## 📁 项目结构

```
design-history-kb/
├── docker-compose.yml          # Docker 编排配置
├── README.md                   # 项目说明
├── .gitignore                  # Git 忽略规则
├── scripts/
│   ├── call_deepseek.py        # 单次对话
│   ├── chat_deepseek.py        # 多轮对话
│   ├── batch_import_docs.py    # 构建向量库
│   └── query.py                # RAG 知识检索
├── docs/
│   ├── 秘色瓷莲花碗知识要点.md
│   └── 钧窑月白釉出戟尊知识要点.md
└── chroma_db/                  # 向量数据库（.gitignore 排除）
```

## 🎯 项目亮点

- 垂直领域深度构建，聚焦钧窑月白釉出戟尊这一经典设计案例
- 完整的 RAG 技术实践：文档解析 → 向量化 → 检索 → 生成
- Docker 容器化部署，支持一键启动
- 支持知识库动态扩展，可添加新的设计史文献

## 📄 数据来源

本项目知识库基于公开文献和资料构建：
- 秘色瓷莲花碗相关资料
- 钧窑月白釉出戟尊相关资料

## 🔄 未来计划

- [ ] 扩展到更多设计史经典案例
- [ ] 支持图像检索
- [ ] 添加更多交互方式

---

> 本项目为独立开发的个人作品，用于学习和实践 RAG 技术在设计史领域的应用。
